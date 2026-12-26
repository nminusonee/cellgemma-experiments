"""Phase 26 External Calibration on MACS-Sorted Human T Cells (GSE284664).

Implements PHASE26_PREREG.md Section 2:
  1. Builds p26_ext_eff (canonical CytoSig ligands + canonical non-CytoSig TCR effector genes:
     GZMB, PRF1, CCL3, CCL4, CD69, IL2RA) strictly from external GSE160311_all.fpkm_anno.txt.gz.
  2. Downloads GSE284664_RESET_tpm_file.csv.gz (MACS-sorted pure T cells, N=4 donors D180/D315/D320/D920,
     18h co-culture with antigen-engineered A549: CAR, TCR, RESET, DARIC vs non-cognate UTD).
  3. Verifies Fail-Closed Gate: min_donor g_eff_geom(x_Tcell) >= 0.50 (with 0.25 per-subunit TCR floor).
  4. Calibrates (c_syn, gamma_syn) on the locked grid {0.5, 1.0, 2.0, 4.0, 6.0, 8.0} x {1, 2, 3}
     for BOTH p26_canon and p26_ext_eff using the minimal canonical target probe (B2M=1, ICAM1=1).

Zero target-holdout leakage (does NOT touch GSE205864 or GSE272885). Zero hardcoded local paths.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.build_phase25_synapse_prior import (
    fetch_gse160311,
    load_gse160311_deltas,
)
from benchmarks.lab_utility import check_safety_guardrails, compute_signal_delta, load_progeny, score_q1, score_q2
from simulator.pairwise_cytosig import (
    CYTOSIG_LIGAND_ALIASES,
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

GSE284664_TPM_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284664/suppl/GSE284664_RESET_tpm_file.csv.gz"
)
P25_DIR = REPO / "benchmarks" / "data" / "phase25_priors"
OUT_DIR = REPO / "benchmarks" / "data" / "phase26_priors"
RAW_DIR = OUT_DIR / "raw"
MANIFEST_PATH = OUT_DIR / "phase26_calibration_manifest.json"

EXTRA_EFFECTOR_GENES: tuple[str, ...] = ("GZMB", "PRF1", "CCL3", "CCL4", "CD69", "IL2RA")
DONORS: tuple[str, ...] = ("D180", "D315", "D320", "D920")
# Locked donor-paired (nostim -> stim, cognate_value) arms per PHASE26_PREREG.md Section 2
LOCKED_ARMS: tuple[tuple[str, str, str, float], ...] = (
    ("CAR", "CAR_nostim_rapa", "CAR_stim_rapa", 1.0),
    ("TCR", "TCR_nostim_norapa", "TCR_stim_norapa", 1.0),
    ("RESET", "RESET_nostim_rapa", "RESET_stim_rapa", 1.0),
    ("DARIC", "DARIC_nostim_rapa", "DARIC_stim_rapa", 1.0),
    ("UTD", "UTD_nostim_rapa", "UTD_stim_rapa", 0.300),
)
C_SYN_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0)
GAMMA_GRID: tuple[int, ...] = (1, 2, 3)
RELAXATION_RATE_18H: float = 18.0 / 24.0


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_gse284664_tpm() -> tuple[Path, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "GSE284664_RESET_tpm_file.csv.gz"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        print(f"Fetching {GSE284664_TPM_URL} ...", flush=True)
        req = urllib.request.Request(GSE284664_TPM_URL, headers={"User-Agent": "CellduoReplay/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r, part.open("wb") as fh:
            while b := r.read(1 << 20):
                fh.write(b)
        os.replace(part, dest)
    digest = sha256(dest)
    print(f"GSE284664_RESET_tpm_file.csv.gz sha256={digest} bytes={dest.stat().st_size}", flush=True)
    return dest, digest


def build_extended_synapse_vector(
    p16_npz: Path, lr_tsv: Path, median_delta: dict[str, float], species: str
) -> tuple[Path, float, dict[str, Any]]:
    """Build p26_ext_eff vector: canonical CytoSig ligands U EXTRA_EFFECTOR_GENES from GSE160311."""
    with np.load(p16_npz, allow_pickle=False) as z:
        genes = [str(g) for g in z["genes"]]
    priors = CytoSigPriors.from_npz(genes, p16_npz, lr_tsv)
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    lig_idx = sorted({l_i for edges in priors.cytokine_lr_edges for l_i, _ in edges})
    ext_idx_set = set(lig_idx)
    added_extra = []
    for eg in EXTRA_EFFECTOR_GENES:
        if eg in g2i:
            ext_idx_set.add(g2i[eg])
            added_extra.append(eg)
    ext_idx = sorted(ext_idx_set)
    ext_upper = [genes[i].upper() for i in ext_idx]

    # Same zero-fit scale anchor s_R (median L2 norm on canonical CytoSig ligand rows L)
    r_sub = priors.response_matrix[lig_idx]
    if priors.gene_confidence is not None:
        r_sub = r_sub * priors.gene_confidence[lig_idx, None]
    col_norms = np.linalg.norm(r_sub, axis=0)
    nz_norms = col_norms[col_norms > 0.0]
    s_R = float(np.median(nz_norms)) if nz_norms.size > 0 else 1.0

    alias_lookup: dict[str, tuple[str, ...]] = {"FASL": ("FASLG", "FASL")}
    for syms in CYTOSIG_LIGAND_ALIASES.values():
        for s in syms:
            alias_lookup.setdefault(s.upper(), tuple(x.upper() for x in syms))

    def _lookup(gu: str) -> float:
        if gu in median_delta:
            return float(median_delta[gu])
        for alt in alias_lookup.get(gu, ()):
            if alt in median_delta:
                return float(median_delta[alt])
        return 0.0

    raw_u = np.array([max(0.0, _lookup(gu)) for gu in ext_upper], dtype=np.float64)
    norm_u = float(np.linalg.norm(raw_u))
    if norm_u <= 0.0:
        raise ValueError(f"Zero positive effector induction in GSE160311 on {species} extended effector set")
    v_syn = raw_u / norm_u

    out_npz = OUT_DIR / f"synapse_effector_ext_{species}.npz"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        genes=np.asarray(ext_upper),
        weights=v_syn,
        s_R=np.asarray([s_R], dtype=np.float64),
    )
    order = np.argsort(-v_syn)
    top = [
        {"gene": ext_upper[i], "weight": float(v_syn[i]), "raw_median_delta": float(_lookup(ext_upper[i]))}
        for i in order[:20]
        if v_syn[i] > 0.0
    ]
    info = {
        "npz": out_npz.name,
        "sha256": sha256(out_npz),
        "n_genes": len(ext_upper),
        "n_positive": int((v_syn > 0.0).sum()),
        "added_extra_genes": added_extra,
        "s_R": s_R,
        "top_genes": top,
    }
    print(f"\n[{species}] Saved {out_npz.name} ({info['n_positive']}/{len(ext_upper)} positive, extra={added_extra}, s_R={s_R:.4f}):", flush=True)
    for row in top[:12]:
        print(f"  {row['gene']:<10} w={row['weight']:.4f}  (raw GSE160311 delta={row['raw_median_delta']:+.3f})", flush=True)
    return out_npz, s_R, info


def load_gse284664_tpm(tpm_path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load GSE284664_RESET_tpm_file.csv.gz into log1p(TPM) vectors keyed by sample name."""
    with gzip.open(tpm_path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip().strip('"') for h in next(reader)]
        # Identify sample columns (start with donor prefix D180/D315/D320/D920 or contain _stim/_nostim)
        sample_cols: list[tuple[int, str]] = []
        gene_col: int | None = None
        for idx, h in enumerate(header):
            hl = h.lower()
            if any(h.startswith(f"{d}_") for d in DONORS):
                sample_cols.append((idx, h))
            elif gene_col is None and hl in ("gene_symbol", "genesymbol", "gene_name", "symbol", "hgnc_symbol", "gene"):
                gene_col = idx
        if gene_col is None:
            # Check non-sample columns for symbol column (prefer second col if col 0 is Ensembl ID)
            non_sample = [i for i in range(len(header)) if all(i != sc[0] for sc in sample_cols)]
            gene_col = non_sample[-1] if non_sample else 0
        print(f"GSE284664 header ({len(header)} cols): gene_col={gene_col} ({header[gene_col]!r}), n_samples={len(sample_cols)}", flush=True)
        print(f"  First 6 sample cols: {[s for _, s in sample_cols[:6]]}", flush=True)

        gene_acc: dict[str, list[np.ndarray]] = {}
        s_indices = [i for i, _ in sample_cols]
        max_col = max(max(s_indices), gene_col)
        for row in reader:
            if len(row) <= max_col:
                continue
            raw_g = row[gene_col].strip().strip('"')
            if "_ENSG" in raw_g:
                raw_g = raw_g.rsplit("_ENSG", 1)[0]
            g = raw_g.strip().upper()
            if not g or g in ("NA", "-", "NAN"):
                continue
            vals = np.array([float(row[i]) if row[i] not in ("", "NA", "NaN") else 0.0 for i in s_indices], dtype=np.float64)
            gene_acc.setdefault(g, []).append(vals)

    genes = sorted(gene_acc.keys())
    n_s = len(sample_cols)
    mat = np.zeros((n_s, len(genes)), dtype=np.float64)
    for gi, g in enumerate(genes):
        vecs = gene_acc[g]
        mean_tpm = vecs[0] if len(vecs) == 1 else np.mean(np.stack(vecs, axis=0), axis=0)
        mat[:, gi] = np.log1p(np.maximum(mean_tpm, 0.0))

    samples = {s_name: mat[pos] for pos, (_, s_name) in enumerate(sample_cols)}
    return genes, samples


def tcr_gate_geom(vec: np.ndarray, g2i: dict[str, int], floor: float = 0.25) -> tuple[float, dict[str, float]]:
    markers = ("CD3D", "CD3E", "CD3G", "CD247")
    s_rec = max(float(np.sqrt(np.mean(np.maximum(vec, 0.0) ** 2))), 1e-6)
    ratios = {m: float(max(vec[g2i[m]], 0.0) / s_rec) if m in g2i else 0.0 for m in markers}
    vals = np.array([max(ratios[m] - floor, 0.0) for m in markers if m in g2i], dtype=np.float64)
    e = 0.0 if (vals.size < 2 or np.any(vals <= 0.0)) else float(np.exp(np.mean(np.log(vals))))
    g_eff = (e * e) / (0.25 + e * e)
    return g_eff, ratios


def attach_synapse_custom(
    priors: CytoSigPriors, syn_npz: Path, c_syn: float, gamma_syn: int
) -> tuple[CytoSigPriors, np.ndarray]:
    g2i = {g.upper(): i for i, g in enumerate(priors.genes)}
    with np.load(syn_npz, allow_pickle=False) as z:
        s_genes = [str(g).upper() for g in z["genes"]]
        s_w = np.asarray(z["weights"], dtype=np.float64)
        s_R = float(z["s_R"][0])
    syn_idx = np.array([g2i[g] for g in s_genes if g in g2i], dtype=np.int64)
    syn_wv = np.array([s_w[i] for i, g in enumerate(s_genes) if g in g2i], dtype=np.float64)
    tcr_idx = np.array([g2i[m] for m in ("CD3D", "CD3E", "CD3G", "CD247") if m in g2i], dtype=np.int64)
    tgt_idx = np.array([g2i[m] for m in ("B2M", "ICAM1") if m in g2i], dtype=np.int64)
    sup_idx = syn_idx[syn_wv > 0.0]
    p_out = replace(
        priors,
        synapse_gene_idx=syn_idx,
        synapse_weights=syn_wv,
        synapse_scale=float(c_syn * s_R),
        synapse_cognate_power=int(gamma_syn),
        synapse_tcr_gene_idx=tcr_idx,
        synapse_tgt_gene_idx=tgt_idx,
    )
    return p_out, sup_idx


def calibrate_arm(
    arm_name: str,
    syn_npz: Path,
    priors_base: CytoSigPriors,
    genes: list[str],
    g2i: dict[str, int],
    samples: dict[str, np.ndarray],
    x_probe: np.ndarray,
    progeny: dict[str, dict[str, float]],
) -> dict[str, Any]:
    cfg_base = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors_base.alpha_cal,
        competition_power=priors_base.competition_power,
        synapse_activation_mode="none",
    )
    op_cb = PairwiseCytoSigOperator(
        replace(priors_base, response_matrix=np.zeros_like(priors_base.response_matrix), basal_attenuation=0.017),
        cfg_base,
    )
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)

    _, sup_idx = attach_synapse_custom(priors_base, syn_npz, c_syn=1.0, gamma_syn=1)
    with np.load(syn_npz, allow_pickle=False) as z:
        s_R = float(z["s_R"][0])

    # Precompute cb_only baseline (c_syn = 0)
    cb_cache: dict[tuple[str, str], np.ndarray] = {}
    base_sup_mae: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
    for d in DONORS:
        for cname, s0_suf, s1_suf, cog_v in LOCKED_ARMS:
            x0 = samples[f"{d}_{s0_suf}"]
            y1 = samples[f"{d}_{s1_suf}"]
            ctx = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), cog_v))
            p_cb = op_cb.rollout(
                np.stack([x0, x_probe]),
                two,
                n_steps=4,
                dt=1.0,
                homeostatic_targets=np.stack([x0, x_probe]),
                relaxation_rate=RELAXATION_RATE_18H,
                edge_context=ctx,
            )[0]
            cb_cache[(d, cname)] = p_cb
            base_sup_mae[cname].append(float(np.mean(np.abs(p_cb[sup_idx] - y1[sup_idx]))))
    base_by_arm = {k: float(np.mean(v)) for k, v in base_sup_mae.items()}
    base_cog_mean = float(np.mean([base_by_arm[c] for c in ("CAR", "TCR", "RESET", "DARIC")]))
    base_obj = 0.5 * base_cog_mean + 0.5 * base_by_arm["UTD"]

    print(f"\n================ CALIBRATING {arm_name} (n_support={sup_idx.size}, s_R={s_R:.4f}) ================", flush=True)
    print(f"  c_syn=0.0 baseline support MAE: " + ", ".join(f"{k}={v:.4f}" for k, v in base_by_arm.items()) + f" | obj={base_obj:.4f}", flush=True)
    print(f"{'c_syn':>5} | {'gam':>3} | {'CAR':>6} | {'TCR':>6} | {'RESET':>6} | {'DARIC':>6} | {'UTD':>6} | {'obj':>7} | {'IFNG_d':>7} | {'t500_ok':>7} | {'all_cog<0':>9}", flush=True)
    print("-" * 98, flush=True)

    ifng_i = g2i.get("IFNG")
    grid_rows: list[dict[str, Any]] = []
    for c_syn in C_SYN_GRID:
        for gamma_syn in GAMMA_GRID:
            p_syn, _ = attach_synapse_custom(priors_base, syn_npz, c_syn=c_syn, gamma_syn=gamma_syn)
            op_syn = PairwiseCytoSigOperator(
                replace(p_syn, basal_attenuation=0.017),
                replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
            )
            sup_maes: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
            ifng_deltas: list[float] = []
            t500_all_ok = True
            q1_cog_list: list[dict[str, float]] = []
            q2_cog_list: list[dict[str, float]] = []

            for d in DONORS:
                for cname, s0_suf, s1_suf, cog_v in LOCKED_ARMS:
                    x0 = samples[f"{d}_{s0_suf}"]
                    y1 = samples[f"{d}_{s1_suf}"]
                    p_cb = cb_cache[(d, cname)]
                    ctx = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), cog_v))
                    p_pred = op_syn.rollout(
                        np.stack([x0, x_probe]),
                        two,
                        n_steps=4,
                        dt=1.0,
                        homeostatic_targets=np.stack([x0, x_probe]),
                        relaxation_rate=RELAXATION_RATE_18H,
                        edge_context=ctx,
                    )[0]
                    sup_maes[cname].append(float(np.mean(np.abs(p_pred[sup_idx] - y1[sup_idx]))))
                    if cname != "UTD":
                        if ifng_i is not None:
                            ifng_deltas.append(float(p_pred[ifng_i] - x0[ifng_i]))
                        gr = check_safety_guardrails(p_pred, p_cb, y1, x0)
                        if not (gr["top500_ok"] and gr["non_blowup_ok"]):
                            t500_all_ok = False
                        sig_d = compute_signal_delta(p_pred, p_cb)
                        obs_d = y1 - x0
                        q1_cog_list.append(score_q1(sig_d, obs_d))
                        q2_cog_list.append(score_q2(sig_d, obs_d, g2i, progeny))

            by_arm = {k: float(np.mean(v)) for k, v in sup_maes.items()}
            cog_mean = float(np.mean([by_arm[c] for c in ("CAR", "TCR", "RESET", "DARIC")]))
            obj = 0.5 * cog_mean + 0.5 * by_arm["UTD"]
            all_cog_imp = all(by_arm[c] < base_by_arm[c] - 1e-9 for c in ("CAR", "TCR", "RESET", "DARIC"))
            ifng_mean = float(np.mean(ifng_deltas)) if ifng_deltas else 0.0
            row = {
                "c_syn": c_syn,
                "gamma_syn": gamma_syn,
                "s_syn": float(c_syn * s_R),
                "support_mae_by_arm": by_arm,
                "cognate_support_mae": cog_mean,
                "utd_support_mae": by_arm["UTD"],
                "objective": obj,
                "objective_delta_vs_base": float(obj - base_obj),
                "all_cognate_improve": all_cog_imp,
                "top500_and_nonblowup_ok": t500_all_ok,
                "eligible": bool(all_cog_imp and t500_all_ok),
                "mean_ifng_pred_delta": ifng_mean,
                "cognate_q1": {k: float(np.mean([x[k] for x in q1_cog_list])) for k in q1_cog_list[0]},
                "cognate_q2": {k: float(np.mean([x[k] for x in q2_cog_list])) for k in q2_cog_list[0]},
            }
            grid_rows.append(row)
            print(
                f"{c_syn:5.1f} | {gamma_syn:3d} | {by_arm['CAR']:6.4f} | {by_arm['TCR']:6.4f} | "
                f"{by_arm['RESET']:6.4f} | {by_arm['DARIC']:6.4f} | {by_arm['UTD']:6.4f} | "
                f"{obj:7.4f} | {ifng_mean:+7.3f} | {str(t500_all_ok):>7} | {str(all_cog_imp):>9}",
                flush=True,
            )

    eligible = [r for r in grid_rows if r["eligible"]]
    if not eligible:
        raise RuntimeError(f"Fail-closed: no eligible (c_syn, gamma_syn) found for {arm_name} on GSE284664!")
    best = min(eligible, key=lambda r: r["objective"])
    print(
        f"\n  SELECTED {arm_name}: c_syn={best['c_syn']}, gamma_syn={best['gamma_syn']} "
        f"(obj={best['objective']:.4f}, dObj={best['objective_delta_vs_base']:+.4f}, "
        f"IFNG_d={best['mean_ifng_pred_delta']:+.3f}, "
        f"P@20={best['cognate_q1']['prec_up_20']:.3f} [{best['cognate_q1']['enr_up_20']:.1f}x], "
        f"Dir@20={best['cognate_q1']['dir_top20']:.3f}, "
        f"EFF_dir={best['cognate_q2']['effector_gene_dir']:.3f})",
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "syn_npz": syn_npz.name,
        "n_support": int(sup_idx.size),
        "s_R": s_R,
        "baseline_support_mae": base_by_arm,
        "baseline_objective": base_obj,
        "selected": best,
        "grid": grid_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--lr-mouse-tsv", type=Path, required=True)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    args = ap.parse_args()

    # Step 1: Build p26_ext_eff strictly from GSE160311
    fpkm_path, gse160_sha = fetch_gse160311()
    median_delta, _ = load_gse160311_deltas(fpkm_path)
    ext_h_npz, _, ext_h_info = build_extended_synapse_vector(args.p16_human_npz, args.lr_human_tsv, median_delta, "human")
    ext_m_npz, _, ext_m_info = build_extended_synapse_vector(args.p16_mouse_npz, args.lr_mouse_tsv, median_delta, "mouse")

    # Step 2: Fetch & load GSE284664 TPM
    tpm_path, gse284_sha = fetch_gse284664_tpm()
    genes, samples = load_gse284664_tpm(tpm_path)
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    # Verify all locked donor-arm samples exist
    missing = []
    for d in DONORS:
        for _, s0, s1, _ in LOCKED_ARMS:
            for nm in (f"{d}_{s0}", f"{d}_{s1}"):
                if nm not in samples:
                    missing.append(nm)
    if missing:
        raise ValueError(f"Missing expected GSE284664 samples: {missing[:10]} (available sample keys: {sorted(samples.keys())[:10]})")

    # Step 3: Fail-Closed TCR/CD3 Competence Gate Check across all 4 donors
    donor_gates: dict[str, dict[str, Any]] = {}
    min_g_eff = 1.0
    print("\n=== FAIL-CLOSED TCR/CD3 GATE CHECK ON SORTED GSE284664 T CELLS ===", flush=True)
    for d in DONORS:
        x_d = np.mean([samples[f"{d}_{s0}"] for _, s0, _, _ in LOCKED_ARMS], axis=0)
        ge, ratios = tcr_gate_geom(x_d, g2i, floor=0.25)
        min_g_eff = min(min_g_eff, ge)
        donor_gates[d] = {"g_eff_geom": ge, "subunit_rms_ratios": ratios}
        print(f"  {d}: g_eff_geom={ge:.6f} | " + ", ".join(f"{k}={v:.2f}x" for k, v in ratios.items()), flush=True)
    if min_g_eff < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: min donor g_eff_geom={min_g_eff:.6f} < 0.50 on GSE284664!")
    print(f"  PASS: min_donor g_eff_geom = {min_g_eff:.6f} >= 0.50", flush=True)

    # Check observed IFNG/GZMB/PRF1/CCL3/CCL4/CSF2/IL2/TNF deltas on GSE284664 (descriptive)
    print("\n=== OBSERVED GSE284664 EFFECTOR DELTAS (mean across N=4 donors, log1p TPM) ===", flush=True)
    for cname, s0, s1, _ in LOCKED_ARMS:
        ds = [samples[f"{d}_{s1}"] - samples[f"{d}_{s0}"] for d in DONORS]
        dm = np.mean(ds, axis=0)
        vals = " ".join(f"{g}={dm[g2i[g]]:+.2f}" for g in ("IFNG", "CSF2", "IL2", "TNF", "GZMB", "CCL3", "CCL4", "IL2RA") if g in g2i)
        print(f"  {cname:6s}: {vals}", flush=True)

    # Step 4: Build minimal canonical target probe & run locked calibration for p26_canon & p26_ext_eff
    x_probe = np.zeros(len(genes), dtype=np.float64)
    for m in ("B2M", "ICAM1"):
        if m not in g2i:
            raise ValueError(f"Required target adhesion marker {m} missing from GSE284664 gene panel")
        x_probe[g2i[m]] = 1.0

    priors_base = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv)
    progeny = load_progeny(args.progeny_tsv)

    canon_h_npz = P25_DIR / "synapse_effector_human.npz"
    cal_canon = calibrate_arm("p26_canon", canon_h_npz, priors_base, genes, g2i, samples, x_probe, progeny)
    cal_ext = calibrate_arm("p26_ext_eff", ext_h_npz, priors_base, genes, g2i, samples, x_probe, progeny)

    manifest = {
        "phase": "26",
        "prereg_doc": "benchmarks/PHASE26_PREREG.md",
        "direction_source": "GSE160311",
        "direction_sha256": gse160_sha,
        "calibration_source": "GSE284664",
        "calibration_url": GSE284664_TPM_URL,
        "calibration_sha256": gse284_sha,
        "calibration_valid": True,
        "min_donor_g_eff_geom": min_g_eff,
        "donor_gates": donor_gates,
        "ext_priors": {"human": ext_h_info, "mouse": ext_m_info},
        "p26_canon": cal_canon,
        "p26_ext_eff": cal_ext,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 26 calibration manifest to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()

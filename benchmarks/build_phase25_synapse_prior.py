"""Phase 25 Step 25.1: Build strictly external cognate-synapse effector activation prior
from FACS-sorted human CD8+ T cells (GSE160311_all.fpkm_anno.txt.gz, 6.9M) and calibrate
(c_syn, gamma_syn) strictly on external GSE223987 (MRC-5 + Flu T cells).

Also explicitly checks whether c_syn saturates or under-scales IFNG.
Zero target-study leakage. Zero-GPU.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from simulator.pairwise_cytosig import (
    CYTOSIG_LIGAND_ALIASES,
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

GSE160311_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE160nnn/GSE160311/suppl/GSE160311_all.fpkm_anno.txt.gz"
OUT_DIR = ROOT / "data" / "phase25_priors"
RAW_DIR = OUT_DIR / "raw"
MANIFEST_PATH = OUT_DIR / "phase25_priors_manifest.json"
CTX_DIR = ROOT / "data" / "phase20_context"

ARCHS = ("CAR-T", "TCR-T", "STAR-T")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_gse160311() -> tuple[Path, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "GSE160311_all.fpkm_anno.txt.gz"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        print(f"Fetching {GSE160311_URL} ...", flush=True)
        req = urllib.request.Request(GSE160311_URL, headers={"User-Agent": "CellReplayLab/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, part.open("wb") as fh:
            while b := r.read(1 << 20):
                fh.write(b)
        os.replace(part, dest)
    digest = sha256(dest)
    print(f"GSE160311_all.fpkm_anno.txt.gz sha256={digest} bytes={dest.stat().st_size}", flush=True)
    return dest, digest


def load_gse160311_deltas(fpkm_path: Path) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute cross-architecture median log1p(FPKM) delta: 0.5*(24h+72h) - 0h."""
    with gzip.open(fpkm_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        # Map columns to (arch, tp)
        col_map: dict[tuple[str, str], list[int]] = {}
        gene_col = None
        for idx, h in enumerate(header):
            hl = h.strip().strip('"')
            if gene_col is None and hl.lower() in ("genesymbol", "gene_name", "gene", "symbol", "gene_symbol", "external_gene_name"):
                gene_col = idx
                continue
            if not hl.endswith("_FPKM"):
                continue
            for arch in ("CAR", "TCR", "STAR"):
                if hl.startswith(f"{arch}-"):
                    for tp in ("0hr", "6hr", "24hr", "72hr"):
                        if f"-{tp}-" in hl:
                            col_map.setdefault((f"{arch}-T", tp.replace("hr", "h")), []).append(idx)
                            break
                    break
        if gene_col is None:
            # Fallback: look for the first non-numeric annotation column near start/end
            gene_col = 0
        print(f"GSE160311 header ({len(header)} cols), gene_col={gene_col} ({header[gene_col]!r})", flush=True)
        for k in sorted(col_map):
            print(f"  {k}: {len(col_map[k])} cols -> {[header[i] for i in col_map[k]]}", flush=True)
        if len(col_map) < 9:
            raise ValueError(f"Could not match expected (arch, tp) columns in GSE160311 header: {header}")

        gene_vals: dict[str, list[np.ndarray]] = {}
        needed_cols = sorted({i for idxs in col_map.values() for i in idxs})
        max_col = max(max(needed_cols), gene_col)
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max_col:
                continue
            g = parts[gene_col].strip().strip('"').upper()
            if not g or g == "NA" or g == "-":
                continue
            vec = np.array([float(parts[i]) if parts[i] not in ("", "NA") else 0.0 for i in needed_cols], dtype=np.float64)
            gene_vals.setdefault(g, []).append(vec)

    col_pos = {c: p for p, c in enumerate(needed_cols)}
    deltas_by_arch: dict[str, dict[str, float]] = {a: {} for a in ARCHS}
    median_delta: dict[str, float] = {}
    for g, vecs in gene_vals.items():
        # Mean duplicates in FPKM, then log1p(FPKM)
        fpkm_mean = np.mean(np.stack(vecs, axis=0), axis=0)
        lp = np.log1p(np.maximum(fpkm_mean, 0.0))
        arch_d = []
        for a in ARCHS:
            v0 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "0h")]]))
            v24 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "24h")]]))
            v72 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "72h")]]))
            d = 0.5 * (v24 + v72) - v0
            deltas_by_arch[a][g] = d
            arch_d.append(d)
        median_delta[g] = float(np.median(arch_d))
    return median_delta, deltas_by_arch


def build_canonical_vector(
    p16_npz: Path, lr_tsv: Path, median_delta: dict[str, float], species: str
) -> tuple[list[str], np.ndarray, float, dict]:
    with np.load(p16_npz, allow_pickle=False) as z:
        genes = [str(g) for g in z["genes"]]
    priors = CytoSigPriors.from_npz(genes, p16_npz, lr_tsv)
    lig_idx = sorted({l_i for edges in priors.cytokine_lr_edges for l_i, _ in edges})
    lig_genes = [genes[i] for i in lig_idx]
    lig_upper = [g.upper() for g in lig_genes]

    # Compute zero-fit scale anchor s_R (median L2 norm of gene_confidence * response_matrix on canonical ligands)
    r_sub = priors.response_matrix[lig_idx]
    if priors.gene_confidence is not None:
        r_sub = r_sub * priors.gene_confidence[lig_idx, None]
    col_norms = np.linalg.norm(r_sub, axis=0)
    nz_norms = col_norms[col_norms > 0.0]
    s_R = float(np.median(nz_norms)) if nz_norms.size > 0 else 1.0

    # Map canonical ligand symbols (including HGNC<->MGI aliases like FASLG/FASL via CYTOSIG_LIGAND_ALIASES)
    alias_lookup: dict[str, tuple[str, ...]] = {"FASL": ("FASLG", "FASL")}
    for c_name, syms in CYTOSIG_LIGAND_ALIASES.items():
        for s in syms:
            alias_lookup.setdefault(s.upper(), tuple(x.upper() for x in syms))

    def _lookup_delta(gu: str) -> float:
        if gu in median_delta:
            return float(median_delta[gu])
        for alt in alias_lookup.get(gu, ()):
            if alt in median_delta:
                return float(median_delta[alt])
        return 0.0

    raw_u = np.array([max(0.0, _lookup_delta(gu)) for gu in lig_upper], dtype=np.float64)
    norm_u = float(np.linalg.norm(raw_u))
    if norm_u <= 0.0:
        raise ValueError(f"Zero positive effector induction in GSE160311 on {species} canonical ligands")
    v_syn = raw_u / norm_u

    nz_mask = v_syn > 0.0
    order = np.argsort(-v_syn)
    top = [
        {"gene": lig_upper[i], "weight": float(v_syn[i]), "raw_median_delta": float(median_delta.get(lig_upper[i], 0.0))}
        for i in order[:15]
        if v_syn[i] > 0.0
    ]
    out_npz = OUT_DIR / f"synapse_effector_{species}.npz"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        genes=np.asarray(lig_upper),
        weights=v_syn,
        s_R=np.asarray([s_R], dtype=np.float64),
    )
    info = {
        "npz": out_npz.name,
        "sha256": sha256(out_npz),
        "n_canonical_ligands": len(lig_upper),
        "n_positive": int(nz_mask.sum()),
        "s_R": s_R,
        "top_ligands": top,
    }
    print(f"\n[{species}] Saved {out_npz.name} ({int(nz_mask.sum())}/{len(lig_upper)} positive, s_R={s_R:.4f}, sha={info['sha256'][:12]}..):", flush=True)
    for row in top[:10]:
        print(f"  {row['gene']:<10} w={row['weight']:.4f}  (raw median delta={row['raw_median_delta']:+.3f})", flush=True)
    return lig_upper, v_syn, s_R, info


def calibrate_on_gse223987(p16_human: Path, lr_human: Path, syn_human_npz: Path, s_R: float) -> dict:
    """Calibrate (c_syn, gamma_syn) strictly on external GSE223987 and check IFNG scaling."""
    with np.load(CTX_DIR / "GSE223987.npz", allow_pickle=False) as d:
        genes = [str(g) for g in d["genes"]]
        expr = np.asarray(d["expr"], dtype=np.float64)
        arm = np.asarray([str(a) for a in d["arm"]])
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    ifng_i = g2i.get("IFNG")

    x_mrc5 = expr[arm == "noTcells"].mean(axis=0)
    x_tcell = expr[arm == "Tcellsonly"].mean(axis=0)
    with np.load(syn_human_npz, allow_pickle=False) as z:
        syn_genes = [str(g).upper() for g in z["genes"]]
        syn_w = np.asarray(z["weights"], dtype=np.float64)
    w_ifng = float(syn_w[syn_genes.index("IFNG")]) if "IFNG" in syn_genes else 0.0

    priors = CytoSigPriors.from_npz(genes, p16_human, lr_human)
    # Build reference active-responder mask on MRC-5 under 100ng cognate co-culture (c_syn=0)
    cfg0 = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors.alpha_cal,
        competition_power=priors.competition_power,
    )
    op0 = PairwiseCytoSigOperator(replace(priors, basal_attenuation=0.017), cfg0)
    drv0, _ = op0._pairwise_message_and_activity(x_mrc5, x_tcell, contact=1.0, soluble=1.0, cognate=1.0)
    resp_mask = np.abs(drv0) > 0.0

    # Check receiver/sender competence gates using exact geometric mean + 0.25 TCR subunit floor (matching PairwiseCytoSigOperator)
    def _gate_geom(vec: np.ndarray, markers: tuple[str, ...], K: float = 0.5, floor: float = 0.0) -> float:
        present = [m for m in markers if m in g2i]
        if len(present) < 2:
            return 0.0
        s = max(float(np.sqrt(np.mean(np.maximum(vec, 0.0) ** 2))), 1e-6)
        vals = np.array([max(max(float(vec[g2i[m]]), 0.0) / s - floor, 0.0) for m in present], dtype=np.float64)
        e = 0.0 if np.any(vals <= 0.0) else float(np.exp(np.mean(np.log(vals))))
        return (e * e) / (K * K + e * e)

    g_eff_t = _gate_geom(x_tcell, ("CD3D", "CD3E", "CD3G", "CD247"), floor=0.25)
    g_tgt_m = _gate_geom(x_mrc5, ("B2M", "ICAM1"), floor=0.0)
    print(f"\n=== GSE223987 CALIBRATION (n_resp={int(resp_mask.sum())}, s_R={s_R:.4f}, w_IFNG={w_ifng:.4f}) ===", flush=True)
    print(f"  Strict geometric-mean competence gates: g_eff(Tcell)={g_eff_t:.6f}, g_tgt(MRC5)={g_tgt_m:.6f}", flush=True)

    # Check IFNG raw per-step drive & equilibrium delta across c_syn grid using exact PairwiseCytoSigOperator (etd2)
    arms_cog = (("noPeptide", 0.300), ("1ng", 0.500), ("10ng", 0.750), ("100ng", 1.000))
    states = np.stack([x_mrc5, x_tcell])
    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    # Precompute ligand indices matching syn_genes + TCR/target marker indices
    syn_idx = np.array([g2i[g] for g in syn_genes if g in g2i], dtype=np.int64)
    syn_wv = np.array([syn_w[i] for i, g in enumerate(syn_genes) if g in g2i], dtype=np.float64)
    tcr_idx = np.array([g2i[m] for m in ("CD3D", "CD3E", "CD3G", "CD247") if m in g2i], dtype=np.int64)
    tgt_idx = np.array([g2i[m] for m in ("B2M", "ICAM1") if m in g2i], dtype=np.int64)

    # Baseline (c_syn = 0) MAEs using exact etd2
    base_maes = {}
    for a_name, cog_val in arms_cog:
        y_true = expr[arm == a_name].mean(axis=0)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.full((2, 2), cog_val))
        end = op0.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)
        base_maes[a_name] = float(np.mean(np.abs(end[0][resp_mask] - y_true[resp_mask])))
    print(f"  c_syn=0.0 baseline MAEs (etd2): " + ", ".join(f"{k}={v:.5f}" for k, v in base_maes.items()), flush=True)

    print(f"\n{'c_syn':>5} | {'gamma':>5} | {'s_syn':>7} | {'IFNG_drv':>8} | {'IFNG_eq_d':>9} | {'MAE_noPep':>9} | {'MAE_100ng':>9} | {'mean_dMAE':>9} | {'100-noPep':>9}", flush=True)
    print("-" * 92, flush=True)
    rows = []
    for c_syn in (0.5, 1.0, 2.0, 4.0):
        s_syn = c_syn * s_R
        for gamma_syn in (1, 2, 3):
            priors_syn = replace(
                priors,
                basal_attenuation=0.017,
                synapse_gene_idx=syn_idx,
                synapse_weights=syn_wv,
                synapse_scale=s_syn,
                synapse_cognate_power=gamma_syn,
                synapse_tcr_gene_idx=tcr_idx,
                synapse_tgt_gene_idx=tgt_idx,
            )
            op_syn = PairwiseCytoSigOperator(
                priors_syn, replace(cfg0, synapse_activation_mode="cognate_tcell_ligands")
            )
            maes = {}
            ifng_eq_d = 0.0
            for a_name, cog_val in arms_cog:
                y_true = expr[arm == a_name].mean(axis=0)
                ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.full((2, 2), cog_val))
                cur = op_syn.rollout(
                    states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx
                )
                maes[a_name] = float(np.mean(np.abs(cur[0][resp_mask] - y_true[resp_mask])))
                if a_name == "100ng" and ifng_i is not None:
                    ifng_eq_d = float(cur[1, ifng_i] - states[1, ifng_i])
            ifng_drv = s_syn * g_eff_t * g_tgt_m * w_ifng
            mean_dmae = float(np.mean([maes[k] - base_maes[k] for k in base_maes]))
            sep = maes["noPeptide"] - maes["100ng"]
            row = {
                "c_syn": c_syn,
                "gamma_syn": gamma_syn,
                "s_syn": s_syn,
                "ifng_drive_per_step": ifng_drv,
                "ifng_eq_delta_100ng": ifng_eq_d,
                "maes": maes,
                "mean_dmae_vs_base": mean_dmae,
                "dmae_100ng_vs_base": maes["100ng"] - base_maes["100ng"],
                "noPep_minus_100ng_mae": sep,
            }
            rows.append(row)
            print(
                f"{c_syn:5.1f} | {gamma_syn:5d} | {s_syn:7.3f} | {ifng_drv:8.4f} | {ifng_eq_d:+9.4f} | "
                f"{maes['noPeptide']:9.5f} | {maes['100ng']:9.5f} | {mean_dmae:+9.5f} | {sep:+9.5f}",
                flush=True,
            )

    best = min(rows, key=lambda r: r["mean_dmae_vs_base"])
    best_100 = min(rows, key=lambda r: r["maes"]["100ng"])
    # Fail-closed guard (PHASE25_PREREG.md §3): require real T-cell gate firing (g_eff >= 0.50) AND strict 100ng MAE improvement
    cal_valid = bool(g_eff_t >= 0.50 and best["dmae_100ng_vs_base"] < -1e-9)
    c_syn_accepted = float(best["c_syn"]) if cal_valid else 0.0
    print(f"\nCalibration valid (fail-closed): {cal_valid} (g_eff_geom={g_eff_t:.6f}, c_syn_accepted={c_syn_accepted})", flush=True)
    print(f"Best mean_dMAE: c_syn={best['c_syn']}, gamma={best['gamma_syn']} (mean_dMAE={best['mean_dmae_vs_base']:+.5f}, 100ng_dMAE={best['dmae_100ng_vs_base']:+.5f}, IFNG_eq_d={best['ifng_eq_delta_100ng']:+.4f})", flush=True)
    return {
        "gate_mode": "geometric_mean",
        "integrator": "etd2",
        "g_eff_tcell_geom": g_eff_t,
        "g_tgt_mrc5_geom": g_tgt_m,
        "w_ifng": w_ifng,
        "calibration_valid": cal_valid,
        "c_syn_accepted": c_syn_accepted,
        "base_maes": base_maes,
        "grid": rows,
        "best_mean_dmae": best,
        "best_100ng": best_100,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--lr-mouse-tsv", type=Path, required=True)
    args = ap.parse_args()

    fpkm_path, gse_sha = fetch_gse160311()
    median_delta, _ = load_gse160311_deltas(fpkm_path)
    print(f"Loaded {len(median_delta)} unique uppercased genes from GSE160311.", flush=True)

    _, _, s_R_h, info_h = build_canonical_vector(args.p16_human_npz, args.lr_human_tsv, median_delta, "human")
    _, _, s_R_m, info_m = build_canonical_vector(args.p16_mouse_npz, args.lr_mouse_tsv, median_delta, "mouse")

    cal = calibrate_on_gse223987(
        args.p16_human_npz, args.lr_human_tsv, OUT_DIR / "synapse_effector_human.npz", s_R_h
    )
    manifest = {
        "phase": "25",
        "source": "GSE160311",
        "source_url": GSE160311_URL,
        "source_sha256": gse_sha,
        "human": info_h,
        "mouse": info_m,
        "gse223987_calibration": cal,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved manifest to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()

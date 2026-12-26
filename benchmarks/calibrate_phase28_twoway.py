"""Phase 28 Step 28.2: External Bidirectional Prior Construction & Zero-Leakage Calibration.

Strictly uses ONLY EXTERNAL_PRIOR (GSE160311) and CALIBRATION_OPENED (GSE284664, GSE201871) studies,
enforcing study_guard.assert_calibration_eligible on every calibration accession. Never reads any
DEV_OPENED or CANDIDATE_UNTOUCHED study.

Outputs:
  - benchmarks/data/phase28_priors/p28_fast_lig_{human,mouse}.npz
  - benchmarks/data/phase28_priors/p28_intra_{human,mouse}.npz
  - benchmarks/phase28_frozen/phase28_calibration_manifest.json (zero PII / zero local paths)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.build_phase25_synapse_prior import ARCHS, fetch_gse160311
from benchmarks.calibrate_phase26_gse284664 import (
    DONORS,
    EXTRA_EFFECTOR_GENES,
    LOCKED_ARMS,
    RELAXATION_RATE_18H,
    fetch_gse284664_tpm,
    load_gse284664_tpm,
    tcr_gate_geom,
)
from benchmarks.calibrate_phase27_tcr_program import (
    HGNC_TO_MGI_OVERRIDES,
    LOCKED_GAMMA_SYN,
    MHC_I_TARGET_GENES,
    N_TOP_DOWN_CONCORDANT,
    N_TOP_UP_CONCORDANT,
    TCR_FLOOR,
    TCR_SUBUNIT_GENES,
    TGT_FLOOR,
    _compute_s_R,
    project_human_to_mouse_preserve_norm,
)
from benchmarks.lab_utility import (
    check_safety_guardrails,
    compute_signal_delta,
    load_progeny,
    score_q1,
    score_q2,
)
from benchmarks.stage_io import atomic_savez_compressed, atomic_write_text, fetch_with_retry, sha256_file
from benchmarks.study_guard import assert_calibration_eligible
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

OUT_DIR = REPO / "benchmarks" / "data" / "phase28_priors"
RAW_DIR = OUT_DIR / "raw"
FROZEN_DIR = REPO / "benchmarks" / "phase28_frozen"
MANIFEST_PATH = FROZEN_DIR / "phase28_calibration_manifest.json"

GSE201871_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201871/suppl/"
    "GSE201871_Full_hit_counts.csv.gz"
)

CHECKPOINT_REC_GENES: tuple[str, ...] = ("PDCD1",)
CHECKPOINT_LIG_GENES: tuple[str, ...] = ("CD274", "PDCD1LG2")
CHECKPOINT_KM: float = 0.5
CHECKPOINT_FLOOR: float = 0.25

ADHESION_GENES: tuple[str, ...] = ("ICAM1",)
ADHESION_FLOOR: float = 0.25
DEFAULT_ADHESION_SCALE: float = 0.25

FAST_RATE_MULT_GRID: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0)
C_FAST_GRID: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)
C_INTRA_GRID: tuple[float, ...] = (4.0, 6.0, 8.0, 10.0, 12.0)
CHECKPOINT_SCALE_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def load_gse160311_timepoint_deltas(
    fpkm_path: Path,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    """Return per-gene cross-architecture median deltas for 6h-0h, 24h-0h, 0.5*(24h+72h)-0h, plus per-arch 24/72."""
    with gzip.open(fpkm_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = [h.strip().strip('"') for h in fh.readline().rstrip("\r\n").split("\t")]
        col_map: dict[tuple[str, str], list[int]] = {}
        gene_col = None
        for idx, hl in enumerate(header):
            if gene_col is None and hl.lower() in (
                "genesymbol",
                "gene_name",
                "gene",
                "symbol",
                "gene_symbol",
                "external_gene_name",
            ):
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
            gene_col = 0
        needed_cols = sorted({i for idxs in col_map.values() for i in idxs})
        max_col = max(max(needed_cols), gene_col)
        gene_vals: dict[str, list[np.ndarray]] = {}
        for line in fh:
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max_col:
                continue
            g = parts[gene_col].strip().strip('"').upper()
            if not g or g in ("NA", "-"):
                continue
            vec = np.array(
                [float(parts[i]) if parts[i] not in ("", "NA") else 0.0 for i in needed_cols],
                dtype=np.float64,
            )
            gene_vals.setdefault(g, []).append(vec)

    col_pos = {c: p for p, c in enumerate(needed_cols)}
    d6_med: dict[str, float] = {}
    d24_med: dict[str, float] = {}
    d2472_med: dict[str, float] = {}
    d2472_arch: dict[str, dict[str, float]] = {a: {} for a in ARCHS}

    for g, vecs in gene_vals.items():
        fpkm_mean = np.mean(np.stack(vecs, axis=0), axis=0)
        lp = np.log1p(np.maximum(fpkm_mean, 0.0))
        a6, a24, a2472 = [], [], []
        for a in ARCHS:
            v0 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "0h")]]))
            v6 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "6h")]]))
            v24 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "24h")]]))
            v72 = float(np.mean([lp[col_pos[i]] for i in col_map[(a, "72h")]]))
            a6.append(v6 - v0)
            a24.append(v24 - v0)
            d_late = 0.5 * (v24 + v72) - v0
            a2472.append(d_late)
            d2472_arch[a][g] = d_late
        d6_med[g] = float(np.median(a6))
        d24_med[g] = float(np.median(a24))
        d2472_med[g] = float(np.median(a2472))
    return d6_med, d24_med, d2472_med, d2472_arch


def attach_phase28_twoway(
    priors: CytoSigPriors,
    fast_npz: Path,
    intra_npz: Path,
    species: str,
    *,
    c_fast: float,
    c_intra: float,
    fast_rate_mult: float,
    checkpoint_scale: float = 0.0,
    adhesion_scale: float = DEFAULT_ADHESION_SCALE,
    gamma_syn: int = LOCKED_GAMMA_SYN,
    tgt_floor: float = TGT_FLOOR,
) -> tuple[CytoSigPriors, np.ndarray, np.ndarray]:
    """Attach disjoint Phase 28 fast secreted + intracellular synapse, checkpoint brake, and adhesion."""
    g2i = {g.upper(): i for i, g in enumerate(priors.genes)}
    with np.load(fast_npz, allow_pickle=False) as zf:
        f_genes = [str(g).upper() for g in zf["genes"]]
        f_w = np.asarray(zf["weights"], dtype=np.float64)
        s_R_f = float(np.asarray(zf["s_R"], dtype=np.float64).reshape(-1)[0].item())
    with np.load(intra_npz, allow_pickle=False) as zi:
        i_genes = [str(g).upper() for g in zi["genes"]]
        i_w = np.asarray(zi["weights"], dtype=np.float64)
        s_R_i = float(np.asarray(zi["s_R"], dtype=np.float64).reshape(-1)[0].item())

    fast_idx = np.array([g2i[g] for g in f_genes if g in g2i], dtype=np.int64)
    fast_wv = np.array([f_w[k] for k, g in enumerate(f_genes) if g in g2i], dtype=np.float64)
    intra_idx = np.array([g2i[g] for g in i_genes if g in g2i], dtype=np.int64)
    intra_wv = np.array([i_w[k] for k, g in enumerate(i_genes) if g in g2i], dtype=np.float64)

    tcr_idx = np.array([g2i[m] for m in TCR_SUBUNIT_GENES if m in g2i], dtype=np.int64)
    tgt_idx = np.array([g2i[m] for m in MHC_I_TARGET_GENES[species] if m in g2i], dtype=np.int64)
    chk_rec_idx = np.array([g2i[m] for m in CHECKPOINT_REC_GENES if m in g2i], dtype=np.int64)
    chk_lig_idx = np.array([g2i[m] for m in CHECKPOINT_LIG_GENES if m in g2i], dtype=np.int64)
    adh_idx = np.array([g2i[m] for m in ADHESION_GENES if m in g2i], dtype=np.int64)

    p_out = replace(
        priors,
        autocrine_mode="excess_first",
        synapse_gene_idx=intra_idx,
        synapse_weights=intra_wv,
        synapse_scale=float(c_intra * s_R_i),
        synapse_cognate_power=int(gamma_syn),
        synapse_tcr_gene_idx=tcr_idx,
        synapse_tgt_gene_idx=tgt_idx,
        synapse_tgt_floor=float(tgt_floor),
        synapse_use_gene_confidence=False,
        synapse_fast_gene_idx=fast_idx,
        synapse_fast_weights=fast_wv,
        synapse_fast_scale=float(c_fast * s_R_f),
        synapse_fast_rate_mult=float(fast_rate_mult),
        checkpoint_rec_gene_idx=chk_rec_idx,
        checkpoint_lig_gene_idx=chk_lig_idx,
        checkpoint_scale=float(checkpoint_scale),
        checkpoint_km=CHECKPOINT_KM,
        checkpoint_floor=CHECKPOINT_FLOOR,
        synapse_adh_gene_idx=adh_idx,
        synapse_adh_scale=float(adhesion_scale),
        synapse_adh_floor=ADHESION_FLOOR,
    )
    return p_out, fast_idx[np.abs(fast_wv) > 0.0], intra_idx[np.abs(intra_wv) > 0.0]


def build_p28_vectors(
    p16_human_npz: Path,
    lr_human_tsv: Path,
    p16_mouse_npz: Path,
    lr_mouse_tsv: Path,
    d6_med: dict[str, float],
    d24_med: dict[str, float],
    d2472_med: dict[str, float],
    d2472_arch: dict[str, dict[str, float]],
    genes284: list[str],
    samp284: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build disjoint p28_fast_lig (canonical secreted ligands, 6h+24h) and p28_intra (24h/72h)."""
    _, h_ligs, s_R_h = _compute_s_R(p16_human_npz, lr_human_tsv)
    m_panel, _, s_R_m = _compute_s_R(p16_mouse_npz, lr_mouse_tsv)
    m_panel_set = {g.upper() for g in m_panel}
    g2i284 = {g.upper(): i for i, g in enumerate(genes284)}

    cog_deltas = []
    for _, s0, s1, _ in LOCKED_ARMS[:4]:
        cog_deltas.append(np.mean([samp284[f"{d}_{s1}"] - samp284[f"{d}_{s0}"] for d in DONORS], axis=0))
    cog_stack = np.stack(cog_deltas, axis=0)
    cog_min = np.min(cog_stack, axis=0)
    cog_max = np.max(cog_stack, axis=0)
    cog_med = np.median(cog_stack, axis=0)
    utd_d = np.mean([samp284[f"{d}_UTD_stim_rapa"] - samp284[f"{d}_UTD_nostim_rapa"] for d in DONORS], axis=0)
    cog_net = cog_med - utd_d

    # --- 1. p28_fast_lig: canonical CytoSig secreted ligands induced in GSE160311 (6h+24h) ∩ GSE284664 (18h) ---
    fast_map: dict[str, float] = {}
    kinetic_ratios: list[tuple[str, float, float]] = []
    for g in sorted(set(h_ligs)):
        gi = g2i284.get(g)
        if gi is None or g not in d6_med:
            continue
        v6 = float(d6_med[g])
        v24 = float(d24_med[g])
        v_early = 0.5 * (v6 + v24)
        vn284 = float(cog_net[gi])
        # Sign-concordant early secreted ligand induction (also restores ultra-fast TNF with 6h=+0.69)
        if (v_early > 0.15 or v6 > 0.50) and vn284 > 0.10:
            v_pos = max(v_early, 0.5 * v6)
            fast_map[g] = float(np.sqrt(v_pos * vn284))
            if v24 > 0.50 and v6 > 0.0:
                kinetic_ratios.append((g, min(v6 / v24, 1.0), fast_map[g]))

    if not fast_map:
        raise RuntimeError("Fail-closed: zero sign-concordant fast canonical ligands found!")

    fast_h_genes = sorted(fast_map.keys())
    raw_fast = np.array([fast_map[g] for g in fast_h_genes], dtype=np.float64)
    v_fast_h = raw_fast / float(np.linalg.norm(raw_fast))
    fast_m_genes, v_fast_m, fast_proj_meta = project_human_to_mouse_preserve_norm(
        fast_h_genes, v_fast_h, m_panel_set
    )
    fast_set = set(fast_h_genes)

    # Calibrate fast_rate_mult strictly from GSE160311 6h/24h kinetic ratios
    if kinetic_ratios:
        w_tot = sum(w for _, _, w in kinetic_ratios)
        emp_r6_24 = sum(r * w for _, r, w in kinetic_ratios) / max(w_tot, 1e-12)
    else:
        emp_r6_24 = 0.75
    rate_grid_rows = []
    for rm in FAST_RATE_MULT_GRID:
        r_mod = (1.0 - np.exp(-0.25 * rm)) / (1.0 - np.exp(-1.0 * rm))
        rate_grid_rows.append(
            {"fast_rate_mult": rm, "model_6h_24h_ratio": float(r_mod), "abs_err": float(abs(r_mod - emp_r6_24))}
        )
    best_rm_row = min(rate_grid_rows, key=lambda r: r["abs_err"])
    selected_fast_rm = float(best_rm_row["fast_rate_mult"])

    # --- 2. p28_intra: disjoint intracellular TCR program (GSE160311 24h/72h ∩ GSE284664 18h \ p28_fast_lig) ---
    up_cand: list[tuple[float, str]] = []
    down_cand: list[tuple[float, str]] = []
    for g, gi in g2i284.items():
        if g in fast_set or g not in d2472_med:
            continue
        a160 = [float(d2472_arch[a].get(g, 0.0)) for a in ARCHS]
        v160 = float(d2472_med[g])
        vn284 = float(cog_net[gi])
        if min(a160) > 0.25 and float(cog_min[gi]) > 0.25 and vn284 > 0.50:
            up_cand.append((float(np.sqrt(v160 * vn284)), g))
        elif max(a160) < -0.25 and float(cog_max[gi]) < -0.25 and vn284 < -0.50:
            down_cand.append((float(np.sqrt((-v160) * (-vn284))), g))

    up_cand.sort(key=lambda t: (-t[0], t[1]))
    down_cand.sort(key=lambda t: (-t[0], t[1]))
    intra_map: dict[str, float] = {}
    for sc, g in up_cand[:N_TOP_UP_CONCORDANT]:
        intra_map[g] = sc
    for sc, g in down_cand[:N_TOP_DOWN_CONCORDANT]:
        intra_map[g] = -sc
    for g in set(EXTRA_EFFECTOR_GENES) | {"PRF1", "CD69", "IL2RA", "GZMB", "CCL3", "CCL4"}:
        if g in fast_set or g in intra_map:
            continue
        v160 = float(d2472_med.get(g, 0.0))
        gi = g2i284.get(g)
        vn284 = float(cog_net[gi]) if gi is not None else 0.0
        if v160 > 0.15 and vn284 > 0.15:
            intra_map[g] = float(np.sqrt(v160 * vn284))

    intra_h_genes = sorted(intra_map.keys())
    raw_intra = np.array([intra_map[g] for g in intra_h_genes], dtype=np.float64)
    v_intra_h = raw_intra / float(np.linalg.norm(raw_intra))

    m_intra_genes: list[str] = []
    m_intra_weights: list[float] = []
    dropped_intra: list[str] = []
    seen_m: set[str] = set()
    for hg, w in zip(intra_h_genes, v_intra_h.tolist()):
        mg = HGNC_TO_MGI_OVERRIDES[hg] if hg in HGNC_TO_MGI_OVERRIDES else hg
        if mg is not None and mg not in seen_m:
            seen_m.add(mg)
            m_intra_genes.append(mg)
            m_intra_weights.append(float(w))
        else:
            dropped_intra.append(hg)
    v_intra_m = np.asarray(m_intra_weights, dtype=np.float64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fast_h_path = atomic_savez_compressed(
        OUT_DIR / "p28_fast_lig_human.npz",
        genes=np.asarray(fast_h_genes, dtype=str),
        weights=v_fast_h,
        s_R=np.asarray([s_R_h], dtype=np.float64),
    )
    fast_m_path = atomic_savez_compressed(
        OUT_DIR / "p28_fast_lig_mouse.npz",
        genes=np.asarray(fast_m_genes, dtype=str),
        weights=v_fast_m,
        s_R=np.asarray([s_R_m], dtype=np.float64),
    )
    intra_h_path = atomic_savez_compressed(
        OUT_DIR / "p28_intra_human.npz",
        genes=np.asarray(intra_h_genes, dtype=str),
        weights=v_intra_h,
        s_R=np.asarray([s_R_h], dtype=np.float64),
    )
    intra_m_path = atomic_savez_compressed(
        OUT_DIR / "p28_intra_mouse.npz",
        genes=np.asarray(m_intra_genes, dtype=str),
        weights=v_intra_m,
        s_R=np.asarray([s_R_m], dtype=np.float64),
    )

    assert set(fast_h_genes).isdisjoint(set(intra_h_genes)), "Fast and intra sets must be strictly disjoint"
    order_f = np.argsort(-v_fast_h)
    top_fast = [{"gene": fast_h_genes[k], "weight": float(v_fast_h[k])} for k in order_f]
    print(f"\nBuilt p28_fast_lig: human={len(fast_h_genes)} genes, mouse={len(fast_m_genes)} genes (||v_m||={fast_proj_meta['mouse_preserved_l2_norm']:.4f})", flush=True)
    print("  Fast ligands:", ", ".join(f"{r['gene']}({r['weight']:.3f})" for r in top_fast), flush=True)
    print(f"  GSE160311 kinetic 6h/24h emp_ratio={emp_r6_24:.3f} -> selected fast_rate_mult={selected_fast_rm:.1f}", flush=True)
    print(f"Built p28_intra (disjoint): human={len(intra_h_genes)} genes ({int((v_intra_h>0).sum())} UP, {int((v_intra_h<0).sum())} DOWN), mouse={len(m_intra_genes)} genes", flush=True)

    return {
        "fast_rate_mult": selected_fast_rm,
        "empirical_6h_24h_ratio": float(emp_r6_24),
        "fast_rate_grid": rate_grid_rows,
        "p28_fast_lig": {
            "human_npz": fast_h_path,
            "mouse_npz": fast_m_path,
            "human_sha256": sha256_file(fast_h_path),
            "mouse_sha256": sha256_file(fast_m_path),
            "top_genes": top_fast,
            "projection": fast_proj_meta,
            "s_R_human": s_R_h,
            "s_R_mouse": s_R_m,
        },
        "p28_intra": {
            "human_npz": intra_h_path,
            "mouse_npz": intra_m_path,
            "human_sha256": sha256_file(intra_h_path),
            "mouse_sha256": sha256_file(intra_m_path),
            "n_human_genes": len(intra_h_genes),
            "n_up": int((v_intra_h > 0).sum()),
            "n_down": int((v_intra_h < 0).sum()),
            "n_mouse_genes": len(m_intra_genes),
            "mouse_preserved_l2_norm": float(np.linalg.norm(v_intra_m)),
            "dropped_human_only": dropped_intra,
            "s_R_human": s_R_h,
            "s_R_mouse": s_R_m,
        },
    }


def calibrate_fast_and_intra(
    fast_npz: Path,
    intra_npz: Path,
    fast_rate_mult: float,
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
        autocrine_mode="excess_first",
    )
    op_cb = PairwiseCytoSigOperator(
        replace(priors_base, response_matrix=np.zeros_like(priors_base.response_matrix), basal_attenuation=0.017),
        cfg_base,
    )
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)

    _, fast_sup, intra_sup = attach_phase28_twoway(
        priors_base, fast_npz, intra_npz, "human", c_fast=1.0, c_intra=1.0, fast_rate_mult=fast_rate_mult
    )
    cb_cache: dict[tuple[str, str], np.ndarray] = {}
    base_full_mae: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
    base_fast_mae: list[float] = []
    for d in DONORS:
        for cname, s0_suf, s1_suf, cog_v in LOCKED_ARMS:
            x0 = samples[f"{d}_{s0_suf}"]
            y1 = samples[f"{d}_{s1_suf}"]
            ctx = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), cog_v))
            p_cb = op_cb.rollout(
                np.stack([x0, x_probe]), two, n_steps=4, dt=1.0,
                homeostatic_targets=np.stack([x0, x_probe]), relaxation_rate=RELAXATION_RATE_18H, edge_context=ctx
            )[0]
            cb_cache[(d, cname)] = p_cb
            base_full_mae[cname].append(float(np.mean(np.abs(p_cb - y1))))
            if cname != "UTD":
                base_fast_mae.append(float(np.mean(np.abs(p_cb[fast_sup] - y1[fast_sup]))))
    base_full_by_arm = {k: float(np.mean(v)) for k, v in base_full_mae.items()}
    base_fast_mean = float(np.mean(base_fast_mae))

    print(
        f"\n=== CALIBRATING (c_fast, c_intra) ON GSE284664 (fast_rate_mult={fast_rate_mult:.1f}, n_fast={fast_sup.size}, n_intra={intra_sup.size}) ===",
        flush=True,
    )
    print(f"  baseline fast_sup_mae={base_fast_mean:.4f}", flush=True)
    print(f"{'c_fast':>6} {'c_int':>6} | {'fastMAE':>7} | {'maxRat':>7} | {'utdRat':>7} | {'IFNG_d':>6} | {'TNF_d':>6} | {'P@20':>5} | {'PROG':>6} | {'elig':>5}", flush=True)
    ifng_i = g2i.get("IFNG")
    tnf_i = g2i.get("TNF")

    rows: list[dict[str, Any]] = []
    for c_fast in C_FAST_GRID:
        for c_intra in C_INTRA_GRID:
            p28, _, _ = attach_phase28_twoway(
                priors_base, fast_npz, intra_npz, "human",
                c_fast=c_fast, c_intra=c_intra, fast_rate_mult=fast_rate_mult,
                checkpoint_scale=0.0, adhesion_scale=0.0,
            )
            op = PairwiseCytoSigOperator(
                replace(p28, basal_attenuation=0.017),
                replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
            )
            full_maes: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
            fast_maes: list[float] = []
            ratios: list[float] = []
            ifng_ds: list[float] = []
            tnf_ds: list[float] = []
            q1s: list[dict[str, float]] = []
            q2s: list[dict[str, float]] = []
            t500_ok = True

            for d in DONORS:
                for cname, s0_suf, s1_suf, cog_v in LOCKED_ARMS:
                    x0 = samples[f"{d}_{s0_suf}"]
                    y1 = samples[f"{d}_{s1_suf}"]
                    p_cb = cb_cache[(d, cname)]
                    ctx = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), cog_v))
                    pred = op.rollout(
                        np.stack([x0, x_probe]), two, n_steps=4, dt=1.0,
                        homeostatic_targets=np.stack([x0, x_probe]), relaxation_rate=RELAXATION_RATE_18H, edge_context=ctx
                    )[0]
                    full_maes[cname].append(float(np.mean(np.abs(pred - y1))))
                    if cname != "UTD":
                        fast_maes.append(float(np.mean(np.abs(pred[fast_sup] - y1[fast_sup]))))
                        gr = check_safety_guardrails(pred, p_cb, y1, x0)
                        ratios.append(float(gr["full_mae_ratio"]))
                        if not (gr["top500_ok"] and gr["non_blowup_ok"]):
                            t500_ok = False
                        if ifng_i is not None:
                            ifng_ds.append(float(pred[ifng_i] - x0[ifng_i]))
                        if tnf_i is not None:
                            tnf_ds.append(float(pred[tnf_i] - x0[tnf_i]))
                        sd = compute_signal_delta(pred, p_cb)
                        od = y1 - x0
                        q1s.append(score_q1(sd, od))
                        q2s.append(score_q2(sd, od, g2i, progeny))

            full_by_arm = {k: float(np.mean(v)) for k, v in full_maes.items()}
            fast_m = float(np.mean(fast_maes))
            max_rat = float(np.max(ratios))
            utd_rat = float(full_by_arm["UTD"] / max(base_full_by_arm["UTD"], 1e-12))
            all_cog_imp = all(full_by_arm[c] < base_full_by_arm[c] - 1e-12 for c in ("CAR", "TCR", "RESET", "DARIC"))
            elig = bool(all_cog_imp and t500_ok and max_rat <= 1.00 and utd_rat <= 1.02 and fast_m < base_fast_mean)
            q1_m = {k: float(np.mean([x[k] for x in q1s])) for k in q1s[0]}
            q2_m = {k: float(np.mean([x[k] for x in q2s])) for k in q2s[0]}
            row = {
                "c_fast": c_fast,
                "c_intra": c_intra,
                "fast_rate_mult": fast_rate_mult,
                "fast_support_mae": fast_m,
                "max_full_mae_ratio": max_rat,
                "utd_full_mae_ratio": utd_rat,
                "mean_ifng_delta": float(np.mean(ifng_ds)) if ifng_ds else 0.0,
                "mean_tnf_delta": float(np.mean(tnf_ds)) if tnf_ds else 0.0,
                "cognate_q1": q1_m,
                "cognate_q2": q2_m,
                "eligible": elig,
            }
            rows.append(row)
            print(
                f"{c_fast:6.1f} {c_intra:6.1f} | {fast_m:7.4f} | {max_rat:7.4f} | {utd_rat:7.4f} | "
                f"{row['mean_ifng_delta']:+6.2f} | {row['mean_tnf_delta']:+6.2f} | {q1_m['prec_up_20']:5.3f} | "
                f"{q2_m['progeny_sp']:+6.3f} | {str(elig):>5}",
                flush=True,
            )

    elig_rows = sorted([r for r in rows if r["eligible"]], key=lambda r: r["max_full_mae_ratio"])
    if not elig_rows:
        raise RuntimeError("Fail-closed: no eligible (c_fast, c_intra) found on GSE284664!")

    # Verify multi-horizon true coupled stability (6h, 24h, 48h, 72h)
    x_d180 = samples["D180_CAR_nostim_rapa"]
    st_d180 = np.stack([x_d180, x_probe])
    ctx_cog = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    best = None
    for cand in elig_rows:
        p28, _, _ = attach_phase28_twoway(
            priors_base, fast_npz, intra_npz, "human",
            c_fast=cand["c_fast"], c_intra=cand["c_intra"], fast_rate_mult=fast_rate_mult,
            checkpoint_scale=0.0, adhesion_scale=DEFAULT_ADHESION_SCALE,
        )
        op = PairwiseCytoSigOperator(
            replace(p28, basal_attenuation=0.017),
            replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
        )
        max_rho = 0.0
        max_re = -1e9
        ok = True
        for hr in (6.0, 24.0, 48.0, 72.0):
            stb = op.check_rollout_stability(
                st_d180, two, n_steps=4, dt=1.0, homeostatic_targets=st_d180,
                relaxation_rate=hr / 24.0, edge_context=ctx_cog,
            )
            max_rho = max(max_rho, float(stb["max_rho_off"]))
            max_re = max(max_re, float(stb["max_real_eig_total"]))
            if not stb["contractive"]:
                ok = False
        cand["max_rho_off_horizons"] = max_rho
        cand["max_real_eig_horizons"] = max_re
        cand["stability_ok"] = ok
        if ok:
            best = cand
            break
    if best is None:
        raise RuntimeError("Fail-closed: no contractive (c_fast, c_intra) found across 6h-72h!")
    print(
        f"\n  SELECTED: c_fast={best['c_fast']}, c_intra={best['c_intra']}, fast_rate_mult={fast_rate_mult} "
        f"(max_ratio={best['max_full_mae_ratio']:.4f}, fastMAE={best['fast_support_mae']:.4f}, "
        f"IFNG_d={best['mean_ifng_delta']:+.2f}, TNF_d={best['mean_tnf_delta']:+.2f}, max_rho={best['max_rho_off_horizons']:.5f})",
        flush=True,
    )
    return {
        "baseline_fast_support_mae": base_fast_mean,
        "selected": best,
        "grid": rows,
    }


def calibrate_checkpoint_gse201871(
    p16_human_npz: Path,
    lr_human_tsv: Path,
    fast_npz: Path,
    intra_npz: Path,
    *,
    c_fast: float,
    c_intra: float,
    fast_rate_mult: float,
) -> dict[str, Any]:
    """Decision 1A: Calibrate checkpoint_scale on CALIBRATION_OPENED GSE201871 with fail-closed held-out contrast."""
    assert_calibration_eligible("GSE201871")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    counts_path, sha = fetch_with_retry(GSE201871_URL, RAW_DIR / "GSE201871_Full_hit_counts.csv.gz")

    with gzip.open(counts_path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        hdr = [h.strip() for h in next(reader)]
        col_names = hdr[2:]
        gene_acc: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) < len(hdr):
                continue
            g = row[0].strip().upper()
            if not g:
                continue
            vals = np.array([float(x) for x in row[2:]], dtype=np.float64)
            if g in gene_acc:
                gene_acc[g] = gene_acc[g] + vals
            else:
                gene_acc[g] = vals

    genes = sorted(gene_acc.keys())
    g2i = {g: i for i, g in enumerate(genes)}
    mat = np.stack([gene_acc[g] for g in genes], axis=0)  # [G, S]
    lib = np.maximum(mat.sum(axis=0, keepdims=True), 1.0)
    lp = np.log1p(mat * (1e6 / lib))
    c2i = {c: i for i, c in enumerate(col_names)}

    # Col 14 = Isotype [1+1], Col 6 = Anti-PD1+Iso [1+1] (calibration contrast)
    # Col 2  = Anti-LAG3+Iso [1+1], Col 10 = Anti-PD1+Anti-LAG3 [1+1] (held-out validation contrast)
    x_iso = lp[:, c2i["14"]]
    x_pd1 = lp[:, c2i["6"]]
    x_lag3 = lp[:, c2i["2"]]
    x_combo = lp[:, c2i["10"]]
    ddx_obs_cal = x_pd1 - x_iso
    ddx_obs_val = x_combo - x_lag3

    priors_base = CytoSigPriors.from_npz(genes, p16_human_npz, lr_human_tsv)
    cfg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors_base.alpha_cal,
        competition_power=priors_base.competition_power,
        synapse_activation_mode="cognate_tcell_ligands",
        autocrine_mode="excess_first",
    )
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)
    zeros = np.zeros((2, 2), dtype=np.float64)

    # Check fail-closed gates on GSE201871 baseline
    ge, _ = tcr_gate_geom(x_iso, g2i, floor=TCR_FLOOR)
    s_iso = max(float(np.sqrt(np.mean(x_iso ** 2))), 1e-6)
    pd1_r = float(x_iso[g2i["PDCD1"]] / s_iso) if "PDCD1" in g2i else 0.0
    pdl1_r = float(x_iso[g2i["CD274"]] / s_iso) if "CD274" in g2i else 0.0
    print(f"\n=== DECISION 1A CHECKPOINT CALIBRATION ON GSE201871 (g_eff={ge:.4f}, PDCD1={pd1_r:.2f}x, CD274={pdl1_r:.2f}x) ===", flush=True)

    _, fast_sup, intra_sup = attach_phase28_twoway(
        priors_base, fast_npz, intra_npz, "human",
        c_fast=c_fast, c_intra=c_intra, fast_rate_mult=fast_rate_mult,
        checkpoint_scale=1.0, adhesion_scale=DEFAULT_ADHESION_SCALE,
    )
    sup_all = np.unique(np.concatenate([fast_sup, intra_sup]))
    # Note: Jurkat does not express IFNG/IL2 strongly at 24h in this assay; evaluate both full synapse support & intra support
    base_cal_sup = float(np.mean(np.abs(ddx_obs_cal[sup_all])))
    base_cal_full = float(np.mean(np.abs(ddx_obs_cal)))
    base_val_sup = float(np.mean(np.abs(ddx_obs_val[sup_all])))
    base_val_full = float(np.mean(np.abs(ddx_obs_val)))

    print(f"{'b_chk':>6} | {'cal_sup':>8} {'d_cal':>8} | {'cal_full':>8} | {'val_sup':>8} {'d_val':>8} | {'val_full':>8} | {'d_CD69':>6} {'d_NR4A1':>7}", flush=True)
    st_iso = np.stack([x_iso, x_iso])
    ctx_off = EdgeContext(contact=ones, soluble=ones, cognate=ones, checkpoint_blockade=zeros)
    ctx_on = EdgeContext(contact=ones, soluble=ones, cognate=ones, checkpoint_blockade=ones)
    cd69_i = g2i.get("CD69")
    nr4a1_i = g2i.get("NR4A1")

    grid_rows: list[dict[str, Any]] = []
    for b_chk in CHECKPOINT_SCALE_GRID:
        p28, _, _ = attach_phase28_twoway(
            priors_base, fast_npz, intra_npz, "human",
            c_fast=c_fast, c_intra=c_intra, fast_rate_mult=fast_rate_mult,
            checkpoint_scale=b_chk, adhesion_scale=DEFAULT_ADHESION_SCALE,
        )
        op = PairwiseCytoSigOperator(replace(p28, basal_attenuation=0.017), cfg)
        pred_off = op.rollout(st_iso, two, n_steps=4, dt=1.0, homeostatic_targets=st_iso, relaxation_rate=1.0, edge_context=ctx_off)[0]
        pred_on = op.rollout(st_iso, two, n_steps=4, dt=1.0, homeostatic_targets=st_iso, relaxation_rate=1.0, edge_context=ctx_on)[0]
        ddx_pred = pred_on - pred_off

        cal_sup = float(np.mean(np.abs(ddx_pred[sup_all] - ddx_obs_cal[sup_all])))
        cal_full = float(np.mean(np.abs(ddx_pred - ddx_obs_cal)))
        val_sup = float(np.mean(np.abs(ddx_pred[sup_all] - ddx_obs_val[sup_all])))
        val_full = float(np.mean(np.abs(ddx_pred - ddx_obs_val)))
        row = {
            "checkpoint_scale": b_chk,
            "cal_sup_mae": cal_sup,
            "cal_sup_delta": cal_sup - base_cal_sup,
            "cal_full_mae": cal_full,
            "cal_full_delta": cal_full - base_cal_full,
            "val_sup_mae": val_sup,
            "val_sup_delta": val_sup - base_val_sup,
            "val_full_mae": val_full,
            "val_full_delta": val_full - base_val_full,
            "pred_ddx_CD69": float(ddx_pred[cd69_i]) if cd69_i is not None else 0.0,
            "pred_ddx_NR4A1": float(ddx_pred[nr4a1_i]) if nr4a1_i is not None else 0.0,
        }
        grid_rows.append(row)
        print(
            f"{b_chk:6.2f} | {cal_sup:8.5f} {row['cal_sup_delta']:+8.5f} | {cal_full:8.5f} | "
            f"{val_sup:8.5f} {row['val_sup_delta']:+8.5f} | {val_full:8.5f} | "
            f"{row['pred_ddx_CD69']:+6.2f} {row['pred_ddx_NR4A1']:+7.2f}",
            flush=True,
        )

    # Select best on calibration contrast (must not worsen full MAE), then fail-closed check on held-out contrast!
    elig_cal = [r for r in grid_rows if r["cal_full_delta"] <= 1e-12]
    best_cal = min(elig_cal, key=lambda r: r["cal_sup_mae"]) if elig_cal else grid_rows[0]
    held_out_pass = bool(
        best_cal["checkpoint_scale"] > 0.0
        and best_cal["val_sup_delta"] < -1e-6
        and best_cal["val_full_delta"] <= 1e-12
    )
    accepted_scale = float(best_cal["checkpoint_scale"]) if held_out_pass else 0.0
    # Verify stability on GSE201871 at accepted_scale
    p28_acc, _, _ = attach_phase28_twoway(
        priors_base, fast_npz, intra_npz, "human",
        c_fast=c_fast, c_intra=c_intra, fast_rate_mult=fast_rate_mult,
        checkpoint_scale=accepted_scale, adhesion_scale=DEFAULT_ADHESION_SCALE,
    )
    op_acc = PairwiseCytoSigOperator(replace(p28_acc, basal_attenuation=0.017), cfg)
    stb = op_acc.check_rollout_stability(st_iso, two, n_steps=4, dt=1.0, homeostatic_targets=st_iso, relaxation_rate=1.0, edge_context=ctx_off)
    if not stb["contractive"]:
        accepted_scale = 0.0
        held_out_pass = False

    print(
        f"\n  DECISION 1A RESULT: best_cal={best_cal['checkpoint_scale']:.2f}, held_out_pass={held_out_pass}, "
        f"checkpoint_scale_accepted={accepted_scale:.2f} (max_rho_off={stb['max_rho_off']:.5f}, contractive={stb['contractive']})",
        flush=True,
    )
    return {
        "accession": "GSE201871",
        "sha256": sha,
        "g_eff_geom": ge,
        "pdcd1_rms_ratio": pd1_r,
        "cd274_rms_ratio": pdl1_r,
        "calibration_contrast": "AntiPD1+Isotype_1ug - Isotype+Isotype_1ug",
        "heldout_contrast": "AntiPD1+AntiLAG3_1ug - AntiLAG3+Isotype_1ug",
        "best_cal_scale": float(best_cal["checkpoint_scale"]),
        "held_out_pass": held_out_pass,
        "checkpoint_scale_accepted": accepted_scale,
        "stability": {
            "max_rho_off": float(stb["max_rho_off"]),
            "max_real_eig_total": float(stb["max_real_eig_total"]),
            "contractive": bool(stb["contractive"]),
        },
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

    assert_calibration_eligible("GSE284664")
    assert_calibration_eligible("GSE201871")

    fpkm_path, gse160_sha = fetch_gse160311()
    d6_med, d24_med, d2472_med, d2472_arch = load_gse160311_timepoint_deltas(fpkm_path)

    tpm_path, gse284_sha = fetch_gse284664_tpm()
    genes284, samp284 = load_gse284664_tpm(tpm_path)
    g2i284 = {g.upper(): i for i, g in enumerate(genes284)}

    min_g_eff = min(
        tcr_gate_geom(np.mean([samp284[f"{d}_{s0}"] for _, s0, _, _ in LOCKED_ARMS], axis=0), g2i284, floor=TCR_FLOOR)[0]
        for d in DONORS
    )
    if min_g_eff < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: min donor g_eff={min_g_eff:.4f} < 0.50")

    built = build_p28_vectors(
        args.p16_human_npz,
        args.lr_human_tsv,
        args.p16_mouse_npz,
        args.lr_mouse_tsv,
        d6_med,
        d24_med,
        d2472_med,
        d2472_arch,
        genes284,
        samp284,
    )

    x_probe = np.zeros(len(genes284), dtype=np.float64)
    for m in MHC_I_TARGET_GENES["human"]:
        x_probe[g2i284[m]] = 1.0

    priors_base = CytoSigPriors.from_npz(genes284, args.p16_human_npz, args.lr_human_tsv)
    progeny = load_progeny(args.progeny_tsv)

    cal_syn = calibrate_fast_and_intra(
        built["p28_fast_lig"]["human_npz"],
        built["p28_intra"]["human_npz"],
        built["fast_rate_mult"],
        priors_base,
        genes284,
        g2i284,
        samp284,
        x_probe,
        progeny,
    )
    sel = cal_syn["selected"]

    cal_chk = calibrate_checkpoint_gse201871(
        args.p16_human_npz,
        args.lr_human_tsv,
        built["p28_fast_lig"]["human_npz"],
        built["p28_intra"]["human_npz"],
        c_fast=sel["c_fast"],
        c_intra=sel["c_intra"],
        fast_rate_mult=built["fast_rate_mult"],
    )

    manifest = {
        "phase": "28",
        "direction_sources": ["GSE160311", "GSE284664"],
        "calibration_sources": ["GSE284664", "GSE201871"],
        "gse160311_sha256": gse160_sha,
        "gse284664_sha256": gse284_sha,
        "gse201871_sha256": cal_chk["sha256"],
        "calibration_valid": True,
        "autocrine_mode": "excess_first",
        "locked_gamma_syn": LOCKED_GAMMA_SYN,
        "tcr_markers": list(TCR_SUBUNIT_GENES),
        "tcr_floor": TCR_FLOOR,
        "mhc_i_target_markers": {k: list(v) for k, v in MHC_I_TARGET_GENES.items()},
        "tgt_floor": TGT_FLOOR,
        "synapse_use_gene_confidence": False,
        "checkpoint_rec_markers": list(CHECKPOINT_REC_GENES),
        "checkpoint_lig_markers": list(CHECKPOINT_LIG_GENES),
        "checkpoint_km": CHECKPOINT_KM,
        "checkpoint_floor": CHECKPOINT_FLOOR,
        "checkpoint_scale": cal_chk["checkpoint_scale_accepted"],
        "adhesion_markers": list(ADHESION_GENES),
        "adhesion_floor": ADHESION_FLOOR,
        "adhesion_scale": DEFAULT_ADHESION_SCALE,
        "fast_rate_mult": built["fast_rate_mult"],
        "empirical_6h_24h_ratio": built["empirical_6h_24h_ratio"],
        "c_fast": sel["c_fast"],
        "c_intra": sel["c_intra"],
        "priors": {
            "p28_fast_lig": {
                "human_npz": built["p28_fast_lig"]["human_npz"].name,
                "mouse_npz": built["p28_fast_lig"]["mouse_npz"].name,
                "human_sha256": built["p28_fast_lig"]["human_sha256"],
                "mouse_sha256": built["p28_fast_lig"]["mouse_sha256"],
                "top_genes": built["p28_fast_lig"]["top_genes"],
                "projection": built["p28_fast_lig"]["projection"],
                "s_R_human": built["p28_fast_lig"]["s_R_human"],
                "s_R_mouse": built["p28_fast_lig"]["s_R_mouse"],
            },
            "p28_intra": {
                "human_npz": built["p28_intra"]["human_npz"].name,
                "mouse_npz": built["p28_intra"]["mouse_npz"].name,
                "human_sha256": built["p28_intra"]["human_sha256"],
                "mouse_sha256": built["p28_intra"]["mouse_sha256"],
                "n_human_genes": built["p28_intra"]["n_human_genes"],
                "n_up": built["p28_intra"]["n_up"],
                "n_down": built["p28_intra"]["n_down"],
                "n_mouse_genes": built["p28_intra"]["n_mouse_genes"],
                "mouse_preserved_l2_norm": built["p28_intra"]["mouse_preserved_l2_norm"],
                "dropped_human_only": built["p28_intra"]["dropped_human_only"],
                "s_R_human": built["p28_intra"]["s_R_human"],
                "s_R_mouse": built["p28_intra"]["s_R_mouse"],
            },
        },
        "synapse_calibration": cal_syn,
        "checkpoint_calibration": cal_chk,
    }
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved Phase 28 calibration manifest to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()

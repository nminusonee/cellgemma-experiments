"""Phase 27 Step 27.2: Floor-Protected MHC-I Target Gate, Norm-Preserved Ortholog Projection,
and External Intracellular TCR-Response Program Calibration (strictly GSE160311 + GSE284664).

Zero target-holdout leakage: enforces study_guard.assert_calibration_eligible("GSE284664") and
never reads any DEV_OPENED or CANDIDATE_UNTOUCHED study during prior construction or calibration.
Zero hardcoded local paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.build_phase25_synapse_prior import fetch_gse160311, load_gse160311_deltas
from benchmarks.calibrate_phase26_gse284664 import (
    DONORS,
    EXTRA_EFFECTOR_GENES,
    LOCKED_ARMS,
    RELAXATION_RATE_18H,
    fetch_gse284664_tpm,
    load_gse284664_tpm,
    tcr_gate_geom,
)
from benchmarks.lab_utility import (
    check_safety_guardrails,
    compute_signal_delta,
    load_progeny,
    score_q1,
    score_q2,
)
from benchmarks.stage_io import atomic_savez_compressed, atomic_write_text, sha256_file
from benchmarks.study_guard import assert_calibration_eligible
from simulator.pairwise_cytosig import (
    CYTOSIG_LIGAND_ALIASES,
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

OUT_DIR = REPO / "benchmarks" / "data" / "phase27_priors"
MANIFEST_PATH = OUT_DIR / "phase27_calibration_manifest.json"

# Floor-protected core MHC-I antigen-presentation competence markers (replaces floorless B2M+ICAM1).
# Every marker is strongly expressed (>= 0.86x RMS) on nucleated tumors including low-Icam1 B16F10,
# while random sender permutation hits <= 0.25 floor on ~97% of seeds (eliminating perm inversion
# and eliminating the t=0 1/sqrt(Icam1) derivative cusp).
MHC_I_TARGET_GENES: dict[str, tuple[str, ...]] = {
    "human": ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP"),
    "mouse": ("B2M", "H2-K1", "H2-D1", "TAPBP"),
}
TCR_SUBUNIT_GENES: tuple[str, ...] = ("CD3D", "CD3E", "CD3G", "CD247")
TGT_FLOOR: float = 0.25
TCR_FLOOR: float = 0.25

# Curated 1:1 HGNC -> MGI immune ortholog exceptions (all other 1:1 orthologs match case-insensitively;
# None marks human-specific genes lacking a 1:1 mouse ortholog so they are cleanly dropped while
# preserving the human reference L2 norm before projection).
HGNC_TO_MGI_OVERRIDES: dict[str, str | None] = {
    "FASLG": "FASL",
    "HLA-A": "H2-K1",
    "HLA-B": "H2-D1",
    "HLA-C": None,
    "CXCL8": None,
    "IL32": None,
    "XCL2": None,
    "CCL3L1": None,
    "CCL3L3": None,
    "CCL4L2": None,
    "CCL18": None,
    "CCL23": None,
    "CCL26": None,
    "CXCL6": None,
    "GZMH": None,
    "GNLY": None,
    "ZBED2": None,
    "C15ORF48": "AA467197",
    "C11ORF21": None,
    "LINC00861": None,
}

# Locked a priori per ROADMAP Step 27.2.3 (unidentifiable on binary {1.0, 0.3} grids)
LOCKED_GAMMA_SYN: int = 3
C_SYN_GRID_EXT: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0, 8.0, 10.0)
C_SYN_GRID_INTRA: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0)
N_TOP_UP_CONCORDANT: int = 150
N_TOP_DOWN_CONCORDANT: int = 50


def map_hgnc_to_mgi(symbol: str, mouse_gene_set: set[str]) -> str | None:
    """Map an uppercased HGNC symbol to a 1:1 uppercased MGI symbol present in `mouse_gene_set`."""
    su = symbol.strip().upper()
    if su in HGNC_TO_MGI_OVERRIDES:
        mapped = HGNC_TO_MGI_OVERRIDES[su]
        return mapped if (mapped is not None and mapped in mouse_gene_set) else None
    if su in mouse_gene_set:
        return su
    return None


def tgt_gate_geom(
    vec: np.ndarray, g2i: dict[str, int], species: str, floor: float = TGT_FLOOR
) -> tuple[float, dict[str, float]]:
    markers = MHC_I_TARGET_GENES[species]
    s_snd = max(float(np.sqrt(np.mean(np.maximum(vec, 0.0) ** 2))), 1e-6)
    ratios = {m: float(max(vec[g2i[m]], 0.0) / s_snd) if m in g2i else 0.0 for m in markers}
    vals = np.array([max(ratios[m] - floor, 0.0) for m in markers if m in g2i], dtype=np.float64)
    e = 0.0 if (vals.size < 2 or np.any(vals <= 0.0)) else float(np.exp(np.mean(np.log(vals))))
    g_tgt = (e * e) / (0.25 + e * e)
    return g_tgt, ratios


def attach_phase27_synapse(
    priors: CytoSigPriors,
    syn_npz: Path,
    species: str,
    *,
    c_syn: float,
    gamma_syn: int = LOCKED_GAMMA_SYN,
    tgt_floor: float = TGT_FLOOR,
    use_gene_confidence: bool = False,
) -> tuple[CytoSigPriors, np.ndarray]:
    """Attach a Phase 27 calibrated synapse vector with floor-protected MHC-I g_tgt and decoupled confidence."""
    g2i = {g.upper(): i for i, g in enumerate(priors.genes)}
    with np.load(syn_npz, allow_pickle=False) as z:
        s_genes = [str(g).upper() for g in z["genes"]]
        s_w = np.asarray(z["weights"], dtype=np.float64)
        s_R = float(np.asarray(z["s_R"], dtype=np.float64).reshape(-1)[0].item())
    syn_idx = np.array([g2i[g] for g in s_genes if g in g2i], dtype=np.int64)
    syn_wv = np.array([s_w[i] for i, g in enumerate(s_genes) if g in g2i], dtype=np.float64)
    tcr_idx = np.array([g2i[m] for m in TCR_SUBUNIT_GENES if m in g2i], dtype=np.int64)
    tgt_idx = np.array([g2i[m] for m in MHC_I_TARGET_GENES[species] if m in g2i], dtype=np.int64)
    sup_idx = syn_idx[np.abs(syn_wv) > 0.0]
    p_out = replace(
        priors,
        synapse_gene_idx=syn_idx,
        synapse_weights=syn_wv,
        synapse_scale=float(c_syn * s_R),
        synapse_cognate_power=int(gamma_syn),
        synapse_tcr_gene_idx=tcr_idx,
        synapse_tgt_gene_idx=tgt_idx,
        synapse_tgt_floor=float(tgt_floor),
        synapse_use_gene_confidence=bool(use_gene_confidence),
    )
    return p_out, sup_idx


def _compute_s_R(p16_npz: Path, lr_tsv: Path) -> tuple[list[str], list[str], float]:
    with np.load(p16_npz, allow_pickle=False) as z:
        genes = [str(g) for g in z["genes"]]
    priors = CytoSigPriors.from_npz(genes, p16_npz, lr_tsv)
    lig_idx = sorted({l_i for edges in priors.cytokine_lr_edges for l_i, _ in edges})
    lig_upper = [genes[i].upper() for i in lig_idx]
    r_sub = priors.response_matrix[lig_idx]
    if priors.gene_confidence is not None:
        r_sub = r_sub * priors.gene_confidence[lig_idx, None]
    col_norms = np.linalg.norm(r_sub, axis=0)
    nz_norms = col_norms[col_norms > 0.0]
    s_R = float(np.median(nz_norms)) if nz_norms.size > 0 else 1.0
    return genes, lig_upper, s_R


def project_human_to_mouse_preserve_norm(
    human_genes: list[str],
    human_weights: np.ndarray,
    mouse_gene_set: set[str],
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Project unit-L2 human v_syn to 1:1 mouse MGI orthologs WITHOUT re-normalizing.

    Preserving the human reference L2 norm before projection eliminates the +11.7% mouse
    weight inflation caused by dropping human-only genes and re-scaling surviving weights.
    """
    m_genes: list[str] = []
    m_weights: list[float] = []
    seen: set[str] = set()
    dropped: list[str] = []
    for hg, w in zip(human_genes, human_weights.tolist()):
        mg = map_hgnc_to_mgi(hg, mouse_gene_set)
        if mg is not None and mg not in seen:
            seen.add(mg)
            m_genes.append(mg)
            m_weights.append(float(w))
        else:
            if abs(w) > 0.0:
                dropped.append(hg)
    arr_w = np.asarray(m_weights, dtype=np.float64)
    meta = {
        "human_l2_norm": float(np.linalg.norm(human_weights)),
        "mouse_preserved_l2_norm": float(np.linalg.norm(arr_w)),
        "n_human_nonzero": int(np.sum(np.abs(human_weights) > 0.0)),
        "n_mouse_mapped_nonzero": int(np.sum(np.abs(arr_w) > 0.0)),
        "dropped_human_only_top10": dropped[:10],
    }
    return m_genes, arr_w, meta


def build_p27_vectors(
    p16_human_npz: Path,
    lr_human_tsv: Path,
    p16_mouse_npz: Path,
    lr_mouse_tsv: Path,
    d160_med: dict[str, float],
    d160_arch: dict[str, dict[str, float]],
    genes284: list[str],
    samp284: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Build p27_ext_eff and p27_tcr_intracellular (human + norm-preserved 1:1 mouse)."""
    h_panel, h_ligs, s_R_h = _compute_s_R(p16_human_npz, lr_human_tsv)
    m_panel, _, s_R_m = _compute_s_R(p16_mouse_npz, lr_mouse_tsv)
    h_panel_set = {g.upper() for g in h_panel}
    m_panel_set = {g.upper() for g in m_panel}
    g2i284 = {g.upper(): i for i, g in enumerate(genes284)}

    # --- 1. p27_ext_eff: human unit-L2 from GSE160311, norm-preserved mouse projection ---
    ext_h_genes = sorted(set(h_ligs) | {g for g in EXTRA_EFFECTOR_GENES if g in h_panel_set})
    raw_ext = np.array([max(0.0, float(d160_med.get(g, 0.0))) for g in ext_h_genes], dtype=np.float64)
    v_ext_h = raw_ext / float(np.linalg.norm(raw_ext))
    # Keep only strictly positive support cleanly
    nz_ext = np.abs(v_ext_h) > 0.0
    ext_h_genes = [g for g, keep in zip(ext_h_genes, nz_ext) if keep]
    v_ext_h = v_ext_h[nz_ext]

    ext_m_genes, v_ext_m, ext_proj_meta = project_human_to_mouse_preserve_norm(
        ext_h_genes, v_ext_h, m_panel_set
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_h_path = atomic_savez_compressed(
        OUT_DIR / "p27_ext_eff_human.npz",
        genes=np.asarray(ext_h_genes, dtype=str),
        weights=v_ext_h,
        s_R=np.asarray([s_R_h], dtype=np.float64),
    )
    ext_m_path = atomic_savez_compressed(
        OUT_DIR / "p27_ext_eff_mouse.npz",
        genes=np.asarray(ext_m_genes, dtype=str),
        weights=v_ext_m,
        s_R=np.asarray([s_R_m], dtype=np.float64),
    )

    # --- 2. p27_tcr_intracellular: cross-study sign-concordant GSE160311 ∩ GSE284664 ---
    cog_deltas = []
    for _, s0, s1, _ in LOCKED_ARMS[:4]:
        cog_deltas.append(np.mean([samp284[f"{d}_{s1}"] - samp284[f"{d}_{s0}"] for d in DONORS], axis=0))
    cog_stack = np.stack(cog_deltas, axis=0)
    cog_min = np.min(cog_stack, axis=0)
    cog_max = np.max(cog_stack, axis=0)
    cog_med = np.median(cog_stack, axis=0)
    utd_d = np.mean([samp284[f"{d}_UTD_stim_rapa"] - samp284[f"{d}_UTD_nostim_rapa"] for d in DONORS], axis=0)
    cog_net = cog_med - utd_d

    up_cand: list[tuple[float, str]] = []
    down_cand: list[tuple[float, str]] = []
    for g, gi in g2i284.items():
        if g not in d160_med:
            continue
        a160 = [float(d160_arch[a].get(g, 0.0)) for a in ("CAR-T", "TCR-T", "STAR-T")]
        v160 = float(d160_med[g])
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

    # Ensure core sign-concordant canonical effectors (e.g. TNF, PRF1, IL2, CD69, IL2RA, FASLG) are included
    for g in set(h_ligs) | set(EXTRA_EFFECTOR_GENES) | {"TNF", "PRF1", "IL2", "FASLG", "TNFSF10"}:
        if g in intra_map:
            continue
        v160 = float(d160_med.get(g, 0.0))
        gi = g2i284.get(g)
        vn284 = float(cog_net[gi]) if gi is not None else 0.0
        if v160 > 0.15 and vn284 > 0.15:
            intra_map[g] = float(np.sqrt(v160 * vn284))

    intra_h_genes = sorted(intra_map.keys())
    raw_intra = np.array([intra_map[g] for g in intra_h_genes], dtype=np.float64)
    v_intra_h = raw_intra / float(np.linalg.norm(raw_intra))
    # For mouse projection, use union of mouse P16 panel + standard MGI universe via GSE205864/P16?
    # Strictly zero-leakage: use mouse P16 + mouse OmniPath LR + standard uppercase MGI genes in P16 (22.4k genes)
    # Wait: some intracellular TCR genes (e.g. TNFRSF9, NR4A3, KLF2) might be in mouse RNA-seq even if not in P16's 22k!
    # So save mouse ortholog symbols by mapping ALL HGNC symbols using HGNC_TO_MGI_OVERRIDES (keeping uppercase for 1:1
    # orthologs and dropping ONLY human-only genes in HGNC_TO_MGI_OVERRIDES[g] is None).
    m_intra_genes: list[str] = []
    m_intra_weights: list[float] = []
    dropped_intra: list[str] = []
    seen_m: set[str] = set()
    for hg, w in zip(intra_h_genes, v_intra_h.tolist()):
        if hg in HGNC_TO_MGI_OVERRIDES:
            mg = HGNC_TO_MGI_OVERRIDES[hg]
        else:
            mg = hg  # 1:1 case-insensitive HGNC <-> MGI symbol (aligned at runtime to target mouse panel)
        if mg is not None and mg not in seen_m:
            seen_m.add(mg)
            m_intra_genes.append(mg)
            m_intra_weights.append(float(w))
        else:
            dropped_intra.append(hg)
    v_intra_m = np.asarray(m_intra_weights, dtype=np.float64)
    intra_proj_meta = {
        "human_l2_norm": float(np.linalg.norm(v_intra_h)),
        "mouse_preserved_l2_norm": float(np.linalg.norm(v_intra_m)),
        "n_human_genes": len(intra_h_genes),
        "n_up": int(np.sum(v_intra_h > 0.0)),
        "n_down": int(np.sum(v_intra_h < 0.0)),
        "n_mouse_mapped": len(m_intra_genes),
        "dropped_human_only": dropped_intra,
    }

    intra_h_path = atomic_savez_compressed(
        OUT_DIR / "p27_tcr_intracellular_human.npz",
        genes=np.asarray(intra_h_genes, dtype=str),
        weights=v_intra_h,
        s_R=np.asarray([s_R_h], dtype=np.float64),
    )
    intra_m_path = atomic_savez_compressed(
        OUT_DIR / "p27_tcr_intracellular_mouse.npz",
        genes=np.asarray(m_intra_genes, dtype=str),
        weights=v_intra_m,
        s_R=np.asarray([s_R_m], dtype=np.float64),
    )

    print(
        f"\nBuilt p27_ext_eff: human={len(ext_h_genes)} genes (||v||=1.000, s_R={s_R_h:.4f}), "
        f"mouse={len(ext_m_genes)} genes (preserved ||v||={ext_proj_meta['mouse_preserved_l2_norm']:.4f}, s_R={s_R_m:.4f})",
        flush=True,
    )
    print(
        f"Built p27_tcr_intracellular: human={len(intra_h_genes)} genes ({intra_proj_meta['n_up']} UP, "
        f"{intra_proj_meta['n_down']} DOWN, ||v||=1.000), mouse={len(m_intra_genes)} genes "
        f"(preserved ||v||={intra_proj_meta['mouse_preserved_l2_norm']:.4f}, dropped={dropped_intra})",
        flush=True,
    )
    return {
        "p27_ext_eff": {
            "human_npz": ext_h_path,
            "mouse_npz": ext_m_path,
            "human_sha256": sha256_file(ext_h_path),
            "mouse_sha256": sha256_file(ext_m_path),
            "projection": ext_proj_meta,
            "s_R_human": s_R_h,
            "s_R_mouse": s_R_m,
        },
        "p27_tcr_intracellular": {
            "human_npz": intra_h_path,
            "mouse_npz": intra_m_path,
            "human_sha256": sha256_file(intra_h_path),
            "mouse_sha256": sha256_file(intra_m_path),
            "projection": intra_proj_meta,
            "s_R_human": s_R_h,
            "s_R_mouse": s_R_m,
        },
    }


def calibrate_arm_p27(
    arm_name: str,
    syn_npz: Path,
    c_grid: tuple[float, ...],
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

    _, sup_idx = attach_phase27_synapse(priors_base, syn_npz, "human", c_syn=1.0)
    with np.load(syn_npz, allow_pickle=False) as z:
        s_R = float(np.asarray(z["s_R"], dtype=np.float64).reshape(-1)[0].item())

    cb_cache: dict[tuple[str, str], np.ndarray] = {}
    base_sup_mae: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
    base_full_mae: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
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
            base_full_mae[cname].append(float(np.mean(np.abs(p_cb - y1))))
    base_by_arm = {k: float(np.mean(v)) for k, v in base_sup_mae.items()}
    base_full_by_arm = {k: float(np.mean(v)) for k, v in base_full_mae.items()}
    base_full_cog = float(np.mean([base_full_by_arm[c] for c in ("CAR", "TCR", "RESET", "DARIC")]))
    base_obj = 0.5 * base_full_cog + 0.5 * base_full_by_arm["UTD"]

    print(
        f"\n================ PHASE 27 CALIBRATION: {arm_name} (n_sup={sup_idx.size}, gamma={LOCKED_GAMMA_SYN} locked, full-L1 obj) ================",
        flush=True,
    )
    print(f"  cb_only baseline full-panel MAE: " + ", ".join(f"{k}={v:.5f}" for k, v in base_full_by_arm.items()) + f" | obj={base_obj:.5f}", flush=True)
    print(
        f"{'c_syn':>5} | {'sup_CAR':>7} | {'sup_TCR':>7} | {'sup_UTD':>7} | {'full_obj':>8} | {'dFull':>8} | {'IFNG_d':>6} | {'ratio':>6} | {'P@20':>5} | {'PROG':>6} | {'COMB':>6} | {'ok':>5}",
        flush=True,
    )
    print("-" * 108, flush=True)

    ifng_i = g2i.get("IFNG")
    grid_rows: list[dict[str, Any]] = []
    for c_syn in c_grid:
        p_syn, _ = attach_phase27_synapse(
            priors_base, syn_npz, "human", c_syn=c_syn, gamma_syn=LOCKED_GAMMA_SYN, use_gene_confidence=False
        )
        op_syn = PairwiseCytoSigOperator(
            replace(p_syn, basal_attenuation=0.017),
            replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
        )
        sup_maes: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
        full_maes: dict[str, list[float]] = {a[0]: [] for a in LOCKED_ARMS}
        ifng_deltas: list[float] = []
        full_ratios: list[float] = []
        t500_all_ok = True
        q1_list: list[dict[str, float]] = []
        q2_list: list[dict[str, float]] = []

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
                full_maes[cname].append(float(np.mean(np.abs(p_pred - y1))))
                if cname != "UTD":
                    if ifng_i is not None:
                        ifng_deltas.append(float(p_pred[ifng_i] - x0[ifng_i]))
                    gr = check_safety_guardrails(p_pred, p_cb, y1, x0)
                    full_ratios.append(float(gr["full_mae_ratio"]))
                    if not (gr["top500_ok"] and gr["non_blowup_ok"]):
                        t500_all_ok = False
                    sd = compute_signal_delta(p_pred, p_cb)
                    od = y1 - x0
                    q1_list.append(score_q1(sd, od))
                    q2_list.append(score_q2(sd, od, g2i, progeny))

        by_arm = {k: float(np.mean(v)) for k, v in sup_maes.items()}
        full_by_arm = {k: float(np.mean(v)) for k, v in full_maes.items()}
        cog_mean = float(np.mean([by_arm[c] for c in ("CAR", "TCR", "RESET", "DARIC")]))
        full_cog_mean = float(np.mean([full_by_arm[c] for c in ("CAR", "TCR", "RESET", "DARIC")]))
        mean_full_obj = 0.5 * full_cog_mean + 0.5 * full_by_arm["UTD"]
        all_cog_imp = all(full_by_arm[c] < base_full_by_arm[c] - 1e-12 for c in ("CAR", "TCR", "RESET", "DARIC"))
        max_ratio = float(np.max(full_ratios))
        # Minimax full_mae_ratio across all 16 (donor, cognate_arm) pairs prevents engineered CAR
        # arms (3:1 over natural TCR) and gene-selection bias from over-amplifying out-of-study T cells.
        utd_ratio = float(full_by_arm["UTD"] / max(base_full_by_arm["UTD"], 1e-12))
        eligible = bool(all_cog_imp and t500_all_ok and max_ratio <= 1.02 and utd_ratio <= 1.02)
        q1_m = {k: float(np.mean([x[k] for x in q1_list])) for k in q1_list[0]}
        q2_m = {k: float(np.mean([x[k] for x in q2_list])) for k in q2_list[0]}
        row = {
            "c_syn": c_syn,
            "gamma_syn": LOCKED_GAMMA_SYN,
            "s_syn": float(c_syn * s_R),
            "support_mae_by_arm": by_arm,
            "full_mae_by_arm": full_by_arm,
            "cognate_support_mae": cog_mean,
            "utd_support_mae": by_arm["UTD"],
            "mean_full_objective": mean_full_obj,
            "objective": max_ratio,
            "objective_delta_vs_base": float(max_ratio - 1.0),
            "utd_full_mae_ratio": utd_ratio,
            "all_cognate_improve": all_cog_imp,
            "top500_and_nonblowup_ok": t500_all_ok,
            "max_full_mae_ratio": max_ratio,
            "eligible": eligible,
            "mean_ifng_pred_delta": float(np.mean(ifng_deltas)) if ifng_deltas else 0.0,
            "cognate_q1": q1_m,
            "cognate_q2": q2_m,
        }
        grid_rows.append(row)
        print(
            f"{c_syn:5.1f} | {by_arm['CAR']:7.4f} | {by_arm['TCR']:7.4f} | {by_arm['UTD']:7.4f} | "
            f"{mean_full_obj:8.5f} | {mean_full_obj - base_obj:+8.5f} | {row['mean_ifng_pred_delta']:+6.2f} | "
            f"{max_ratio:6.4f} | {q1_m['prec_up_20']:5.3f} | {q2_m['progeny_sp']:+6.3f} | {q2_m['combined_sp']:+6.3f} | {str(eligible):>5}",
            flush=True,
        )

    eligible_rows = sorted([r for r in grid_rows if r["eligible"]], key=lambda r: r["objective"])
    if not eligible_rows:
        raise RuntimeError(f"Fail-closed: no eligible c_syn found for {arm_name} on GSE284664!")

    # Verify multi-horizon true coupled stability (6h, 24h, 48h, 72h) on the selected optimum (fail-closed)
    x_d180 = samples["D180_CAR_nostim_rapa"]
    st_d180 = np.stack([x_d180, x_probe])
    ctx_cog = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    best = None
    for cand in eligible_rows:
        p_syn, _ = attach_phase27_synapse(
            priors_base, syn_npz, "human", c_syn=cand["c_syn"], gamma_syn=LOCKED_GAMMA_SYN, use_gene_confidence=False
        )
        op_syn = PairwiseCytoSigOperator(
            replace(p_syn, basal_attenuation=0.017),
            replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
        )
        max_rho_h = 0.0
        max_re_h = -1e9
        stab_ok = True
        for hr in (6.0, 24.0, 48.0, 72.0):
            stb = op_syn.check_rollout_stability(
                st_d180, two, n_steps=4, dt=1.0, homeostatic_targets=st_d180, relaxation_rate=hr / 24.0, edge_context=ctx_cog
            )
            max_rho_h = max(max_rho_h, float(stb["max_rho_off"]))
            max_re_h = max(max_re_h, float(stb["max_real_eig_total"]))
            if not stb["contractive"]:
                stab_ok = False
        cand["max_rho_off_horizons"] = max_rho_h
        cand["max_real_eig_horizons"] = max_re_h
        cand["stability_ok"] = stab_ok
        if stab_ok:
            best = cand
            break
    if best is None:
        raise RuntimeError(f"Fail-closed: no contractive c_syn found for {arm_name} across 6h/24h/48h/72h!")
    print(
        f"\n  SELECTED {arm_name}: c_syn={best['c_syn']}, gamma_syn={LOCKED_GAMMA_SYN} "
        f"(full_obj={best['objective']:.5f}, dFull={best['objective_delta_vs_base']:+.5f}, "
        f"IFNG_d={best['mean_ifng_pred_delta']:+.2f}, P@20={best['cognate_q1']['prec_up_20']:.3f}, "
        f"PROG={best['cognate_q2']['progeny_sp']:+.3f}, COMB={best['cognate_q2']['combined_sp']:+.3f}, "
        f"max_rho={best['max_rho_off_horizons']:.4f})",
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

    # Enforce burn-guard strictly
    assert_calibration_eligible("GSE284664")

    fpkm_path, gse160_sha = fetch_gse160311()
    d160_med, d160_arch = load_gse160311_deltas(fpkm_path)

    tpm_path, gse284_sha = fetch_gse284664_tpm()
    genes, samples = load_gse284664_tpm(tpm_path)
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    # Fail-closed TCR/CD3 gate check across all 4 donors
    donor_gates: dict[str, dict[str, Any]] = {}
    min_g_eff = 1.0
    for d in DONORS:
        x_d = np.mean([samples[f"{d}_{s0}"] for _, s0, _, _ in LOCKED_ARMS], axis=0)
        ge, ratios = tcr_gate_geom(x_d, g2i, floor=TCR_FLOOR)
        min_g_eff = min(min_g_eff, ge)
        donor_gates[d] = {"g_eff_geom": ge, "subunit_rms_ratios": ratios}
    if min_g_eff < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: min donor g_eff_geom={min_g_eff:.6f} < 0.50")
    print(f"GSE284664 Fail-Closed TCR Gate PASS: min_donor g_eff = {min_g_eff:.6f}", flush=True)

    built = build_p27_vectors(
        args.p16_human_npz,
        args.lr_human_tsv,
        args.p16_mouse_npz,
        args.lr_mouse_tsv,
        d160_med,
        d160_arch,
        genes,
        samples,
    )

    # Minimal canonical human MHC-I target probe (1.0 on all 5 MHC-I target markers)
    x_probe = np.zeros(len(genes), dtype=np.float64)
    for m in MHC_I_TARGET_GENES["human"]:
        if m not in g2i:
            raise ValueError(f"Required MHC-I target marker {m} missing from GSE284664 panel")
        x_probe[g2i[m]] = 1.0

    priors_base = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv)
    progeny = load_progeny(args.progeny_tsv)

    cal_ext = calibrate_arm_p27(
        "p27_ext_eff",
        built["p27_ext_eff"]["human_npz"],
        C_SYN_GRID_EXT,
        priors_base,
        genes,
        g2i,
        samples,
        x_probe,
        progeny,
    )
    cal_intra = calibrate_arm_p27(
        "p27_tcr_intracellular",
        built["p27_tcr_intracellular"]["human_npz"],
        C_SYN_GRID_INTRA,
        priors_base,
        genes,
        g2i,
        samples,
        x_probe,
        progeny,
    )

    manifest = {
        "phase": "27",
        "direction_sources": ["GSE160311", "GSE284664"],
        "gse160311_sha256": gse160_sha,
        "gse284664_sha256": gse284_sha,
        "calibration_valid": True,
        "locked_gamma_syn": LOCKED_GAMMA_SYN,
        "tcr_markers": list(TCR_SUBUNIT_GENES),
        "tcr_floor": TCR_FLOOR,
        "mhc_i_target_markers": {k: list(v) for k, v in MHC_I_TARGET_GENES.items()},
        "tgt_floor": TGT_FLOOR,
        "synapse_use_gene_confidence": False,
        "min_donor_g_eff_geom": min_g_eff,
        "donor_gates": donor_gates,
        "priors": {
            k: {
                "human_npz": v["human_npz"].name,
                "mouse_npz": v["mouse_npz"].name,
                "human_sha256": v["human_sha256"],
                "mouse_sha256": v["mouse_sha256"],
                "projection": v["projection"],
                "s_R_human": v["s_R_human"],
                "s_R_mouse": v["s_R_mouse"],
            }
            for k, v in built.items()
        },
        "p27_ext_eff": cal_ext,
        "p27_tcr_intracellular": cal_intra,
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved Phase 27 calibration manifest to {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 25.5 Stage A (Baseline-Only Forecast & Freeze) on Untouched GSE255888
(DIISCO Human MEC1 B-CLL Tumor + CAR-T Co-Culture, CARB T1 -> T2..T5).

Reads ONLY baseline rows (CARB T1) from GSE255888_counts_car_t.csv.gz, enforces
fail-closed anti-leak assertions (g_eff(MEC1) < 1e-3, g_eff(CART) >= 0.50), and
freezes forecasts for all 4 locked arms using exclusive 'xb' writes + SHA-256.
See benchmarks/PHASE25_PREREG_GSE255888.md. Zero-GPU.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.run_phase25_gate import attach_synapse
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

DATA_DIR = ROOT / "data" / "phase25_gse255888"
CSV_PATH = DATA_DIR / "GSE255888_counts_car_t.csv.gz"
P24_PRIORS_DIR = ROOT / "data" / "phase24_priors"
P25_PRIORS_DIR = ROOT / "data" / "phase25_priors"
FROZEN_DIR = ROOT / "phase25_frozen"

TAU_HOURS = 96.0
STEPS = 4
# DIISCO MEC1 + CAR-T spans 24h across 10 timepoints T0..T9 (~2.667h per interval).
# Use --legacy-6h only to reproduce the historical Phase 25.5 frozen bundle.
TARGET_TPS_DIISCO: tuple[tuple[str, float], ...] = (
    ("T2", 24.0 / 9.0),
    ("T3", 48.0 / 9.0),
    ("T4", 72.0 / 9.0),
    ("T5", 96.0 / 9.0),
)
TARGET_TPS_LEGACY_6H: tuple[tuple[str, float], ...] = (
    ("T2", 6.0),
    ("T3", 12.0),
    ("T4", 18.0),
    ("T5", 24.0),
)
TARGET_TPS = TARGET_TPS_DIISCO
T_MARKERS = ("CD3D", "CD3E", "CD3G", "CD247")
B_MARKERS = ("CD19", "MS4A1", "CD79A")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_baseline_pseudobulks(
    csv_path: Path, experiment: str = "CARB", baseline_tp: str = "T1", scale_factor: float = 1e6
) -> tuple[list[str], dict[str, np.ndarray], dict[str, int]]:
    """Stream-parse ONLY (experiment, baseline_tp) rows and aggregate pure MEC1 & CART log1p(CPM)."""
    with gzip.open(csv_path, "rt", encoding="utf-8", errors="replace") as f:
        header = [h.strip().strip('"') for h in f.readline().rstrip("\r\n").split(",")]
        assert header[-4:] == ["metacluster", "cluster_number", "time", "experiment"], f"Unexpected tail cols: {header[-4:]}"
        genes = [g.upper() for g in header[1:-4]]
        n_genes = len(genes)
        t_idx = [genes.index(g) for g in T_MARKERS]
        b_idx = [genes.index(g) for g in B_MARKERS]

        sums = {"MEC1": np.zeros(n_genes, dtype=np.float64), "CART": np.zeros(n_genes, dtype=np.float64)}
        counts = {"MEC1": 0, "CART": 0, "DOUBLET": 0, "NONE": 0}

        for line in f:
            tail = line.rstrip("\r\n").rsplit(",", 4)
            tm, ex = tail[3].strip().strip('"'), tail[4].strip().strip('"')
            if ex != experiment or tm != baseline_tp:
                continue
            fields = line.rstrip("\r\n").split(",")
            vec = np.fromiter((float(x) for x in fields[1 : 1 + n_genes]), dtype=np.float64, count=n_genes)
            t_sum = float(vec[t_idx].sum())
            b_sum = float(vec[b_idx].sum())
            if t_sum > 0.0 and b_sum == 0.0:
                sums["CART"] += vec
                counts["CART"] += 1
            elif b_sum > 0.0 and t_sum == 0.0:
                sums["MEC1"] += vec
                counts["MEC1"] += 1
            elif t_sum > 0.0 and b_sum > 0.0:
                counts["DOUBLET"] += 1
            else:
                counts["NONE"] += 1

    pb = {}
    for side in ("MEC1", "CART"):
        tot = float(sums[side].sum())
        assert tot > 0.0, f"Zero UMI total for {side}"
        pb[side] = np.log1p(sums[side] / tot * scale_factor)
    return genes, pb, counts


def _synapse_gates(op: PairwiseCytoSigOperator, vec: np.ndarray) -> tuple[float, float]:
    """Exact mirror of PairwiseCytoSigOperator geometric-mean g_eff / g_tgt gates."""
    s_v = max(float(np.sqrt(np.mean(np.maximum(vec, 0.0) ** 2))), 1e-6) if op.config.normalize_scale else 1.0
    tcr_idx = op.priors.synapse_tcr_gene_idx
    tgt_idx = op.priors.synapse_tgt_gene_idx
    g_eff, g_tgt = 0.0, 0.0
    if tcr_idx is not None and tcr_idx.size >= 2:
        tv = np.maximum(np.maximum(vec[tcr_idx], 0.0) / s_v - 0.25, 0.0)
        e_t = 0.0 if np.any(tv <= 0.0) else float(np.exp(np.mean(np.log(tv))))
        g_eff = (e_t * e_t) / (0.25 + e_t * e_t)
    if tgt_idx is not None and tgt_idx.size >= 2:
        gv = np.maximum(vec[tgt_idx], 0.0) / s_v
        e_g = 0.0 if np.any(gv <= 0.0) else float(np.exp(np.mean(np.log(gv))))
        g_tgt = (e_g * e_g) / (0.25 + e_g * e_g)
    return g_eff, g_tgt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--legacy-cp10k", action="store_true", help="Use log1p(CP10K) instead of log1p(CPM)")
    ap.add_argument("--legacy-6h", action="store_true", help="Use legacy 6h intervals instead of DIISCO 24/9h intervals")
    args = ap.parse_args()

    scale_factor = 1e4 if args.legacy_cp10k else 1e6
    target_tps = TARGET_TPS_LEGACY_6H if args.legacy_6h else TARGET_TPS_DIISCO

    manifest = json.loads((P25_PRIORS_DIR / "phase25_priors_manifest.json").read_text(encoding="utf-8"))
    best_cal = manifest["gse223987_calibration"]["best_mean_dmae"]
    c_syn, gamma_syn = float(best_cal["c_syn"]), int(best_cal["gamma_syn"])

    print(f"Stage A: Loading ONLY CARB T1 baseline rows from {CSV_PATH.name} (scale={scale_factor:.0e}) ...", flush=True)
    genes, pb, cell_counts = load_baseline_pseudobulks(CSV_PATH, experiment="CARB", baseline_tp="T1", scale_factor=scale_factor)
    print(f"  Loaded {len(genes)} genes | cell counts: {cell_counts}", flush=True)
    assert cell_counts["MEC1"] >= 50, f"MEC1 baseline n={cell_counts['MEC1']} < 50"
    assert cell_counts["CART"] >= 50, f"CART baseline n={cell_counts['CART']} < 50"

    syn_h = P25_PRIORS_DIR / "synapse_effector_human.npz"
    fix1b_h = P24_PRIORS_DIR / "ligand_induction_fix1b_nn_purified_top5_human.npz"
    fix2_h = P24_PRIORS_DIR / "ligand_induction_fix2_23a_22b_sign_agree_human.npz"
    arms = (
        ("p25_baseline", "none", None, "none"),
        ("p25a_synapse_only", "none", None, "cognate_tcell_ligands"),
        ("p25b_synapse_plus_fix2", "cytokine_dict_ligands", fix2_h, "cognate_tcell_ligands"),
        ("p25c_synapse_plus_fix1b", "nichenet_v2_ligands", fix1b_h, "cognate_tcell_ligands"),
    )

    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    zero = np.zeros((2, 2), dtype=np.float64)
    ctx_dir = EdgeContext(contact=ones, soluble=ones, cognate=ones)

    x_mec1 = pb["MEC1"]
    x_cart = pb["CART"]
    states0 = np.stack([x_mec1, x_cart])

    FROZEN_DIR.mkdir(exist_ok=True)
    for arm_name, lig_mode, lig_npz, syn_mode in arms:
        priors = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv, ligand_induction_npz_path=lig_npz)
        if syn_mode == "cognate_tcell_ligands":
            priors = attach_synapse(priors, syn_h, c_syn, gamma_syn)
        cfg = replace(
            PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
            competition_power=priors.competition_power if priors.competition_power is not None else 1,
            ligand_induction_mode=lig_mode,
            synapse_activation_mode=syn_mode,
        )
        op = PairwiseCytoSigOperator(priors, cfg)

        # Mandatory fail-closed anti-leak gate on every synapse-active arm
        g_eff_mec1, g_tgt_mec1 = _synapse_gates(op, x_mec1)
        g_eff_cart, g_tgt_cart = _synapse_gates(op, x_cart)
        if syn_mode == "cognate_tcell_ligands":
            assert g_eff_mec1 < 1e-3, f"ANTI-LEAK FAIL ({arm_name}): g_eff(MEC1)={g_eff_mec1:.6f} >= 1e-3"
            assert g_eff_cart >= 0.50, f"ANTI-LEAK FAIL ({arm_name}): g_eff(CART)={g_eff_cart:.6f} < 0.50"

        rho = float(op.estimate_intercellular_loop_gain(states0, two, edge_context=ctx_dir))
        beta = float(priors.basal_attenuation or 0.0)

        out: dict[str, np.ndarray] = {"genes": np.asarray(genes, dtype=str)}
        n_ident_mec1 = 0
        for tp, dt_h in target_tps:
            def _roll_traj(st: np.ndarray, adj: np.ndarray) -> np.ndarray:
                return op.rollout(
                    st, adj, n_steps=STEPS, dt=dt_h / TAU_HOURS, homeostatic_targets=st,
                    relaxation_rate=1.0, return_trajectory=True, edge_context=ctx_dir,
                )

            tr2 = _roll_traj(states0, two)
            tr1_mec1 = _roll_traj(states0, one)
            tr1_cart = _roll_traj(np.stack([x_cart, x_mec1]), one)
            e2 = tr2[-1]
            e1_mec1 = tr1_mec1[-1, 0]
            e1_cart = tr1_cart[-1, 0]
            eu = _roll_traj(states0, zero)[-1]
            decay = 1.0 - float(np.exp(-dt_h / TAU_HOURS))
            cb_only = states0 * (1.0 - beta * 0.999 * decay)

            # True rollout-union active-responder mask across all STEPS rollout states
            a2_u = np.zeros_like(states0, dtype=bool)
            a1_m_u = np.zeros(states0.shape[1], dtype=bool)
            a1_c_u = np.zeros(states0.shape[1], dtype=bool)
            for s_k in range(STEPS):
                a2_u |= np.abs(op.aggregate_messages(tr2[s_k], two, edge_context=ctx_dir)) > 0.0
                a1_m_u |= np.abs(op.aggregate_messages(tr1_mec1[s_k], one, edge_context=ctx_dir)[0]) > 0.0
                a1_c_u |= np.abs(op.aggregate_messages(tr1_cart[s_k], one, edge_context=ctx_dir)[0]) > 0.0

            for side, i, a1u, y1, y2, yu, ycb in (
                ("MEC1", 0, a1_m_u, e1_mec1, e2[0], eu[0], cb_only[0]),
                ("CART", 1, a1_c_u, e1_cart, e2[1], eu[1], cb_only[1]),
            ):
                k = f"CARB|{side}|{tp}"
                mask = a2_u[i] | a1u
                out[k + "|own"] = states0[i]
                out[k + "|two_way"] = y2
                out[k + "|one_way"] = y1
                out[k + "|uncoupled"] = yu
                out[k + "|cb_only"] = ycb
                out[k + "|act_mask"] = mask
                if side == "MEC1":
                    diff = np.abs(y2 - y1)
                    act_diff = diff[mask]
                    rel_med = float(np.median(act_diff) / max(float(np.median(np.abs(y1[mask] - states0[i][mask]))), 1e-12)) if act_diff.size else 0.0
                    if int(mask.sum()) >= 10 and (rel_med >= 1e-3 or float(diff.max()) >= 1e-2):
                        n_ident_mec1 += 1

        meta = {
            "study": "GSE255888",
            "experiment": "CARB",
            "baseline_tp": "T1",
            "scale_factor": scale_factor,
            "act_mask_mode": "exact_rollout_union",
            "arm": arm_name,
            "c_syn": c_syn,
            "gamma_syn": gamma_syn,
            "baseline_cell_counts": cell_counts,
            "g_eff_mec1": g_eff_mec1,
            "g_eff_cart": g_eff_cart,
            "g_tgt_mec1": g_tgt_mec1,
            "g_tgt_cart": g_tgt_cart,
            "max_rho": rho,
            "n_ident_mec1": n_ident_mec1,
            "n_primary_units": len(target_tps),
        }
        npz_p = FROZEN_DIR / f"GSE255888_{arm_name}.npz"
        with npz_p.open("xb") as fh:
            np.savez_compressed(fh, metadata=json.dumps(meta), **out)
        h = sha256_file(npz_p)
        (FROZEN_DIR / f"GSE255888_{arm_name}.sha256").write_text(h + "\n", encoding="utf-8", newline="\n")
        print(
            f"  [Stage A {arm_name:24s}] sha={h[:12]}.. | g_eff(MEC1)={g_eff_mec1:.6f} g_eff(CART)={g_eff_cart:.4f} | "
            f"rho={rho:.4f} | ident_MEC1={n_ident_mec1}/{len(TARGET_TPS)}",
            flush=True,
        )

    print("Stage A complete: all 4 frozen bundles & SHA-256 digests written.", flush=True)


if __name__ == "__main__":
    main()

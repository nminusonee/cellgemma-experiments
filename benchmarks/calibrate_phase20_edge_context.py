"""Phase 20.3: External-only calibration of continuous EdgeContext weights.

Strictly zero benchmark leakage — uses ONLY 3 disjoint Homo sapiens GEO studies:
  1. GSE223987 (MRC-5 + Flu T cells: noPeptide vs 1/10/100 ng/mL + both monocultures)
     -> calibrates continuous `cognate_noncognate_scale` in [0, 1] and checks dose monotonicity.
  2. GSE314128 (EC Monolayer vs Transwell vs Direct with SMCs)
  3. GSE186650 (CD14+ Monocyte alone vs Transwell vs Direct across 6 HEK293 constructs)
     -> cross-study calibration of `soluble_transwell_scale` in [0, 1].
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 0.0
    ac, bc = a - a.mean(), b - b.mean()
    d = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.dot(ac, bc) / d) if d > 1e-12 else 0.0


def _l1_best_scale(pred_delta: np.ndarray, obs_delta: np.ndarray, grid: np.ndarray) -> tuple[float, float, float]:
    """Find s in grid minimizing mean(|s * pred_delta - obs_delta|)."""
    null_l1 = float(np.mean(np.abs(obs_delta)))
    best_s, best_l1 = 0.0, null_l1
    for s in grid:
        l1 = float(np.mean(np.abs(float(s) * pred_delta - obs_delta)))
        if l1 < best_l1:
            best_l1, best_s = l1, float(s)
    return best_s, best_l1, null_l1


def calibrate_cognate_gse223987(ctx_dir: Path, priors_dir: Path, p16_dir: Path) -> dict:
    """Calibrate continuous cognate weight on GSE223987 (MRC-5 + Flu T cells)."""
    with np.load(ctx_dir / "GSE223987.npz", allow_pickle=False) as d:
        genes = [str(g) for g in d["genes"]]
        expr = np.asarray(d["expr"], dtype=np.float64)
        arm = np.asarray([str(a) for a in d["arm"]])

    x_mrc5 = expr[arm == "noTcells"].mean(axis=0)
    x_tcell = expr[arm == "Tcellsonly"].mean(axis=0)

    priors = CytoSigPriors.from_npz(
        genes,
        p16_dir / "neural_response_phase16_human.npz",
        priors_dir / "omnipath_lr_human.tsv",
    )
    cfg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors.alpha_cal,
        competition_power=priors.competition_power,
    )
    op = PairwiseCytoSigOperator(replace(priors, basal_attenuation=0.017), cfg)
    drv0, _ = op._pairwise_message_and_activity(x_mrc5, x_tcell, contact=0.0, soluble=1.0, cognate=1.0)
    resp_mask = np.abs(drv0) > 0.0
    n_resp = int(np.count_nonzero(resp_mask))

    # Empirical delta of each arm relative to MRC-5 monoculture (noTcells)
    arms_order = ("noPeptide", "1ng", "10ng", "100ng")
    obs_deltas = {a: expr[arm == a].mean(axis=0) - x_mrc5 for a in arms_order}
    top500_100ng = np.argsort(np.abs(obs_deltas["100ng"]))[-500:]

    print("=== 1. COGNATE & DOSE CALIBRATION ON GSE223987 (MRC-5 + FLU T CELLS) ===")
    print(f"CytoSig active responder genes: n_resp = {n_resp}")
    print(f"{'Arm':<12} | {'|d_obs| t500':>12} | {'|d_obs| resp':>12} | {'best_c (resp)':>13} | {'resp MAE(c=0)':>13} | {'resp MAE(c*)':>12} | {'resp MAE(c=1)':>13} | {'r_resp(c=1)':>11}")
    print("-" * 116)

    c_grid = np.linspace(0.0, 1.0, 21)
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])
    states = np.stack([x_mrc5, x_tcell])
    # Precompute 1-step ETD1 predictions for each c in c_grid (super fast & exact for contact=0)
    preds_by_c = {}
    for c in c_grid:
        ctx = EdgeContext(contact=np.zeros((2, 2)), cognate=np.full((2, 2), float(c)))
        preds_by_c[float(c)] = op.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)[0]

    arm_stats = {}
    for a in arms_order:
        y_true = expr[arm == a].mean(axis=0)
        d_obs = obs_deltas[a]
        norm_t500 = float(np.mean(np.abs(d_obs[top500_100ng])))
        norm_resp = float(np.mean(np.abs(d_obs[resp_mask]))) if n_resp > 0 else 0.0

        best_c, best_mae = 0.0, float("inf")
        for c in c_grid:
            p = preds_by_c[float(c)]
            mae = float(np.mean(np.abs(p[resp_mask] - y_true[resp_mask]))) if n_resp > 0 else 0.0
            if mae < best_mae:
                best_mae, best_c = mae, float(c)

        mae_c0 = float(np.mean(np.abs(preds_by_c[0.0][resp_mask] - y_true[resp_mask])))
        mae_c1 = float(np.mean(np.abs(preds_by_c[1.0][resp_mask] - y_true[resp_mask])))
        r_c1 = _pearson_r(preds_by_c[1.0][resp_mask] - x_mrc5[resp_mask], d_obs[resp_mask])
        print(
            f"{a:<12} | {norm_t500:12.4f} | {norm_resp:12.4f} | {best_c:13.2f} | "
            f"{mae_c0:13.4f} | {best_mae:12.4f} | {mae_c1:13.4f} | {r_c1:+11.4f}"
        )
        arm_stats[a] = {
            "mean_abs_delta_t500": norm_t500,
            "mean_abs_delta_resp": norm_resp,
            "best_cognate_c": best_c,
            "resp_mae_c0": mae_c0,
            "resp_mae_c_best": best_mae,
            "resp_mae_c1": mae_c1,
            "r_resp_c1": r_c1,
        }

    emp_ratio_t500 = arm_stats["noPeptide"]["mean_abs_delta_t500"] / max(arm_stats["100ng"]["mean_abs_delta_t500"], 1e-12)
    emp_ratio_resp = arm_stats["noPeptide"]["mean_abs_delta_resp"] / max(arm_stats["100ng"]["mean_abs_delta_resp"], 1e-12)
    print(f"Empirical non-cognate / cognate(100ng) ratio: top500={emp_ratio_t500:.3f}, resp={emp_ratio_resp:.3f}, L1-best c(noPeptide)={arm_stats['noPeptide']['best_cognate_c']:.2f}")
    return {
        "n_resp": n_resp,
        "arms": arm_stats,
        "emp_ratio_t500": emp_ratio_t500,
        "emp_ratio_resp": emp_ratio_resp,
        "l1_best_c_noPeptide": arm_stats["noPeptide"]["best_cognate_c"],
    }


def calibrate_transwell_ratio(ctx_dir: Path, p16_dir: Path) -> dict:
    """Measure empirical transwell/direct soluble attenuation ratio on GSE314128 and GSE186650."""
    with np.load(p16_dir / "neural_response_phase16_human.npz", allow_pickle=False) as d:
        cs_genes = {str(g).upper() for g in d["genes"]}

    s_grid = np.linspace(0.0, 1.0, 41)
    print("\n=== 2. DIRECT VS TRANSWELL SOLUBLE ATTENUATION ON GSE314128 & GSE186650 ===")

    # Study A: GSE314128 (EC Monolayer vs Transwell vs Direct)
    with np.load(ctx_dir / "GSE314128.npz", allow_pickle=False) as d:
        g1 = [str(g).upper() for g in d["genes"]]
        e1 = np.asarray(d["expr"], dtype=np.float64)
        a1 = np.asarray([str(a) for a in d["arm"]])

    d_dir_1 = e1[a1 == "direct"].mean(axis=0) - e1[a1 == "monolayer"].mean(axis=0)
    d_tw_1 = e1[a1 == "transwell"].mean(axis=0) - e1[a1 == "monolayer"].mean(axis=0)
    t500_1 = np.argsort(np.abs(d_dir_1))[-500:]
    cs_mask_1 = np.array([g in cs_genes for g in g1], dtype=bool)

    s_t500_1, l1_t500_1, null_t500_1 = _l1_best_scale(d_dir_1[t500_1], d_tw_1[t500_1], s_grid)
    s_cs_1, l1_cs_1, null_cs_1 = _l1_best_scale(d_dir_1[cs_mask_1], d_tw_1[cs_mask_1], s_grid)
    r_t500_1 = _pearson_r(d_dir_1[t500_1], d_tw_1[t500_1])
    print(f"GSE314128 (EC ± SMC): top500 s_tw*={s_t500_1:.3f} (r={r_t500_1:+.3f}, L1 {l1_t500_1:.4f} vs {null_t500_1:.4f}) | CytoSig-panel s_tw*={s_cs_1:.3f}")

    # Study B: GSE186650 (CD14+ Monocyte ± HEK293 across 6 constructs)
    with np.load(ctx_dir / "GSE186650.npz", allow_pickle=False) as d:
        g2 = [str(g).upper() for g in d["genes"]]
        e2 = np.asarray(d["expr"], dtype=np.float64)
        a2 = np.asarray([str(a) for a in d["arm"]])
        c2 = np.asarray([str(c) for c in d["condition"]])

    x_alone = e2[a2 == "CD14p.cult.alone"].mean(axis=0)
    cs_mask_2 = np.array([g in cs_genes for g in g2], dtype=bool)
    constructs = sorted(set(c2[a2 == "CD14p.TW.coculture.HEK"]))
    c_stats = {}
    s_t500_list, s_cs_list = [], []
    for cond in constructs:
        d_dir = e2[(a2 == "CD14p.coculture.HEK") & (c2 == cond)].mean(axis=0) - x_alone
        d_tw = e2[(a2 == "CD14p.TW.coculture.HEK") & (c2 == cond)].mean(axis=0) - x_alone
        t500 = np.argsort(np.abs(d_dir))[-500:]
        st, lt, nt = _l1_best_scale(d_dir[t500], d_tw[t500], s_grid)
        sc, lc, nc = _l1_best_scale(d_dir[cs_mask_2], d_tw[cs_mask_2], s_grid)
        rt = _pearson_r(d_dir[t500], d_tw[t500])
        s_t500_list.append(st)
        s_cs_list.append(sc)
        print(f"GSE186650 ({cond:<9}): top500 s_tw*={st:.3f} (r={rt:+.3f}, L1 {lt:.4f} vs {nt:.4f}) | CytoSig-panel s_tw*={sc:.3f}")
        c_stats[cond] = {"s_tw_t500": st, "r_t500": rt, "s_tw_cs": sc}

    med_gse186_t500 = float(np.median(s_t500_list))
    med_gse186_cs = float(np.median(s_cs_list))
    # Cross-study consensus (equal weight to GSE314128 and GSE186650 median)
    s_tw_consensus = 0.5 * (s_cs_1 + med_gse186_cs)
    print(f"Cross-study transwell soluble scale: GSE314128={s_cs_1:.3f}, GSE186650_med={med_gse186_cs:.3f} -> consensus s_tw_cal={s_tw_consensus:.3f}")
    return {
        "GSE314128": {"s_tw_t500": s_t500_1, "r_t500": r_t500_1, "s_tw_cs": s_cs_1},
        "GSE186650": {"constructs": c_stats, "median_s_tw_t500": med_gse186_t500, "median_s_tw_cs": med_gse186_cs},
        "s_tw_consensus": s_tw_consensus,
    }


def main() -> None:
    ctx_dir = REPO_ROOT / "benchmarks/data/phase20_context"
    priors_dir = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(REPO_ROOT / "benchmarks/data/priors"))))
    p16_dir = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(REPO_ROOT / "benchmarks/data/phase16_artifacts"))))

    cog = calibrate_cognate_gse223987(ctx_dir, priors_dir, p16_dir)
    tw = calibrate_transwell_ratio(ctx_dir, p16_dir)

    out = {
        "cognate_noncognate_cal": float(cog["emp_ratio_resp"]),
        "cognate_l1_best_noPeptide": float(cog["l1_best_c_noPeptide"]),
        "soluble_transwell_cal": float(tw["s_tw_consensus"]),
        "gse223987": cog,
        "transwell_studies": tw,
    }
    out_path = ctx_dir / "edge_context_calibration.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved external EdgeContext calibration to {out_path}")


if __name__ == "__main__":
    main()

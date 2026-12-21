"""Iterative error-blowup, step-size convergence, and multi-horizon stability benchmark.

Evaluates contractive equilibrium_etd (ETD2) vs legacy additive rollout across
GSE264477 (chained 0h -> 6h -> 12h), GSE168405 (96h), and GSE359667 (24h direct & transwell).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.diagnostics import load_matrix_tsv, score_profile
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

STUDIES = {
    "GSE264477": {"species": "mouse", "units": "RPKM", "pops": ("CD8", "melanoma"), "patient": False},
    "GSE168405": {"species": "human", "units": "counts", "pops": ("epithelial", "stromal"), "patient": True},
    "GSE359667": {"species": "mouse", "units": "counts", "pops": ("macrophage", "pdac"), "patient": False},
}


def load_study(study: str, data_root: Path):
    cfg = STUDIES[study]
    ddir = data_root / study
    sheet = (
        REPO_ROOT / "benchmarks" / f"{study}.samples.tsv"
        if study == "GSE264477"
        else ddir / "samples.tsv"
    )
    with sheet.open("r", encoding="utf-8", newline="") as f:
        samples = list(csv.DictReader(f, delimiter="\t"))
    init_genes, init_ids, init_mat = load_matrix_tsv(ddir / "initial.tsv", units=cfg["units"])
    out_genes, out_ids, out_mat = load_matrix_tsv(ddir / "outcome.tsv", units=cfg["units"])
    if init_genes != out_genes:
        raise ValueError("Gene panel mismatch")
    return cfg, samples, init_genes, init_ids, init_mat, out_ids, out_mat


def evaluate_study_iterative(
    study: str,
    data_root: Path,
    prior_dir: Path,
    calibrated_npz: Path,
    step_scale: float,
    response_threshold: float,
    dynamics_mode: str,
    n_steps: int,
    normalize_scale: bool,
) -> dict:
    cfg, samples, genes, init_ids, init_mat, out_ids, out_mat = load_study(study, data_root)
    priors = CytoSigPriors.from_npz(genes, calibrated_npz, prior_dir / f"omnipath_lr_{cfg['species']}.tsv")
    op = PairwiseCytoSigOperator(
        priors,
        PairwiseCytoSigConfig(
            step_scale=step_scale,
            response_threshold=response_threshold,
            edge_aggregation="expressed_mean",
            normalize_scale=normalize_scale,
            dynamics_mode=dynamics_mode,
            integrator="etd2",
        ),
    )

    init_idx = {sid: i for i, sid in enumerate(init_ids)}
    out_idx = {sid: i for i, sid in enumerate(out_ids)}
    init_s = [s for s in samples if s["role"] == "initial"]
    out_s = [s for s in samples if s["role"] == "outcome"]
    if not out_s:
        raise ValueError(f"No outcome samples found for {study}")
    pop0, pop1 = cfg["pops"]
    max_hours = max(int(s["time_hours"]) for s in out_s)
    if max_hours <= 0:
        raise ValueError(f"max_hours must be > 0, got {max_hours}")

    pop_meds: dict[tuple[str, str], np.ndarray] = {}
    for arm in sorted({s["arm"] for s in out_s}):
        for pop in (pop0, pop1):
            m = [init_idx[s["sample_id"]] for s in init_s if s["population"] == pop and s["arm"] == arm]
            if not m:
                m = [init_idx[s["sample_id"]] for s in init_s if s["population"] == pop]
            if not m:
                raise ValueError(f"No initial samples found for population={pop!r}, arm={arm!r}")
            pop_meds[arm, pop] = np.median(init_mat[m], axis=0)

    keys = sorted({(s["arm"], s.get("patient", "") if cfg["patient"] else "") for s in out_s})
    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    trajs: dict[tuple[str, str], np.ndarray] = {}
    starts: dict[tuple[str, str, str], np.ndarray] = {}
    lip_vals: list[float] = []
    long_drift: list[float] = []
    long_max: list[float] = []

    for arm, pat in keys:
        for pop in (pop0, pop1):
            m = [
                init_idx[s["sample_id"]]
                for s in init_s
                if s["population"] == pop and (not pat or s.get("patient", "") == pat) and s["arm"] == arm
            ]
            if not m:
                m = [
                    init_idx[s["sample_id"]]
                    for s in init_s
                    if s["population"] == pop and (not pat or s.get("patient", "") == pat)
                ]
            if not m:
                raise ValueError(
                    f"No initial samples found for population={pop!r}, arm={arm!r}, patient={pat!r}"
                )
            starts[arm, pat, pop] = init_mat[m].mean(axis=0)
        s0 = np.stack([starts[arm, pat, pop0], starts[arm, pat, pop1]], axis=0)
        t0 = np.stack([pop_meds[arm, pop0], pop_meds[arm, pop1]], axis=0)
        trajs[arm, pat] = op.rollout(
            s0, adj, n_steps=n_steps, dt=1.0, homeostatic_targets=t0, relaxation_rate=1.0, return_trajectory=True
        )
        lip_vals.append(op.estimate_feedback_lipschitz(s0, adj))
        # Long-horizon 10x rollout stability check (T=10.0 over 40 steps)
        long_traj = op.rollout(
            s0, adj, n_steps=40, dt=10.0, homeostatic_targets=t0, relaxation_rate=1.0, return_trajectory=True
        )
        long_drift.append(float(np.max(np.abs(long_traj[-1] - long_traj[20]))))
        long_max.append(float(np.max(long_traj[-1])))

    group_res: dict[tuple[str, str, int], list[dict]] = {}
    for s in out_s:
        pop, arm, hrs = s["population"], s["arm"], int(s["time_hours"])
        if not (0 <= hrs <= max_hours):
            raise ValueError(
                f"Outcome sample {s['sample_id']!r} has time_hours={hrs} outside [0, {max_hours}]"
            )
        pat = s.get("patient", "") if cfg["patient"] else ""
        t_idx = int(round((hrs / max_hours) * n_steps))
        pred = trajs[arm, pat][t_idx, 0 if pop == pop0 else 1]
        x0 = starts[arm, pat, pop]
        med = pop_meds[arm, pop]
        base = med + np.exp(-(hrs / max_hours)) * (x0 - med)
        truth = out_mat[out_idx[s["sample_id"]]]

        m_pred = score_profile(pred, truth, x0)
        m_base = score_profile(base, truth, x0)
        group_res.setdefault((pop, arm, hrs), []).append(
            {
                "mae": m_pred["full_mae"],
                "base_mae": m_base["full_mae"],
                "top500_mae": m_pred["topk_mae"],
                "base_top500_mae": m_base["topk_mae"],
                "spearman": m_pred["spearman_delta"],
                "sign": m_pred["topk_sign_agree"],
            }
        )

    primary_wins = 0
    primary_total = 0
    rows = []
    for (pop, arm, hrs), items in sorted(group_res.items()):
        mae = float(np.mean([i["mae"] for i in items]))
        bmae = float(np.mean([i["base_mae"] for i in items]))
        t500 = float(np.mean([i["top500_mae"] for i in items]))
        bt500 = float(np.mean([i["base_top500_mae"] for i in items]))
        sp_vals = [i["spearman"] for i in items if not np.isnan(i["spearman"])]
        sp = float(np.mean(sp_vals)) if sp_vals else float("nan")
        is_primary = hrs == max_hours
        if is_primary:
            primary_total += 1
            if mae < bmae:
                primary_wins += 1
        rows.append(
            {
                "population": pop,
                "arm": arm,
                "hours": hrs,
                "primary": is_primary,
                "delta_mae": mae - bmae,
                "delta_top500": t500 - bt500,
                "spearman": sp,
            }
        )

    return {
        "study": study,
        "mode": dynamics_mode,
        "n_steps": n_steps,
        "primary_wins": primary_wins,
        "primary_total": primary_total,
        "max_lipschitz": max(lip_vals) if lip_vals else 0.0,
        "long_10x_drift": max(long_drift) if long_drift else 0.0,
        "long_10x_max_expr": max(long_max) if long_max else 0.0,
        "rows": rows,
    }


def _resolve_alpha(npz_path: Path, step_scale: float | None) -> float:
    if step_scale is not None:
        return step_scale
    with np.load(npz_path, allow_pickle=False) as d:
        return float(d["alpha_cal"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--step-scale", type=float, default=None, help="Override calibrated alpha")
    parser.add_argument("--response-threshold", type=float, default=0.25)
    parser.add_argument("--normalize-scale", action="store_true")
    args = parser.parse_args()

    # Load externally calibrated alpha per study if not overridden
    mouse_npz = args.prior_dir / "cytosig_calibrated_mouse.npz"
    human_npz = args.prior_dir / "cytosig_calibrated_human.npz"
    mouse_alpha = _resolve_alpha(mouse_npz, args.step_scale)
    print(
        f"Using mouse step_scale (alpha) = {mouse_alpha:.4f}, "
        f"threshold = {args.response_threshold}, normalize_scale = {args.normalize_scale}\n"
    )

    # 1. Step-count stress test on GSE264477 (additive vs equilibrium_etd)
    print("=== Step-Count & Long-Horizon Blowup Stress Test (GSE264477, chained 0h->6h->12h) ===")
    for mode in ("additive", "equilibrium_etd"):
        for n_steps in (2, 4, 8, 16, 32):
            res = evaluate_study_iterative(
                "GSE264477", args.data_root, args.prior_dir, mouse_npz,
                mouse_alpha, args.response_threshold, mode, n_steps, args.normalize_scale,
            )
            ova12_matches = [
                r for r in res["rows"]
                if r["population"] == "melanoma" and r["arm"] == "OVA" and r["hours"] == 12
            ]
            if not ova12_matches:
                raise ValueError("Missing melanoma/OVA/12h row in GSE264477 results")
            ova12 = ova12_matches[0]
            print(
                f"  mode={mode:15s} steps={n_steps:2d} | wins={res['primary_wins']}/{res['primary_total']} "
                f"| mel_OVA_12h_dMAE={ova12['delta_mae']:+.7f} dTop500={ova12['delta_top500']:+.5f} "
                f"| L_fb={res['max_lipschitz']:.4f} | 10x_drift={res['long_10x_drift']:.4f} max_expr={res['long_10x_max_expr']:.2f}"
            )

    # 2. Full 3-study zero-shot summary under contractive equilibrium_etd (n_steps=8)
    print("\n=== All 3 Real Co-Culture Studies (equilibrium_etd, ETD2, n_steps=8) ===")
    total_wins, total_groups = 0, 0
    for study, npz in (("GSE264477", mouse_npz), ("GSE168405", human_npz), ("GSE359667", mouse_npz)):
        alpha = _resolve_alpha(npz, args.step_scale)
        res = evaluate_study_iterative(
            study, args.data_root, args.prior_dir, npz,
            alpha, args.response_threshold, "equilibrium_etd", 8, args.normalize_scale,
        )
        total_wins += res["primary_wins"]
        total_groups += res["primary_total"]
        print(
            f"\n[{study}] (alpha={alpha:.4f}) Primary wins: {res['primary_wins']}/{res['primary_total']} "
            f"| L_fb={res['max_lipschitz']:.4f} | 10x_drift={res['long_10x_drift']:.4f}"
        )
        for r in res["rows"]:
            tag = "PRIMARY" if r["primary"] else "6h-sec "
            print(
                f"  {tag} | {r['population']:10s} {r['arm']:9s} {r['hours']:2d}h "
                f"| dMAE={r['delta_mae']:+.7f} | dTop500={r['delta_top500']:+.5f} | spearman={r['spearman']:+.3f}"
            )
    print(f"\nTOTAL ZERO-SHOT PRIMARY WINS ACROSS 3 STUDIES: {total_wins}/{total_groups}")


if __name__ == "__main__":
    main()

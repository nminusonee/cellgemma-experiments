"""Phase 20.0: Zero-GPU two-way vs. one-way 4-step coupled rollout diagnostic.

Tests whether true reciprocal feedback (two-way `adj = [[0, 1], [1, 0]]`, 4-step ETD2)
improves over one-way coupling (`adj = [[0, 1], [0, 0]]`, where the partner never responds
to the receiver) and uncoupled `constant_beta` (beta = 0.017) across all 4 benchmarks.

Reports two separate pre-registered metric blocks (no merged "full-gate" count):
  1. Calibration Floor: full-panel MAE vs independent and constant_beta.
  2. Specificity & Reciprocal Feedback:
     - Feedback amplitude: max|x_two - x_one| and mean|x_two - x_one|
     - Top-500 changing genes MAE (two_way vs one_way vs uncoupled)
     - Prior-defined responder-set MAE (genes with |msg(t=0)| > 0; zero outcome leakage)
     - CytoSig pathway-activation correlation (Pearson r on responder set)
     - Permuted-sender specificity (actual permuted sender expression, never zeroed)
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

from benchmarks.diagnostics import score_profile
from benchmarks.frozen_replay import HOURS, SEED, design, matrix, soluble_only
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from simulator.pairwise_cytosig import CytoSigPriors, PairwiseCytoSigConfig, PairwiseCytoSigOperator

BETA_CONST = 0.017


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 0.0
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


def _constant_beta_pred(own: np.ndarray, center: np.ndarray, t: float = 1.0, beta: float = BETA_CONST) -> np.ndarray:
    x_star = np.clip((1.0 - beta) * center, 0.0, 20.0)
    return x_star + math.exp(-t) * (own - x_star)


def main() -> None:
    data_dir = Path((os.environ.get("CELLDUOREPLAY_DATA_DIR") or os.environ.get("CELL_REPLAY_DATA_DIR", str(REPO_ROOT / "benchmarks/data/benchmarks"))))
    g264_dir = Path((os.environ.get("CELLDUOREPLAY_GSE264276_DIR") or os.environ.get("CELL_REPLAY_GSE264276_DIR", str(data_dir / "GSE264276"))))
    priors_dir = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(REPO_ROOT / "benchmarks/data/priors"))))
    p16_dir = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(REPO_ROOT / "benchmarks/data/phase16_artifacts"))))

    specs = [
        ("GSE264477", data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", p16_dir / "neural_response_phase16_human.npz", priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", g264_dir / "initial.tsv", g264_dir / "samples.tsv", g264_dir / "outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    adj_one = np.array([[0.0, 1.0], [0.0, 0.0]])
    adj_two = np.array([[0.0, 1.0], [1.0, 0.0]])

    print("=== PHASE 20.0: TWO-WAY VS ONE-WAY 4-STEP COUPLED ETD2 FEEDBACK DIAGNOSTIC ===", flush=True)
    hdr = (
        f"{'Group':<28} | {'n_resp':>6} | {'max|2-1|':>9} | "
        f"{'t500(1-CB)':>10} | {'t500(2-1)':>10} | "
        f"{'resp(1-CB)':>10} | {'resp(2-1)':>10} | "
        f"{'r_resp(1)':>9} | {'r_resp(2)':>9} | {'t500(2-P)':>10}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    counts = {
        "n_groups": 0,
        "cal_two_vs_ind": 0,
        "cal_two_vs_cb": 0,
        "spec_one_vs_cb_t500": 0,
        "spec_two_vs_one_t500": 0,
        "spec_one_vs_cb_resp": 0,
        "spec_two_vs_one_resp": 0,
        "spec_two_vs_one_r": 0,
        "spec_two_vs_perm_t500": 0,
        "spec_two_vs_perm_resp": 0,
    }
    group_results = []

    for study, init_p, sheet_p, out_p, cal_npz, lr_p, contact_p in specs:
        rows = design(study, sheet_p)
        pops = STUDY_CONFIG[study]["populations"]
        inputs = [r for r in rows if r["role"] == "initial"]
        outputs = [r for r in rows if r["role"] == "outcome" and int(r["time_hours"]) == HOURS[study]]
        genes, data_in = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in inputs])
        _, data_out = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in rows if r["role"] == "outcome"])

        cs_priors = replace(CytoSigPriors.from_npz(genes, cal_npz, lr_p), basal_attenuation=BETA_CONST)
        cs_soluble = replace(soluble_only(cs_priors, contact_p), basal_attenuation=BETA_CONST) if contact_p else None
        cs_cfg = PairwiseCytoSigConfig(
            edge_aggregation="expressed_mean",
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
            normalize_scale=True,
            step_scale=cs_priors.alpha_cal,
            competition_power=cs_priors.competition_power,
        )

        profiles = {}
        for r in outputs:
            for pop in pops:
                key = (r["arm"], r["patient"], pop)
                if key in profiles:
                    continue
                source = [i for i in inputs if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
                pool = [data_in[i["sample_id"]] for i in source]
                start = [data_in[i["sample_id"]] for i in source if i["patient"] == r["patient"]]
                profiles[key] = (np.mean(start, axis=0), np.median(pool, axis=0))

        perm_idx = np.random.default_rng(SEED).permutation(len(genes))
        groups: dict[tuple[str, str], list[dict]] = {}
        for r in outputs:
            groups.setdefault((r["population"], r["arm"]), []).append(r)

        for (pop, arm), g_rows in sorted(groups.items()):
            counts["n_groups"] += 1
            partner = pops[1 - pops.index(pop)]
            act_cs = cs_soluble if (arm == "transwell" and cs_soluble is not None) else cs_priors
            op = PairwiseCytoSigOperator(act_cs, cs_cfg)

            roll_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            acc = {k: [] for k in (
                "full_ind", "full_cb", "full_one", "full_two", "full_perm",
                "t500_cb", "t500_one", "t500_two", "t500_perm",
                "resp_cb", "resp_one", "resp_two", "resp_perm",
                "r_one", "r_two", "max_diff_21", "mean_diff_21", "n_resp",
            )}

            for r in g_rows:
                donor = r["patient"]
                own, center = profiles[arm, donor, pop]
                o_own, o_center = profiles[arm, donor, partner]
                t = 1.0
                base = center + math.exp(-t) * (own - center)
                pred_cb = _constant_beta_pred(own, center, t=t, beta=BETA_CONST)
                truth = data_out[r["sample_id"]]

                if donor not in roll_cache:
                    states = np.stack([own, o_own])
                    targets = np.stack([center, o_center])
                    p_one = op.rollout(states, adj_one, n_steps=4, dt=t, homeostatic_targets=targets, relaxation_rate=1.0)[0]
                    p_two = op.rollout(states, adj_two, n_steps=4, dt=t, homeostatic_targets=targets, relaxation_rate=1.0)[0]
                    states_p = np.stack([own, o_own[perm_idx]])
                    targets_p = np.stack([center, o_center[perm_idx]])
                    p_perm = op.rollout(states_p, adj_two, n_steps=4, dt=t, homeostatic_targets=targets_p, relaxation_rate=1.0)[0]
                    drv0, _ = op._pairwise_message_and_activity(own, o_own)
                    resp_mask = np.abs(drv0) > 0.0
                    roll_cache[donor] = (p_one, p_two, p_perm, resp_mask)

                p_one, p_two, p_perm, resp_mask = roll_cache[donor]
                diff_21 = np.abs(p_two - p_one)
                acc["max_diff_21"].append(float(np.max(diff_21)))
                acc["mean_diff_21"].append(float(np.mean(diff_21)))
                acc["n_resp"].append(int(np.count_nonzero(resp_mask)))

                m_ind = score_profile(base, truth, own)
                m_cb = score_profile(pred_cb, truth, own)
                m_one = score_profile(p_one, truth, own)
                m_two = score_profile(p_two, truth, own)
                m_perm = score_profile(p_perm, truth, own)

                acc["full_ind"].append(m_ind["full_mae"])
                acc["full_cb"].append(m_cb["full_mae"])
                acc["full_one"].append(m_one["full_mae"])
                acc["full_two"].append(m_two["full_mae"])
                acc["full_perm"].append(m_perm["full_mae"])

                acc["t500_cb"].append(m_cb["topk_mae"])
                acc["t500_one"].append(m_one["topk_mae"])
                acc["t500_two"].append(m_two["topk_mae"])
                acc["t500_perm"].append(m_perm["topk_mae"])

                if np.any(resp_mask):
                    acc["resp_cb"].append(float(np.mean(np.abs(pred_cb[resp_mask] - truth[resp_mask]))))
                    acc["resp_one"].append(float(np.mean(np.abs(p_one[resp_mask] - truth[resp_mask]))))
                    acc["resp_two"].append(float(np.mean(np.abs(p_two[resp_mask] - truth[resp_mask]))))
                    acc["resp_perm"].append(float(np.mean(np.abs(p_perm[resp_mask] - truth[resp_mask]))))
                    obs_d = truth[resp_mask] - own[resp_mask]
                    acc["r_one"].append(_pearson_r(p_one[resp_mask] - own[resp_mask], obs_d))
                    acc["r_two"].append(_pearson_r(p_two[resp_mask] - own[resp_mask], obs_d))
                else:
                    acc["resp_cb"].append(0.0)
                    acc["resp_one"].append(0.0)
                    acc["resp_two"].append(0.0)
                    acc["resp_perm"].append(0.0)
                    acc["r_one"].append(0.0)
                    acc["r_two"].append(0.0)

            m = {k: float(np.mean(v)) for k, v in acc.items()}
            if m["full_two"] < m["full_ind"]:
                counts["cal_two_vs_ind"] += 1
            if m["full_two"] < m["full_cb"]:
                counts["cal_two_vs_cb"] += 1
            if m["t500_one"] < m["t500_cb"]:
                counts["spec_one_vs_cb_t500"] += 1
            if m["t500_two"] < m["t500_one"]:
                counts["spec_two_vs_one_t500"] += 1
            if m["resp_one"] < m["resp_cb"]:
                counts["spec_one_vs_cb_resp"] += 1
            if m["resp_two"] < m["resp_one"]:
                counts["spec_two_vs_one_resp"] += 1
            if m["r_two"] > m["r_one"]:
                counts["spec_two_vs_one_r"] += 1
            if m["t500_two"] < m["t500_perm"]:
                counts["spec_two_vs_perm_t500"] += 1
            if m["resp_two"] < m["resp_perm"]:
                counts["spec_two_vs_perm_resp"] += 1

            label = f"{study}:{pop}/{arm}"
            print(
                f"{label:<28} | {int(round(m['n_resp'])):>6} | {m['max_diff_21']:9.6f} | "
                f"{m['t500_one'] - m['t500_cb']:+10.6f} | {m['t500_two'] - m['t500_one']:+10.6f} | "
                f"{m['resp_one'] - m['resp_cb']:+10.6f} | {m['resp_two'] - m['resp_one']:+10.6f} | "
                f"{m['r_one']:+9.4f} | {m['r_two']:+9.4f} | {m['t500_two'] - m['t500_perm']:+10.6f}",
                flush=True,
            )
            group_results.append({"group": label, "metrics": m})

    n = counts["n_groups"]
    print("-" * len(hdr))
    print("\n=== SPLIT PRE-REGISTERED SUMMARY (NO MERGED FULL-GATE COUNT) ===")
    print(f"  [CALIBRATION FLOOR]  two_way vs independent (full-panel MAE): {counts['cal_two_vs_ind']}/{n}")
    print(f"  [CALIBRATION FLOOR]  two_way vs constant_beta (full-panel):   {counts['cal_two_vs_cb']}/{n}")
    print(f"  [SPECIFICITY 1-WAY]  one_way vs constant_beta (top-500 MAE):  {counts['spec_one_vs_cb_t500']}/{n}")
    print(f"  [SPECIFICITY 1-WAY]  one_way vs constant_beta (responder):    {counts['spec_one_vs_cb_resp']}/{n}")
    print(f"  [FEEDBACK 2-vs-1]    two_way vs one_way (top-500 MAE):        {counts['spec_two_vs_one_t500']}/{n}")
    print(f"  [FEEDBACK 2-vs-1]    two_way vs one_way (responder MAE):      {counts['spec_two_vs_one_resp']}/{n}")
    print(f"  [FEEDBACK 2-vs-1]    two_way vs one_way (responder Pearson):  {counts['spec_two_vs_one_r']}/{n}")
    print(f"  [SPECIFICITY PERM]   two_way vs perm_sender (top-500 MAE):    {counts['spec_two_vs_perm_t500']}/{n}")
    print(f"  [SPECIFICITY PERM]   two_way vs perm_sender (responder MAE):  {counts['spec_two_vs_perm_resp']}/{n}")

    out_path = REPO_ROOT / "benchmarks/data/phase20_feedback/phase20_0_feedback_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"counts": counts, "groups": group_results}, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 20.0 results to {out_path}")


if __name__ == "__main__":
    main()

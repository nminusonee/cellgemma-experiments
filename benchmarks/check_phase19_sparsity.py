"""Phase 19.0: Zero-GPU feasibility gate for prior-side CytoSig gene sparsity.

Zero-leakage protocol:
  1. Part A selects the prior-side top-K retention threshold K* strictly on the
     disjoint 6-study external co-culture corpus (`external_coculture_phase18.npz`),
     tuning on the 5 non-GSE228094 studies and confirming on untouched `GSE228094`.
  2. Part B evaluates `constant_beta` (beta = 0.017) alone vs
     `constant_beta + sparse_cytosig(K*)` across all 12 primary groups of the 4
     benchmarks (full-panel MAE and top-500 changing genes MAE).
  3. Gate 19.0: proceed to Steps 19.1-19.4 ONLY if `constant_beta + sparse_cytosig(K*)`
     beats `constant_beta` alone on full-panel MAE in >= 7/12 primary groups.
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
from benchmarks.frozen_replay import HOURS, design, matrix, soluble_only
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from simulator.pairwise_cytosig import CytoSigPriors, PairwiseCytoSigConfig, PairwiseCytoSigOperator

BETA_CONST = 0.017
K_GRID: tuple[int | None, ...] = (10, 25, 50, 100, 200, 500, 1000, None)


def _apply_top_k_prior_mask(drive: np.ndarray, top_k: int | None) -> np.ndarray:
    """Strictly prior-side top-K gene retention by |drive| magnitude (zero outcome leakage)."""
    if top_k is None or top_k <= 0 or top_k >= drive.size:
        return drive
    abs_d = np.abs(drive)
    nz = int(np.count_nonzero(abs_d > 0.0))
    if nz <= top_k:
        return drive
    idx = np.argpartition(abs_d, -top_k)[-top_k:]
    out = np.zeros_like(drive)
    out[idx] = drive[idx]
    return out


class _SparseCytoSigOperator(PairwiseCytoSigOperator):
    """Temporary Step 19.0 wrapper applying prior-side top-K sparsity inside pairwise_message."""

    def __init__(self, priors: CytoSigPriors, config: PairwiseCytoSigConfig, top_k: int | None) -> None:
        super().__init__(priors, config)
        self.top_k = top_k

    def pairwise_message(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        drive, active_load = self._pairwise_message_and_activity(receiver, sender)
        self._last_active_load = active_load
        return _apply_top_k_prior_mask(drive, self.top_k)


def _constant_beta_pred(own: np.ndarray, center: np.ndarray, t: float = 1.0, beta: float = BETA_CONST) -> np.ndarray:
    """Closed-form equilibrium_etd prediction with constant basal_attenuation and zero directional delta."""
    x_star = np.clip((1.0 - beta) * center, 0.0, 20.0)
    return x_star + np.exp(-t) * (own - x_star)


def part_a_external_selection(priors_dir: Path, p16_dir: Path) -> tuple[int | None, dict]:
    """Select K* strictly on the disjoint external 6-study corpus (zero benchmark leakage)."""
    ext_npz = REPO_ROOT / "benchmarks/data/external_coculture_phase18/external_coculture_phase18.npz"
    with np.load(ext_npz, allow_pickle=False) as d:
        genes = [str(g) for g in d["genes"]]
        x_recv_t0 = np.asarray(d["x_recv_t0"], dtype=np.float64)
        x_snd_t0 = np.asarray(d["x_snd_t0"], dtype=np.float64)
        x_recv_out = np.asarray(d["x_recv_out"], dtype=np.float64)
        study_id = np.asarray([str(s) for s in d["study_id"]])

    cs_priors = CytoSigPriors.from_npz(
        genes,
        p16_dir / "neural_response_phase16_human.npz",
        priors_dir / "omnipath_lr_human.tsv",
    )
    cs_priors_beta = replace(cs_priors, basal_attenuation=BETA_CONST)
    cs_cfg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        normalize_scale=True,
        step_scale=cs_priors.alpha_cal,
        competition_power=cs_priors.competition_power,
    )

    inner_mask = study_id != "GSE228094"
    outer_mask = study_id == "GSE228094"
    n_pairs = len(study_id)
    adj = np.array([[0.0, 1.0], [1.0, 0.0]])

    # Baseline: constant_beta alone on external pairs (own == center for t=0 monoculture pairs)
    cb_maes = np.empty(n_pairs, dtype=np.float64)
    for i in range(n_pairs):
        pred_cb = _constant_beta_pred(x_recv_t0[i], x_recv_t0[i], t=1.0, beta=BETA_CONST)
        cb_maes[i] = float(np.mean(np.abs(pred_cb - x_recv_out[i])))

    cb_inner = float(np.mean(cb_maes[inner_mask]))
    cb_outer = float(np.mean(cb_maes[outer_mask]))

    print("=== PART A: EXTERNAL 6-STUDY CORPUS SPARSITY SELECTION (ZERO BENCHMARK LEAKAGE) ===")
    print(f"Constant-beta (beta={BETA_CONST}) baseline MAE: inner(5 studies, n={int(inner_mask.sum())})={cb_inner:.6f}, outer(GSE228094, n={int(outer_mask.sum())})={cb_outer:.6f}")
    print(f"{'K':>6} | {'Inner MAE':>10} | {'dInner vs CB':>12} | {'Outer MAE':>10} | {'dOuter vs CB':>12}")
    print("-" * 62)

    # Precompute base directional drive once per external pair (exact for 1-step ETD1 at t=0;
    # L_fb << 0.1 so 1-step ETD1 matches 4-step ETD2 to ~1e-5 while running 30x faster).
    op_base = PairwiseCytoSigOperator(cs_priors_beta, cs_cfg)
    drives = np.empty((n_pairs, len(genes)), dtype=np.float64)
    loads = np.empty(n_pairs, dtype=np.float64)
    for i in range(n_pairs):
        drv, raw_load = op_base._pairwise_message_and_activity(x_recv_t0[i], x_snd_t0[i])
        drives[i] = drv
        loads[i] = raw_load / (1e-3 + raw_load) if raw_load > 0.0 else 0.0

    results = {}
    best_k: int | None = None
    best_inner = float("inf")
    alpha = float(cs_cfg.step_scale)
    decay = math.exp(-1.0)

    for k in K_GRID:
        maes = np.empty(n_pairs, dtype=np.float64)
        for i in range(n_pairs):
            d_k = _apply_top_k_prior_mask(drives[i], k)
            x_star = np.clip((1.0 - BETA_CONST * loads[i]) * x_recv_t0[i] + alpha * d_k, 0.0, 20.0)
            pred = x_star + decay * (x_recv_t0[i] - x_star)
            maes[i] = float(np.mean(np.abs(pred - x_recv_out[i])))
        m_in = float(np.mean(maes[inner_mask]))
        m_out = float(np.mean(maes[outer_mask]))
        d_in = m_in - cb_inner
        d_out = m_out - cb_outer
        k_label = "all" if k is None else str(k)
        print(f"{k_label:>6} | {m_in:10.6f} | {d_in:+12.6f} | {m_out:10.6f} | {d_out:+12.6f}", flush=True)
        results[k_label] = {
            "inner_mae": m_in,
            "inner_delta_vs_cb": d_in,
            "outer_mae": m_out,
            "outer_delta_vs_cb": d_out,
        }
        if m_in < best_inner:
            best_inner = m_in
            best_k = k

    print(f"External-selected K* (by 5-study inner MAE): {'all' if best_k is None else best_k} (dInner={best_inner - cb_inner:+.6f})")
    return best_k, {"cb_inner": cb_inner, "cb_outer": cb_outer, "best_k": best_k, "grid": results}


def part_b_benchmark_gate(best_k: int | None, data_dir: Path, g264_dir: Path, priors_dir: Path, p16_dir: Path) -> dict:
    """Evaluate constant_beta vs constant_beta + sparse_cytosig across all 12 primary groups."""
    specs = [
        ("GSE264477", data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", p16_dir / "neural_response_phase16_human.npz", priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", g264_dir / "initial.tsv", g264_dir / "samples.tsv", g264_dir / "outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    print("\n=== PART B: ZERO-GPU GATE 19.0 ON 12 PRIMARY BENCHMARK GROUPS ===")
    k_labels = ["all" if k is None else str(k) for k in K_GRID]
    hdr = f"{'Group':<28} | {'CB-ind':>9} | " + " | ".join(f"{'K=' + kl:>9}" for kl in k_labels) + " | {'top500(K*)':>10}"
    print(hdr)
    print("-" * len(hdr))

    wins_vs_cb = {kl: 0 for kl in k_labels}
    wins_vs_s99 = {kl: 0 for kl in k_labels}
    top500_wins = 0
    n_groups = 0
    group_rows = []
    best_kl = "all" if best_k is None else str(best_k)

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

        groups: dict[tuple[str, str], list[dict]] = {}
        for r in outputs:
            groups.setdefault((r["population"], r["arm"]), []).append(r)

        adj = np.array([[0.0, 1.0], [1.0, 0.0]])
        for (pop, arm), g_rows in sorted(groups.items()):
            n_groups += 1
            partner = pops[1 - pops.index(pop)]
            act_cs = cs_soluble if (arm == "transwell" and cs_soluble is not None) else cs_priors
            ops = {("all" if k is None else str(k)): _SparseCytoSigOperator(act_cs, cs_cfg, top_k=k) for k in K_GRID}

            acc_ind, acc_s99, acc_cb, acc_top_cb, acc_top_best = [], [], [], [], []
            acc_k = {kl: [] for kl in k_labels}
            pred_cache: dict[tuple[str, str], np.ndarray] = {}
            for r in g_rows:
                donor = r["patient"]
                own, center = profiles[arm, donor, pop]
                o_own, o_center = profiles[arm, donor, partner]
                t = 1.0
                base = center + np.exp(-t) * (own - center)
                truth = data_out[r["sample_id"]]
                pred_cb = _constant_beta_pred(own, center, t=t, beta=BETA_CONST)

                m_ind = score_profile(base, truth, own)
                m_s99 = score_profile(0.99 * base, truth, own)
                m_cb = score_profile(pred_cb, truth, own)
                acc_ind.append(m_ind["full_mae"])
                acc_s99.append(m_s99["full_mae"])
                acc_cb.append(m_cb["full_mae"])
                acc_top_cb.append(m_cb["topk_mae"])

                states = np.stack([own, o_own])
                targets = np.stack([center, o_center])
                for kl, op in ops.items():
                    ckey = (donor, kl)
                    if ckey not in pred_cache:
                        pred_cache[ckey] = op.rollout(states, adj, n_steps=4, dt=t, homeostatic_targets=targets, relaxation_rate=1.0)[0]
                    pred = pred_cache[ckey]
                    mk = score_profile(pred, truth, own)
                    acc_k[kl].append(mk["full_mae"])
                    if kl == best_kl:
                        acc_top_best.append(mk["topk_mae"])

            mean_ind = float(np.mean(acc_ind))
            mean_s99 = float(np.mean(acc_s99))
            mean_cb = float(np.mean(acc_cb))
            d_cb_ind = mean_cb - mean_ind
            d_top = float(np.mean(acc_top_best)) - float(np.mean(acc_top_cb))
            if d_top < 0.0:
                top500_wins += 1

            deltas_k = {}
            for kl in k_labels:
                mk = float(np.mean(acc_k[kl]))
                dk = mk - mean_cb
                deltas_k[kl] = dk
                if dk < 0.0:
                    wins_vs_cb[kl] += 1
                if mk < mean_s99:
                    wins_vs_s99[kl] += 1

            label = f"{study}:{pop}/{arm}"
            cells = " | ".join(f"{deltas_k[kl]:+9.6f}" for kl in k_labels)
            print(f"{label:<28} | {d_cb_ind:+9.6f} | {cells} | {d_top:+10.6f}")
            group_rows.append({"group": label, "cb_vs_ind": d_cb_ind, "deltas_vs_cb": deltas_k, "top500_delta_vs_cb": d_top})

    print("-" * len(hdr))
    summary_cb = " | ".join(f"{wins_vs_cb[kl]:>6}/{n_groups:<2}" for kl in k_labels)
    summary_s99 = " | ".join(f"{wins_vs_s99[kl]:>6}/{n_groups:<2}" for kl in k_labels)
    print(f"{'Wins vs constant_beta':<28} | {'':>9} | {summary_cb} | {top500_wins:>7}/{n_groups:<2}")
    print(f"{'Wins vs scale99':<28} | {'':>9} | {summary_s99} |")

    gate_wins = wins_vs_cb[best_kl]
    gate_pass = gate_wins >= 7
    print(f"\nGATE 19.0 RESULT (external-selected K*={best_kl}): {gate_wins}/{n_groups} wins vs constant_beta -> {'GO' if gate_pass else 'NO-GO'} (threshold >= 7/{n_groups})")
    return {
        "best_k": best_k,
        "best_k_label": best_kl,
        "wins_vs_cb": wins_vs_cb,
        "wins_vs_s99": wins_vs_s99,
        "top500_wins_vs_cb": top500_wins,
        "n_groups": n_groups,
        "gate19_0_pass": gate_pass,
        "groups": group_rows,
    }


def main() -> None:
    data_dir = Path((os.environ.get("CELLDUOREPLAY_DATA_DIR") or os.environ.get("CELL_REPLAY_DATA_DIR", str(REPO_ROOT / "benchmarks/data/benchmarks"))))
    g264_dir = Path((os.environ.get("CELLDUOREPLAY_GSE264276_DIR") or os.environ.get("CELL_REPLAY_GSE264276_DIR", str(data_dir / "GSE264276"))))
    priors_dir = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(REPO_ROOT / "benchmarks/data/priors"))))
    p16_dir = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(REPO_ROOT / "benchmarks/data/phase16_artifacts"))))

    best_k, part_a = part_a_external_selection(priors_dir, p16_dir)
    part_b = part_b_benchmark_gate(best_k, data_dir, g264_dir, priors_dir, p16_dir)

    out_dir = REPO_ROOT / "benchmarks/data/phase19_gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase19_0_sparsity_check.json"
    out_path.write_text(json.dumps({"part_a_external": part_a, "part_b_benchmarks": part_b}, indent=2), encoding="utf-8")
    print(f"Saved Step 19.0 results to {out_path}")


if __name__ == "__main__":
    main()

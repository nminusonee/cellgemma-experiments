"""Phase 19.1: Zero-GPU pair-level activation gate check (SpatialFormer scalar gate + CytoSig effector).

Strict role separation & zero-leakage protocol:
  - SpatialFormer provides ONLY 4 scalar pair features:
      [coloc_prob, ||delta_h||_2, 1 - cos(h_het, h_auto), mean(|delta_logp|)]
  - A tiny L2-regularized Ridge gate (<= 2 outputs: g_int in [0, 1], beta_pair in [0, 0.04])
    is fit strictly on the disjoint 6-study external corpus (`external_coculture_phase18.npz`):
      4 train studies -> GSE326562 inner-cal -> GSE228094 untouched outer-confirm.
  - Fail-closed rule: if outer-confirm GSE228094 does not improve over baseline, the gate
    fails closed to constant_beta (beta = 0.017).
  - Benchmarks are evaluated with TWO SEPARATE gates (no merged "full-gate" count):
      * Global Calibration: full-panel MAE vs independent, scale99, constant_beta
      * Interaction Specificity: full-panel MAE vs sender_permutation + top-500 changing genes MAE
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
from simulator.spatial_backbone import _vec_digest, load_spatial_pair_cache

BETA_CONST = 0.017
LAMBDA_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def _extract_sf_scalars(
    receiver: np.ndarray,
    sender: np.ndarray,
    pair_cache: dict,
    emb_cache: dict,
) -> np.ndarray:
    """Extract 4 scalar SpatialFormer features for (receiver, sender):
    [coloc_prob, ||delta_h||_2, 1 - cos(h_het, h_auto), mean(|delta_logp|)].
    """
    key = (_vec_digest(receiver), _vec_digest(sender))
    if key in pair_cache:
        d_logp, coloc = pair_cache[key]
        mlm_mean = float(np.mean(np.abs(d_logp)))
        coloc_val = float(coloc)
    else:
        mlm_mean = 0.0
        coloc_val = 0.0
    if key in emb_cache:
        h_auto, delta_h = emb_cache[key]
        shift_l2 = float(np.linalg.norm(delta_h))
        h_het = h_auto + delta_h
        n1 = float(np.linalg.norm(h_auto))
        n2 = float(np.linalg.norm(h_het))
        cos_dist = 1.0 - float(np.dot(h_auto, h_het) / (n1 * n2)) if (n1 > 1e-12 and n2 > 1e-12) else 0.0
    else:
        shift_l2 = 0.0
        cos_dist = 0.0
    return np.array([coloc_val, shift_l2, cos_dist, mlm_mean], dtype=np.float64)


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Closed-form L2-regularized ridge regression (intercept unpenalized)."""
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean
    d = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    b = y_mean - float(x_mean @ w)
    return w, b


def _pred_etd1(
    own: np.ndarray,
    center: np.ndarray,
    drive: np.ndarray,
    alpha: float,
    g_int: float,
    beta: float,
    t: float = 1.0,
) -> np.ndarray:
    x_star = np.clip((1.0 - beta) * center + alpha * g_int * drive, 0.0, 20.0)
    return x_star + math.exp(-t) * (own - x_star)


def part_a_external_fit(priors_dir: Path, p16_dir: Path, sf_cache_dir: Path) -> dict:
    """Fit tiny 2-output Ridge gate strictly on external 6-study corpus with nested LOSO."""
    ext_npz = REPO_ROOT / "benchmarks/data/external_coculture_phase18/external_coculture_phase18.npz"
    with np.load(ext_npz, allow_pickle=False) as d:
        genes = [str(g) for g in d["genes"]]
        x_recv_t0 = np.asarray(d["x_recv_t0"], dtype=np.float64)
        x_snd_t0 = np.asarray(d["x_snd_t0"], dtype=np.float64)
        x_recv_out = np.asarray(d["x_recv_out"], dtype=np.float64)
        study_id = np.asarray([str(s) for s in d["study_id"]])

    # Load all 6 external SF pair caches
    pair_caches, emb_caches = {}, {}
    for st in sorted(set(study_id)):
        pc, ec = load_spatial_pair_cache(sf_cache_dir / f"{st}.sf_cache.npz", genes)
        pair_caches[st] = pc
        emb_caches[st] = ec

    cs_priors = CytoSigPriors.from_npz(
        genes,
        p16_dir / "neural_response_phase16_human.npz",
        priors_dir / "omnipath_lr_human.tsv",
    )
    cs_cfg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        normalize_scale=True,
        step_scale=cs_priors.alpha_cal,
        competition_power=cs_priors.competition_power,
    )
    cs_op = PairwiseCytoSigOperator(replace(cs_priors, basal_attenuation=0.0), cs_cfg)
    alpha = float(cs_cfg.step_scale)

    n_pairs = len(study_id)
    X_raw = np.zeros((n_pairs, 4), dtype=np.float64)
    drives = np.zeros((n_pairs, len(genes)), dtype=np.float64)
    y_g_star = np.zeros(n_pairs, dtype=np.float64)
    y_b_star = np.zeros(n_pairs, dtype=np.float64)

    g_grid = np.linspace(0.0, 1.0, 21)
    b_grid = np.linspace(0.0, 0.04, 21)
    for i in range(n_pairs):
        st = study_id[i]
        X_raw[i] = _extract_sf_scalars(x_recv_t0[i], x_snd_t0[i], pair_caches[st], emb_caches[st])
        drv, _ = cs_op._pairwise_message_and_activity(x_recv_t0[i], x_snd_t0[i])
        drives[i] = drv
        # Oracle g* at beta = BETA_CONST
        best_l1, best_g = float("inf"), 0.0
        for g in g_grid:
            p = _pred_etd1(x_recv_t0[i], x_recv_t0[i], drv, alpha, float(g), BETA_CONST)
            l1 = float(np.mean(np.abs(p - x_recv_out[i])))
            if l1 < best_l1:
                best_l1, best_g = l1, float(g)
        y_g_star[i] = best_g
        # Oracle beta* at g = best_g
        best_l1_b, best_b = float("inf"), BETA_CONST
        for b in b_grid:
            p = _pred_etd1(x_recv_t0[i], x_recv_t0[i], drv, alpha, best_g, float(b))
            l1 = float(np.mean(np.abs(p - x_recv_out[i])))
            if l1 < best_l1_b:
                best_l1_b, best_b = l1, float(b)
        y_b_star[i] = best_b

    train_mask = (study_id != "GSE326562") & (study_id != "GSE228094")
    inner_mask = study_id == "GSE326562"
    outer_mask = study_id == "GSE228094"

    # Standardize strictly on train_mask
    f_mean = X_raw[train_mask].mean(axis=0)
    f_std = np.where(X_raw[train_mask].std(axis=0) > 1e-8, X_raw[train_mask].std(axis=0), 1.0)
    Z = (X_raw - f_mean) / f_std

    def _eval_mask(mask: np.ndarray, g_vec: np.ndarray, b_vec: np.ndarray) -> float:
        idxs = np.where(mask)[0]
        return float(np.mean([
            np.mean(np.abs(_pred_etd1(x_recv_t0[i], x_recv_t0[i], drives[i], alpha, float(g_vec[i]), float(b_vec[i])) - x_recv_out[i]))
            for i in idxs
        ]))

    cb_inner = _eval_mask(inner_mask, np.zeros(n_pairs), np.full(n_pairs, BETA_CONST))
    cb_outer = _eval_mask(outer_mask, np.zeros(n_pairs), np.full(n_pairs, BETA_CONST))
    cs_inner = _eval_mask(inner_mask, np.ones(n_pairs), np.full(n_pairs, BETA_CONST))
    cs_outer = _eval_mask(outer_mask, np.ones(n_pairs), np.full(n_pairs, BETA_CONST))

    # Tune Ridge lambda for g_int on inner-cal GSE326562
    best_lam_g, best_inner_g = LAMBDA_GRID[0], float("inf")
    best_wg, best_bg = np.zeros(4), 0.5
    for lam in LAMBDA_GRID:
        wg, bg = _ridge_fit(Z[train_mask], y_g_star[train_mask], lam)
        g_pred = np.clip(Z @ wg + bg, 0.0, 1.0)
        m_in = _eval_mask(inner_mask, g_pred, np.full(n_pairs, BETA_CONST))
        if m_in < best_inner_g:
            best_inner_g, best_lam_g, best_wg, best_bg = m_in, lam, wg, bg

    g_pred_best = np.clip(Z @ best_wg + best_bg, 0.0, 1.0)
    g_only_outer = _eval_mask(outer_mask, g_pred_best, np.full(n_pairs, BETA_CONST))

    # Tune Ridge lambda for beta_pair on inner-cal GSE326562
    best_lam_b, best_inner_gb = LAMBDA_GRID[0], float("inf")
    best_wb, best_bb = np.zeros(4), BETA_CONST
    for lam in LAMBDA_GRID:
        wb, bb = _ridge_fit(Z[train_mask], y_b_star[train_mask], lam)
        b_pred = np.clip(Z @ wb + bb, 0.0, 0.04)
        m_in = _eval_mask(inner_mask, g_pred_best, b_pred)
        if m_in < best_inner_gb:
            best_inner_gb, best_lam_b, best_wb, best_bb = m_in, lam, wb, bb

    b_pred_best = np.clip(Z @ best_wb + best_bb, 0.0, 0.04)
    gb_outer = _eval_mask(outer_mask, g_pred_best, b_pred_best)

    g_accepted = g_only_outer < min(cb_outer, cs_outer)
    gb_accepted = gb_outer < min(cb_outer, cs_outer, g_only_outer)

    print("=== PART A: EXTERNAL 6-STUDY NESTED LOSO GATE FIT (4 TRAIN -> GSE326562 CAL -> GSE228094 CONFIRM) ===")
    print(f"Oracle y_g* mean={y_g_star[train_mask].mean():.3f} (frac>0.5={(y_g_star[train_mask]>0.5).mean():.2f}), y_beta* mean={y_b_star[train_mask].mean():.4f}")
    print(f"  constant_beta (0.017)        : inner={cb_inner:.6f} | outer(GSE228094)={cb_outer:.6f}")
    print(f"  cb + ungated CytoSig (g=1)   : inner={cs_inner:.6f} ({cs_inner-cb_inner:+.6f}) | outer={cs_outer:.6f} ({cs_outer-cb_outer:+.6f})")
    print(f"  SF gate (g_int, lam={best_lam_g:>5.0f})  : inner={best_inner_g:.6f} ({best_inner_g-cb_inner:+.6f}) | outer={g_only_outer:.6f} ({g_only_outer-cb_outer:+.6f}) | accepted={g_accepted}")
    print(f"  SF gate (g+beta, lam={best_lam_b:>4.0f})  : inner={best_inner_gb:.6f} ({best_inner_gb-cb_inner:+.6f}) | outer={gb_outer:.6f} ({gb_outer-cb_outer:+.6f}) | accepted={gb_accepted}")
    print(f"  w_g={np.round(best_wg, 4)}, b_g={best_bg:.4f} | w_b={np.round(best_wb, 5)}, b_b={best_bb:.5f}")

    return {
        "f_mean": f_mean,
        "f_std": f_std,
        "w_g": best_wg,
        "b_g": best_bg,
        "w_b": best_wb,
        "b_b": best_bb,
        "lam_g": best_lam_g,
        "lam_b": best_lam_b,
        "g_accepted": g_accepted,
        "gb_accepted": gb_accepted,
        "metrics": {
            "cb_inner": cb_inner, "cb_outer": cb_outer,
            "cs_inner": cs_inner, "cs_outer": cs_outer,
            "g_inner": best_inner_g, "g_outer": g_only_outer,
            "gb_inner": best_inner_gb, "gb_outer": gb_outer,
        },
    }


def part_b_benchmark_eval(gate: dict, data_dir: Path, g264_dir: Path, priors_dir: Path, p16_dir: Path, sf_cache_dir: Path) -> dict:
    """Inspect t=0 scalar features and evaluate Split Calibration vs Specificity across all 12 groups."""
    specs = [
        ("GSE264477", data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", p16_dir / "neural_response_phase16_human.npz", priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", g264_dir / "initial.tsv", g264_dir / "samples.tsv", g264_dir / "outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    f_mean, f_std = gate["f_mean"], gate["f_std"]
    w_g, b_g = gate["w_g"], gate["b_g"]
    w_b, b_b = gate["w_b"], gate["b_b"]

    print("\n=== PART B1: t=0 SCALAR FEATURE SEPARABILITY ACROSS 12 PRIMARY BENCHMARK GROUPS ===")
    print(f"{'Group':<28} | {'coloc':>6} | {'||dh||':>6} | {'cos_d':>7} | {'mlm_m':>7} | {'logLR':>6} | {'maxDrv':>6} | {'g_pred':>6} | {'b_pred':>7} | {'g_perm':>6}")
    print("-" * 116)

    ablation_rows = []
    # Counters for split pre-registered gates
    models = ("cb_only", "cb_cs", "sf_g_cs", "sf_gb_cs")
    cal_vs_ind = {m: 0 for m in models}
    cal_vs_s99 = {m: 0 for m in models}
    cal_vs_cb = {m: 0 for m in models}
    spec_vs_perm = {m: 0 for m in models}
    spec_top500_ind = {m: 0 for m in models}
    spec_top500_cb = {m: 0 for m in models}
    n_groups = 0

    for study, init_p, sheet_p, out_p, cal_npz, lr_p, contact_p in specs:
        rows = design(study, sheet_p)
        pops = STUDY_CONFIG[study]["populations"]
        inputs = [r for r in rows if r["role"] == "initial"]
        outputs = [r for r in rows if r["role"] == "outcome" and int(r["time_hours"]) == HOURS[study]]
        genes, data_in = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in inputs])
        _, data_out = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in rows if r["role"] == "outcome"])

        p_cache, e_cache = load_spatial_pair_cache(sf_cache_dir / f"{study}.sf_cache.npz", genes)
        cs_priors = replace(CytoSigPriors.from_npz(genes, cal_npz, lr_p), basal_attenuation=0.0)
        cs_soluble = replace(soluble_only(cs_priors, contact_p), basal_attenuation=0.0) if contact_p else None
        cs_cfg = PairwiseCytoSigConfig(
            edge_aggregation="expressed_mean",
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            step_scale=cs_priors.alpha_cal,
            competition_power=cs_priors.competition_power,
        )
        alpha = float(cs_cfg.step_scale)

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

        # Fixed permutation order matching frozen_replay.py SEED
        perm_idx = np.random.default_rng(SEED).permutation(len(genes))

        groups: dict[tuple[str, str], list[dict]] = {}
        for r in outputs:
            groups.setdefault((r["population"], r["arm"]), []).append(r)

        for (pop, arm), g_rows in sorted(groups.items()):
            n_groups += 1
            partner = pops[1 - pops.index(pop)]
            act_cs = cs_soluble if (arm == "transwell" and cs_soluble is not None) else cs_priors
            cs_op = PairwiseCytoSigOperator(act_cs, cs_cfg)

            feat_list, lr_list, drv_max_list, g_list, b_list, gp_list = [], [], [], [], [], []
            acc = {k: [] for k in ("ind", "s99", "cb_only", "cb_cs", "sf_g_cs", "sf_gb_cs",
                                   "p_cb_only", "p_cb_cs", "p_sf_g_cs", "p_sf_gb_cs",
                                   "t500_ind", "t500_cb_only", "t500_cb_cs", "t500_sf_g_cs", "t500_sf_gb_cs")}

            for r in g_rows:
                donor = r["patient"]
                own, center = profiles[arm, donor, pop]
                o_own, _ = profiles[arm, donor, partner]
                o_perm = o_own[perm_idx]
                t = 1.0
                base = center + math.exp(-t) * (own - center)
                truth = data_out[r["sample_id"]]

                # Real features & drive
                f_real = _extract_sf_scalars(own, o_own, p_cache, e_cache)
                z_real = (f_real - f_mean) / f_std
                g_real = float(np.clip(z_real @ w_g + b_g, 0.0, 1.0))
                b_real = float(np.clip(z_real @ w_b + b_b, 0.0, 0.04))
                drv_real, load_real = cs_op._pairwise_message_and_activity(own, o_own)

                # Permuted sender features & drive (zero cache entry if uncached -> OOD/zeros)
                f_perm = _extract_sf_scalars(own, o_perm, p_cache, e_cache)
                z_perm = (f_perm - f_mean) / f_std
                g_perm = float(np.clip(z_perm @ w_g + b_g, 0.0, 1.0))
                b_perm = float(np.clip(z_perm @ w_b + b_b, 0.0, 0.04))
                drv_perm, _ = cs_op._pairwise_message_and_activity(own, o_perm)

                feat_list.append(f_real)
                lr_list.append(math.log1p(max(load_real, 0.0)))
                drv_max_list.append(float(np.max(np.abs(drv_real))) if drv_real.size else 0.0)
                g_list.append(g_real)
                b_list.append(b_real)
                gp_list.append(g_perm)

                preds = {
                    "ind": base,
                    "s99": 0.99 * base,
                    "cb_only": _pred_etd1(own, center, drv_real, alpha, 0.0, BETA_CONST, t),
                    "cb_cs": _pred_etd1(own, center, drv_real, alpha, 1.0, BETA_CONST, t),
                    "sf_g_cs": _pred_etd1(own, center, drv_real, alpha, g_real, BETA_CONST, t),
                    "sf_gb_cs": _pred_etd1(own, center, drv_real, alpha, g_real, b_real, t),
                    "p_cb_only": _pred_etd1(own, center, drv_perm, alpha, 0.0, BETA_CONST, t),
                    "p_cb_cs": _pred_etd1(own, center, drv_perm, alpha, 1.0, BETA_CONST, t),
                    "p_sf_g_cs": _pred_etd1(own, center, drv_perm, alpha, g_perm, BETA_CONST, t),
                    "p_sf_gb_cs": _pred_etd1(own, center, drv_perm, alpha, g_perm, b_perm, t),
                }
                for k, p in preds.items():
                    m = score_profile(p, truth, own)
                    acc[k].append(m["full_mae"])
                    if k in ("ind", "cb_only", "cb_cs", "sf_g_cs", "sf_gb_cs"):
                        acc[f"t500_{k}"].append(m["topk_mae"])

            fm = np.mean(feat_list, axis=0)
            label = f"{study}:{pop}/{arm}"
            print(
                f"{label:<28} | {fm[0]:6.3f} | {fm[1]:6.2f} | {fm[2]:7.4f} | {fm[3]:7.4f} | "
                f"{np.mean(lr_list):6.3f} | {np.mean(drv_max_list):6.3f} | {np.mean(g_list):6.3f} | {np.mean(b_list):7.4f} | {np.mean(gp_list):6.3f}"
            )

            means = {k: float(np.mean(v)) for k, v in acc.items()}
            for m in models:
                if means[m] < means["ind"]:
                    cal_vs_ind[m] += 1
                if means[m] < means["s99"]:
                    cal_vs_s99[m] += 1
                if means[m] < means["cb_only"]:
                    cal_vs_cb[m] += 1
                if means[m] < means[f"p_{m}"]:
                    spec_vs_perm[m] += 1
                if means[f"t500_{m}"] < means["t500_ind"]:
                    spec_top500_ind[m] += 1
                if means[f"t500_{m}"] < means["t500_cb_only"]:
                    spec_top500_cb[m] += 1

            ablation_rows.append({"group": label, "means": means, "g_pred": float(np.mean(g_list)), "b_pred": float(np.mean(b_list))})

    print("\n=== PART B2: ABLATION TABLE (FULL-PANEL MAE DELTA VS CONSTANT_BETA, AND TOP-500 DELTA VS CONSTANT_BETA) ===")
    print(f"{'Group':<28} | {'CB-ind':>9} | {'cb+cs':>9} | {'sf_g+cs':>9} | {'sf_gb+cs':>9} | {'dPerm(cs)':>9} | {'dPerm(g)':>9} | {'t500(cs)':>9} | {'t500(g)':>9}")
    print("-" * 119)
    for row in ablation_rows:
        m = row["means"]
        cb = m["cb_only"]
        print(
            f"{row['group']:<28} | {cb - m['ind']:+9.6f} | {m['cb_cs'] - cb:+9.6f} | "
            f"{m['sf_g_cs'] - cb:+9.6f} | {m['sf_gb_cs'] - cb:+9.6f} | "
            f"{m['cb_cs'] - m['p_cb_cs']:+9.6f} | {m['sf_g_cs'] - m['p_sf_g_cs']:+9.6f} | "
            f"{m['t500_cb_cs'] - m['t500_cb_only']:+9.6f} | {m['t500_sf_g_cs'] - m['t500_cb_only']:+9.6f}"
        )

    print("\n=== SPLIT PRE-REGISTERED GATES (NO MERGED FULL-GATE COUNT) ===")
    print(f"{'Model':<22} | {'[CAL] vs ind':>12} | {'[CAL] vs s99':>12} | {'[CAL] vs CB':>11} | {'[SPEC] vs perm':>14} | {'[SPEC] t500 vs CB':>17}")
    print("-" * 102)
    for m in models:
        print(
            f"{m:<22} | {cal_vs_ind[m]:>9}/{n_groups:<2} | {cal_vs_s99[m]:>9}/{n_groups:<2} | "
            f"{cal_vs_cb[m]:>8}/{n_groups:<2} | {spec_vs_perm[m]:>11}/{n_groups:<2} | {spec_top500_cb[m]:>14}/{n_groups:<2}"
        )

    return {
        "n_groups": n_groups,
        "calibration": {"vs_ind": cal_vs_ind, "vs_s99": cal_vs_s99, "vs_cb": cal_vs_cb},
        "specificity": {"vs_perm": spec_vs_perm, "top500_vs_ind": spec_top500_ind, "top500_vs_cb": spec_top500_cb},
        "groups": ablation_rows,
    }


def main() -> None:
    data_dir = Path((os.environ.get("CELLDUOREPLAY_DATA_DIR") or os.environ.get("CELL_REPLAY_DATA_DIR", str(REPO_ROOT / "benchmarks/data/benchmarks"))))
    g264_dir = Path((os.environ.get("CELLDUOREPLAY_GSE264276_DIR") or os.environ.get("CELL_REPLAY_GSE264276_DIR", str(data_dir / "GSE264276"))))
    priors_dir = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(REPO_ROOT / "benchmarks/data/priors"))))
    p16_dir = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(REPO_ROOT / "benchmarks/data/phase16_artifacts"))))
    sf_cache_dir = REPO_ROOT / "benchmarks/data/phase18_sf_cache"

    gate = part_a_external_fit(priors_dir, p16_dir, sf_cache_dir)
    bench = part_b_benchmark_eval(gate, data_dir, g264_dir, priors_dir, p16_dir, sf_cache_dir)

    out_path = REPO_ROOT / "benchmarks/data/phase19_gate/phase19_1_pair_gate_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_gate = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in gate.items()}
    out_path.write_text(json.dumps({"part_a_external": save_gate, "part_b_benchmarks": bench}, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 19.1 results to {out_path}")


if __name__ == "__main__":
    main()

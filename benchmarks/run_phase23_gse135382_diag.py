"""Phase 23.3: Exploratory GSE135382 reciprocal-feedback diagnostic (20h primary + 3h/48h trajectory).

Compares `baseline`, `22b_omnipath_grn`, `23a_cytokine_dict`, and `23b_nichenet_v2` across:
  1. Full-G (|G| = 12,785): Spearman, sign agreement (non-zero), MAE.
  2. Active-Responder set A_union = {g in G: |agg_two[g]| > 0 or |agg_one[g]| > 0}:
     Spearman, sign agreement (non-zero), MAE (removes global basal_attenuation rank dominance).
  3. Top-500 largest observed |delta_x| within G: Spearman, MAE.
  4. Exact 2-hop intercellular cycle spectral radius `estimate_intercellular_loop_gain` (rho_loop < 1.0).

Note: GSE135382 Stage-B outcomes were opened in Phase 22.4, so this script is strictly
exploratory / diagnostic (see benchmarks/PHASE23_PREREG.md). Zero-GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.diagnostics import transform_log1p
from benchmarks.phase22_forecast import SOLUBLE_TRANSWELL, STEPS, load_mouse_mono
from benchmarks.phase22_score_stage_b import _prior_gene_mask, load_mouse_outcomes
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _view_metrics(pred_delta: np.ndarray, obs_delta: np.ndarray, mask: np.ndarray) -> dict[str, float | int | None]:
    p = pred_delta[mask]
    o = obs_delta[mask]
    n = int(p.size)
    if n == 0:
        return dict(n_genes=0, spearman=None, sign_agree_nz=None, mae=None)
    mae = float(np.mean(np.abs(p - o)))
    if np.all(p == p[0]) or np.all(o == o[0]):
        sp = None
    else:
        r = float(spearmanr(p, o).statistic)
        sp = r if np.isfinite(r) else None
    nz = o != 0.0
    sign_nz = float(np.mean(np.sign(p[nz]) == np.sign(o[nz]))) if np.any(nz) else None
    return dict(n_genes=n, spearman=sp, sign_agree_nz=sign_nz, mae=mae)


def _top500_metrics(pred_delta: np.ndarray, obs_delta: np.ndarray, g_mask: np.ndarray) -> dict[str, float | int | None]:
    p = pred_delta[g_mask]
    o = obs_delta[g_mask]
    k = min(500, o.size)
    top_idx = np.argsort(-np.abs(o))[:k]
    pt, ot = p[top_idx], o[top_idx]
    mae = float(np.mean(np.abs(pt - ot)))
    if np.all(pt == pt[0]) or np.all(ot == ot[0]):
        sp = None
    else:
        r = float(spearmanr(pt, ot).statistic)
        sp = r if np.isfinite(r) else None
    nz = ot != 0.0
    sign_nz = float(np.mean(np.sign(pt[nz]) == np.sign(ot[nz]))) if np.any(nz) else None
    return dict(n_genes=k, spearman=sp, sign_agree_nz=sign_nz, mae=mae)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--priors-dir", type=Path, required=True)
    ap.add_argument("--p23-priors-dir", type=Path, default=REPO / "benchmarks/data/phase23_priors")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO / "benchmarks/data/phase23_audit/phase23_gse135382_diag.json",
    )
    args = ap.parse_args()

    lr_m = args.priors_dir / "omnipath_lr_mouse.tsv"
    sig_m = args.priors_dir / "omnipath_sig_mouse.tsv"
    grn_m = args.priors_dir / "omnipath_grn_mouse.tsv"
    p23a_m = args.p23_priors_dir / "ligand_induction_23a_cytokine_dict_mouse.npz"
    p23b_m = args.p23_priors_dir / "ligand_induction_23b_nichenet_v2_mouse.npz"

    print("Loading GSE135382 mono and outcome pseudobulks ...", flush=True)
    genes, mono_pb, mono_cells, dropped, _ = load_mouse_mono()
    obs_logp, obs_cells = load_mouse_outcomes(genes)
    mono_units = sorted(mono_pb)
    mono_logp = dict(zip(mono_units, transform_log1p(np.stack([mono_pb[u] for u in mono_units]), "counts")))

    groups = sorted(
        {(t, r) for (_, t, r) in mono_units if ("DC", t, r) in mono_pb and ("T", t, r) in mono_pb},
        key=lambda tr: (float(tr[0][:-1]), int(tr[1])),
    )
    all_vecs = list(mono_logp.values()) + list(obs_logp.values())
    g_mask = _prior_gene_mask(genes, args.p16_mouse_npz, lr_m, np.stack(all_vecs))
    print(f"GSE135382 |G| = {int(g_mask.sum())} / {len(genes)} | groups = {groups}", flush=True)

    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    zero = np.zeros((2, 2), dtype=np.float64)
    tau_h = 12.0

    arms = (
        ("baseline", "none", None, None, None),
        ("22b_omnipath_grn", "omnipath_grn_ligands", sig_m, grn_m, None),
        ("23a_cytokine_dict", "cytokine_dict_ligands", None, None, p23a_m),
        ("23b_nichenet_v2", "nichenet_v2_ligands", None, None, p23b_m),
    )

    report = {
        "study": "GSE135382",
        "status": "exploratory_diagnostic_only",
        "n_genes_G": int(g_mask.sum()),
        "groups": groups,
        "arms": {},
    }

    for arm_name, lig_mode, s_p, g_p, npz_p in arms:
        priors = CytoSigPriors.from_npz(
            genes,
            args.p16_mouse_npz,
            lr_m,
            omnipath_sig_path=s_p,
            omnipath_grn_path=g_p,
            ligand_induction_npz_path=npz_p,
        )
        cfg = replace(
            PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
            competition_power=priors.competition_power if priors.competition_power is not None else 1,
            ligand_induction_mode=lig_mode,
        )
        op = PairwiseCytoSigOperator(priors, cfg)

        unit_res = {}
        max_rho_20h = 0.0
        for t, r in groups:
            hours = float(t[:-1])
            diff_time_alts = [(tt, rr) for (tt, rr) in groups if tt != t]
            st, sr = next((a for a in diff_time_alts if float(a[0][:-1]) > hours), diff_time_alts[0])
            for recv, send in (("DC", "T"), ("T", "DC")):
                own, other = mono_logp[(recv, t, r)], mono_logp[(send, t, r)]
                swap_other = mono_logp[(send, st, sr)]
                for tw in (False, True):
                    if tw and (t, r) != ("20h", "2"):
                        continue
                    cond = "transwell" if tw else "coculture"
                    if (recv, t, r, cond) not in obs_logp:
                        continue
                    ctx = EdgeContext(
                        contact=ones * (0.0 if tw else 1.0),
                        soluble=ones * (SOLUBLE_TRANSWELL if tw else 1.0),
                        cognate=ones,
                    )

                    def _run(s_vec: np.ndarray, adj: np.ndarray) -> np.ndarray:
                        return op.rollout(
                            np.stack([own, s_vec]),
                            adj,
                            n_steps=STEPS,
                            dt=hours / tau_h,
                            homeostatic_targets=np.stack([own, s_vec]),
                            relaxation_rate=1.0,
                            edge_context=ctx,
                        )[0]

                    y2 = _run(other, two)
                    y1 = _run(other, one)
                    ys = _run(swap_other, two)
                    yu = _run(other, zero)

                    obs_d = obs_logp[(recv, t, r, cond)] - own
                    # Active-responder mask within G: genes with non-zero coupled drive at rollout endpoint or t=0
                    agg1 = op.aggregate_messages(np.stack([own, other]), one, edge_context=ctx)[0]
                    agg2_end = op.aggregate_messages(np.stack([y2, op.rollout(np.stack([own, other]), two, n_steps=STEPS, dt=hours / tau_h, homeostatic_targets=np.stack([own, other]), relaxation_rate=1.0, edge_context=ctx)[1]]), two, edge_context=ctx)[0]
                    active_mask = g_mask & ((np.abs(agg1) > 0.0) | (np.abs(agg2_end) > 0.0))

                    rho = op.estimate_intercellular_loop_gain(np.stack([own, other]), two, edge_context=ctx)
                    if t == "20h" and not tw and rho > max_rho_20h:
                        max_rho_20h = rho

                    k = f"{recv}|{t}|{r}|{cond}"
                    preds = {"two_way": y2 - own, "one_way": y1 - own, "partner_swap": ys - own, "uncoupled": yu - own}
                    unit_res[k] = {
                        "rho_loop": float(rho),
                        "max_abs_2_minus_1": float(np.max(np.abs(y2 - y1))),
                        "n_active_responders": int(active_mask.sum()),
                        "full_G": {m: _view_metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
                        "active_resp": {m: _view_metrics(pd, obs_d, active_mask) for m, pd in preds.items()},
                        "top500": {m: _top500_metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
                    }

        # Summarize 20h primary across both Full-G and Active-Responder views
        summary_20h = {}
        for view in ("full_G", "active_resp", "top500"):
            pv = {}
            for recv in ("DC", "T"):
                s1 = unit_res[f"{recv}|20h|1|coculture"][view]
                s2 = unit_res[f"{recv}|20h|2|coculture"][view]
                st = unit_res[f"{recv}|20h|2|transwell"][view]

                def _sp(s, key):
                    return s[key]["spearman"]

                w21 = sum(1 for s in (s1, s2) if _sp(s, "two_way") is not None and _sp(s, "one_way") is not None and _sp(s, "two_way") > _sp(s, "one_way"))
                w2s = sum(1 for s in (s1, s2) if _sp(s, "two_way") is not None and _sp(s, "partner_swap") is not None and _sp(s, "two_way") > _sp(s, "partner_swap"))
                adv_co = (_sp(s2, "two_way") - _sp(s2, "one_way")) if (_sp(s2, "two_way") is not None and _sp(s2, "one_way") is not None) else None
                adv_tw = (_sp(st, "two_way") - _sp(st, "one_way")) if (_sp(st, "two_way") is not None and _sp(st, "one_way") is not None) else None
                mae_21 = sum(1 for s in (s1, s2) if s["two_way"]["mae"] < s["one_way"]["mae"])
                mae_2s = sum(1 for s in (s1, s2) if s["two_way"]["mae"] < s["partner_swap"]["mae"])
                pv[recv] = {
                    "two_gt_one_sp": f"{w21}/2",
                    "two_gt_swap_sp": f"{w2s}/2",
                    "two_lt_one_mae": f"{mae_21}/2",
                    "two_lt_swap_mae": f"{mae_2s}/2",
                    "adv_co_rep2": adv_co,
                    "adv_tw_rep2": adv_tw,
                    "co_gt_tw": bool(adv_co is not None and adv_tw is not None and adv_co > adv_tw),
                    "sp_two": [_sp(s1, "two_way"), _sp(s2, "two_way")],
                    "sp_one": [_sp(s1, "one_way"), _sp(s2, "one_way")],
                    "sp_swap": [_sp(s1, "partner_swap"), _sp(s2, "partner_swap")],
                    "mae_two": [s1["two_way"]["mae"], s2["two_way"]["mae"]],
                    "mae_one": [s1["one_way"]["mae"], s2["one_way"]["mae"]],
                    "mae_swap": [s1["partner_swap"]["mae"], s2["partner_swap"]["mae"]],
                }
            summary_20h[view] = pv

        report["arms"][arm_name] = {
            "ligand_induction_mode": lig_mode,
            "max_rho_20h": float(max_rho_20h),
            "summary_20h": summary_20h,
            "units": unit_res,
        }
        print(f"\n=== [{arm_name}] max_rho_20h={max_rho_20h:.4f} ===", flush=True)
        for view in ("full_G", "active_resp", "top500"):
            print(f"  -- {view} --", flush=True)
            for recv in ("DC", "T"):
                p = summary_20h[view][recv]
                sp2 = [round(x, 4) if x is not None else None for x in p["sp_two"]]
                sp1 = [round(x, 4) if x is not None else None for x in p["sp_one"]]
                sps = [round(x, 4) if x is not None else None for x in p["sp_swap"]]
                adv_c = f"{p['adv_co_rep2']:+.5f}" if p["adv_co_rep2"] is not None else "None"
                adv_t = f"{p['adv_tw_rep2']:+.5f}" if p["adv_tw_rep2"] is not None else "None"
                print(
                    f"    {recv}: sp(2>1={p['two_gt_one_sp']}, 2>sw={p['two_gt_swap_sp']}) "
                    f"two={sp2} one={sp1} sw={sps} | adv_co={adv_c} vs tw={adv_t} (co>tw={p['co_gt_tw']}) | "
                    f"mae(2<1={p['two_lt_one_mae']}, 2<sw={p['two_lt_swap_mae']})",
                    flush=True,
                )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 23 GSE135382 exploratory diagnostic to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

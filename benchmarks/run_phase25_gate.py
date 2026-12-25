"""Phase 25 Step 25.3 (Gate 25A, Zero-GPU):
Evaluates the 4 locked Phase 25 arms:
  - p25_baseline (none + none)
  - p25a_synapse_only (none + cognate_tcell_ligands)
  - p25b_synapse_plus_fix2 (fix2_23a_22b_sign_agree + cognate_tcell_ligands)
  - p25c_synapse_plus_fix1b (fix1b_nn_purified_top5 + cognate_tcell_ligands)

Runs:
  1. GSE185214 dev-grade sanity check (cached 0d/3d pseudobulks; checks T-cell IFNG
     saturation/under-scaling, Neoplastic exact |agg|>0 2>1, DiD, swap, rho_loop).
  2. GSE135382 contractivity check (cached 3h/20h/48h pseudobulks; verifies rho_loop < 1.0).
Zero-GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.phase24_gse185214_stage_a import (
    COGNATE_NONCOGNATE,
    CONSTRUCTS,
    HOURS_3D,
    PATIENTS,
    STEPS,
    TAU_HOURS,
)
from benchmarks.phase24_gse185214_stage_b import _metrics, _prior_gene_mask, _top500_metrics, _verify_and_load_bundle
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

P25_PRIORS_DIR = ROOT / "data" / "phase25_priors"
P24_PRIORS_DIR = ROOT / "data" / "phase24_priors"
GSE185214_CACHE = ROOT / "data" / "phase24_audit" / "gse185214_3d_cache.npz"
GSE135382_CACHE = ROOT / "data" / "phase23_audit" / "gse135382_cache.npz"
OUT_JSON = ROOT / "data" / "phase25_audit" / "phase25_gate25a.json"

TCR_MARKERS = ("CD3D", "CD3E", "CD3G", "CD247")
TGT_MARKERS = ("B2M", "ICAM1")
ELIGIBLE_TCELL = (
    "Tcell|8167|2173|3d",
    "Tcell|8673|2173|3d",
    "Tcell|9057|2173|3d",
    "Tcell|8167|806|3d",
)


def attach_synapse(priors: CytoSigPriors, syn_npz: Path, c_syn: float, gamma_syn: int) -> CytoSigPriors:
    g2i = {g.upper(): i for i, g in enumerate(priors.genes)}
    with np.load(syn_npz, allow_pickle=False) as z:
        s_genes = [str(g).upper() for g in z["genes"]]
        s_w = np.asarray(z["weights"], dtype=np.float64)
        s_R = float(z["s_R"][0])
    s_idx_list, s_w_list = [], []
    for g, w in zip(s_genes, s_w):
        if g in g2i and w > 0.0:
            s_idx_list.append(g2i[g])
            s_w_list.append(w)
    tcr_idx = np.array([g2i[m] for m in TCR_MARKERS if m in g2i], dtype=np.int64)
    tgt_idx = np.array([g2i[m] for m in TGT_MARKERS if m in g2i], dtype=np.int64)
    return replace(
        priors,
        synapse_gene_idx=np.asarray(s_idx_list, dtype=np.int64),
        synapse_weights=np.asarray(s_w_list, dtype=np.float64),
        synapse_scale=float(c_syn * s_R),
        synapse_cognate_power=int(gamma_syn),
        synapse_tcr_gene_idx=tcr_idx,
        synapse_tgt_gene_idx=tgt_idx,
    )


def build_op(
    genes: list[str],
    p16_npz: Path,
    lr_tsv: Path,
    lig_mode: str,
    lig_npz: Path | None,
    syn_mode: str,
    syn_npz: Path,
    c_syn: float,
    gamma_syn: int,
) -> PairwiseCytoSigOperator:
    priors = CytoSigPriors.from_npz(genes, p16_npz, lr_tsv, ligand_induction_npz_path=lig_npz)
    if syn_mode == "cognate_tcell_ligands":
        priors = attach_synapse(priors, syn_npz, c_syn, gamma_syn)
    cfg = replace(
        PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
        dynamics_mode="equilibrium_etd",
        normalize_scale=True,
        step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
        competition_power=priors.competition_power if priors.competition_power is not None else 1,
        ligand_induction_mode=lig_mode,
        synapse_activation_mode=syn_mode,
    )
    return PairwiseCytoSigOperator(priors, cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--lr-mouse-tsv", type=Path, required=True)
    ap.add_argument("--c-syn", type=float, default=None, help="Override c_syn (default: manifest best_mean_dmae)")
    ap.add_argument("--gamma-syn", type=int, default=None, help="Override gamma_syn (default: manifest best_mean_dmae)")
    ap.add_argument("--data-dir", type=Path, default=None, help="Optional dir with GSE264477/GSE168405/GSE359667 for Hard Gate 25A-1")
    ap.add_argument("--gse264276-dir", type=Path, default=None, help="Optional dir with GSE264276 for Hard Gate 25A-1")
    args = ap.parse_args()

    manifest = json.loads((P25_PRIORS_DIR / "phase25_priors_manifest.json").read_text(encoding="utf-8"))
    cal_block = manifest["gse223987_calibration"]
    best_cal = cal_block["best_mean_dmae"]
    c_syn = float(args.c_syn) if args.c_syn is not None else float(best_cal["c_syn"])
    gamma_syn = int(args.gamma_syn) if args.gamma_syn is not None else int(best_cal["gamma_syn"])
    cal_valid = bool(cal_block.get("calibration_valid", False))
    print(f"Loaded Phase 25 parameters: c_syn={c_syn}, gamma_syn={gamma_syn} (gse223987_calibration_valid={cal_valid})", flush=True)

    meta0, arr0 = _verify_and_load_bundle("baseline")
    genes = meta0["genes"]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    with np.load(GSE185214_CACHE, allow_pickle=False) as z:
        u_names = [str(u) for u in z["unit_names"]]
        u_mat = np.asarray(z["obs_logp"], dtype=np.float64)
        obs_logp = {u: u_mat[i] for i, u in enumerate(u_names)}

    neo_keys = [k for k in meta0["keys"] if k in obs_logp]
    all_neo_vecs = [arr0[k + "|own"] for k in neo_keys] + [obs_logp[k] for k in neo_keys]
    g_mask = _prior_gene_mask(genes, args.p16_human_npz, args.lr_human_tsv, np.stack(all_neo_vecs))

    syn_h = P25_PRIORS_DIR / "synapse_effector_human.npz"
    syn_m = P25_PRIORS_DIR / "synapse_effector_mouse.npz"
    fix1b_h = P24_PRIORS_DIR / "ligand_induction_fix1b_nn_purified_top5_human.npz"
    fix2_h = P24_PRIORS_DIR / "ligand_induction_fix2_23a_22b_sign_agree_human.npz"
    fix1b_m = P24_PRIORS_DIR / "ligand_induction_fix1b_nn_purified_top5_mouse.npz"
    fix2_m = P24_PRIORS_DIR / "ligand_induction_fix2_23a_22b_sign_agree_mouse.npz"

    arms = (
        ("p25_baseline", "none", None, None, "none"),
        ("p25a_synapse_only", "none", None, None, "cognate_tcell_ligands"),
        ("p25b_synapse_plus_fix2", "cytokine_dict_ligands", fix2_h, fix2_m, "cognate_tcell_ligands"),
        ("p25c_synapse_plus_fix1b", "nichenet_v2_ligands", fix1b_h, fix1b_m, "cognate_tcell_ligands"),
    )

    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    zero = np.zeros((2, 2), dtype=np.float64)

    report = {
        "c_syn": c_syn,
        "gamma_syn": gamma_syn,
        "gse223987_calibration_valid": cal_valid,
        "act_mask_mode": "exact_rollout_union",
        "gate_mode": "geometric_mean",
        "arms": {},
    }

    for arm_name, lig_mode, lig_h, lig_m, syn_mode in arms:
        op_h = build_op(genes, args.p16_human_npz, args.lr_human_tsv, lig_mode, lig_h, syn_mode, syn_h, c_syn, gamma_syn)
        unit_scores = {}
        t_ifng_ds, t_csf2_ds, t_il2_ds = [], [], []
        max_rho = 0.0
        beta_h = float(op_h.priors.basal_attenuation or 0.0)
        decay_3d = 1.0 - float(np.exp(-HOURS_3D / TAU_HOURS))

        for pat in PATIENTS:
            own_neo = arr0[f"Neoplastic|{pat}|2173|3d|own"]
            for ca in CONSTRUCTS:
                is_cog = ca in ("2173", "806")
                own_t = arr0[f"Tcell|{pat}|{ca}|3d|own"]
                swap_t = arr0[f"Tcell|{pat}|CD19|3d|own"] if is_cog else arr0[f"Tcell|{pat}|2173|3d|own"]
                ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones * (1.0 if is_cog else COGNATE_NONCOGNATE))

                def _roll(s_vec: np.ndarray, adj: np.ndarray, ret_traj: bool = False) -> np.ndarray:
                    return op_h.rollout(
                        np.stack([own_neo, s_vec]),
                        adj,
                        n_steps=STEPS,
                        dt=HOURS_3D / TAU_HOURS,
                        homeostatic_targets=np.stack([own_neo, s_vec]),
                        relaxation_rate=1.0,
                        return_trajectory=ret_traj,
                        edge_context=ctx,
                    )

                tr2 = _roll(own_t, two, ret_traj=True)
                tr1 = _roll(own_t, one, ret_traj=True)
                end2 = tr2[-1]
                end1 = tr1[-1]
                ends = _roll(swap_t, two)
                endu = _roll(own_t, zero)
                cb_only_neo = own_neo * (1.0 - beta_h * 0.999 * decay_3d)

                k = f"Neoplastic|{pat}|{ca}|3d"
                obs_d = obs_logp[k] - own_neo
                rho = float(op_h.estimate_intercellular_loop_gain(np.stack([own_neo, own_t]), two, edge_context=ctx))
                max_rho = max(max_rho, rho)

                # Exact rollout-union |agg| > 0 mask across all STEPS rollout states
                act_u = np.zeros(len(genes), dtype=bool)
                for s_k in range(STEPS):
                    act_u |= np.abs(op_h.aggregate_messages(tr2[s_k], two, edge_context=ctx)[0]) > 0.0
                    act_u |= np.abs(op_h.aggregate_messages(tr1[s_k], one, edge_context=ctx)[0]) > 0.0
                act_mask = g_mask & act_u

                preds = {
                    "two_way": end2[0] - own_neo,
                    "one_way": end1[0] - own_neo,
                    "partner_swap": ends[0] - own_neo,
                    "uncoupled": endu[0] - own_neo,
                    "cb_only": cb_only_neo - own_neo,
                }
                unit_scores[k] = {
                    "n_act": int(act_mask.sum()),
                    "rho_loop": rho,
                    "full_G": {m: _metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
                    "active_resp": {m: _metrics(pd, obs_d, act_mask) for m, pd in preds.items()},
                    "top500": {m: _top500_metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
                }

                tk = f"Tcell|{pat}|{ca}|3d"
                if tk in ELIGIBLE_TCELL:
                    t_ifng_ds.append(float(end2[1, g2i["IFNG"]] - own_t[g2i["IFNG"]]))
                    t_csf2_ds.append(float(end2[1, g2i["CSF2"]] - own_t[g2i["CSF2"]]))
                    t_il2_ds.append(float(end2[1, g2i["IL2"]] - own_t[g2i["IL2"]]))

        cog_keys = [k for k in neo_keys if "|2173|" in k or "|806|" in k]
        def _sp(k: str, v: str, m: str) -> float | None:
            return unit_scores[k][v][m]["spearman"]

        act_2v1 = sum(1 for k in cog_keys if _sp(k, "active_resp", "two_way") > _sp(k, "active_resp", "one_way"))
        margins = [_sp(k, "active_resp", "two_way") - _sp(k, "active_resp", "one_way") for k in cog_keys]
        med_m = float(np.median(margins))
        swap_full = sum(1 for k in cog_keys if _sp(k, "full_G", "two_way") > _sp(k, "full_G", "partner_swap"))
        swap_act = sum(1 for k in cog_keys if _sp(k, "active_resp", "two_way") > _sp(k, "active_resp", "partner_swap"))
        top500_unc = sum(1 for k in cog_keys if unit_scores[k]["top500"]["two_way"]["mae"] < unit_scores[k]["top500"]["uncoupled"]["mae"])
        top500_cb = sum(1 for k in cog_keys if unit_scores[k]["top500"]["two_way"]["mae"] < unit_scores[k]["top500"]["cb_only"]["mae"])
        did_wins = 0
        for pat in PATIENTS:
            c_adv = float(np.mean([_sp(f"Neoplastic|{pat}|{ca}|3d", "active_resp", "two_way") - _sp(f"Neoplastic|{pat}|{ca}|3d", "active_resp", "one_way") for ca in ("2173", "806")]))
            n_adv = _sp(f"Neoplastic|{pat}|CD19|3d", "active_resp", "two_way") - _sp(f"Neoplastic|{pat}|CD19|3d", "active_resp", "one_way")
            if c_adv > n_adv:
                did_wins += 1

        # GSE135382 contractivity check (mouse)
        rho_135 = {}
        with np.load(GSE135382_CACHE, allow_pickle=False) as z135:
            m_genes = [str(g) for g in z135["genes"]]
            u135 = {k: np.asarray(z135[k], dtype=np.float64) for k in z135.files if k.startswith("m|")}
        op_m = build_op(m_genes, args.p16_mouse_npz, args.lr_mouse_tsv, lig_mode, lig_m, syn_mode, syn_m, c_syn, gamma_syn)
        for tp in ("3h", "20h", "48h"):
            dc_k = f"m|DC|{tp}|1"
            t_k = f"m|T|{tp}|1"
            if dc_k in u135 and t_k in u135:
                ctx_m = EdgeContext(contact=ones, soluble=ones, cognate=ones)
                rho_135[tp] = float(op_m.estimate_intercellular_loop_gain(np.stack([u135[dc_k], u135[t_k]]), two, edge_context=ctx_m))

        summary = {
            "gse185214_max_rho": max_rho,
            "gse135382_rho": rho_135,
            "tcell_mean_IFNG_2w": float(np.mean(t_ifng_ds)),
            "tcell_pos_IFNG": f"{sum(1 for v in t_ifng_ds if v > 0)}/4",
            "tcell_mean_CSF2_2w": float(np.mean(t_csf2_ds)),
            "tcell_mean_IL2_2w": float(np.mean(t_il2_ds)),
            "act_2gt1_units": f"{act_2v1}/10",
            "med_act_2_minus_1": med_m,
            "did_patients": f"{did_wins}/5",
            "swap_act_units": f"{swap_act}/10",
            "swap_full_units": f"{swap_full}/10",
            "top500_lt_unc": f"{top500_unc}/10",
            "top500_lt_cb_only": f"{top500_cb}/10",
            "mean_sp_act": float(np.mean([_sp(k, "active_resp", "two_way") for k in cog_keys])),
            "mean_sp_top500": float(np.mean([_sp(k, "top500", "two_way") for k in cog_keys])),
        }
        report["arms"][arm_name] = summary
        print(
            f"\n[{arm_name}]\n"
            f"  T-cell 3d pred_2w: IFNG={summary['tcell_mean_IFNG_2w']:+.4f} ({summary['tcell_pos_IFNG']}) | "
            f"CSF2={summary['tcell_mean_CSF2_2w']:+.4f} | IL2={summary['tcell_mean_IL2_2w']:+.4f}\n"
            f"  Neoplastic (exact rollout-union |agg|>0): 2>1={summary['act_2gt1_units']} (med={med_m:+.5f}) | "
            f"DiD={summary['did_patients']} | swap(act={summary['swap_act_units']}, full={summary['swap_full_units']}) | "
            f"top500<unc={summary['top500_lt_unc']} (<cb={summary['top500_lt_cb_only']}) | sp_act={summary['mean_sp_act']:.4f} | sp_t500={summary['mean_sp_top500']:.4f}\n"
            f"  Contractivity: GSE185214 max_rho={max_rho:.4f} | GSE135382 rho={rho_135}",
            flush=True,
        )

    # Hard Gate 25A-1: 4-study non-regression check when benchmark paths are supplied
    if args.data_dir is not None:
        from benchmarks.diagnostics import score_profile
        from benchmarks.frozen_replay import HOURS, design, matrix
        from benchmarks.run_cytosig_replay import STUDY_CONFIG

        g25a1: dict = {}
        study_specs = [
            ("GSE264477", "mouse", args.data_dir / "GSE264477/initial.tsv", ROOT / "GSE264477.samples.tsv", args.data_dir / "GSE264477/outcome.tsv"),
            ("GSE168405", "human", args.data_dir / "GSE168405/initial.tsv", args.data_dir / "GSE168405/samples.tsv", args.data_dir / "GSE168405/outcome.tsv"),
            ("GSE359667", "mouse", args.data_dir / "GSE359667/initial.tsv", args.data_dir / "GSE359667/samples.tsv", args.data_dir / "GSE359667/outcome.tsv"),
        ]
        if args.gse264276_dir is not None:
            study_specs.append(("GSE264276", "mouse", args.gse264276_dir / "initial.tsv", args.gse264276_dir / "samples.tsv", args.gse264276_dir / "outcome.tsv"))
        print("\n=== HARD GATE 25A-1 (4-STUDY NON-T-CELL NON-REGRESSION & GSE264477 DELTAS) ===", flush=True)
        for study, sp, init_p, sheet_p, out_p in study_specs:
            rows = design(study, sheet_p)
            pops = STUDY_CONFIG[study]["populations"]
            in_rows = [r for r in rows if r["role"] == "initial"]
            out_rows = [r for r in rows if r["role"] == "outcome" and int(r["time_hours"]) == HOURS[study]]
            st_genes, din = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in in_rows])
            _, dout = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in rows if r["role"] == "outcome"])
            p16_p = args.p16_human_npz if sp == "human" else args.p16_mouse_npz
            lr_p = args.lr_human_tsv if sp == "human" else args.lr_mouse_tsv
            syn_p = syn_h if sp == "human" else syn_m
            profiles = {}
            for r in out_rows:
                for pop in pops:
                    key = (r["arm"], r["patient"], pop)
                    if key in profiles:
                        continue
                    src = [i for i in in_rows if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
                    pool = [din[i["sample_id"]] for i in src]
                    start = [din[i["sample_id"]] for i in src if i["patient"] == r["patient"]]
                    profiles[key] = (np.mean(start, axis=0), np.median(pool, axis=0))
            st_res = {}
            for arm_name, lig_mode, lig_h, lig_m, syn_mode in arms:
                if syn_mode != "cognate_tcell_ligands":
                    continue
                lig_p = lig_h if sp == "human" else lig_m
                op_syn = build_op(st_genes, p16_p, lr_p, lig_mode, lig_p, "cognate_tcell_ligands", syn_p, c_syn, gamma_syn)
                op_nosyn = build_op(st_genes, p16_p, lr_p, lig_mode, lig_p, "none", syn_p, c_syn, gamma_syn)
                max_diff = 0.0
                grp_d = {}
                groups: dict[tuple[str, str], list[dict]] = {}
                for r in out_rows:
                    groups.setdefault((r["population"], r["arm"]), []).append(r)
                for (pop, arm), g_rows in sorted(groups.items()):
                    partner = pops[1 - pops.index(pop)]
                    m_syn, m_nosyn, t_syn, t_nosyn = [], [], [], []
                    for r in g_rows:
                        own, ctr = profiles[(arm, r["patient"], pop)]
                        o_own, o_ctr = profiles[(arm, r["patient"], partner)]
                        c_v = 0.0 if arm == "transwell" else 1.0
                        s_v = 0.4125 if arm == "transwell" else 1.0
                        g_v = 0.300 if (study == "GSE264477" and arm == "WT") else 1.0
                        ctx = EdgeContext(contact=np.full((2, 2), c_v), soluble=np.full((2, 2), s_v), cognate=np.full((2, 2), g_v))
                        p_s = op_syn.rollout(np.stack([own, o_own]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([ctr, o_ctr]), relaxation_rate=1.0, edge_context=ctx)[0]
                        p_n = op_nosyn.rollout(np.stack([own, o_own]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([ctr, o_ctr]), relaxation_rate=1.0, edge_context=ctx)[0]
                        max_diff = max(max_diff, float(np.max(np.abs(p_s - p_n))))
                        sc_s = score_profile(p_s, dout[r["sample_id"]], own)
                        sc_n = score_profile(p_n, dout[r["sample_id"]], own)
                        m_syn.append(sc_s["full_mae"])
                        m_nosyn.append(sc_n["full_mae"])
                        t_syn.append(sc_s["topk_mae"])
                        t_nosyn.append(sc_n["topk_mae"])
                    grp_d[f"{pop}/{arm}"] = {
                        "full_mae_delta_vs_nosyn": float(np.mean(m_syn) - np.mean(m_nosyn)),
                        "top500_mae_delta_vs_nosyn": float(np.mean(t_syn) - np.mean(t_nosyn)),
                    }
                st_res[arm_name] = {"max_abs_diff_vs_nosyn": max_diff, "groups": grp_d}
            g25a1[study] = st_res
            non_t_max = max(v["max_abs_diff_vs_nosyn"] for v in st_res.values())
            print(f"  {study:10s}: max_abs_diff_vs_nosyn={non_t_max:.3e} | p25a groups={ {k: round(v['top500_mae_delta_vs_nosyn'], 5) for k, v in st_res['p25a_synapse_only']['groups'].items()} }", flush=True)
        report["hard_gate_25a1"] = g25a1

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Gate 25A report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

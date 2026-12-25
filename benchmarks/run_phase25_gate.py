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
    args = ap.parse_args()

    manifest = json.loads((P25_PRIORS_DIR / "phase25_priors_manifest.json").read_text(encoding="utf-8"))
    best_cal = manifest["gse223987_calibration"]["best_mean_dmae"]
    c_syn = float(best_cal["c_syn"])
    gamma_syn = int(best_cal["gamma_syn"])
    print(f"Loaded Phase 25 external calibration: c_syn={c_syn}, gamma_syn={gamma_syn}", flush=True)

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

    report = {"c_syn": c_syn, "gamma_syn": gamma_syn, "arms": {}}

    for arm_name, lig_mode, lig_h, lig_m, syn_mode in arms:
        op_h = build_op(genes, args.p16_human_npz, args.lr_human_tsv, lig_mode, lig_h, syn_mode, syn_h, c_syn, gamma_syn)
        unit_scores = {}
        t_ifng_ds, t_csf2_ds, t_il2_ds = [], [], []
        max_rho = 0.0

        for pat in PATIENTS:
            own_neo = arr0[f"Neoplastic|{pat}|2173|3d|own"]
            for ca in CONSTRUCTS:
                is_cog = ca in ("2173", "806")
                own_t = arr0[f"Tcell|{pat}|{ca}|3d|own"]
                swap_t = arr0[f"Tcell|{pat}|CD19|3d|own"] if is_cog else arr0[f"Tcell|{pat}|2173|3d|own"]
                ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones * (1.0 if is_cog else COGNATE_NONCOGNATE))

                def _roll(s_vec: np.ndarray, adj: np.ndarray) -> np.ndarray:
                    return op_h.rollout(
                        np.stack([own_neo, s_vec]),
                        adj,
                        n_steps=STEPS,
                        dt=HOURS_3D / TAU_HOURS,
                        homeostatic_targets=np.stack([own_neo, s_vec]),
                        relaxation_rate=1.0,
                        edge_context=ctx,
                    )

                end2 = _roll(own_t, two)
                end1 = _roll(own_t, one)
                ends = _roll(swap_t, two)
                endu = _roll(own_t, zero)

                k = f"Neoplastic|{pat}|{ca}|3d"
                obs_d = obs_logp[k] - own_neo
                rho = float(op_h.estimate_intercellular_loop_gain(np.stack([own_neo, own_t]), two, edge_context=ctx))
                max_rho = max(max_rho, rho)

                # Exact |agg| > 0 mask at t=0
                agg2 = op_h.aggregate_messages(np.stack([own_neo, own_t]), two, edge_context=ctx)[0]
                agg1 = op_h.aggregate_messages(np.stack([own_neo, own_t]), one, edge_context=ctx)[0]
                act_mask = g_mask & ((np.abs(agg2) > 0.0) | (np.abs(agg1) > 0.0))

                preds = {
                    "two_way": end2[0] - own_neo,
                    "one_way": end1[0] - own_neo,
                    "partner_swap": ends[0] - own_neo,
                    "uncoupled": endu[0] - own_neo,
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
            "mean_sp_act": float(np.mean([_sp(k, "active_resp", "two_way") for k in cog_keys])),
            "mean_sp_top500": float(np.mean([_sp(k, "top500", "two_way") for k in cog_keys])),
        }
        report["arms"][arm_name] = summary
        print(
            f"\n[{arm_name}]\n"
            f"  T-cell 3d pred_2w: IFNG={summary['tcell_mean_IFNG_2w']:+.4f} ({summary['tcell_pos_IFNG']}) | "
            f"CSF2={summary['tcell_mean_CSF2_2w']:+.4f} | IL2={summary['tcell_mean_IL2_2w']:+.4f}\n"
            f"  Neoplastic (exact |agg|>0): 2>1={summary['act_2gt1_units']} (med={med_m:+.5f}) | "
            f"DiD={summary['did_patients']} | swap(act={summary['swap_act_units']}, full={summary['swap_full_units']}) | "
            f"top500<unc={summary['top500_lt_unc']} | sp_act={summary['mean_sp_act']:.4f} | sp_t500={summary['mean_sp_top500']:.4f}\n"
            f"  Contractivity: GSE185214 max_rho={max_rho:.4f} | GSE135382 rho={rho_135}",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Gate 25A report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

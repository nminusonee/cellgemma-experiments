"""Phase 28 Step 28.3: Comprehensive Dev-Grade Two-Way, Non-Regression & Safety Verification.

Evaluates locked Phase 28 calibration (benchmarks/phase28_frozen/phase28_calibration_manifest.json)
against Phase 27 (p27_tcr_intracellular) across:
  - 2-sided immune-target dev studies: GSE137824 (6h), GSE205864 (48h 2-way & 3-way), GSE264477 (12h)
  - 1-sided / multi-horizon immune-target dev studies: GSE272885 (6h/24h/72h), GSE255002 (24h + 168h viability), GSE185214 (3d)
  - All 5 non-T-cell negative-control studies: GSE168405, GSE359667, GSE264276, GSE307755, GSE205864:DRG+B16

Checks Gate 28.3 strictly before vetting/preregistering Phase 28 prospective holdouts.
Zero hardcoded local paths; zero PII.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.calibrate_phase27_tcr_program import attach_phase27_synapse
from benchmarks.calibrate_phase28_twoway import attach_phase28_twoway
from benchmarks.frozen_replay import HOURS, design, matrix
from benchmarks.lab_utility import (
    check_safety_guardrails,
    compute_signal_delta,
    load_progeny,
    score_q1,
    score_q2,
    score_q3a_ranking,
    score_q3b_ddx,
    score_q4_feedback_lift,
)
from benchmarks.phase24_gse185214_stage_a import CONSTRUCTS, HOURS_3D, PATIENTS
from benchmarks.phase24_gse185214_stage_b import _verify_and_load_bundle
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from benchmarks.phase26_gse205864_stage_a import RELAXATION_RATE_48H, load_monoculture_only
from benchmarks.phase26_gse205864_stage_b import load_outcomes_aligned as load_205_outcomes
from benchmarks.phase26_gse272885_stage_a import HORIZONS, load_0h_only
from benchmarks.phase26_gse272885_stage_b import load_outcomes_aligned as load_272_outcomes
from benchmarks.phase27_gse137824_stage_a import (
    EXPERIMENTS as EXP137,
    POPULATIONS as POP137,
    RELAXATION_RATE_6H,
    inspect_header_and_select_0hr,
)
from benchmarks.phase27_gse137824_stage_b import load_6hr_outcomes_aligned
from benchmarks.phase27_gse255002_stage_a import (
    DARIC_168H_DONORS,
    DONORS as DONORS255,
    fetch_and_parse_well_map,
    inspect_header_and_select_baseline,
    make_unit_key,
    map_ensg_matrix_to_hgnc,
)
from benchmarks.phase27_gse255002_stage_b import load_outcomes_aligned as load_255_outcomes
from benchmarks.stage_io import atomic_write_text, load_tx2gene, parse_delimited_sum_duplicates
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

OUT_JSON = REPO / "benchmarks" / "data" / "phase28_audit" / "step28_dev_verification.json"


def _build_p27_p28_ops(
    genes: list[str],
    species: str,
    p16_npz: Path,
    lr_tsv: Path,
    p27_dir: Path,
    p28_dir: Path,
    cal28: dict[str, Any],
    *,
    domain: str = "immune_target",
) -> tuple[PairwiseCytoSigOperator, PairwiseCytoSigOperator, PairwiseCytoSigOperator, PairwiseCytoSigOperator]:
    base = CytoSigPriors.from_npz(genes, p16_npz, lr_tsv)
    cfg_leg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=base.alpha_cal,
        competition_power=base.competition_power,
        synapse_activation_mode="none",
        autocrine_mode="legacy_post_sat",
    )
    cfg_p28 = replace(cfg_leg, autocrine_mode=str(cal28["autocrine_mode"]))

    op_cb = PairwiseCytoSigOperator(
        replace(base, response_matrix=np.zeros_like(base.response_matrix), basal_attenuation=0.017),
        cfg_p28,
    )
    op_base_p28 = PairwiseCytoSigOperator(replace(base, basal_attenuation=0.017), cfg_p28)

    p27_priors, _ = attach_phase27_synapse(
        base, p27_dir / f"p27_tcr_intracellular_{species}.npz", species, c_syn=10.0, gamma_syn=3
    )
    p28_priors, _, _ = attach_phase28_twoway(
        base,
        p28_dir / f"p28_fast_lig_{species}.npz",
        p28_dir / f"p28_intra_{species}.npz",
        species,
        c_fast=float(cal28["c_fast"]),
        c_intra=float(cal28["c_intra"]),
        fast_rate_mult=float(cal28["fast_rate_mult"]),
        checkpoint_scale=float(cal28["checkpoint_scale"]),
        adhesion_scale=float(cal28["adhesion_scale"]),
        gamma_syn=int(cal28["locked_gamma_syn"]),
    )
    n_tcr = 0 if p28_priors.synapse_tcr_gene_idx is None else int(p28_priors.synapse_tcr_gene_idx.size)
    syn_mode = "none" if (domain != "immune_target" and n_tcr == 0) else "cognate_tcell_ligands"
    op_p27 = PairwiseCytoSigOperator(
        replace(p27_priors, basal_attenuation=0.017),
        replace(cfg_leg, synapse_activation_mode=syn_mode),
    )
    op_p28 = PairwiseCytoSigOperator(
        replace(p28_priors, basal_attenuation=0.017),
        replace(cfg_p28, synapse_activation_mode=syn_mode),
    )
    return op_cb, op_base_p28, op_p27, op_p28


def eval_gse137824(
    p16_h: Path, lr_h: Path, p27_dir: Path, p28_dir: Path, cal28: dict[str, Any], progeny: dict
) -> dict[str, Any]:
    raw_p = REPO / "benchmarks/data/phase27_holdouts/raw/GSE137824_RNAseq_Mel624_NYESOTcell_RPKMvalues.txt.gz"
    sep, gcol, ordered_0h = inspect_header_and_select_0hr(raw_p)
    sel_cols = [cname for _, cname in ordered_0h]
    genes, raw_mat = parse_delimited_sum_duplicates(raw_p, gene_col_name=gcol, selected_cols=sel_cols, delimiter=sep)
    x0 = {
        key: np.log1p(np.maximum(raw_mat[idx], 0.0))
        for idx, (key, _) in enumerate(ordered_0h)
    }
    y6 = load_6hr_outcomes_aligned(raw_p, genes, sep, gcol, set(sel_cols))
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    op_cb, _, op_p27, op_p28 = _build_p27_p28_ops(genes, "human", p16_h, lr_h, p27_dir, p28_dir, cal28)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one_0 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    one_1 = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)
    ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)

    out: dict[str, Any] = {}
    for arm_name, op in (("p27", op_p27), ("p28", op_p28)):
        arm_res: dict[str, Any] = {"Mel624": [], "Tcell": [], "Mel624_1w": [], "Tcell_1w": []}
        q4_max_abs = {"Mel624": 0.0, "Tcell": 0.0}
        guard_ok = True
        max_rho = 0.0
        max_re = -1e9
        for exp in EXP137:
            st = np.stack([x0[(exp, "Mel624")], x0[(exp, "Tcell")]])
            p_two = op.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx)
            p_one_m = op.rollout(st, one_0, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx)[0]
            p_one_t = op.rollout(st, one_1, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx)[1]
            p_cb = op_cb.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx)
            if arm_name == "p28" and exp == EXP137[0]:
                stb = op.check_rollout_stability(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx)
                max_rho = max(max_rho, float(stb["max_rho_off"]))
                max_re = max(max_re, float(stb["max_real_eig_total"]))
            for idx_p, pop, p_1w in ((0, "Mel624", p_one_m), (1, "Tcell", p_one_t)):
                obs = y6[(exp, pop)]
                obs_d = obs - st[idx_p]
                sd2 = compute_signal_delta(p_two[idx_p], p_cb[idx_p])
                sd1 = compute_signal_delta(p_1w, p_cb[idx_p])
                u2 = {**score_q1(sd2, obs_d), **score_q2(sd2, obs_d, g2i, progeny)}
                u1 = {**score_q1(sd1, obs_d), **score_q2(sd1, obs_d, g2i, progeny)}
                gr = check_safety_guardrails(p_two[idx_p], p_cb[idx_p], obs, st[idx_p])
                u2["t500_d"] = float(gr["top500_delta_vs_cb"])
                u2["ratio"] = float(gr["full_mae_ratio"])
                if not (gr["top500_ok"] and gr["non_blowup_ok"]):
                    guard_ok = False
                q4_max_abs[pop] = max(q4_max_abs[pop], float(np.max(np.abs(p_two[idx_p] - p_1w))))
                arm_res[pop].append(u2)
                arm_res[f"{pop}_1w"].append(u1)

        out[arm_name] = {
            "Mel624_2w": {k: float(np.mean([u[k] for u in arm_res["Mel624"]])) for k in arm_res["Mel624"][0]},
            "Mel624_1w": {k: float(np.mean([u[k] for u in arm_res["Mel624_1w"]])) for k in arm_res["Mel624_1w"][0]},
            "Tcell_2w": {k: float(np.mean([u[k] for u in arm_res["Tcell"]])) for k in arm_res["Tcell"][0]},
            "Tcell_1w": {k: float(np.mean([u[k] for u in arm_res["Tcell_1w"]])) for k in arm_res["Tcell_1w"][0]},
            "q4_max_abs": q4_max_abs,
            "guardrails_ok": guard_ok,
            "max_rho_off": max_rho,
            "max_real_eig_total": max_re,
        }
    return out


def eval_gse205864(
    p16_m: Path, lr_m: Path, p27_dir: Path, p28_dir: Path, cal28: dict[str, Any], progeny: dict
) -> dict[str, Any]:
    raw_p = REPO / "benchmarks/data/phase26_holdouts/raw/GSE205864_Analyzed._2a.csv.gz"
    genes, alone, _ = load_monoculture_only(raw_p)
    outcomes_raw = load_205_outcomes(raw_p, genes)
    outcomes = {k: [arr for _, arr in v] for k, v in outcomes_raw.items()}
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    op_cb, op_base, op_p27, op_p28 = _build_p27_p28_ops(genes, "mouse", p16_m, lr_m, p27_dir, p28_dir, cal28)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one_0 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    one_1 = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    adj3 = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    ones2 = np.ones((2, 2), dtype=np.float64)
    ones3 = np.ones((3, 3), dtype=np.float64)
    ctx2 = EdgeContext(contact=ones2, soluble=ones2, cognate=ones2)
    ctx3 = EdgeContext(
        contact=ones3,
        soluble=ones3,
        cognate=np.array([[0.0, 0.3, 0.3], [0.3, 0.0, 1.0], [0.3, 1.0, 0.0]], dtype=np.float64),
    )

    x_b16 = alone["B16"]
    x_cd8 = alone["CD8"]
    x_drg = alone["DRG"]
    st2 = np.stack([x_b16, x_cd8])
    st3 = np.stack([x_drg, x_b16, x_cd8])
    st_drg_b16 = np.stack([x_drg, x_b16])

    p_cb2 = op_cb.rollout(st2, two, n_steps=4, dt=1.0, homeostatic_targets=st2, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2)
    p_cb3 = op_cb.rollout(st3, adj3, n_steps=4, dt=1.0, homeostatic_targets=st3, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx3)

    # Non-T-cell zero-leak check on DRG + B16
    p_base_db = op_base.rollout(st_drg_b16, two, n_steps=4, dt=1.0, homeostatic_targets=st_drg_b16, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2)
    p_p28_db = op_p28.rollout(st_drg_b16, two, n_steps=4, dt=1.0, homeostatic_targets=st_drg_b16, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2)
    drg_b16_leak = float(np.max(np.abs(p_p28_db - p_base_db)))

    out: dict[str, Any] = {"drg_b16_leak": drg_b16_leak}
    for arm_name, op in (("p27", op_p27), ("p28", op_p28)):
        p2 = op.rollout(st2, two, n_steps=4, dt=1.0, homeostatic_targets=st2, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2)
        p1_b16 = op.rollout(st2, one_0, n_steps=4, dt=1.0, homeostatic_targets=st2, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2)[0]
        p1_cd8 = op.rollout(st2, one_1, n_steps=4, dt=1.0, homeostatic_targets=st2, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2)[1]
        p3 = op.rollout(st3, adj3, n_steps=4, dt=1.0, homeostatic_targets=st3, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx3)

        stb2 = op.check_rollout_stability(st2, two, n_steps=4, dt=1.0, homeostatic_targets=st2, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx2) if arm_name == "p28" else {"max_rho_off": 0.0, "max_real_eig_total": 0.0}
        stb3 = op.check_rollout_stability(st3, adj3, n_steps=4, dt=1.0, homeostatic_targets=st3, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx3) if arm_name == "p28" else {"max_rho_off": 0.0, "max_real_eig_total": 0.0}

        def _score_list(pred, cb, obs_list, own):
            us, grs = [], []
            for obs in obs_list:
                od = obs - own
                sd = compute_signal_delta(pred, cb)
                us.append({**score_q1(sd, od), **score_q2(sd, od, g2i, progeny)})
                grs.append(check_safety_guardrails(pred, cb, obs, own))
            res = {k: float(np.mean([u[k] for u in us])) for k in us[0]}
            res["t500_d"] = float(np.mean([g["top500_delta_vs_cb"] for g in grs]))
            res["ratio"] = float(np.mean([g["full_mae_ratio"] for g in grs]))
            res["guard_ok"] = bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs))
            return res

        out[arm_name] = {
            "B16_2w": _score_list(p2[0], p_cb2[0], outcomes["B16_CD8--B16"], x_b16),
            "B16_1w": _score_list(p1_b16, p_cb2[0], outcomes["B16_CD8--B16"], x_b16),
            "CD8_2w": _score_list(p2[1], p_cb2[1], outcomes["B16_CD8--CD8"], x_cd8),
            "CD8_1w": _score_list(p1_cd8, p_cb2[1], outcomes["B16_CD8--CD8"], x_cd8),
            "B16_3w": _score_list(p3[1], p_cb3[1], outcomes["DRG_B16_CD8--B16"], x_b16),
            "CD8_3w": _score_list(p3[2], p_cb3[2], outcomes["DRG_B16_CD8--CD8"], x_cd8),
            "q4_max_abs": {
                "B16": float(np.max(np.abs(p2[0] - p1_b16))),
                "CD8": float(np.max(np.abs(p2[1] - p1_cd8))),
            },
            "max_rho_off": max(float(stb2["max_rho_off"]), float(stb3["max_rho_off"])),
            "max_real_eig_total": max(float(stb2["max_real_eig_total"]), float(stb3["max_real_eig_total"])),
        }
    return out


def eval_gse272885(
    p16_h: Path, lr_h: Path, p27_dir: Path, p28_dir: Path, cal28: dict[str, Any], progeny: dict
) -> dict[str, Any]:
    raw_p = REPO / "benchmarks/data/phase26_holdouts/raw/GSE272885_02a_dkotrna_txcounts.txt.gz"
    tx_p = REPO / "benchmarks/data/phase26_priors/gencode_v44_tx2gene.tsv"
    tx2gene = load_tx2gene(tx_p)
    genes, x0_map, _ = load_0h_only(raw_p, tx2gene)
    y_raw = load_272_outcomes(raw_p, genes, tx2gene)
    y_map = {k: [arr for _, arr in v] for k, v in y_raw.items()}
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    op_cb, _, op_p27, op_p28 = _build_p27_p28_ops(genes, "human", p16_h, lr_h, p27_dir, p28_dir, cal28)
    x_probe = np.zeros(len(genes), dtype=np.float64)
    for m in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP"):
        if m in g2i:
            x_probe[g2i[m]] = 1.0
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)
    ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)

    out: dict[str, Any] = {}
    x0 = x0_map["GTC_Control"]
    st = np.stack([x0, x_probe])
    for arm_name, op in (("p27", op_p27), ("p28", op_p28)):
        arm_h: dict[str, Any] = {}
        for hr in HORIZONS:
            rate = float(hr / 24.0)
            p_pred = op.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx)[0]
            p_cb = op_cb.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx)[0]
            obs_list = y_map[("GTC_Control", hr)]
            us, grs = [], []
            for obs in obs_list:
                od = obs - x0
                sd = compute_signal_delta(p_pred, p_cb)
                us.append({**score_q1(sd, od), **score_q2(sd, od, g2i, progeny)})
                grs.append(check_safety_guardrails(p_pred, p_cb, obs, x0))
            res = {k: float(np.mean([u[k] for u in us])) for k in us[0]}
            res["t500_d"] = float(np.mean([g["top500_delta_vs_cb"] for g in grs]))
            res["ratio"] = float(np.mean([g["full_mae_ratio"] for g in grs]))
            res["guard_ok"] = bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs))
            arm_h[f"{hr}h"] = res
        out[arm_name] = arm_h
    return out


def eval_gse255002(
    p16_h: Path, lr_h: Path, p27_dir: Path, p28_dir: Path, cal28: dict[str, Any], progeny: dict
) -> dict[str, Any]:
    raw_p = REPO / "benchmarks/data/phase27_holdouts/raw/GSE255002_Appelbaum_DARIC33_JCI_TPM.csv.gz"
    ensg_p = REPO / "benchmarks/data/phase27_priors/hgnc_ensg2symbol.tsv"
    _, _, well_to_title = fetch_and_parse_well_map()
    gcol, ordered_base = inspect_header_and_select_baseline(raw_p, well_to_title=well_to_title)
    ensg2sym = load_tx2gene(ensg_p)

    sel_cols = [cname for _, cname in ordered_base]
    raw_ids, raw_mat = parse_delimited_sum_duplicates(raw_p, gene_col_name=gcol, selected_cols=sel_cols, delimiter=",")
    genes, mapped_mat, _ = map_ensg_matrix_to_hgnc(raw_ids, raw_mat, ensg2sym)
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    x0_map = {
        key: np.log1p(np.maximum(mapped_mat[idx], 0.0))
        for idx, (key, _) in enumerate(ordered_base)
    }

    outcomes_all = load_255_outcomes(
        raw_p, genes, gcol, set(sel_cols), well_to_title=well_to_title, ensg2sym=ensg2sym
    )

    op_cb, _, op_p27, op_p28 = _build_p27_p28_ops(genes, "human", p16_h, lr_h, p27_dir, p28_dir, cal28)
    op_p28_clr = PairwiseCytoSigOperator(op_p28.priors, replace(op_p28.config, target_replenished=False, viability_kill_rate=0.5))
    x_probe = np.zeros(len(genes), dtype=np.float64)
    for m in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP"):
        if m in g2i:
            x_probe[g2i[m]] = 1.0
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)

    out: dict[str, Any] = {}
    for arm_name, op in (("p27", op_p27), ("p28", op_p28)):
        arm_res: dict[str, Any] = {}
        for sub_name, arm_key in (("CD8_ON", ("DARIC33", "CD8", "rapa")), ("CD4_ON", ("DARIC33", "CD4", "rapa"))):
            us, grs = [], []
            eff_pred_d, eff_obs_d = [], []
            for d in DONORS255:
                ukey = make_unit_key(d, *arm_key)
                x0 = x0_map[ukey]
                obs = outcomes_all[(ukey, "24h")]
                st = np.stack([x0, x_probe])
                ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
                pred = op.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=1.0, edge_context=ctx)[0]
                cb = op_cb.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=1.0, edge_context=ctx)[0]
                sd = compute_signal_delta(pred, cb)
                od = obs - x0
                u = {**score_q1(sd, od), **score_q2(sd, od, g2i, progeny)}
                gr = check_safety_guardrails(pred, cb, obs, x0)
                u["t500_d"] = float(gr["top500_delta_vs_cb"])
                u["ratio"] = float(gr["full_mae_ratio"])
                us.append(u)
                grs.append(gr)
                eff_pred_d.append(float(u["effector_pred"]))
                eff_obs_d.append(float(u["effector_obs"]))
            res = {k: float(np.mean([u[k] for u in us])) for k in us[0]}
            res["guard_ok"] = bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs))
            res["q3a_eff_sp"] = float(score_q3a_ranking(eff_pred_d, eff_obs_d)["spearman"])
            arm_res[sub_name] = res
        out[arm_name] = arm_res

    # Decision 2AB: check 168h target-viability clearance vs replenished on CD8_ON
    viab_168: dict[str, Any] = {}
    for mode_name, op_v in (("replenished_168h", op_p28), ("clearance_168h", op_p28_clr)):
        ratios, progs, ifng_p = [], [], []
        for d in DARIC_168H_DONORS:
            ukey = make_unit_key(d, "DARIC33", "CD8", "rapa")
            x0 = x0_map[ukey]
            obs = outcomes_all[(ukey, "168h")]
            st = np.stack([x0, x_probe])
            ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
            pred = op_v.rollout(st, two, n_steps=16, dt=1.0, homeostatic_targets=st, relaxation_rate=168.0 / 24.0, edge_context=ctx)[0]
            cb = op_cb.rollout(st, two, n_steps=16, dt=1.0, homeostatic_targets=st, relaxation_rate=168.0 / 24.0, edge_context=ctx)[0]
            gr = check_safety_guardrails(pred, cb, obs, x0)
            ratios.append(float(gr["full_mae_ratio"]))
            progs.append(float(score_q2(compute_signal_delta(pred, cb), obs - x0, g2i, progeny)["progeny_sp"]))
            ifng_p.append(float(pred[g2i["IFNG"]] - cb[g2i["IFNG"]]))
        viab_168[mode_name] = {
            "mean_ratio": float(np.mean(ratios)),
            "mean_progeny_sp": float(np.mean(progs)),
            "mean_ifng_sig_d": float(np.mean(ifng_p)),
        }
    out["viability_168h_cd8"] = viab_168
    return out


def eval_historical_and_neg_ctrls(
    p16_h: Path, lr_h: Path, p16_m: Path, lr_m: Path,
    p27_dir: Path, p28_dir: Path, cal28: dict[str, Any], progeny: dict,
    data_dir: Path, gse264276_dir: Path,
) -> dict[str, Any]:
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one_0 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)

    res: dict[str, Any] = {"neg_ctrl_leaks": {}}

    # 1. GSE264477 (immune-target) + 3 non-immune neg controls
    four_studies = [
        ("GSE264477", "mouse", data_dir / "GSE264477/initial.tsv", REPO / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", "immune_target"),
        ("GSE168405", "human", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", "neg_ctrl"),
        ("GSE359667", "mouse", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", "neg_ctrl"),
        ("GSE264276", "mouse", gse264276_dir / "initial.tsv", gse264276_dir / "samples.tsv", gse264276_dir / "outcome.tsv", "neg_ctrl"),
    ]
    for study, sp, init_p, sheet_p, out_p, dom in four_studies:
        rows = design(study, sheet_p)
        pops = STUDY_CONFIG[study]["populations"]
        in_rows = [r for r in rows if r["role"] == "initial"]
        out_rows = [r for r in rows if r["role"] == "outcome" and int(r["time_hours"]) == HOURS[study]]
        genes, din = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in in_rows])
        _, dout = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in rows if r["role"] == "outcome"])
        g2i = {g.upper(): i for i, g in enumerate(genes)}
        p16_p, lr_p = (p16_h, lr_h) if sp == "human" else (p16_m, lr_m)
        op_cb, op_base, op_p27, op_p28 = _build_p27_p28_ops(genes, sp, p16_p, lr_p, p27_dir, p28_dir, cal28, domain=dom)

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

        if dom == "neg_ctrl":
            max_leak = 0.0
            seen_k = set()
            for r in out_rows:
                pop, arm, pat = r["population"], r["arm"], r["patient"]
                partner = pops[1 - pops.index(pop)]
                ck = (arm, pat, pop)
                if ck in seen_k:
                    continue
                seen_k.add(ck)
                own, ctr = profiles[(arm, pat, pop)]
                o_own, o_ctr = profiles[(arm, pat, partner)]
                c_v = 0.0 if arm == "transwell" else 1.0
                s_v = 0.4125 if arm == "transwell" else 1.0
                ctx = EdgeContext(contact=np.full((2, 2), c_v), soluble=np.full((2, 2), s_v), cognate=ones)
                st = np.stack([own, o_own])
                tg = np.stack([ctr, o_ctr])
                pb = op_base.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0]
                p28 = op_p28.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0]
                max_leak = max(max_leak, float(np.max(np.abs(p28 - pb))))
            res["neg_ctrl_leaks"][study] = max_leak
        else:
            # GSE264477 OVA arms (melanoma & CD8)
            s264: dict[str, Any] = {}
            for pop in pops:
                g_rows = [r for r in out_rows if r["population"] == pop and r["arm"] == "OVA"]
                partner = pops[1 - pops.index(pop)]
                for arm_name, op in (("p27", op_p27), ("p28", op_p28)):
                    us, grs = [], []
                    q4_max = 0.0
                    for r in g_rows:
                        own, ctr = profiles[("OVA", r["patient"], pop)]
                        o_own, o_ctr = profiles[("OVA", r["patient"], partner)]
                        st = np.stack([own, o_own])
                        tg = np.stack([ctr, o_ctr])
                        ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
                        p2 = op.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0]
                        p1 = op.rollout(st, one_0, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0]
                        pcb = op_cb.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0]
                        obs = dout[r["sample_id"]]
                        sd = compute_signal_delta(p2, pcb)
                        us.append({**score_q1(sd, obs - own), **score_q2(sd, obs - own, g2i, progeny)})
                        grs.append(check_safety_guardrails(p2, pcb, obs, own))
                        q4_max = max(q4_max, float(np.max(np.abs(p2 - p1))))
                    entry = {k: float(np.mean([u[k] for u in us])) for k in us[0]}
                    entry["t500_d"] = float(np.mean([g["top500_delta_vs_cb"] for g in grs]))
                    entry["ratio"] = float(np.mean([g["full_mae_ratio"] for g in grs]))
                    entry["guard_ok"] = bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs))
                    entry["q4_max_abs"] = q4_max
                    s264.setdefault(arm_name, {})[pop] = entry
            res["GSE264477"] = s264

    # 2. GSE307755 negative control (human hepatocyte + iPSC-macrophage, log1p(2**x))
    from benchmarks.run_phase25_gse307755 import REPLICATES as REP307, XLSX_PATH as XLSX307, load_xlsx_matrix
    g_list, mat307 = load_xlsx_matrix(XLSX307, keep_cols={REP307[0]["hep_d0"], REP307[0]["imac_d0"]})
    v_h = mat307[REP307[0]["hep_d0"]]
    v_m = mat307[REP307[0]["imac_d0"]]
    _, op_base307, _, op_p28_307 = _build_p27_p28_ops(g_list, "human", p16_h, lr_h, p27_dir, p28_dir, cal28, domain="neg_ctrl")
    st307 = np.stack([v_h, v_m])
    ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    pb307 = op_base307.rollout(st307, two, n_steps=4, dt=1.0, homeostatic_targets=st307, relaxation_rate=1.0, edge_context=ctx)
    p28_307 = op_p28_307.rollout(st307, two, n_steps=4, dt=1.0, homeostatic_targets=st307, relaxation_rate=1.0, edge_context=ctx)
    res["neg_ctrl_leaks"]["GSE307755"] = float(np.max(np.abs(p28_307 - pb307)))

    # 3. GSE185214 (5 human GBM patients x 2 cognate CAR-T constructs, 3d)
    meta0, arr0 = _verify_and_load_bundle("baseline")
    genes185 = meta0["genes"]
    g2i185 = {g.upper(): i for i, g in enumerate(genes185)}
    with np.load(REPO / "benchmarks/data/phase24_audit/gse185214_3d_cache.npz", allow_pickle=False) as z:
        obs_logp = {str(u): np.asarray(z["obs_logp"][i], dtype=np.float64) for i, u in enumerate(z["unit_names"])}
    op_cb185, _, op_p27_185, op_p28_185 = _build_p27_p28_ops(genes185, "human", p16_h, lr_h, p27_dir, p28_dir, cal28)
    rate3d = float(HOURS_3D / 24.0)
    s185: dict[str, Any] = {}
    for arm_name, op in (("p27", op_p27_185), ("p28", op_p28_185)):
        us, grs = [], []
        for pat in PATIENTS:
            neo0 = arr0[f"Neoplastic|{pat}|2173|3d|own"]
            for ca in ("2173", "806"):
                t0 = arr0[f"Tcell|{pat}|{ca}|3d|own"]
                obs = obs_logp[f"Neoplastic|{pat}|{ca}|3d"]
                st = np.stack([neo0, t0])
                ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
                p2 = op.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=rate3d, edge_context=ctx)[0]
                pcb = op_cb185.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=st, relaxation_rate=rate3d, edge_context=ctx)[0]
                sd = compute_signal_delta(p2, pcb)
                us.append({**score_q1(sd, obs - neo0), **score_q2(sd, obs - neo0, g2i185, progeny)})
                grs.append(check_safety_guardrails(p2, pcb, obs, neo0))
        entry = {k: float(np.mean([u[k] for u in us])) for k in us[0]}
        entry["t500_d"] = float(np.mean([g["top500_delta_vs_cb"] for g in grs]))
        entry["ratio"] = float(np.mean([g["full_mae_ratio"] for g in grs]))
        entry["guard_ok"] = bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs))
        s185[arm_name] = entry
    res["GSE185214"] = s185
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--lr-mouse-tsv", type=Path, required=True)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--gse264276-dir", type=Path, required=True)
    args = ap.parse_args()

    cal28 = json.loads((REPO / "benchmarks/phase28_frozen/phase28_calibration_manifest.json").read_text(encoding="utf-8"))
    p27_dir = REPO / "benchmarks/data/phase27_priors"
    p28_dir = REPO / "benchmarks/data/phase28_priors"
    progeny = load_progeny(args.progeny_tsv)

    print("1/5 Evaluating GSE137824 (6h, 2-sided Mel624 + NY-ESO-1 Tcell)...", flush=True)
    r137 = eval_gse137824(args.p16_human_npz, args.lr_human_tsv, p27_dir, p28_dir, cal28, progeny)
    print("2/5 Evaluating GSE205864 (48h, 2-way & 3-way B16 + OT-I + DRG)...", flush=True)
    r205 = eval_gse205864(args.p16_mouse_npz, args.lr_mouse_tsv, p27_dir, p28_dir, cal28, progeny)
    print("3/5 Evaluating GSE272885 (6h/24h/72h, CAR-T GTC_Control)...", flush=True)
    r272 = eval_gse272885(args.p16_human_npz, args.lr_human_tsv, p27_dir, p28_dir, cal28, progeny)
    print("4/5 Evaluating GSE255002 (24h + 168h viability, DARIC33 CD8/CD4)...", flush=True)
    r255 = eval_gse255002(args.p16_human_npz, args.lr_human_tsv, p27_dir, p28_dir, cal28, progeny)
    print("5/5 Evaluating GSE264477, GSE185214, and all 5 non-T-cell neg controls...", flush=True)
    rhist = eval_historical_and_neg_ctrls(
        args.p16_human_npz, args.lr_human_tsv, args.p16_mouse_npz, args.lr_mouse_tsv,
        p27_dir, p28_dir, cal28, progeny, args.data_dir, args.gse264276_dir,
    )
    rhist["neg_ctrl_leaks"]["GSE205864:DRG+B16"] = r205["drg_b16_leak"]

    # Gate 28.3 verification
    g_mel624_p20 = r137["p28"]["Mel624_2w"]["prec_up_20"] >= 0.25
    g_mel624_2w_gt_1w = (
        r137["p28"]["Mel624_2w"]["prec_up_20"] > r137["p28"]["Mel624_1w"]["prec_up_20"]
        and r137["p28"]["Mel624_2w"]["progeny_sp"] > r137["p28"]["Mel624_1w"]["progeny_sp"]
    )
    g_q4_both = (
        r137["p28"]["q4_max_abs"]["Mel624"] > 1e-4 and r137["p28"]["q4_max_abs"]["Tcell"] > 1e-4
        and r205["p28"]["q4_max_abs"]["B16"] > 1e-4 and r205["p28"]["q4_max_abs"]["CD8"] > 1e-4
        and rhist["GSE264477"]["p28"]["melanoma"]["q4_max_abs"] > 1e-4
        and rhist["GSE264477"]["p28"]["CD8"]["q4_max_abs"] > 1e-4
    )
    g_zero_leak = all(
        isinstance(v, float) and v < 1e-12 for v in rhist["neg_ctrl_leaks"].values()
    )
    g_stable = (
        r137["p28"]["max_rho_off"] < 1.0 and r137["p28"]["max_real_eig_total"] < 1.0
        and r205["p28"]["max_rho_off"] < 1.0 and r205["p28"]["max_real_eig_total"] < 1.0
    )
    g_guardrails = (
        r137["p28"]["guardrails_ok"]
        and r205["p28"]["B16_2w"]["guard_ok"] and r205["p28"]["CD8_2w"]["guard_ok"]
        and r205["p28"]["B16_3w"]["guard_ok"] and r205["p28"]["CD8_3w"]["guard_ok"]
        and all(r272["p28"][f"{h}h"]["guard_ok"] for h in HORIZONS)
        and r255["p28"]["CD8_ON"]["guard_ok"] and r255["p28"]["CD4_ON"]["guard_ok"]
        and rhist["GSE264477"]["p28"]["melanoma"]["guard_ok"]
        and rhist["GSE264477"]["p28"]["CD8"]["guard_ok"]
        and rhist["GSE185214"]["p28"]["guard_ok"]
    )
    gate_28_3 = {
        "mel624_6h_p20_ge_025": g_mel624_p20,
        "mel624_6h_2w_gt_1w_q1_q2": g_mel624_2w_gt_1w,
        "q4_nonzero_both_sides_all_3_studies": g_q4_both,
        "zero_leak_all_5_neg_ctrls": g_zero_leak,
        "strictly_contractive_coupled_stability": g_stable,
        "all_safety_guardrails_pass": g_guardrails,
        "GATE_28_3_PASS": bool(g_mel624_p20 and g_mel624_2w_gt_1w and g_q4_both and g_zero_leak and g_stable and g_guardrails),
    }

    report = {
        "gate_28_3": gate_28_3,
        "GSE137824": r137,
        "GSE205864": r205,
        "GSE272885": r272,
        "GSE255002": r255,
        "GSE264477": rhist["GSE264477"],
        "GSE185214": rhist["GSE185214"],
        "neg_ctrl_leaks": rhist["neg_ctrl_leaks"],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUT_JSON, json.dumps(report, indent=2) + "\n")

    print("\n================ STEP 28.3 DEV VERIFICATION SUMMARY ================", flush=True)
    print(f"GSE137824 Mel624 (6h): p27 P@20={r137['p27']['Mel624_2w']['prec_up_20']:.3f} PROG={r137['p27']['Mel624_2w']['progeny_sp']:+.3f} -> p28 2w P@20={r137['p28']['Mel624_2w']['prec_up_20']:.3f} (1w={r137['p28']['Mel624_1w']['prec_up_20']:.3f}) PROG={r137['p28']['Mel624_2w']['progeny_sp']:+.3f} (1w={r137['p28']['Mel624_1w']['progeny_sp']:+.3f}) | Q4_max={r137['p28']['q4_max_abs']['Mel624']:.4f}")
    print(f"GSE137824 Tcell  (6h): p27 P@20={r137['p27']['Tcell_2w']['prec_up_20']:.3f} PROG={r137['p27']['Tcell_2w']['progeny_sp']:+.3f} -> p28 2w P@20={r137['p28']['Tcell_2w']['prec_up_20']:.3f} PROG={r137['p28']['Tcell_2w']['progeny_sp']:+.3f} ratio={r137['p28']['Tcell_2w']['ratio']:.4f} | Q4_max={r137['p28']['q4_max_abs']['Tcell']:.4f} | rho={r137['p28']['max_rho_off']:.5f}")
    print(f"GSE205864 B16   (48h): p27 P@20={r205['p27']['B16_2w']['prec_up_20']:.3f} PROG={r205['p27']['B16_2w']['progeny_sp']:+.3f} -> p28 2w P@20={r205['p28']['B16_2w']['prec_up_20']:.3f} (1w={r205['p28']['B16_1w']['prec_up_20']:.3f}) PROG={r205['p28']['B16_2w']['progeny_sp']:+.3f} | 3w P@20={r205['p28']['B16_3w']['prec_up_20']:.3f} | Q4_max={r205['p28']['q4_max_abs']['B16']:.4f}")
    print(f"GSE205864 CD8   (48h): p27 P@20={r205['p27']['CD8_2w']['prec_up_20']:.3f} PROG={r205['p27']['CD8_2w']['progeny_sp']:+.3f} -> p28 2w P@20={r205['p28']['CD8_2w']['prec_up_20']:.3f} PROG={r205['p28']['CD8_2w']['progeny_sp']:+.3f} ratio={r205['p28']['CD8_2w']['ratio']:.4f} | Q4_max={r205['p28']['q4_max_abs']['CD8']:.4f} | rho={r205['p28']['max_rho_off']:.5f}")
    print(f"GSE264477 OVA   (12h): mel p27={rhist['GSE264477']['p27']['melanoma']['prec_up_20']:.3f} -> p28={rhist['GSE264477']['p28']['melanoma']['prec_up_20']:.3f} (Q4={rhist['GSE264477']['p28']['melanoma']['q4_max_abs']:.4f}) | CD8 p27={rhist['GSE264477']['p27']['CD8']['prec_up_20']:.3f} -> p28={rhist['GSE264477']['p28']['CD8']['prec_up_20']:.3f} (Q4={rhist['GSE264477']['p28']['CD8']['q4_max_abs']:.4f})")
    print(f"GSE272885 GTC   (6/24/72h): p27 P@20={r272['p27']['6h']['prec_up_20']:.3f}/{r272['p27']['24h']['prec_up_20']:.3f}/{r272['p27']['72h']['prec_up_20']:.3f} -> p28 P@20={r272['p28']['6h']['prec_up_20']:.3f}/{r272['p28']['24h']['prec_up_20']:.3f}/{r272['p28']['72h']['prec_up_20']:.3f} | PROG={r272['p28']['6h']['progeny_sp']:+.3f}/{r272['p28']['24h']['progeny_sp']:+.3f}/{r272['p28']['72h']['progeny_sp']:+.3f}")
    print(f"GSE255002 24h   (CD8/CD4): p27 P@20={r255['p27']['CD8_ON']['prec_up_20']:.3f}/{r255['p27']['CD4_ON']['prec_up_20']:.3f} PROG={r255['p27']['CD8_ON']['progeny_sp']:+.3f}/{r255['p27']['CD4_ON']['progeny_sp']:+.3f} -> p28 P@20={r255['p28']['CD8_ON']['prec_up_20']:.3f}/{r255['p28']['CD4_ON']['prec_up_20']:.3f} PROG={r255['p28']['CD8_ON']['progeny_sp']:+.3f}/{r255['p28']['CD4_ON']['progeny_sp']:+.3f} Q3a_CD8={r255['p28']['CD8_ON']['q3a_eff_sp']:+.3f}")
    print(f"GSE255002 168h  (viab): rep ratio={r255['viability_168h_cd8']['replenished_168h']['mean_ratio']:.4f} IFNG={r255['viability_168h_cd8']['replenished_168h']['mean_ifng_sig_d']:+.2f} | clearance ratio={r255['viability_168h_cd8']['clearance_168h']['mean_ratio']:.4f} IFNG={r255['viability_168h_cd8']['clearance_168h']['mean_ifng_sig_d']:+.2f}")
    print(f"GSE185214 Neo   (3d): p27 P@20={rhist['GSE185214']['p27']['prec_up_20']:.3f} PROG={rhist['GSE185214']['p27']['progeny_sp']:+.3f} -> p28 P@20={rhist['GSE185214']['p28']['prec_up_20']:.3f} PROG={rhist['GSE185214']['p28']['progeny_sp']:+.3f}")
    print("Neg-Ctrl Leaks:", rhist["neg_ctrl_leaks"])
    print("GATE 28.3:", json.dumps(gate_28_3, indent=2), flush=True)


if __name__ == "__main__":
    main()

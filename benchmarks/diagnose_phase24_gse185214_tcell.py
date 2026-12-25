"""Phase 24 Verification Diagnostic (Development-Grade Only, Zero-GPU):
Verifies the Phase 24 GSE185214 explanation before designing Phase 25:
  1A. T-cell side 3d outcomes on units with >= 50 T cells (8167|2173, 8673|2173, 9057|2173, 8167|806):
      - Observed delta of effector genes (IFNG, TNF, CSF2, IL2, GZMB, etc.) vs two_way & one_way.
      - Top canonical CytoSig ligands shifted by two_way on T cells vs observed 3d delta.
      - Compartment-level T-cell metrics (full_G, active_resp, top500).
  1B. Neoplastic 3d two_way - one_way error attribution on the 10 cognate units:
      - Exact cytokine activity shifts driving (y2_Neo - y1_Neo) and sign match of top responder moves.
  1C. Exact Prereg Active-Responder Mask (|agg| > 0) vs Stage-B (|y - pure_cb| > 1e-4) audit.
  1D. Quick check of GSE223987 effector cytokine signal for Phase 25 external calibration planning.

Caches 3d pseudobulks once to benchmarks/data/phase24_audit/gse185214_3d_cache.npz (gitignored).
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

from benchmarks.fetch_phase21 import OUT, sha256
from benchmarks.phase24_gse185214_stage_a import (
    COGNATE_NONCOGNATE,
    CONSTRUCTS,
    FROZEN_DIR,
    HOURS_3D,
    PATIENTS,
    PINNED_SHA256,
    STEPS,
    TAU_HOURS,
)
from benchmarks.phase24_gse185214_stage_b import (
    ARMS,
    _metrics,
    _prior_gene_mask,
    _top500_metrics,
    _verify_and_load_bundle,
    load_stage_b_outcomes,
)
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

CACHE_PATH = ROOT / "data" / "phase24_audit" / "gse185214_3d_cache.npz"
OUT_JSON = ROOT / "data" / "phase24_audit" / "phase24_gse185214_tcell_diag.json"

EFFECTOR_GENES = (
    "IFNG", "TNF", "CSF2", "IL2", "GZMB", "PRF1",
    "IL2RA", "CD69", "FASLG", "TNFSF10", "CCL3", "CCL4",
)
ELIGIBLE_TCELL_UNITS = (
    "Tcell|8167|2173|3d",
    "Tcell|8673|2173|3d",
    "Tcell|9057|2173|3d",
    "Tcell|8167|806|3d",
)


def load_or_cache_3d_outcomes(
    meta_path: Path, counts_path: Path, expected_genes: list[str]
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=False) as z:
            cached_genes = [str(g) for g in z["genes"]]
            if cached_genes == expected_genes:
                unit_names = [str(u) for u in z["unit_names"]]
                mat = np.asarray(z["obs_logp"], dtype=np.float64)
                cell_counts = json.loads(str(z["cell_counts_json"]))
                print(f"Loaded cached 3d pseudobulks from {CACHE_PATH} ({len(unit_names)} units).", flush=True)
                return {u: mat[i] for i, u in enumerate(unit_names)}, cell_counts
    obs_logp, cell_counts = load_stage_b_outcomes(meta_path, counts_path, expected_genes)
    unit_names = sorted(obs_logp.keys())
    mat = np.stack([obs_logp[u] for u in unit_names], axis=0)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        genes=np.asarray(expected_genes),
        unit_names=np.asarray(unit_names),
        obs_logp=mat,
        cell_counts_json=json.dumps(cell_counts, sort_keys=True),
    )
    print(f"Cached 3d pseudobulks to {CACHE_PATH} ({len(unit_names)} units).", flush=True)
    return obs_logp, cell_counts


def build_arm_operator(
    arm_name: str,
    genes: list[str],
    p16_human: Path,
    lr_human: Path,
    p24_priors_dir: Path,
) -> PairwiseCytoSigOperator:
    spec = {
        "baseline": ("none", None),
        "fix1b_nn_purified_top5": ("nichenet_v2_ligands", p24_priors_dir / "ligand_induction_fix1b_nn_purified_top5_human.npz"),
        "fix2_23a_22b_sign_agree": ("cytokine_dict_ligands", p24_priors_dir / "ligand_induction_fix2_23a_22b_sign_agree_human.npz"),
    }
    lig_mode, lig_npz = spec[arm_name]
    priors = CytoSigPriors.from_npz(genes, p16_human, lr_human, ligand_induction_npz_path=lig_npz)
    cfg = replace(
        PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
        dynamics_mode="equilibrium_etd",
        normalize_scale=True,
        step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
        competition_power=priors.competition_power if priors.competition_power is not None else 1,
        ligand_induction_mode=lig_mode,
    )
    return PairwiseCytoSigOperator(priors, cfg)


def compute_exact_agg_masks(
    op: PairwiseCytoSigOperator,
    own: np.ndarray,
    other: np.ndarray,
    ctx: EdgeContext,
    g_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact prereg A_union masks: |agg_two| > 0 | |agg_one| > 0 at t=0 and across 4 rollout steps."""
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    states0 = np.stack([own, other])
    agg2_t0 = op.aggregate_messages(states0, two, edge_context=ctx)[0]
    agg1_t0 = op.aggregate_messages(states0, one, edge_context=ctx)[0]
    mask_t0 = g_mask & ((np.abs(agg2_t0) > 0.0) | (np.abs(agg1_t0) > 0.0))

    # Union across rollout steps (step 1..STEPS) for two_way
    active_roll = (np.abs(agg2_t0) > 0.0) | (np.abs(agg1_t0) > 0.0)
    cur = states0.copy()
    sub_dt = (HOURS_3D / TAU_HOURS) / float(STEPS)
    for _ in range(STEPS):
        cur = op.rollout(
            cur, two, n_steps=1, dt=sub_dt,
            homeostatic_targets=states0, relaxation_rate=1.0, edge_context=ctx,
        )
        agg_s = op.aggregate_messages(cur, two, edge_context=ctx)[0]
        active_roll |= np.abs(agg_s) > 0.0
    mask_roll = g_mask & active_roll
    return mask_t0, mask_roll


def evaluate_gate_for_mask(
    neo_keys: list[str],
    arr: dict[str, np.ndarray],
    obs_logp: dict[str, np.ndarray],
    diag: dict[str, dict],
    g_mask: np.ndarray,
    act_masks: dict[str, np.ndarray],
) -> dict:
    unit_scores = {}
    for k in neo_keys:
        own = arr[k + "|own"]
        obs_d = obs_logp[k] - own
        preds = {
            "two_way": arr[k + "|two_way"] - own,
            "one_way": arr[k + "|one_way"] - own,
            "partner_swap": arr[k + "|partner_swap"] - own,
            "uncoupled": arr[k + "|uncoupled"] - own,
        }
        am = act_masks[k]
        unit_scores[k] = {
            "n_active_resp": int(am.sum()),
            "full_G": {m: _metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
            "active_resp": {m: _metrics(pd, obs_d, am) for m, pd in preds.items()},
            "top500": {m: _top500_metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
        }

    cog_keys = [k for k in neo_keys if "|2173|" in k or "|806|" in k]
    id_cog = sum(1 for k in cog_keys if diag[k]["identifiable"])
    max_rho = max(diag[k]["rho_loop"] for k in neo_keys)

    def _sp(k: str, view: str, m: str) -> float | None:
        return unit_scores[k][view][m]["spearman"]

    act_2v1 = sum(
        1 for k in cog_keys
        if _sp(k, "active_resp", "two_way") is not None
        and _sp(k, "active_resp", "one_way") is not None
        and _sp(k, "active_resp", "two_way") > _sp(k, "active_resp", "one_way")
    )
    act_margins = [
        _sp(k, "active_resp", "two_way") - _sp(k, "active_resp", "one_way")
        for k in cog_keys
        if _sp(k, "active_resp", "two_way") is not None and _sp(k, "active_resp", "one_way") is not None
    ]
    med_margin = float(np.median(act_margins)) if act_margins else 0.0

    did_wins = pat_2v1 = pat_swap_act = pat_swap_full = 0
    for pat in PATIENTS:
        c_advs = [
            _sp(f"Neoplastic|{pat}|{ca}|3d", "active_resp", "two_way")
            - _sp(f"Neoplastic|{pat}|{ca}|3d", "active_resp", "one_way")
            for ca in ("2173", "806")
            if _sp(f"Neoplastic|{pat}|{ca}|3d", "active_resp", "two_way") is not None
            and _sp(f"Neoplastic|{pat}|{ca}|3d", "active_resp", "one_way") is not None
        ]
        nc = f"Neoplastic|{pat}|CD19|3d"
        n2, n1 = _sp(nc, "active_resp", "two_way"), _sp(nc, "active_resp", "one_way")
        if c_advs and n2 is not None and n1 is not None and float(np.mean(c_advs)) > (n2 - n1):
            did_wins += 1
        if c_advs and float(np.mean(c_advs)) > 0.0:
            pat_2v1 += 1
        for view, is_act in (("active_resp", True), ("full_G", False)):
            sw = [
                _sp(f"Neoplastic|{pat}|{ca}|3d", view, "two_way")
                - _sp(f"Neoplastic|{pat}|{ca}|3d", view, "partner_swap")
                for ca in ("2173", "806")
                if _sp(f"Neoplastic|{pat}|{ca}|3d", view, "two_way") is not None
                and _sp(f"Neoplastic|{pat}|{ca}|3d", view, "partner_swap") is not None
            ]
            if sw and float(np.mean(sw)) > 0.0:
                if is_act:
                    pat_swap_act += 1
                else:
                    pat_swap_full += 1

    swap_act = sum(
        1 for k in cog_keys
        if _sp(k, "active_resp", "two_way") is not None
        and _sp(k, "active_resp", "partner_swap") is not None
        and _sp(k, "active_resp", "two_way") > _sp(k, "active_resp", "partner_swap")
    )
    swap_full = sum(
        1 for k in cog_keys
        if _sp(k, "full_G", "two_way") is not None
        and _sp(k, "full_G", "partner_swap") is not None
        and _sp(k, "full_G", "two_way") > _sp(k, "full_G", "partner_swap")
    )
    top500_unc = sum(
        1 for k in cog_keys
        if unit_scores[k]["top500"]["two_way"]["mae"] < unit_scores[k]["top500"]["uncoupled"]["mae"]
    )

    if id_cog < 8 or len(neo_keys) < 12:
        verdict = "INCONCLUSIVE"
    else:
        c1 = max_rho < 1.0 and id_cog >= 8
        c2 = (act_2v1 >= 8 or pat_2v1 >= 4) and med_margin > 0.0
        c3 = did_wins >= 4
        c4 = (swap_act >= 7 or swap_full >= 7 or pat_swap_act >= 4 or pat_swap_full >= 4) and top500_unc >= 8
        verdict = "GO (prospective)" if (c1 and c2 and c3 and c4) else "NO-GO"

    n_acts_cog = [unit_scores[k]["n_active_resp"] for k in cog_keys]
    n_acts_cd19 = [unit_scores[f"Neoplastic|{p}|CD19|3d"]["n_active_resp"] for p in PATIENTS]
    mean_sp_act = float(np.mean([_sp(k, "active_resp", "two_way") for k in cog_keys if _sp(k, "active_resp", "two_way") is not None]))
    return {
        "verdict": verdict,
        "n_act_cog_min_max": [int(min(n_acts_cog)), int(max(n_acts_cog))],
        "n_act_cd19_min_max": [int(min(n_acts_cd19)), int(max(n_acts_cd19))],
        "act_2gt1_units": f"{act_2v1}/{len(cog_keys)}",
        "act_2gt1_patients": f"{pat_2v1}/5",
        "med_act_2_minus_1": med_margin,
        "did_patients": f"{did_wins}/5",
        "swap_act_units": f"{swap_act}/{len(cog_keys)}",
        "swap_act_patients": f"{pat_swap_act}/5",
        "mean_sp_active": mean_sp_act,
    }


def check_gse223987_effector_signal(ctx_dir: Path) -> dict:
    p = ctx_dir / "GSE223987.npz"
    if not p.exists():
        return {"error": f"Missing {p}"}
    with np.load(p, allow_pickle=False) as z:
        genes = [str(g).upper() for g in z["genes"]]
        expr = np.asarray(z["expr"], dtype=np.float64)
        arm = np.asarray([str(a) for a in z["arm"]])
    g2i = {g: i for i, g in enumerate(genes)}
    arms = ("noTcells", "Tcellsonly", "noPeptide", "1ng", "10ng", "100ng")
    means = {a: expr[arm == a].mean(axis=0) for a in arms if np.any(arm == a)}
    out = {}
    print("\n=== CHECK 1D: GSE223987 EFFECTOR CYTOKINE SIGNAL (EXTERNAL BULK CO-CULTURE) ===", flush=True)
    print(f"{'Gene':<8} | {'noTcells':>8} | {'Tonly':>8} | {'noPep':>8} | {'1ng':>8} | {'10ng':>8} | {'100ng':>8} | {'100-noPep':>9}", flush=True)
    print("-" * 82, flush=True)
    for g in EFFECTOR_GENES:
        idx = g2i.get(g)
        if idx is None:
            out[g] = None
            print(f"{g:<8} | NOT IN PANEL", flush=True)
            continue
        row = {a: float(means[a][idx]) for a in means}
        row["delta_100ng_minus_noPep"] = row["100ng"] - row["noPeptide"]
        out[g] = row
        print(
            f"{g:<8} | {row['noTcells']:8.3f} | {row['Tcellsonly']:8.3f} | {row['noPeptide']:8.3f} | "
            f"{row['1ng']:8.3f} | {row['10ng']:8.3f} | {row['100ng']:8.3f} | {row['delta_100ng_minus_noPep']:+9.3f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--p24-priors-dir", type=Path, default=ROOT / "data/phase24_priors")
    ap.add_argument("--ctx-dir", type=Path, default=ROOT / "data/phase20_context")
    args = ap.parse_args()

    meta0, arr0 = _verify_and_load_bundle("baseline")
    genes = meta0["genes"]
    g2i = {g: i for i, g in enumerate(genes)}

    counts_path = OUT / "GSE185214_scRNAseq_counts.txt.gz"
    meta_path = OUT / "GSE185214_metadata.txt.gz"
    if sha256(counts_path) != meta0["counts_sha256"]:
        raise ValueError("Counts SHA-256 mismatch vs frozen Stage-A metadata")

    obs_logp, obs_cells = load_or_cache_3d_outcomes(meta_path, counts_path, genes)
    neo_keys = [k for k in meta0["keys"] if k in obs_logp]
    tcell_keys = [k for k in ELIGIBLE_TCELL_UNITS if k in obs_logp]
    print(f"\nEligible T-cell 3d units ({len(tcell_keys)}): " + ", ".join(f"{k} (n={obs_cells[k]})" for k in tcell_keys), flush=True)

    all_neo_vecs = [arr0[k + "|own"] for k in neo_keys] + [obs_logp[k] for k in neo_keys]
    g_mask_neo = _prior_gene_mask(genes, args.p16_human_npz, args.lr_human_tsv, np.stack(all_neo_vecs))
    all_t_vecs = [arr0[k + "|own"] for k in tcell_keys] + [obs_logp[k] for k in tcell_keys]
    g_mask_t = _prior_gene_mask(genes, args.p16_human_npz, args.lr_human_tsv, np.stack(all_t_vecs))

    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)

    report: dict = {
        "study": "GSE185214",
        "status": "diagnostic_development_grade",
        "eligible_tcell_units": {k: obs_cells[k] for k in tcell_keys},
        "check_1a_tcell": {},
        "check_1b_neoplastic_attribution": {},
        "check_1c_mask_audit": {},
        "check_1d_gse223987": {},
    }

    for arm_name in ARMS:
        meta, arr = _verify_and_load_bundle(arm_name)
        op = build_arm_operator(arm_name, genes, args.p16_human_npz, args.lr_human_tsv, args.p24_priors_dir)
        lig_idx = op._canonical_ligand_idx

        # --- CHECK 1A: T-cell side 3d effector genes + top shifted canonical ligands ---
        print(f"\n==================== CHECK 1A: T-CELL 3d [{arm_name}] ====================", flush=True)
        eff_rows = {}
        print(f"{'Gene':<8} | {'x_0d':>7} | {'obs_d':>8} | {'obs_pos':>7} | {'pred_2w':>8} | {'pred_1w':>8} | {'2w-1w':>8} | {'sign_ok':>7}", flush=True)
        print("-" * 82, flush=True)
        for g in EFFECTOR_GENES:
            idx = g2i.get(g)
            if idx is None:
                continue
            x0s = [float(arr[k + "|own"][idx]) for k in tcell_keys]
            obs_ds = [float(obs_logp[k][idx] - arr[k + "|own"][idx]) for k in tcell_keys]
            p2s = [float(arr[k + "|two_way"][idx] - arr[k + "|own"][idx]) for k in tcell_keys]
            p1s = [float(arr[k + "|one_way"][idx] - arr[k + "|own"][idx]) for k in tcell_keys]
            d21 = [a - b for a, b in zip(p2s, p1s)]
            pos_cnt = sum(1 for v in obs_ds if v > 0.0)
            sgn_ok = sum(1 for o, p in zip(obs_ds, p2s) if o != 0.0 and np.sign(o) == np.sign(p))
            eff_rows[g] = {
                "mean_x0": float(np.mean(x0s)),
                "mean_obs_d": float(np.mean(obs_ds)),
                "obs_pos_units": f"{pos_cnt}/{len(tcell_keys)}",
                "per_unit_obs_d": {k: v for k, v in zip(tcell_keys, obs_ds)},
                "mean_pred_2w": float(np.mean(p2s)),
                "mean_pred_1w": float(np.mean(p1s)),
                "mean_2w_minus_1w": float(np.mean(d21)),
                "sign_match_2w": f"{sgn_ok}/{len(tcell_keys)}",
            }
            print(
                f"{g:<8} | {np.mean(x0s):7.3f} | {np.mean(obs_ds):+8.3f} | {pos_cnt}/{len(tcell_keys):<5} | "
                f"{np.mean(p2s):+8.4f} | {np.mean(p1s):+8.4f} | {np.mean(d21):+8.4f} | {sgn_ok}/{len(tcell_keys)}",
                flush=True,
            )

        # Top-12 canonical CytoSig ligands shifted by two_way on T cells (mean |y2 - own| across 4 units)
        lig_shifts = []
        for li in lig_idx:
            g = genes[li]
            obs_ds = [float(obs_logp[k][li] - arr[k + "|own"][li]) for k in tcell_keys]
            p2s = [float(arr[k + "|two_way"][li] - arr[k + "|own"][li]) for k in tcell_keys]
            p1s = [float(arr[k + "|one_way"][li] - arr[k + "|own"][li]) for k in tcell_keys]
            m_abs_p2 = float(np.mean(np.abs(p2s)))
            m_abs_21 = float(np.mean(np.abs(np.array(p2s) - np.array(p1s))))
            m_p2 = float(np.mean(p2s))
            m_obs = float(np.mean(obs_ds))
            lig_shifts.append({
                "gene": g,
                "mean_abs_pred_2w": m_abs_p2,
                "mean_abs_2w_minus_1w": m_abs_21,
                "mean_pred_2w": m_p2,
                "mean_pred_1w": float(np.mean(p1s)),
                "mean_obs_d": m_obs,
                "sign_agree": bool(m_p2 != 0.0 and m_obs != 0.0 and np.sign(m_p2) == np.sign(m_obs)),
            })
        lig_shifts.sort(key=lambda r: -r["mean_abs_pred_2w"])
        top12_ligs = lig_shifts[:12]
        n_top12_agree = sum(1 for r in top12_ligs if r["sign_agree"])
        print(f"\nTop-12 canonical ligands shifted by two_way on T cells (sign_agree={n_top12_agree}/12):", flush=True)
        print(f"{'Ligand':<10} | {'mean pred_2w':>12} | {'mean pred_1w':>12} | {'mean obs_d':>10} | {'agree':>5}", flush=True)
        for r in top12_ligs:
            print(
                f"{r['gene']:<10} | {r['mean_pred_2w']:+12.4f} | {r['mean_pred_1w']:+12.4f} | "
                f"{r['mean_obs_d']:+10.4f} | {'YES' if r['sign_agree'] else 'NO':>5}",
                flush=True,
            )

        # Compartment-level T-cell scores
        tcell_comp = {}
        for k in tcell_keys:
            _, pat, ca, _ = k.split("|")
            own_t = arr[k + "|own"]
            own_neo = arr[f"Neoplastic|{pat}|{ca}|3d|own"]
            obs_d = obs_logp[k] - own_t
            ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
            agg_t0 = op.aggregate_messages(np.stack([own_t, own_neo]), two, edge_context=ctx)[0]
            am_t = g_mask_t & (np.abs(agg_t0) > 0.0)
            preds_t = {
                "two_way": arr[k + "|two_way"] - own_t,
                "one_way": arr[k + "|one_way"] - own_t,
                "uncoupled": np.zeros_like(own_t),
            }
            tcell_comp[k] = {
                "n_active_resp_t0": int(am_t.sum()),
                "full_G": {m: _metrics(pd, obs_d, g_mask_t) for m, pd in preds_t.items()},
                "active_resp": {m: _metrics(pd, obs_d, am_t) for m, pd in preds_t.items()},
                "top500": {m: _top500_metrics(pd, obs_d, g_mask_t) for m, pd in preds_t.items()},
            }

        report["check_1a_tcell"][arm_name] = {
            "effector_genes": eff_rows,
            "top12_shifted_ligands": top12_ligs,
            "top12_shifted_ligands_sign_agree": f"{n_top12_agree}/12",
            "compartment_metrics": tcell_comp,
        }

        # --- CHECK 1B: Neoplastic two_way - one_way error attribution ---
        cog_keys = [k for k in neo_keys if "|2173|" in k or "|806|" in k]
        cyto_shift_accum = np.zeros(len(op.priors.cytokines), dtype=np.float64)
        top20_wrong_fracs = []
        top_neo_gene_counts: dict[str, list[tuple[float, float]]] = {}
        for k in cog_keys:
            _, pat, ca, _ = k.split("|")
            own_neo = arr[k + "|own"]
            own_t = arr[f"Tcell|{pat}|{ca}|3d|own"]
            y2_t = arr[f"Tcell|{pat}|{ca}|3d|two_way"]
            act0 = op.cytokine_activity(own_neo, own_t)
            act_end = op.cytokine_activity(own_neo, y2_t)
            cyto_shift_accum += (act_end - act0)

            d21_neo = arr[k + "|two_way"] - arr[k + "|one_way"]
            obs_d_neo = obs_logp[k] - own_neo
            top20 = np.argsort(-np.abs(d21_neo))[:20]
            nz_top = [i for i in top20 if np.abs(d21_neo[i]) > 1e-12 and obs_d_neo[i] != 0.0]
            if nz_top:
                wrong = sum(1 for i in nz_top if np.sign(d21_neo[i]) != np.sign(obs_d_neo[i]))
                top20_wrong_fracs.append(wrong / len(nz_top))
                for i in nz_top[:5]:
                    top_neo_gene_counts.setdefault(genes[i], []).append((float(d21_neo[i]), float(obs_d_neo[i])))

        cyto_shift_mean = cyto_shift_accum / float(len(cog_keys))
        top_cyto_idx = np.argsort(-np.abs(cyto_shift_mean))[:10]
        top_cyto_shifts = [
            {"cytokine": op.priors.cytokines[i], "mean_act_shift_T_to_Neo": float(cyto_shift_mean[i])}
            for i in top_cyto_idx
            if abs(cyto_shift_mean[i]) > 1e-12
        ]
        mean_wrong = float(np.mean(top20_wrong_fracs)) if top20_wrong_fracs else 0.0
        top_neo_summary = sorted(
            [
                {
                    "gene": g,
                    "n_units_in_top5": len(vals),
                    "mean_2w_minus_1w": float(np.mean([v[0] for v in vals])),
                    "mean_obs_d": float(np.mean([v[1] for v in vals])),
                }
                for g, vals in top_neo_gene_counts.items()
            ],
            key=lambda r: (-r["n_units_in_top5"], -abs(r["mean_2w_minus_1w"])),
        )[:10]

        print(f"\n--- CHECK 1B: NEOPLASTIC 2w-1w ATTRIBUTION [{arm_name}] ---", flush=True)
        print(f"  Mean fraction of top-20 |y2-y1| Neoplastic shifts with WRONG sign vs obs_d: {mean_wrong:.3f}", flush=True)
        print("  Top T->Neo cytokine activity shifts (act(Neo, y2_T) - act(Neo, own_T)):", flush=True)
        for c in top_cyto_shifts[:8]:
            print(f"    {c['cytokine']:<12}: {c['mean_act_shift_T_to_Neo']:+.5f}", flush=True)
        print("  Most frequent top-5 shifted Neoplastic genes (y2 - y1 vs obs_d):", flush=True)
        for r in top_neo_summary[:8]:
            print(f"    {r['gene']:<10} (n={r['n_units_in_top5']:2d}): 2w-1w={r['mean_2w_minus_1w']:+.5f} | obs_d={r['mean_obs_d']:+.4f}", flush=True)

        report["check_1b_neoplastic_attribution"][arm_name] = {
            "mean_top20_wrong_sign_frac": mean_wrong,
            "top_cytokine_act_shifts_T_to_Neo": top_cyto_shifts,
            "top_shifted_neoplastic_genes": top_neo_summary,
        }

        # --- CHECK 1C: Exact Prereg Active-Responder Mask (|agg| > 0) vs Stage-B (1e-4) ---
        decay = float(np.exp(-meta["hours_3d"] / meta["tau_hours"]))
        beta_eff = 0.017 * (1.0 - decay)
        masks_stage_b: dict[str, np.ndarray] = {}
        masks_t0: dict[str, np.ndarray] = {}
        masks_roll: dict[str, np.ndarray] = {}
        for k in neo_keys:
            _, pat, ca, _ = k.split("|")
            own_neo = arr[k + "|own"]
            other_t = arr[f"Tcell|{pat}|{ca}|3d|own"]
            pure_cb = (1.0 - beta_eff) * own_neo
            masks_stage_b[k] = g_mask_neo & (
                (np.abs(arr[k + "|one_way"] - pure_cb) > 1e-4) | (np.abs(arr[k + "|two_way"] - pure_cb) > 1e-4)
            )
            is_cog = ca in ("2173", "806")
            ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones * (1.0 if is_cog else COGNATE_NONCOGNATE))
            m_t0, m_roll = compute_exact_agg_masks(op, own_neo, other_t, ctx, g_mask_neo)
            masks_t0[k] = m_t0
            masks_roll[k] = m_roll

        res_sb = evaluate_gate_for_mask(neo_keys, arr, obs_logp, meta["stage_a_identifiability_3d"], g_mask_neo, masks_stage_b)
        res_t0 = evaluate_gate_for_mask(neo_keys, arr, obs_logp, meta["stage_a_identifiability_3d"], g_mask_neo, masks_t0)
        res_rl = evaluate_gate_for_mask(neo_keys, arr, obs_logp, meta["stage_a_identifiability_3d"], g_mask_neo, masks_roll)
        report["check_1c_mask_audit"][arm_name] = {
            "stage_b_approx_1e4": res_sb,
            "exact_agg_t0": res_t0,
            "exact_agg_rollout": res_rl,
        }

    print("\n==================== CHECK 1C: EXACT |agg|>0 MASK AUDIT ====================", flush=True)
    for arm_name in ARMS:
        print(f"\n[{arm_name}]", flush=True)
        for label, d in report["check_1c_mask_audit"][arm_name].items():
            print(
                f"  {label:<20s} | verdict={d['verdict']:<12s} | n_act_cog={d['n_act_cog_min_max']} "
                f"cd19={d['n_act_cd19_min_max']} | 2>1={d['act_2gt1_units']} (pat {d['act_2gt1_patients']}) "
                f"med={d['med_act_2_minus_1']:+.5f} | DiD={d['did_patients']} | "
                f"swap_act={d['swap_act_units']} (pat {d['swap_act_patients']}) | mean_sp={d['mean_sp_active']:.4f}",
                flush=True,
            )

    report["check_1d_gse223987"] = check_gse223987_effector_signal(args.ctx_dir)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved full Phase 24 verification diagnostic to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

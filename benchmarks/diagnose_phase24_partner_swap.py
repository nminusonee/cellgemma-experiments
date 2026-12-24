"""Phase 24 diagnostic:
1. Diagnose why 23a loses to cross-timepoint partner_swap on GSE135382 20h (DC & T):
   inspect sender ligand differences (20h matched vs 48h swap), cytokine activities,
   and per-gene contributions to Spearman / MAE.
2. Evaluate two focused zero-fit fixes (strictly derived from existing 22b, 23a, 23b priors):
   - Fix 1 (24a_nn_sign_purified): Drop all unsigned +1.0 fallback entries from NicheNet v2
     (keep ONLY OmniPath- or CytokineDict-signed entries) + optional top-k per cytokine.
   - Fix 2 (24b_dict_omni_agree): Restrict ligand induction to edges where experimental 23a
     and mechanistic 22b AGREE in sign (zero-fit intersection).

Caches GSE135382 mono/outcome pseudobulks locally (gitignored) so subsequent runs take <5s.
Zero-GPU. Exploratory diagnostic on GSE135382 only (GSE185214 remains untouched).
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


def _load_or_build_cache(cache_path: Path, p16_m: Path, lr_m: Path):
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            genes = [str(g) for g in z["genes"]]
            g_mask = np.asarray(z["g_mask"], dtype=bool)
            meta = json.loads(str(z["meta"]))
            mono_logp = {tuple(k.split("|")): z["m|" + k] for k in meta["mono_keys"]}
            obs_logp = {tuple(k.split("|")): z["o|" + k] for k in meta["obs_keys"]}
        return genes, mono_logp, obs_logp, g_mask

    genes, mono_pb, _, _, _ = load_mouse_mono()
    obs_logp, _ = load_mouse_outcomes(genes)
    mono_units = sorted(mono_pb)
    mono_logp = dict(zip(mono_units, transform_log1p(np.stack([mono_pb[u] for u in mono_units]), "counts")))
    all_vecs = list(mono_logp.values()) + list(obs_logp.values())
    g_mask = _prior_gene_mask(genes, p16_m, lr_m, np.stack(all_vecs))

    mono_keys = ["|".join(u) for u in sorted(mono_logp)]
    obs_keys = ["|".join(u) for u in sorted(obs_logp)]
    arrays = {
        "genes": np.asarray(genes, dtype=str),
        "g_mask": g_mask,
        "meta": json.dumps({"mono_keys": mono_keys, "obs_keys": obs_keys}),
    }
    for k in mono_keys:
        arrays["m|" + k] = mono_logp[tuple(k.split("|"))]
    for k in obs_keys:
        arrays["o|" + k] = obs_logp[tuple(k.split("|"))]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    return genes, mono_logp, obs_logp, g_mask


def _sp(p: np.ndarray, o: np.ndarray) -> float | None:
    if p.size == 0 or np.all(p == p[0]) or np.all(o == o[0]):
        return None
    r = float(spearmanr(p, o).statistic)
    return r if np.isfinite(r) else None


def _scale_match(raw_mat: np.ndarray, target_norm: float) -> np.ndarray:
    out = np.zeros_like(raw_mat, dtype=np.float64)
    for c_i in range(raw_mat.shape[1]):
        nrm = float(np.linalg.norm(raw_mat[:, c_i]))
        if nrm > 1e-12:
            out[:, c_i] = raw_mat[:, c_i] * (target_norm / nrm)
    return out


def _eval_arm(
    label: str,
    priors_base: CytoSigPriors,
    lig_idx: np.ndarray,
    lig_mat: np.ndarray | None,
    lig_mode: str,
    mono_logp: dict,
    obs_logp: dict,
    g_mask: np.ndarray,
    groups: list[tuple[str, str]],
) -> dict:
    priors = replace(
        priors_base,
        ligand_induction_gene_idx=lig_idx if lig_mat is not None else None,
        ligand_induction_matrix=lig_mat,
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
    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    tau_h = 12.0

    rhos = {}
    units = {}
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
                    )

                end2 = _run(other, two)
                y2 = end2[0]
                y1 = _run(other, one)[0]
                ys = _run(swap_other, two)[0]
                obs_d = obs_logp[(recv, t, r, cond)] - own

                agg1 = op.aggregate_messages(np.stack([own, other]), one, edge_context=ctx)[0]
                agg2 = op.aggregate_messages(end2, two, edge_context=ctx)[0]
                act_mask = g_mask & ((np.abs(agg1) > 0.0) | (np.abs(agg2) > 0.0))

                k = f"{recv}|{t}|{r}|{cond}"
                if not tw:
                    rho = op.estimate_intercellular_loop_gain(np.stack([own, other]), two, edge_context=ctx)
                    rhos[f"{t}|{r}|{recv}"] = float(rho)

                # top500 within G
                o_g = obs_d[g_mask]
                top_idx = np.argsort(-np.abs(o_g))[:500]

                def _m(pred_d: np.ndarray) -> dict:
                    pg = pred_d[g_mask]
                    return {
                        "full_G_sp": _sp(pg, o_g),
                        "full_G_mae": float(np.mean(np.abs(pg - o_g))),
                        "act_sp": _sp(pred_d[act_mask], obs_d[act_mask]),
                        "act_mae": float(np.mean(np.abs(pred_d[act_mask] - obs_d[act_mask]))) if np.any(act_mask) else None,
                        "top500_sp": _sp(pg[top_idx], o_g[top_idx]),
                        "top500_mae": float(np.mean(np.abs(pg[top_idx] - o_g[top_idx]))),
                    }

                units[k] = {
                    "n_act": int(act_mask.sum()),
                    "max_2_1": float(np.max(np.abs(y2 - y1))),
                    "two": _m(y2 - own),
                    "one": _m(y1 - own),
                    "swap": _m(ys - own),
                }

    rho_by_t = {
        tp: max(v for k, v in rhos.items() if k.startswith(tp + "|"))
        for tp in ("3h", "20h", "48h")
    }
    contractive_all = all(v < 1.0 for v in rho_by_t.values())

    print(
        f"\n=== [{label}] rho(3h={rho_by_t['3h']:.4f}, 20h={rho_by_t['20h']:.4f}, 48h={rho_by_t['48h']:.4f}) contractive={contractive_all} ===",
        flush=True,
    )
    for view in ("full_G_sp", "act_sp", "top500_sp"):
        line_parts = []
        for recv in ("DC", "T"):
            u1 = units[f"{recv}|20h|1|coculture"]
            u2 = units[f"{recv}|20h|2|coculture"]
            ut = units[f"{recv}|20h|2|transwell"]
            w21 = sum(1 for u in (u1, u2) if u["two"][view] is not None and u["one"][view] is not None and u["two"][view] > u["one"][view])
            w2s = sum(1 for u in (u1, u2) if u["two"][view] is not None and u["swap"][view] is not None and u["two"][view] > u["swap"][view])
            ac = (u2["two"][view] - u2["one"][view]) if (u2["two"][view] is not None and u2["one"][view] is not None) else None
            at = (ut["two"][view] - ut["one"][view]) if (ut["two"][view] is not None and ut["one"][view] is not None) else None
            cgt = bool(ac is not None and at is not None and ac > at)
            sp2 = [round(u["two"][view], 4) if u["two"][view] is not None else None for u in (u1, u2)]
            sps = [round(u["swap"][view], 4) if u["swap"][view] is not None else None for u in (u1, u2)]
            line_parts.append(f"{recv}: 2>1={w21}/2 2>sw={w2s}/2 co>tw={cgt} (two={sp2} sw={sps})")
        print(f"  {view:10s} | " + " || ".join(line_parts), flush=True)

    return {"rho_by_t": rho_by_t, "contractive_all": contractive_all, "units": units}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--priors-dir", type=Path, required=True)
    ap.add_argument("--p23-priors-dir", type=Path, default=REPO / "benchmarks/data/phase23_priors")
    ap.add_argument("--cache-npz", type=Path, default=REPO / "benchmarks/data/phase23_audit/gse135382_cache.npz")
    args = ap.parse_args()

    lr_m = args.priors_dir / "omnipath_lr_mouse.tsv"
    sig_m = args.priors_dir / "omnipath_sig_mouse.tsv"
    grn_m = args.priors_dir / "omnipath_grn_mouse.tsv"
    p23a_m = args.p23_priors_dir / "ligand_induction_23a_cytokine_dict_mouse.npz"
    p23b_m = args.p23_priors_dir / "ligand_induction_23b_nichenet_v2_mouse.npz"

    print("Loading/caching GSE135382 pseudobulks ...", flush=True)
    genes, mono_logp, obs_logp, g_mask = _load_or_build_cache(args.cache_npz, args.p16_mouse_npz, lr_m)
    groups = sorted(
        {(t, r) for (_, t, r) in mono_logp if ("DC", t, r) in mono_logp and ("T", t, r) in mono_logp},
        key=lambda tr: (float(tr[0][:-1]), int(tr[1])),
    )

    priors_base = CytoSigPriors.from_npz(genes, args.p16_mouse_npz, lr_m)
    lig_idx, omni_mat = CytoSigPriors.build_ligand_induction_prior(
        genes, priors_base.cytokines, priors_base.cytokine_lr_edges,
        priors_base.response_matrix, lr_m, sig_m, grn_m,
        gene_confidence=priors_base.gene_confidence,
    )
    resp_lig = priors_base.response_matrix[lig_idx]
    if priors_base.gene_confidence is not None:
        resp_lig = resp_lig * priors_base.gene_confidence[lig_idx][:, None]
    col_norms = np.linalg.norm(resp_lig, axis=0)
    target_norm = float(np.median(col_norms[col_norms > 1e-12]))

    # Load raw 23a and 23b matrices aligned to lig_idx & priors_base.cytokines
    def _load_raw(npz_p: Path) -> np.ndarray:
        with np.load(npz_p, allow_pickle=False) as d:
            sl = {str(g).strip().upper(): i for i, g in enumerate(d["ligand_symbols"])}
            sc = {str(c).strip(): j for j, c in enumerate(d["cytokines"])}
            sm = np.asarray(d["ligand_induction_matrix"], dtype=np.float64)
        out = np.zeros((lig_idx.size, len(priors_base.cytokines)), dtype=np.float64)
        for c_i, c_name in enumerate(priors_base.cytokines):
            j = sc.get(c_name)
            if j is None:
                continue
            for pos, gi in enumerate(lig_idx.tolist()):
                i = sl.get(genes[gi].upper())
                if i is not None:
                    out[pos, c_i] = sm[i, j]
        return out

    raw_23a = _load_raw(p23a_m)
    raw_23b = _load_raw(p23b_m)

    # ------------------------------------------------------------------
    # DIAGNOSTIC 3: Why does partner_swap beat two_way on GSE135382 20h?
    # ------------------------------------------------------------------
    print("\n" + "=" * 80 + "\nDIAGNOSTIC 3: 20h MATCHED vs 48h SWAP SENDER (23a_cytokine_dict)\n" + "=" * 80, flush=True)
    priors_23a = replace(
        priors_base,
        ligand_induction_gene_idx=lig_idx,
        ligand_induction_matrix=_scale_match(raw_23a, target_norm),
    )
    cfg_23a = replace(
        PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
        dynamics_mode="equilibrium_etd",
        normalize_scale=True,
        step_scale=priors_base.alpha_cal if priors_base.alpha_cal is not None else 1.0,
        competition_power=priors_base.competition_power if priors_base.competition_power is not None else 1,
        ligand_induction_mode="cytokine_dict_ligands",
    )
    op_23a = PairwiseCytoSigOperator(priors_23a, cfg_23a)
    for recv, send in (("DC", "T"), ("T", "DC")):
        for rep in ("1", "2"):
            own = mono_logp[(recv, "20h", rep)]
            other = mono_logp[(send, "20h", rep)]
            swap_other = mono_logp[(send, "48h", "1")]
            act_real = op_23a.cytokine_activity(own, other)
            act_swap = op_23a.cytokine_activity(own, swap_other)
            diff_act = act_swap - act_real
            top_c = np.argsort(-np.abs(diff_act))[:6]
            c_str = ", ".join(
                f"{priors_base.cytokines[i]}:{act_real[i]:.3f}->{act_swap[i]:.3f}({diff_act[i]:+.3f})"
                for i in top_c if abs(diff_act[i]) > 1e-4
            )
            # Also check which ligands differ most between 20h and 48h sender
            lig_diff = swap_other[lig_idx] - other[lig_idx]
            top_l = np.argsort(-np.abs(lig_diff))[:5]
            l_str = ", ".join(
                f"{genes[lig_idx[i]]}:{other[lig_idx[i]]:.2f}->{swap_other[lig_idx[i]]:.2f}({lig_diff[i]:+.2f})"
                for i in top_l if abs(lig_diff[i]) > 0.1
            )
            print(f"  {recv}|20h|{rep} (sender={send} 20h vs 48h):", flush=True)
            print(f"    total_act: real={act_real.sum():.4f} vs swap={act_swap.sum():.4f} | top dAct: {c_str}", flush=True)
            print(f"    top dLig(sender): {l_str}", flush=True)

    # ------------------------------------------------------------------
    # EVALUATE FIX 1 (Sign-purified / sparse NicheNet v2) & FIX 2 (23a ∩ 22b)
    # ------------------------------------------------------------------
    signed_mask = (np.abs(omni_mat) > 1e-12) | (np.abs(raw_23a) > 1e-12)
    nn_purified = np.where(signed_mask, raw_23b, 0.0)
    print(
        f"\n[Fix 1 stats] 23b nz={int((np.abs(raw_23b) > 1e-12).sum())} -> sign_purified nz={int((np.abs(nn_purified) > 1e-12).sum())} "
        f"(+{int((nn_purified > 1e-12).sum())}/-{int((nn_purified < -1e-12).sum())})",
        flush=True,
    )

    # Also top-k=5 per cytokine of sign-purified NicheNet v2
    nn_purified_top5 = np.zeros_like(nn_purified)
    for c_i in range(nn_purified.shape[1]):
        col = nn_purified[:, c_i]
        nz_i = np.where(np.abs(col) > 1e-12)[0]
        if nz_i.size > 0:
            keep_i = nz_i[np.argsort(-np.abs(col[nz_i]))[:5]]
            nn_purified_top5[keep_i, c_i] = col[keep_i]

    # Fix 2: 23a ∩ 22b sign-agreement intersection
    agree_mask = (np.abs(raw_23a) > 1e-12) & (np.abs(omni_mat) > 1e-12) & (np.sign(raw_23a) == np.sign(omni_mat))
    dict_omni_agree = np.where(agree_mask, raw_23a, 0.0)
    print(
        f"[Fix 2 stats] 23a nz={int((np.abs(raw_23a) > 1e-12).sum())} -> 23a∩22b sign-agree nz={int(agree_mask.sum())} "
        f"(+{int((dict_omni_agree > 1e-12).sum())}/-{int((dict_omni_agree < -1e-12).sum())}, cols={int(np.any(agree_mask, axis=0).sum())})",
        flush=True,
    )

    # Also damped 23a (0.25x s_R) as a reference point for spectral damping
    dict_damped = 0.25 * _scale_match(raw_23a, target_norm)

    results = {}
    for name, mat, mode in (
        ("22b_omnipath_grn", omni_mat, "omnipath_grn_ligands"),
        ("23a_cytokine_dict", _scale_match(raw_23a, target_norm), "cytokine_dict_ligands"),
        ("fix1_nn_sign_purified", _scale_match(nn_purified, target_norm), "nichenet_v2_ligands"),
        ("fix1b_nn_purified_top5", _scale_match(nn_purified_top5, target_norm), "nichenet_v2_ligands"),
        ("fix2_23a_22b_sign_agree", _scale_match(dict_omni_agree, target_norm), "cytokine_dict_ligands"),
        ("fix2b_23a_damped_0.25", dict_damped, "cytokine_dict_ligands"),
    ):
        results[name] = _eval_arm(name, priors_base, lig_idx, mat, mode, mono_logp, obs_logp, g_mask, groups)

    out_p = REPO / "benchmarks/data/phase23_audit/phase24_diag_fixes.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 24 diagnostic to {out_p}", flush=True)


if __name__ == "__main__":
    main()

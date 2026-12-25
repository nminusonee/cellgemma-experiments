"""Phase 26 Prospective Holdout 1 (GSE205864): Single-Shot Stage-B Reveal Scorer.

Verifies exact SHA-256 digests of frozen Stage-A bundles against
benchmarks/phase26_frozen/gse205864_stage_a_manifest.json BEFORE reading any co-culture
outcome columns, then scores all pre-registered Q1-Q4 + safety guardrail gates from
PHASE26_PREREG.md Section 3.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.lab_utility import (
    check_safety_guardrails,
    compute_signal_delta,
    load_progeny,
    score_q1,
    score_q2,
    score_q3b_ddx,
    score_q4_feedback_lift,
)

RAW_CSV = REPO / "benchmarks" / "data" / "phase26_holdouts" / "raw" / "GSE205864_Analyzed._2a.csv.gz"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase26_frozen"
MANIFEST_PATH = REPO / "benchmarks" / "phase26_frozen" / "gse205864_stage_a_manifest.json"
OUT_JSON = REPO / "benchmarks" / "data" / "phase26_audit" / "gse205864_stage_b_reveal.json"

OUTCOME_ARMS: dict[str, tuple[str, str]] = {
    "B16_CD8--B16": ("B16", "immune_target_2way"),
    "B16_CD8--CD8": ("CD8", "immune_target_2way"),
    "DRG_CD8--CD8": ("CD8", "noncognate_neuro_immune"),
    "DRG_CD8--DRG": ("DRG", "noncognate_neuro_immune"),
    "DRG_B16--B16": ("B16", "non_immune_zero_leak"),
    "DRG_B16_CD8--B16": ("B16", "triculture_3way"),
    "DRG_B16_CD8--CD8": ("CD8", "triculture_3way"),
    "DRG_B16_CD8--DRG": ("DRG", "triculture_3way"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_and_load_bundles() -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if sha256(RAW_CSV) != manifest["raw_sha256"]:
        raise RuntimeError("RAW GSE205864 CSV SHA-256 mismatch vs Stage-A manifest!")
    bundles: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, binfo in manifest["bundles"].items():
        npz_path = BUNDLE_DIR / binfo["npz"]
        actual = sha256(npz_path)
        if actual != binfo["sha256"]:
            raise RuntimeError(f"Frozen Stage-A bundle {arm_name} SHA-256 mismatch: {actual} != {binfo['sha256']}")
        with np.load(npz_path, allow_pickle=False) as z:
            bundles[arm_name] = {k: np.asarray(z[k]) for k in z.files}
    print(f"Verified Stage-A SHA-256 digests for {list(bundles.keys())} (OK).", flush=True)
    return manifest, bundles


def load_outcomes_aligned(csv_gz: Path, genes: list[str]) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Load all co-culture outcome replicates aligned exactly to Stage-A gene order (log1p TPM)."""
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        gene_col = 0
        for idx, h in enumerate(header):
            if h.strip().strip('"').lower() in ("gene", "gene_name", "genesymbol", "gene_symbol", "symbol"):
                gene_col = idx
                break

        arm_cols: dict[str, list[tuple[int, str]]] = {a: [] for a in OUTCOME_ARMS}
        for idx, h in enumerate(header):
            if idx == gene_col:
                continue
            hs = h.strip().strip('"')
            norm = re.sub(r"[^A-Za-z0-9]+", "_", hs).strip("_").upper()
            for arm_key in sorted(OUTCOME_ARMS.keys(), key=len, reverse=True):
                arm_norm = re.sub(r"[^A-Za-z0-9]+", "_", arm_key).strip("_").upper()
                if norm.startswith(arm_norm + "_REP") or norm == arm_norm:
                    arm_cols[arm_key].append((idx, hs))
                    break

        all_cols: list[tuple[str, int, str]] = []
        for arm_key, cols in arm_cols.items():
            print(f"  Stage-B OUTCOME {arm_key:18s} ({len(cols)} reps): {[c[1] for c in cols]}", flush=True)
            for idx, name in cols:
                all_cols.append((arm_key, idx, name))

        col_indices = [idx for _, idx, _ in all_cols]
        max_col = max(max(col_indices), gene_col)
        gene_acc: dict[str, list[np.ndarray]] = {}
        for row in reader:
            if len(row) <= max_col:
                continue
            g = row[gene_col].strip().strip('"').upper()
            if g not in g2i:
                continue
            vals = np.array(
                [float(row[i].strip()) if row[i].strip() not in ("", "NA", "NaN") else 0.0 for i in col_indices],
                dtype=np.float64,
            )
            gene_acc.setdefault(g, []).append(vals)

    mat = np.zeros((len(all_cols), len(genes)), dtype=np.float64)
    for g, vecs in gene_acc.items():
        gi = g2i[g]
        mean_v = vecs[0] if len(vecs) == 1 else np.mean(np.stack(vecs, axis=0), axis=0)
        mat[:, gi] = np.log1p(np.maximum(mean_v, 0.0))

    out: dict[str, list[tuple[str, np.ndarray]]] = {a: [] for a in OUTCOME_ARMS}
    for pos, (arm_key, _, cname) in enumerate(all_cols):
        out[arm_key].append((cname, mat[pos]))
    return out


def _avg_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    keys = list(items[0].keys())
    return {k: float(np.mean([it[k] for it in items])) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    args = ap.parse_args()

    manifest, bundles = verify_and_load_bundles()
    genes = [str(g) for g in bundles["p26_baseline"]["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    progeny = load_progeny(args.progeny_tsv)
    n_perm = len(manifest["perm_seeds"])

    outcomes = load_outcomes_aligned(RAW_CSV, genes)

    reveal: dict[str, Any] = {
        "phase": "26",
        "study": "GSE205864",
        "arms": {},
    }

    for arm_name, arr in bundles.items():
        max_rho = float(manifest["bundles"][arm_name]["max_rho"])
        drg_b16_leak = float(manifest["bundles"][arm_name]["drg_b16_max_abs_diff_vs_baseline"])
        arm_rep: dict[str, Any] = {
            "max_rho": max_rho,
            "drg_b16_leak_vs_baseline": drg_b16_leak,
            "groups": {},
            "q3b_ddx": {},
            "verdict_gates": {},
        }

        for grp_key, (pop, role) in OUTCOME_ARMS.items():
            reps = outcomes[grp_key]
            if not reps:
                continue
            own = arr[f"own|{pop}"]
            p_two = arr[f"{grp_key}|two_way"]
            p_one = arr[f"{grp_key}|one_way"]
            p_cb = arr[f"{grp_key}|cb_only"]
            has_swap = f"{grp_key}|partner_swap" in arr
            has_perm = f"{grp_key}|perm_0" in arr

            per_model: dict[str, list[dict[str, float]]] = {"cb_only": [], "one_way": [], "two_way": []}
            if has_swap:
                per_model["partner_swap"] = []
            if has_perm:
                per_model["perm_mean"] = []
            guards = []

            for rep_name, obs in reps:
                obs_d = obs - own
                for m_name, pv in (("cb_only", p_cb), ("one_way", p_one), ("two_way", p_two)):
                    sd = compute_signal_delta(pv, p_cb)
                    u = score_q1(sd, obs_d)
                    u.update(score_q2(sd, obs_d, g2i, progeny))
                    per_model[m_name].append(u)
                if has_swap:
                    sd = compute_signal_delta(arr[f"{grp_key}|partner_swap"], p_cb)
                    u = score_q1(sd, obs_d)
                    u.update(score_q2(sd, obs_d, g2i, progeny))
                    per_model["partner_swap"].append(u)
                if has_perm:
                    p_runs = []
                    for pi in range(n_perm):
                        sd = compute_signal_delta(arr[f"{grp_key}|perm_{pi}"], p_cb)
                        u = score_q1(sd, obs_d)
                        u.update(score_q2(sd, obs_d, g2i, progeny))
                        p_runs.append(u)
                    per_model["perm_mean"].append(_avg_dicts(p_runs))

                guards.append(
                    check_safety_guardrails(
                        p_two,
                        p_cb,
                        obs,
                        own,
                        max_rho=max_rho,
                        non_tcell_max_abs_diff=drg_b16_leak if role == "non_immune_zero_leak" else None,
                    )
                )

            grp_summary = {
                "role": role,
                "n_reps": len(reps),
                "models": {m: _avg_dicts(v) for m, v in per_model.items()},
                "q4_two_vs_one": score_q4_feedback_lift(per_model["two_way"], per_model["one_way"]),
                "guardrails_two_way": {
                    "top500_mae_pred": float(np.mean([g["top500_mae_pred"] for g in guards])),
                    "top500_mae_cb": float(np.mean([g["top500_mae_cb"] for g in guards])),
                    "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in guards])),
                    "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in guards])),
                    "top500_ok": bool(np.mean([g["top500_delta_vs_cb"] for g in guards]) <= 1e-12),
                    "non_blowup_ok": bool(np.mean([g["full_mae_ratio"] for g in guards]) <= 1.02 + 1e-12),
                    "all_reps_pass": bool(all(g["all_guardrails_pass"] for g in guards)),
                },
            }

            # Sensitivity excluding rep4 for DRG_B16_CD8--B16 per PHASE26_PREREG.md Section 3
            if grp_key == "DRG_B16_CD8--B16":
                sub_idx = [i for i, (rn, _) in enumerate(reps) if "rep4" not in rn.lower()]
                if sub_idx:
                    grp_summary["sensitivity_excl_rep4_two_way"] = _avg_dicts([per_model["two_way"][i] for i in sub_idx])

            arm_rep["groups"][grp_key] = grp_summary

        # Q3b Delta-Delta-x contrasts
        def _mean_obs(k: str) -> np.ndarray:
            return np.mean([v for _, v in outcomes[k]], axis=0)

        ddx_specs = [
            ("CD8:B16_CD8-DRG_CD8", "B16_CD8--CD8", "DRG_CD8--CD8", "CD8"),
            ("B16:B16_CD8-DRG_B16", "B16_CD8--B16", "DRG_B16--B16", "B16"),
            ("B16:3way-2way", "DRG_B16_CD8--B16", "B16_CD8--B16", "B16"),
            ("CD8:3way-2way", "DRG_B16_CD8--CD8", "B16_CD8--CD8", "CD8"),
        ]
        for label, hi_k, lo_k, pop in ddx_specs:
            own = arr[f"own|{pop}"]
            obs_hi = _mean_obs(hi_k) - own
            obs_lo = _mean_obs(lo_k) - own
            arm_rep["q3b_ddx"][label] = {
                m: score_q3b_ddx(arr[f"{hi_k}|{m}"] - own, arr[f"{lo_k}|{m}"] - own, obs_hi, obs_lo, g2i, progeny)
                for m in ("cb_only", "one_way", "two_way")
            }

        reveal["arms"][arm_name] = arm_rep

    # Evaluate pre-registered Phase 26 gates for p26_canon and p26_ext_eff vs p26_baseline
    base_rep = reveal["arms"]["p26_baseline"]
    for arm_name in ("p26_canon", "p26_ext_eff"):
        r = reveal["arms"][arm_name]
        b16_2 = r["groups"]["B16_CD8--B16"]["models"]
        cd8_2 = r["groups"]["B16_CD8--CD8"]["models"]
        cd8_base = base_rep["groups"]["B16_CD8--CD8"]["models"]["two_way"]
        ddx_cd8 = r["q3b_ddx"]["CD8:B16_CD8-DRG_CD8"]
        ddx_cd8_base = base_rep["q3b_ddx"]["CD8:B16_CD8-DRG_CD8"]["two_way"]
        ddx_b16 = r["q3b_ddx"]["B16:B16_CD8-DRG_B16"]
        q4_b16 = r["groups"]["B16_CD8--B16"]["q4_two_vs_one"]

        gates = {
            "G1_B16_Q1_triage": bool(
                b16_2["two_way"]["prec_up_20"] >= 0.25
                and b16_2["two_way"]["dir_top20"] >= 0.70
                and b16_2["two_way"]["prec_up_20"] > b16_2["cb_only"]["prec_up_20"]
                and b16_2["two_way"]["prec_up_20"] > b16_2["perm_mean"]["prec_up_20"]
                and b16_2["two_way"]["prec_up_20"] > b16_2["partner_swap"]["prec_up_20"]
                and b16_2["two_way"]["auprc_up"] > b16_2["perm_mean"]["auprc_up"]
                and b16_2["two_way"]["auprc_up"] > b16_2["partner_swap"]["auprc_up"]
            ),
            "G1_CD8_Q1_triage": bool(
                cd8_2["two_way"]["dir_top20"] >= 0.60
                and (
                    (cd8_2["two_way"]["prec_up_20"] > cd8_2["perm_mean"]["prec_up_20"]
                     and cd8_2["two_way"]["prec_up_20"] > cd8_base["prec_up_20"])
                    or (cd8_2["two_way"]["auprc_up"] > cd8_2["perm_mean"]["auprc_up"]
                        and cd8_2["two_way"]["auprc_up"] > cd8_base["auprc_up"])
                )
            ),
            "G2_B16_Q2_pathway": bool(
                b16_2["two_way"]["progeny_sp"] >= 0.30
                and b16_2["two_way"]["progeny_sp"] > b16_2["perm_mean"]["progeny_sp"]
            ),
            "G2_CD8_Q2_effector": bool(
                cd8_2["two_way"]["effector_sign_match"] == 1.0
                and cd8_2["two_way"]["combined_sp"] > cd8_base["combined_sp"]
                and cd8_2["two_way"]["combined_sp"] > cd8_2["perm_mean"]["combined_sp"]
            ),
            "G3b_CD8_ddx": bool(
                ddx_cd8["two_way"]["ddx_effector_sign_match"] == 1.0
                and ddx_cd8["two_way"]["ddx_prec_up_20"] > ddx_cd8["cb_only"]["ddx_prec_up_20"]
                and ddx_cd8["two_way"]["ddx_prec_up_20"] > ddx_cd8_base["ddx_prec_up_20"]
            ),
            "G3b_B16_ddx": bool(
                ddx_b16["two_way"]["ddx_prec_up_20"] > ddx_b16["one_way"]["ddx_prec_up_20"]
                or ddx_b16["two_way"]["ddx_progeny_sp"] > ddx_b16["one_way"]["ddx_progeny_sp"]
            ),
            "G4_B16_feedback_lift": bool(
                q4_b16["lift_prec_up_20"] > 0.0 or q4_b16["lift_auprc_up"] > 0.0 or q4_b16["lift_progeny_sp"] > 0.0
            ),
            "G5_safety_guardrails": bool(
                r["drg_b16_leak_vs_baseline"] < 1e-12
                and r["max_rho"] < 1.0
                and r["groups"]["B16_CD8--B16"]["guardrails_two_way"]["top500_ok"]
                and r["groups"]["B16_CD8--B16"]["guardrails_two_way"]["non_blowup_ok"]
                and r["groups"]["B16_CD8--CD8"]["guardrails_two_way"]["top500_ok"]
                and r["groups"]["B16_CD8--CD8"]["guardrails_two_way"]["non_blowup_ok"]
            ),
        }
        r["verdict_gates"] = gates

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(reveal, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved GSE205864 Stage-B reveal to {OUT_JSON}\n", flush=True)

    for arm_name in ("p26_baseline", "p26_canon", "p26_ext_eff"):
        r = reveal["arms"][arm_name]
        print(f"================ {arm_name} (max_rho={r['max_rho']:.5f}, DRG_B16_leak={r['drg_b16_leak_vs_baseline']:.2e}) ================", flush=True)
        for gk, gd in r["groups"].items():
            m2 = gd["models"]["two_way"]
            m1 = gd["models"]["one_way"]
            mp = gd["models"].get("perm_mean")
            ms = gd["models"].get("partner_swap")
            gr = gd["guardrails_two_way"]
            p_str = f"perm={mp['prec_up_20']:.3f}" if mp else ""
            s_str = f"swap={ms['prec_up_20']:.3f}" if ms else ""
            print(
                f"  {gk:18s} | 2w P@20={m2['prec_up_20']:.3f} ({m2['enr_up_20']:5.1f}x) Dir={m2['dir_top20']:.2f} "
                f"AUPRC={m2['auprc_up']:.3f} PROG={m2['progeny_sp']:+.3f} COMB={m2['combined_sp']:+.3f} EFF={m2['effector_sign_match']:.0f} "
                f"| 1w P@20={m1['prec_up_20']:.3f} PROG={m1['progeny_sp']:+.3f} | {p_str} {s_str} "
                f"| t500_d={gr['top500_delta_vs_cb']:+.4f} ratio={gr['full_mae_ratio']:.4f}",
                flush=True,
            )
        for dk, dm in r["q3b_ddx"].items():
            m2 = dm["two_way"]
            m1 = dm["one_way"]
            print(
                f"  Q3b {dk:20s} | 2w P@20={m2['ddx_prec_up_20']:.3f} ({m2['ddx_enr_up_20']:5.1f}x) "
                f"PROG={m2['ddx_progeny_sp']:+.3f} COMB={m2['ddx_combined_sp']:+.3f} EFF={m2['ddx_effector_sign_match']:.0f} "
                f"| 1w P@20={m1['ddx_prec_up_20']:.3f} PROG={m1['ddx_progeny_sp']:+.3f}",
                flush=True,
            )
        if r["verdict_gates"]:
            passed = sum(1 for v in r["verdict_gates"].values() if v)
            print(f"  PRE-REG GATES ({passed}/{len(r['verdict_gates'])}): {r['verdict_gates']}", flush=True)


if __name__ == "__main__":
    main()

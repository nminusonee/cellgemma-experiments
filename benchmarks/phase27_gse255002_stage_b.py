"""Phase 27 Prospective Holdout 1 (GSE255002): Hardened Single-Shot Stage-B Reveal Scorer.

Verifies the Stage-A manifest SHA-256, raw CSV SHA-256, bundle containment, and NPZ SHA-256
digests via stage_io.verify_stage_b_envelope(...) BEFORE reading any co-culture outcome column.
Loads ONLY the 38 co-culture outcome columns (32 @ 24h + 6 @ 168h) aligned to Stage-A gene order
via stage_io.parse_delimited_sum_duplicates + log1p(TPM), scores all 4 pre-registered primary
gates (G1..G4), secondary p27_tcr_intracellular progeny_sp superiority, exploratory Q3a donor
ranking, and 168h chronic co-culture metrics.

Zero hardcoded local paths; zero PII.
"""
from __future__ import annotations

import argparse
import csv
import gzip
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
    pathway_activity_scores,
    score_q1,
    score_q2,
    score_q3a_ranking,
    score_q3b_ddx,
)
from benchmarks.phase27_gse255002_stage_a import (
    CONSTRUCTS,
    DARIC_168H_DONORS,
    DEFAULT_ENSG2SYM_TSV,
    DONORS,
    DRUGS,
    LINEAGES,
    fetch_and_parse_well_map,
    make_unit_key,
    map_ensg_matrix_to_hgnc,
)
from benchmarks.stage_io import (
    atomic_write_text,
    load_tx2gene,
    parse_delimited_sum_duplicates,
    sha256_file,
    verify_stage_b_envelope,
)

RAW_CSV = REPO / "benchmarks" / "data" / "phase27_holdouts" / "raw" / "GSE255002_Appelbaum_DARIC33_JCI_TPM.csv.gz"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase27_frozen"
DEFAULT_MANIFEST = REPO / "benchmarks" / "phase27_frozen" / "gse255002_stage_a_manifest.json"
OUT_JSON = REPO / "benchmarks" / "data" / "phase27_audit" / "gse255002_stage_b_reveal.json"


def _classify_outcome_column(col_name: str) -> tuple[str, str, str, str, str] | None:
    """Classify a Stage-B co-culture column into (donor, construct, lineage, drug, horizon), or None."""
    cl = col_name.strip().lower()
    if "unstim" in cl or "nostim" in cl:
        return None
    tokens = [t for t in re.split(r"[^a-z0-9]+", cl) if t]
    tok_set = set(tokens)

    is_coculture = any(tok in cl for tok in ("mv4", "aml", "cd33", "target")) or ("stim" in cl)
    if not is_coculture:
        return None

    is_24h = bool(re.search(r"(?:^|[^0-9])24\s*_?\s*hr?(?:$|[^a-z0-9])", cl))
    is_168h = bool(re.search(r"(?:^|[^0-9])168\s*_?\s*hr?(?:$|[^a-z0-9])", cl))
    if is_24h == is_168h:
        return None
    horizon = "24h" if is_24h else "168h"

    donors_hit = [d for d in DONORS if d.lower() in tok_set or re.search(rf"(?:^|[^a-z0-9]){d.lower()}(?:$|[^0-9])", cl)]
    if len(donors_hit) != 1:
        return None

    is_utd = "untransduced" in tok_set or "utd" in tok_set
    is_daric = "daric33" in tok_set or "daric" in tok_set
    if is_utd == is_daric:
        return None
    construct = "UTD" if is_utd else "DARIC33"

    is_cd4 = "cd4" in tok_set
    is_cd8 = "cd8" in tok_set
    if is_cd4 == is_cd8:
        return None
    lineage = "CD4" if is_cd4 else "CD8"

    is_norapa = ("norapa" in tok_set or "media" in tok_set
                 or re.search(r"\bno[\s._-]*rapa", cl) is not None)
    is_rapa = (not is_norapa) and ("rapamycin" in tok_set or "rapa" in tok_set or "rapamycin" in cl)
    if is_norapa == is_rapa:
        return None
    drug = "rapa" if is_rapa else "media"

    return (donors_hit[0], construct, lineage, drug, horizon)


def load_outcomes_aligned(
    csv_gz: Path,
    genes: list[str],
    gene_col_name: str | None,
    stage_a_cols: set[str],
    well_to_title: dict[str, str] | None = None,
    ensg2sym: dict[str, str] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Load ONLY the 38 co-culture outcome columns aligned to Stage-A gene order (log1p TPM)."""
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        raw_header = next(csv.reader(fh), None)
        if not raw_header:
            raise ValueError(f"Empty header in {csv_gz}")
    header = [h.strip() for h in raw_header]

    by_key: dict[tuple[str, str, str, str, str], list[str]] = {}
    for col in header:
        if gene_col_name is not None and col == gene_col_name:
            continue
        label = well_to_title.get(col, col) if well_to_title is not None else col
        cls = _classify_outcome_column(label)
        if cls is not None:
            by_key.setdefault(cls, []).append(col)

    expected: list[tuple[str, str, str, str, str]] = [
        (d, c, lin, dr, "24h")
        for d in DONORS
        for c in CONSTRUCTS
        for lin in LINEAGES
        for dr in DRUGS
    ] + [
        (d, "DARIC33", lin, "rapa", "168h")
        for d in DARIC_168H_DONORS
        for lin in LINEAGES
    ]

    missing: list[tuple[str, str, str, str, str]] = []
    ambiguous: list[tuple[tuple[str, str, str, str, str], list[str]]] = []
    ordered: list[tuple[tuple[str, str], str]] = []
    for k in expected:
        matches = by_key.get(k, [])
        if len(matches) == 0:
            missing.append(k)
        elif len(matches) > 1:
            ambiguous.append((k, matches))
        else:
            ukey = make_unit_key(k[0], k[1], k[2], k[3])
            ordered.append(((ukey, k[4]), matches[0]))

    if missing or ambiguous:
        raise ValueError(f"GSE255002 Stage-B outcome column match failed: missing={missing}, ambiguous={ambiguous}")

    selected_cols = [col for _, col in ordered]
    overlap = set(selected_cols) & stage_a_cols
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED: Stage-B outcome columns overlap Stage-A inputs: {sorted(overlap)}")

    print(f"Matched {len(selected_cols)} Stage-B co-culture columns (32 @ 24h + 6 @ 168h):", flush=True)
    for (ukey, hr), cname in ordered:
        print(f"  {ukey:26s} {hr:4s} <- {cname}", flush=True)

    raw_genes_b, raw_mat = parse_delimited_sum_duplicates(
        csv_gz,
        gene_col_name=gene_col_name,
        selected_cols=selected_cols,
        delimiter=",",
        compressed=True,
    )
    if ensg2sym is not None:
        genes_b, hgnc_mat, mapped_frac = map_ensg_matrix_to_hgnc(raw_genes_b, raw_mat, ensg2sym)
        print(f"Stage-B mapped {len(genes_b)} HGNC genes (mapped TPM fraction={mapped_frac:.4f}).", flush=True)
        log_mat = np.log1p(np.maximum(hgnc_mat, 0.0))
    else:
        genes_b = raw_genes_b
        log_mat = np.log1p(np.maximum(raw_mat, 0.0))

    # Align explicitly to Stage-A gene order
    gb2i = {g.upper(): i for i, g in enumerate(genes_b)}
    missing_genes = [g for g in genes if g.upper() not in gb2i]
    if missing_genes:
        raise ValueError(f"Stage-A genes missing in Stage-B parse: {missing_genes[:10]}")
    col_map = np.array([gb2i[g.upper()] for g in genes], dtype=np.int64)
    aligned = log_mat[:, col_map]

    return {key: aligned[pos] for pos, (key, _) in enumerate(ordered)}


def _avg_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    keys = list(items[0].keys())
    return {k: float(np.mean([it[k] for it in items])) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-sha256", type=str, required=True)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--ensg2symbol-tsv", type=Path, default=DEFAULT_ENSG2SYM_TSV)
    args = ap.parse_args()

    # 1. Verify Stage-A envelope BEFORE reading any outcome column
    manifest, bundles = verify_stage_b_envelope(
        args.manifest,
        args.manifest_sha256,
        BUNDLE_DIR,
        RAW_CSV,
    )
    print(f"Verified Stage-A SHA-256 envelope for {list(bundles.keys())} (OK).", flush=True)

    genes = [str(g) for g in bundles["p27_baseline"]["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    progeny = load_progeny(args.progeny_tsv)
    n_perm = len(manifest["perm_seeds"])
    gene_col_name = manifest.get("gene_col_name")
    stage_a_cols = set(manifest["stage_a_input_columns"].values())

    # 2. Load ONLY the 38 co-culture outcome columns aligned to Stage-A gene order
    _, soft_sha, well_to_title = fetch_and_parse_well_map()
    if "soft_metadata_sha256" in manifest and soft_sha != manifest["soft_metadata_sha256"]:
        raise RuntimeError("GSE255002 GEO SOFT metadata SHA-256 mismatch vs Stage-A manifest!")
    prov_tx_sha = manifest.get("provenance", {}).get("tx2gene_sha256")
    if prov_tx_sha and sha256_file(args.ensg2symbol_tsv) != prov_tx_sha:
        raise RuntimeError("GSE255002 ensg2symbol_tsv SHA-256 mismatch vs Stage-A provenance!")
    ensg2sym = load_tx2gene(args.ensg2symbol_tsv)
    outcomes = load_outcomes_aligned(
        RAW_CSV, genes, gene_col_name, stage_a_cols, well_to_title=well_to_title, ensg2sym=ensg2sym
    )

    reveal: dict[str, Any] = {
        "phase": "27",
        "study": "GSE255002",
        "manifest_sha256": args.manifest_sha256.strip().lower(),
        "arms": {},
    }

    arm_groups_24: list[tuple[str, str, str, tuple[str, ...]]] = [
        (f"{c}_{lin}_{dr}", c, lin, DONORS)
        for c in CONSTRUCTS
        for lin in LINEAGES
        for dr in DRUGS
    ]
    arm_groups_168: list[tuple[str, str, str, tuple[str, ...]]] = [
        (f"DARIC33_{lin}_rapa", "DARIC33", lin, DARIC_168H_DONORS)
        for lin in LINEAGES
    ]

    for arm_name, arr in bundles.items():
        b_meta = manifest["bundles"][arm_name]
        max_rho_off = float(b_meta["max_rho_off"])
        max_real_eig = float(b_meta["max_real_eig_total"])
        arm_rep: dict[str, Any] = {
            "max_rho_off": max_rho_off,
            "max_real_eig_total": max_real_eig,
            "contractive": bool(b_meta["contractive"]),
            "groups_24h": {},
            "groups_168h": {},
            "q3b_ddx_24h": {},
            "q3b_ddx_24h_per_donor_mean": {},
            "q3a_donor_ranking_24h": {},
            "verdict_gates": {},
        }

        def _score_horizon(
            group_specs: list[tuple[str, str, str, tuple[str, ...]]], horizon: str
        ) -> dict[str, Any]:
            out_groups: dict[str, Any] = {}
            for gname, construct, lineage, d_list in group_specs:
                drug = gname.rsplit("_", 1)[1]
                per_model: dict[str, list[dict[str, float]]] = {"cb_only": [], "perm_mean": [], "two_way": []}
                guards: list[dict[str, Any]] = []
                for d in d_list:
                    ukey = make_unit_key(d, construct, lineage, drug)
                    own = arr[f"own|{ukey}"]
                    obs = outcomes[(ukey, horizon)]
                    obs_d = obs - own
                    p_two = arr[f"{ukey}|{horizon}|two_way"]
                    p_cb = arr[f"{ukey}|{horizon}|cb_only"]
                    for m_name, pv in (("cb_only", p_cb), ("two_way", p_two)):
                        sd = compute_signal_delta(pv, p_cb)
                        u = score_q1(sd, obs_d)
                        u.update(score_q2(sd, obs_d, g2i, progeny))
                        per_model[m_name].append(u)
                    p_runs = []
                    for pi in range(n_perm):
                        sd = compute_signal_delta(arr[f"{ukey}|{horizon}|perm_{pi}"], p_cb)
                        u = score_q1(sd, obs_d)
                        u.update(score_q2(sd, obs_d, g2i, progeny))
                        p_runs.append(u)
                    per_model["perm_mean"].append(_avg_dicts(p_runs))
                    guards.append(check_safety_guardrails(p_two, p_cb, obs, own, max_rho=max_rho_off))

                t500_delta = float(np.mean([g["top500_delta_vs_cb"] for g in guards]))
                full_ratio = float(np.mean([g["full_mae_ratio"] for g in guards]))
                out_groups[gname] = {
                    "n_donors": len(d_list),
                    "models": {m: _avg_dicts(v) for m, v in per_model.items()},
                    "guardrails_two_way": {
                        "top500_mae_pred": float(np.mean([g["top500_mae_pred"] for g in guards])),
                        "top500_mae_cb": float(np.mean([g["top500_mae_cb"] for g in guards])),
                        "top500_delta_vs_cb": t500_delta,
                        "full_mae_ratio": full_ratio,
                        "top500_ok": bool(all(g["top500_ok"] for g in guards)),
                        "non_blowup_ok": bool(all(g["non_blowup_ok"] for g in guards)),
                        "all_donors_pass": bool(all(g["all_guardrails_pass"] for g in guards)),
                    },
                }
            return out_groups

        arm_rep["groups_24h"] = _score_horizon(arm_groups_24, "24h")
        arm_rep["groups_168h"] = _score_horizon(arm_groups_168, "168h")

        # Q3b Delta-Delta-x contrasts on CD8 (24h, stripping cb_only)
        ddx_specs = [
            ("CD8:DARIC33_ON-OFF", ("DARIC33", "CD8", "rapa"), ("DARIC33", "CD8", "media")),
            ("CD8:DARIC33_ON-UTD_rapa", ("DARIC33", "CD8", "rapa"), ("UTD", "CD8", "rapa")),
        ]
        for label, (c_hi, l_hi, dr_hi), (c_lo, l_lo, dr_lo) in ddx_specs:
            # 1) Donor-mean deltas (primary, matching lab_utility.py convention)
            pred_hi_list, pred_lo_list, cb_hi_list, cb_lo_list, obs_hi_list, obs_lo_list = [], [], [], [], [], []
            per_donor_ddx: dict[str, list[dict[str, float]]] = {"cb_only": [], "two_way": []}
            for d in DONORS:
                u_hi = make_unit_key(d, c_hi, l_hi, dr_hi)
                u_lo = make_unit_key(d, c_lo, l_lo, dr_lo)
                own_hi, own_lo = arr[f"own|{u_hi}"], arr[f"own|{u_lo}"]
                p_hi = arr[f"{u_hi}|24h|two_way"] - own_hi
                p_lo = arr[f"{u_lo}|24h|two_way"] - own_lo
                c_hi_d = arr[f"{u_hi}|24h|cb_only"] - own_hi
                c_lo_d = arr[f"{u_lo}|24h|cb_only"] - own_lo
                o_hi = outcomes[(u_hi, "24h")] - own_hi
                o_lo = outcomes[(u_lo, "24h")] - own_lo
                pred_hi_list.append(p_hi)
                pred_lo_list.append(p_lo)
                cb_hi_list.append(c_hi_d)
                cb_lo_list.append(c_lo_d)
                obs_hi_list.append(o_hi)
                obs_lo_list.append(o_lo)
                per_donor_ddx["cb_only"].append(
                    score_q3b_ddx(c_hi_d, c_lo_d, o_hi, o_lo, g2i, progeny, cb_hi=c_hi_d, cb_lo=c_lo_d)
                )
                per_donor_ddx["two_way"].append(
                    score_q3b_ddx(p_hi, p_lo, o_hi, o_lo, g2i, progeny, cb_hi=c_hi_d, cb_lo=c_lo_d)
                )

            m_p_hi = np.mean(pred_hi_list, axis=0)
            m_p_lo = np.mean(pred_lo_list, axis=0)
            m_c_hi = np.mean(cb_hi_list, axis=0)
            m_c_lo = np.mean(cb_lo_list, axis=0)
            m_o_hi = np.mean(obs_hi_list, axis=0)
            m_o_lo = np.mean(obs_lo_list, axis=0)
            arm_rep["q3b_ddx_24h"][label] = {
                "cb_only": score_q3b_ddx(m_c_hi, m_c_lo, m_o_hi, m_o_lo, g2i, progeny, cb_hi=m_c_hi, cb_lo=m_c_lo),
                "two_way": score_q3b_ddx(m_p_hi, m_p_lo, m_o_hi, m_o_lo, g2i, progeny, cb_hi=m_c_hi, cb_lo=m_c_lo),
            }
            arm_rep["q3b_ddx_24h_per_donor_mean"][label] = {
                m: _avg_dicts(v) for m, v in per_donor_ddx.items()
            }

        # Exploratory Q3a equal-context donor ranking across the 4 donors on DARIC33 ON (CD8 & CD4)
        for lin in LINEAGES:
            p_eff, o_eff, p_l1, o_l1 = [], [], [], []
            for d in DONORS:
                ukey = make_unit_key(d, "DARIC33", lin, "rapa")
                own = arr[f"own|{ukey}"]
                sd = compute_signal_delta(arr[f"{ukey}|24h|two_way"], arr[f"{ukey}|24h|cb_only"])
                od = outcomes[(ukey, "24h")] - own
                p_pw = pathway_activity_scores(sd, g2i, progeny, include_effector=True)
                o_pw = pathway_activity_scores(od, g2i, progeny, include_effector=True)
                p_eff.append(float(p_pw.get("TCR_Effector", 0.0)))
                o_eff.append(float(o_pw.get("TCR_Effector", 0.0)))
                p_l1.append(float(np.mean(np.abs(sd))))
                o_l1.append(float(np.mean(np.abs(od))))
            arm_rep["q3a_donor_ranking_24h"][f"DARIC33_{lin}_rapa"] = {
                "tcr_effector_score": score_q3a_ranking(p_eff, o_eff),
                "mean_abs_delta": score_q3a_ranking(p_l1, o_l1),
            }

        reveal["arms"][arm_name] = arm_rep

    # Evaluate all 4 pre-registered primary gates + secondary superiority test
    min_donor_g_eff = float(manifest["gates"]["min_donor_g_eff_geom"])
    base_rep = reveal["arms"]["p27_baseline"]
    ext_rep = reveal["arms"]["p27_ext_eff"]
    utd_guard_groups = ("UTD_CD8_rapa", "UTD_CD4_rapa", "UTD_CD8_media", "UTD_CD4_media")

    for arm_name in ("p27_ext_eff", "p27_tcr_intracellular"):
        r = reveal["arms"][arm_name]
        cd8 = r["groups_24h"]["DARIC33_CD8_rapa"]["models"]
        cd8_base = base_rep["groups_24h"]["DARIC33_CD8_rapa"]["models"]["two_way"]
        cd4 = r["groups_24h"]["DARIC33_CD4_rapa"]["models"]
        cd4_base = base_rep["groups_24h"]["DARIC33_CD4_rapa"]["models"]["two_way"]

        ddx_off = r["q3b_ddx_24h"]["CD8:DARIC33_ON-OFF"]
        ddx_off_base = base_rep["q3b_ddx_24h"]["CD8:DARIC33_ON-OFF"]["two_way"]
        ddx_utd = r["q3b_ddx_24h"]["CD8:DARIC33_ON-UTD_rapa"]
        ddx_utd_base = base_rep["q3b_ddx_24h"]["CD8:DARIC33_ON-UTD_rapa"]["two_way"]

        safety_groups = ("DARIC33_CD8_rapa", "DARIC33_CD4_rapa") + utd_guard_groups
        safety_ok = bool(
            min_donor_g_eff >= 0.50
            and r["contractive"]
            and r["max_rho_off"] < 1.0
            and r["max_real_eig_total"] < 1.0
            and all(
                r["groups_24h"][gk]["guardrails_two_way"]["top500_ok"]
                and r["groups_24h"][gk]["guardrails_two_way"]["non_blowup_ok"]
                for gk in safety_groups
            )
        )

        gates = {
            "G1_CD8_Q1_triage": bool(
                cd8["two_way"]["prec_up_20"] >= 0.30
                and cd8["two_way"]["dir_top20"] >= 0.70
                and cd8["two_way"]["prec_up_20"] > cd8["cb_only"]["prec_up_20"]
                and cd8["two_way"]["prec_up_20"] > cd8["perm_mean"]["prec_up_20"]
                and cd8["two_way"]["prec_up_20"] > cd8_base["prec_up_20"]
                and cd8["two_way"]["auprc_up"] > cd8["cb_only"]["auprc_up"]
                and cd8["two_way"]["auprc_up"] > cd8["perm_mean"]["auprc_up"]
                and cd8["two_way"]["auprc_up"] > cd8_base["auprc_up"]
            ),
            "G2_CD8_Q2_pathway": bool(
                cd8["two_way"]["effector_sign_match"] == 1.0
                and cd8["two_way"]["effector_gene_dir"] >= 0.70
                and cd8["two_way"]["combined_sp"] > cd8["cb_only"]["combined_sp"]
                and cd8["two_way"]["combined_sp"] > cd8["perm_mean"]["combined_sp"]
                and cd8["two_way"]["combined_sp"] > cd8_base["combined_sp"]
            ),
            "G3_CD8_Q3b_ON_vs_OFF_and_UTD": bool(
                ddx_off["two_way"]["ddx_prec_up_20"] > ddx_off["cb_only"]["ddx_prec_up_20"]
                and ddx_off["two_way"]["ddx_prec_up_20"] > ddx_off_base["ddx_prec_up_20"]
                and ddx_off["two_way"]["ddx_effector_sign_match"] == 1.0
                and ddx_utd["two_way"]["ddx_prec_up_20"] > ddx_utd["cb_only"]["ddx_prec_up_20"]
                and ddx_utd["two_way"]["ddx_prec_up_20"] > ddx_utd_base["ddx_prec_up_20"]
                and ddx_utd["two_way"]["ddx_effector_sign_match"] == 1.0
            ),
            "G4_CD4_generalization_and_safety": bool(
                cd4["two_way"]["prec_up_20"] > cd4["cb_only"]["prec_up_20"]
                and cd4["two_way"]["prec_up_20"] > cd4["perm_mean"]["prec_up_20"]
                and cd4["two_way"]["prec_up_20"] > cd4_base["prec_up_20"]
                and cd4["two_way"]["dir_top20"] >= 0.65
                and safety_ok
            ),
        }
        r["verdict_gates"] = gates
        if arm_name == "p27_tcr_intracellular":
            ext_cd8 = ext_rep["groups_24h"]["DARIC33_CD8_rapa"]["models"]["two_way"]
            r["secondary_progeny_superiority"] = {
                "progeny_sp": cd8["two_way"]["progeny_sp"],
                "ext_eff_progeny_sp": ext_cd8["progeny_sp"],
                "pass": bool(
                    cd8["two_way"]["progeny_sp"] >= 0.30
                    and cd8["two_way"]["progeny_sp"] > ext_cd8["progeny_sp"]
                ),
            }

    atomic_write_text(OUT_JSON, json.dumps(reveal, indent=2) + "\n")
    print(f"\nSaved GSE255002 Stage-B reveal to {OUT_JSON}\n", flush=True)

    for arm_name in ("p27_baseline", "p27_ext_eff", "p27_tcr_intracellular"):
        r = reveal["arms"][arm_name]
        print(
            f"================ {arm_name} (max_rho_off={r['max_rho_off']:.5f}, "
            f"max_Re_eig={r['max_real_eig_total']:.2e}) ================",
            flush=True,
        )
        for label, grp_map in (("24h", r["groups_24h"]), ("168h", r["groups_168h"])):
            for gk, gd in grp_map.items():
                m2 = gd["models"]["two_way"]
                mp = gd["models"]["perm_mean"]
                gr = gd["guardrails_two_way"]
                print(
                    f"  [{label:4s}] {gk:18s} | P@20={m2['prec_up_20']:.3f} ({m2['enr_up_20']:5.1f}x) "
                    f"Dir={m2['dir_top20']:.2f} AUPRC={m2['auprc_up']:.3f} PROG={m2['progeny_sp']:+.3f} "
                    f"COMB={m2['combined_sp']:+.3f} EFF={m2['effector_sign_match']:.0f}/{m2['effector_gene_dir']:.2f} "
                    f"| perm P@20={mp['prec_up_20']:.3f} | t500_d={gr['top500_delta_vs_cb']:+.4f} "
                    f"ratio={gr['full_mae_ratio']:.4f}",
                    flush=True,
                )
        for dk, dm in r["q3b_ddx_24h"].items():
            m2 = dm["two_way"]
            mc = dm["cb_only"]
            print(
                f"  [Q3b ] {dk:24s} | 2w P@20={m2['ddx_prec_up_20']:.3f} AUPRC={m2['ddx_auprc_up']:.3f} "
                f"PROG={m2['ddx_progeny_sp']:+.3f} COMB={m2['ddx_combined_sp']:+.3f} "
                f"EFF_sig={m2['ddx_effector_sign_match']:.0f} | cb P@20={mc['ddx_prec_up_20']:.3f}",
                flush=True,
            )
        for q3k, q3v in r["q3a_donor_ranking_24h"].items():
            print(
                f"  [Q3a ] {q3k:24s} | eff_sp={q3v['tcr_effector_score']['spearman']:+.3f} "
                f"pw={q3v['tcr_effector_score']['pairwise_acc']:.2f} "
                f"| L1_sp={q3v['mean_abs_delta']['spearman']:+.3f}",
                flush=True,
            )
        if r["verdict_gates"]:
            passed = sum(1 for v in r["verdict_gates"].values() if v)
            print(f"  PRIMARY GATES ({passed}/{len(r['verdict_gates'])}): {r['verdict_gates']}", flush=True)
        if "secondary_progeny_superiority" in r:
            print(f"  SECONDARY PROGENY SUPERIORITY: {r['secondary_progeny_superiority']}", flush=True)


if __name__ == "__main__":
    main()

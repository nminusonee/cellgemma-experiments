"""Phase 27 Prospective Holdout 2 (GSE137824): Hardened Single-Shot Stage-B Reveal Scorer.

Verifies the Stage-A manifest SHA-256, raw RPKM SHA-256, bundle containment, and NPZ SHA-256
digests via stage_io.verify_stage_b_envelope(...) BEFORE reading any 6hr outcome column.
Loads ONLY the 6 6hr co-culture outcome columns (Exp{1,2,3}_{Mel624,Tcell}_{6hr|6_hr}) aligned
to Stage-A gene order via stage_io.parse_delimited_sum_duplicates + log1p(RPKM), scores all 5
pre-registered primary gates (G1..G5) plus secondary p27_tcr_intracellular progeny_sp superiority.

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
    score_q1,
    score_q2,
    score_q4_feedback_lift,
)
from benchmarks.phase27_gse137824_stage_a import EXPERIMENTS, POPULATIONS
from benchmarks.stage_io import (
    atomic_write_text,
    parse_delimited_sum_duplicates,
    verify_stage_b_envelope,
)

RAW_TXT = REPO / "benchmarks" / "data" / "phase27_holdouts" / "raw" / "GSE137824_RNAseq_Mel624_NYESOTcell_RPKMvalues.txt.gz"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase27_frozen"
DEFAULT_MANIFEST = REPO / "benchmarks" / "phase27_frozen" / "gse137824_stage_a_manifest.json"
OUT_JSON = REPO / "benchmarks" / "data" / "phase27_audit" / "gse137824_stage_b_reveal.json"


def load_6hr_outcomes_aligned(
    txt_gz: Path,
    genes: list[str],
    sep: str,
    gene_col_name: str | None,
    stage_a_cols: set[str],
) -> dict[tuple[str, str], np.ndarray]:
    """Load ONLY the 6 6hr co-culture outcome columns aligned to Stage-A gene order (log1p RPKM)."""
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        first_line = fh.readline()
        if not first_line or not first_line.strip():
            raise ValueError(f"Empty header in {txt_gz}")
    raw_header = next(csv.reader([first_line], delimiter=sep))
    header = [h.strip() for h in raw_header]

    by_key: dict[tuple[str, str], list[str]] = {}
    for col in header:
        if gene_col_name is not None and col == gene_col_name:
            continue
        cl = col.lower()
        if re.search(r"0[._-]?hr", cl):
            continue
        # Note: author's TSV header names Exp1 Mel624 6h column 'Exp1_Mel624_5_hr_star.genome.sorted'
        m = re.match(r"^(Exp[123])[._-]+(Mel624|Tcell)[._-]+(?:5|6)[._-]?hr(?:$|[^0-9])", col, flags=re.IGNORECASE)
        if m:
            exp_canon = f"Exp{m.group(1)[3:]}"
            pop_canon = "Mel624" if m.group(2).lower() == "mel624" else "Tcell"
            by_key.setdefault((exp_canon, pop_canon), []).append(col)

    expected = [(e, p) for e in EXPERIMENTS for p in POPULATIONS]
    missing: list[tuple[str, str]] = []
    ambiguous: list[tuple[tuple[str, str], list[str]]] = []
    ordered: list[tuple[tuple[str, str], str]] = []
    for k in expected:
        matches = by_key.get(k, [])
        if len(matches) == 0:
            missing.append(k)
        elif len(matches) > 1:
            ambiguous.append((k, matches))
        else:
            ordered.append((k, matches[0]))

    if missing or ambiguous:
        raise ValueError(f"GSE137824 Stage-B 6hr column match failed: missing={missing}, ambiguous={ambiguous}")

    selected_cols = [col for _, col in ordered]
    overlap = set(selected_cols) & stage_a_cols
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED: Stage-B outcome columns overlap Stage-A inputs: {sorted(overlap)}")

    print("Matched 6 Stage-B 6hr co-culture columns:", flush=True)
    for (exp_name, pop), cname in ordered:
        print(f"  {exp_name}_{pop:6s} <- {cname}", flush=True)

    # Parse 6hr columns strictly via csv.reader, summing duplicate symbols.
    # Handle the documented 1-cell author typo in GEO file (Line 2276 CD274 Exp3_Mel624_6hr = 'bcl')
    # conservatively as 0.0 RPKM (cannot inflate model scores), failing closed if >1 corrupt cells exist.
    corrupt_cells: list[dict[str, str]] = []
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=sep)
        hdr = [h.strip() for h in next(reader)]
        expected_width = len(hdr)
        g_idx = hdr.index(gene_col_name) if gene_col_name is not None else 0
        c_indices = [hdr.index(c) for c in selected_cols]
        gene_acc: dict[str, np.ndarray] = {}
        n_sel = len(c_indices)
        for ln, row in enumerate(reader, 2):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != expected_width:
                raise ValueError(f"Row {ln} width {len(row)} != header width {expected_width}")
            g = row[g_idx].strip().upper()
            if not g or g in ("NA", "NAN", "-"):
                continue
            vals = np.empty(n_sel, dtype=np.float64)
            for pos, ci in enumerate(c_indices):
                raw_v = row[ci].strip()
                if raw_v in ("", "NA", "NaN"):
                    vals[pos] = 0.0
                else:
                    try:
                        v = float(raw_v)
                    except ValueError:
                        corrupt_cells.append({"line": str(ln), "gene": g, "col": selected_cols[pos], "raw": raw_v})
                        if len(corrupt_cells) > 1:
                            raise ValueError(f"Multiple non-numeric cells in {txt_gz}: {corrupt_cells}")
                        v = 0.0
                    if not np.isfinite(v):
                        raise ValueError(f"Non-finite value at line {ln} col {selected_cols[pos]}")
                    vals[pos] = v
            if g in gene_acc:
                gene_acc[g] = gene_acc[g] + vals
            else:
                gene_acc[g] = vals
    if corrupt_cells:
        print(f"  NOTE (GEO raw-file typo, handled conservatively as 0.0 RPKM): {corrupt_cells}", flush=True)
    genes_b = sorted(gene_acc.keys())
    raw_mat = np.zeros((n_sel, len(genes_b)), dtype=np.float64)
    for gi, g in enumerate(genes_b):
        raw_mat[:, gi] = gene_acc[g]
    log_mat = np.log1p(np.maximum(raw_mat, 0.0))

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
    args = ap.parse_args()

    # 1. Verify Stage-A envelope BEFORE reading any 6hr outcome column
    manifest, bundles = verify_stage_b_envelope(
        args.manifest,
        args.manifest_sha256,
        BUNDLE_DIR,
        RAW_TXT,
    )
    print(f"Verified Stage-A SHA-256 envelope for {list(bundles.keys())} (OK).", flush=True)

    genes = [str(g) for g in bundles["p27_baseline"]["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    progeny = load_progeny(args.progeny_tsv)
    n_perm = len(manifest["perm_seeds"])
    sep = str(manifest["delimiter"])
    gene_col_name = manifest.get("gene_col_name")
    stage_a_cols = set(manifest["stage_a_input_columns"].values())

    # 2. Load ONLY the 6 6hr outcome columns aligned to Stage-A gene order
    outcomes = load_6hr_outcomes_aligned(RAW_TXT, genes, sep, gene_col_name, stage_a_cols)

    reveal: dict[str, Any] = {
        "phase": "27",
        "study": "GSE137824",
        "manifest_sha256": args.manifest_sha256.strip().lower(),
        "arms": {},
    }

    for arm_name, arr in bundles.items():
        b_meta = manifest["bundles"][arm_name]
        max_rho_off = float(b_meta["max_rho_off"])
        max_real_eig = float(b_meta["max_real_eig_total"])
        arm_rep: dict[str, Any] = {
            "max_rho_off": max_rho_off,
            "max_real_eig_total": max_real_eig,
            "contractive": bool(b_meta["contractive"]),
            "populations": {},
            "verdict_gates": {},
        }

        for pop in POPULATIONS:
            per_model: dict[str, list[dict[str, float]]] = {
                "cb_only": [],
                "one_way": [],
                "perm_mean": [],
                "two_way": [],
            }
            guards_two: list[dict[str, Any]] = []
            guards_one: list[dict[str, Any]] = []

            for exp_name in EXPERIMENTS:
                own = arr[f"own|{exp_name}|{pop}"]
                obs = outcomes[(exp_name, pop)]
                obs_d = obs - own
                p_two = arr[f"{exp_name}|{pop}|two_way"]
                p_one = arr[f"{exp_name}|{pop}|one_way"]
                p_cb = arr[f"{exp_name}|{pop}|cb_only"]

                for m_name, pv in (("cb_only", p_cb), ("one_way", p_one), ("two_way", p_two)):
                    sd = compute_signal_delta(pv, p_cb)
                    u = score_q1(sd, obs_d)
                    u.update(score_q2(sd, obs_d, g2i, progeny))
                    per_model[m_name].append(u)

                p_runs = []
                for pi in range(n_perm):
                    sd = compute_signal_delta(arr[f"{exp_name}|{pop}|perm_{pi}"], p_cb)
                    u = score_q1(sd, obs_d)
                    u.update(score_q2(sd, obs_d, g2i, progeny))
                    p_runs.append(u)
                per_model["perm_mean"].append(_avg_dicts(p_runs))

                guards_two.append(check_safety_guardrails(p_two, p_cb, obs, own, max_rho=max_rho_off))
                guards_one.append(check_safety_guardrails(p_one, p_cb, obs, own, max_rho=max_rho_off))

            t500_2w = float(np.mean([g["top500_mae_pred"] for g in guards_two]))
            t500_1w = float(np.mean([g["top500_mae_pred"] for g in guards_one]))
            arm_rep["populations"][pop] = {
                "n_experiments": len(EXPERIMENTS),
                "models": {m: _avg_dicts(v) for m, v in per_model.items()},
                "q4_two_vs_one": score_q4_feedback_lift(per_model["two_way"], per_model["one_way"]),
                "top500_mae_two_way": t500_2w,
                "top500_mae_one_way": t500_1w,
                "top500_two_lt_one": bool(t500_2w < t500_1w),
                "guardrails_two_way": {
                    "top500_mae_pred": t500_2w,
                    "top500_mae_cb": float(np.mean([g["top500_mae_cb"] for g in guards_two])),
                    "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in guards_two])),
                    "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in guards_two])),
                    "top500_ok": bool(all(g["top500_ok"] for g in guards_two)),
                    "non_blowup_ok": bool(all(g["non_blowup_ok"] for g in guards_two)),
                    "all_exps_pass": bool(all(g["all_guardrails_pass"] for g in guards_two)),
                },
            }

        reveal["arms"][arm_name] = arm_rep

    # Evaluate all 5 pre-registered primary gates + secondary progeny superiority
    gates_meta = manifest["gates"]
    gates_pass_meta = bool(
        float(gates_meta["min_tcell_g_eff"]) >= 0.50
        and float(gates_meta["max_mel624_g_eff"]) == 0.0
        and bool(gates_meta["all_mel624_g_tgt_gt_perm"])
    )
    base_rep = reveal["arms"]["p27_baseline"]
    ext_rep = reveal["arms"]["p27_ext_eff"]

    for arm_name in ("p27_ext_eff", "p27_tcr_intracellular"):
        r = reveal["arms"][arm_name]
        mel = r["populations"]["Mel624"]["models"]
        mel_q4 = r["populations"]["Mel624"]["q4_two_vs_one"]
        mel_gr = r["populations"]["Mel624"]["guardrails_two_way"]
        tc = r["populations"]["Tcell"]["models"]
        tc_base = base_rep["populations"]["Tcell"]["models"]["two_way"]
        tc_gr = r["populations"]["Tcell"]["guardrails_two_way"]

        feedback_ok = bool(
            mel_q4["lift_prec_up_20"] > 0.0
            or mel_q4["lift_auprc_up"] > 0.0
            or mel_q4["lift_progeny_sp"] > 0.0
            or r["populations"]["Mel624"]["top500_two_lt_one"]
        )
        safety_ok = bool(
            gates_pass_meta
            and r["contractive"]
            and r["max_rho_off"] < 1.0
            and r["max_real_eig_total"] < 1.0
            and mel_gr["top500_ok"]
            and mel_gr["non_blowup_ok"]
            and tc_gr["top500_ok"]
            and tc_gr["non_blowup_ok"]
        )

        gates = {
            "G1_Mel624_Q1_triage": bool(
                mel["two_way"]["prec_up_20"] >= 0.20
                and mel["two_way"]["dir_top20"] >= 0.65
                and mel["two_way"]["prec_up_20"] > mel["cb_only"]["prec_up_20"]
                and mel["two_way"]["prec_up_20"] > mel["perm_mean"]["prec_up_20"]
                and mel["two_way"]["auprc_up"] > mel["cb_only"]["auprc_up"]
                and mel["two_way"]["auprc_up"] > mel["perm_mean"]["auprc_up"]
            ),
            "G2_Mel624_Q2_pathway": bool(
                mel["two_way"]["progeny_sp"] >= 0.30
                and mel["two_way"]["progeny_sp"] > mel["cb_only"]["progeny_sp"]
                and mel["two_way"]["progeny_sp"] > mel["perm_mean"]["progeny_sp"]
            ),
            "G3_Tcell_Q1_triage": bool(
                tc["two_way"]["prec_up_20"] >= 0.25
                and tc["two_way"]["dir_top20"] >= 0.65
                and tc["two_way"]["prec_up_20"] > tc["cb_only"]["prec_up_20"]
                and tc["two_way"]["prec_up_20"] > tc["perm_mean"]["prec_up_20"]
                and tc["two_way"]["prec_up_20"] > tc_base["prec_up_20"]
                and tc["two_way"]["auprc_up"] > tc["cb_only"]["auprc_up"]
                and tc["two_way"]["auprc_up"] > tc["perm_mean"]["auprc_up"]
                and tc["two_way"]["auprc_up"] > tc_base["auprc_up"]
            ),
            "G4_Tcell_Q2_pathway": bool(
                tc["two_way"]["effector_sign_match"] == 1.0
                and tc["two_way"]["effector_gene_dir"] >= 0.65
                and tc["two_way"]["combined_sp"] > tc["cb_only"]["combined_sp"]
                and tc["two_way"]["combined_sp"] > tc["perm_mean"]["combined_sp"]
                and tc["two_way"]["combined_sp"] > tc_base["combined_sp"]
            ),
            "G5_feedback_and_safety": bool(feedback_ok and safety_ok),
        }
        r["verdict_gates"] = gates
        if arm_name == "p27_tcr_intracellular":
            ext_tc = ext_rep["populations"]["Tcell"]["models"]["two_way"]
            r["secondary_progeny_superiority"] = {
                "progeny_sp": tc["two_way"]["progeny_sp"],
                "ext_eff_progeny_sp": ext_tc["progeny_sp"],
                "pass": bool(tc["two_way"]["progeny_sp"] > ext_tc["progeny_sp"]),
            }

    atomic_write_text(OUT_JSON, json.dumps(reveal, indent=2) + "\n")
    print(f"\nSaved GSE137824 Stage-B reveal to {OUT_JSON}\n", flush=True)

    for arm_name in ("p27_baseline", "p27_ext_eff", "p27_tcr_intracellular"):
        r = reveal["arms"][arm_name]
        print(
            f"================ {arm_name} (max_rho_off={r['max_rho_off']:.5f}, "
            f"max_Re_eig={r['max_real_eig_total']:.2e}) ================",
            flush=True,
        )
        for pop in POPULATIONS:
            pd = r["populations"][pop]
            m2 = pd["models"]["two_way"]
            m1 = pd["models"]["one_way"]
            mp = pd["models"]["perm_mean"]
            gr = pd["guardrails_two_way"]
            print(
                f"  {pop:6s} | 2w P@20={m2['prec_up_20']:.3f} ({m2['enr_up_20']:5.1f}x) "
                f"Dir={m2['dir_top20']:.2f} AUPRC={m2['auprc_up']:.3f} PROG={m2['progeny_sp']:+.3f} "
                f"COMB={m2['combined_sp']:+.3f} EFF={m2['effector_sign_match']:.0f}/{m2['effector_gene_dir']:.2f} "
                f"| 1w P@20={m1['prec_up_20']:.3f} PROG={m1['progeny_sp']:+.3f} "
                f"| perm P@20={mp['prec_up_20']:.3f} | t500_d={gr['top500_delta_vs_cb']:+.4f} "
                f"ratio={gr['full_mae_ratio']:.4f}",
                flush=True,
            )
        if r["verdict_gates"]:
            passed = sum(1 for v in r["verdict_gates"].values() if v)
            print(f"  PRIMARY GATES ({passed}/{len(r['verdict_gates'])}): {r['verdict_gates']}", flush=True)
        if "secondary_progeny_superiority" in r:
            print(f"  SECONDARY PROGENY SUPERIORITY: {r['secondary_progeny_superiority']}", flush=True)


if __name__ == "__main__":
    main()

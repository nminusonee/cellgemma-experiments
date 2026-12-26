"""Phase 28 Prospective Holdout 1 (GSE215803): Hardened Single-Shot Stage-B Reveal Scorer.

Verifies the Stage-A manifest SHA-256, raw counts SHA-256, bundle containment, and NPZ SHA-256
digests via stage_io.verify_stage_b_envelope(...) BEFORE reading any 6h or 24h outcome column.
Scores all 4 pre-registered primary gates (G1..G4) plus secondary p28_twoway vs p27 superiority
and exploratory Epi - Mes Q3b resistance contrast.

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
    score_q3b_ddx,
)
from benchmarks.phase28_gse215803_stage_a import HORIZONS, PERM_SEEDS, STATES, counts_to_log1p_cpm
from benchmarks.stage_io import (
    atomic_write_text,
    parse_delimited_sum_duplicates,
    verify_stage_b_envelope,
)

RAW_CSV = REPO / "benchmarks" / "data" / "phase28_holdouts" / "raw" / "GSE215803_htseq.counts.csv.gz"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase28_frozen"
DEFAULT_MANIFEST = REPO / "benchmarks" / "phase28_frozen" / "gse215803_stage_a_manifest.json"
OUT_JSON = REPO / "benchmarks" / "data" / "phase28_audit" / "gse215803_stage_b_reveal.json"


def load_outcomes_aligned(
    csv_gz: Path, genes: list[str], sep: str, gcol: str | None, stage_a_cols: set[str]
) -> dict[tuple[str, int], list[np.ndarray]]:
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        header = [h.strip() for h in next(csv.reader([fh.readline()], delimiter=sep))]
    groups: dict[tuple[str, int], list[str]] = {}
    for col in header[1:]:
        cl = col.lower()
        m = re.match(r"^(epi|mes)[._-]*ot([123])[._-]*(6|24)h$", cl)
        if m:
            groups.setdefault((m.group(1), int(m.group(3))), []).append(col)
    sel_cols: list[str] = []
    for st in STATES:
        for hr in HORIZONS:
            cols = sorted(groups.get((st, hr), []))
            if len(cols) != 3:
                raise ValueError(f"Expected 3 outcome cols for ({st}, {hr}h), got {cols} from {header}")
            sel_cols.extend(cols)
    if set(sel_cols) & stage_a_cols:
        raise RuntimeError("FAIL-CLOSED: Stage-B columns overlap Stage-A inputs!")

    raw_genes, raw_mat = parse_delimited_sum_duplicates(
        csv_gz, gene_col_name=gcol, selected_cols=sel_cols, delimiter=sep
    )
    keep = [i for i, g in enumerate(raw_genes) if not g.startswith("__")]
    if len(keep) < len(raw_genes):
        raw_genes = [raw_genes[i] for i in keep]
        raw_mat = raw_mat[:, keep]
    log_cpm = counts_to_log1p_cpm(raw_mat)
    rg2i = {g.upper(): i for i, g in enumerate(raw_genes)}
    aligned = np.zeros((log_cpm.shape[0], len(genes)), dtype=np.float64)
    for j, g in enumerate(genes):
        idx = rg2i.get(g.upper())
        if idx is not None:
            aligned[:, j] = log_cpm[:, idx]

    out: dict[tuple[str, int], list[np.ndarray]] = {}
    pos = 0
    for st in STATES:
        for hr in HORIZONS:
            out[(st, hr)] = [aligned[pos + r] for r in range(3)]
            pos += 3
    return out


def _avg(items: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([d[k] for d in items])) for k in items[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--manifest-sha256", type=str, required=True)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    args = ap.parse_args()

    manifest, bundles = verify_stage_b_envelope(
        manifest_path=args.manifest,
        expected_manifest_sha256=args.manifest_sha256,
        raw_path=RAW_CSV,
        bundle_dir=BUNDLE_DIR,
    )
    genes = [str(g) for g in bundles["p28_twoway"]["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    progeny = load_progeny(args.progeny_tsv)
    outcomes = load_outcomes_aligned(
        RAW_CSV, genes, manifest["sep"], manifest["gene_col_name"], set(manifest["stage_a_cols"])
    )

    arm_scores: dict[str, Any] = {}
    for arm_name, arrs in bundles.items():
        res: dict[str, Any] = {}
        for st in STATES:
            own = arrs[f"{st}|own"]
            for hr in HORIZONS:
                obs_list = outcomes[(st, hr)]
                p_two = arrs[f"{st}|{hr}h|two_way"]
                p_one = arrs[f"{st}|{hr}h|one_way"]
                p_swap = arrs[f"{st}|{hr}h|swap"]
                p_cb = arrs[f"{st}|{hr}h|cb_only"]
                p_perms = [arrs[f"{st}|{hr}h|perm_{i}"] for i in range(len(PERM_SEEDS))]

                m_lists: dict[str, list[dict[str, float]]] = {k: [] for k in ("two_way", "one_way", "swap", "cb_only", "perm_mean")}
                grs: list[dict[str, Any]] = []
                for obs in obs_list:
                    od = obs - own
                    for mname, pv in (("two_way", p_two), ("one_way", p_one), ("swap", p_swap), ("cb_only", p_cb)):
                        sd = compute_signal_delta(pv, p_cb)
                        m_lists[mname].append({**score_q1(sd, od), **score_q2(sd, od, g2i, progeny)})
                    perm_u = [
                        {**score_q1(compute_signal_delta(pp, p_cb), od), **score_q2(compute_signal_delta(pp, p_cb), od, g2i, progeny)}
                        for pp in p_perms
                    ]
                    m_lists["perm_mean"].append(_avg(perm_u))
                    grs.append(check_safety_guardrails(p_two, p_cb, obs, own))

                res[f"{st}|{hr}h"] = {
                    "models": {k: _avg(v) for k, v in m_lists.items()},
                    "guardrails": {
                        "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in grs])),
                        "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in grs])),
                        "all_pass": bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs)),
                    },
                }
        # Exploratory Q3b Epi - Mes contrast at 24h
        obs_epi24 = np.mean(outcomes[("epi", 24)], axis=0) - arrs["epi|own"]
        obs_mes24 = np.mean(outcomes[("mes", 24)], axis=0) - arrs["mes|own"]
        res["q3b_epi_minus_mes_24h"] = score_q3b_ddx(
            arrs["epi|24h|two_way"] - arrs["epi|own"],
            arrs["mes|24h|two_way"] - arrs["mes|own"],
            obs_epi24,
            obs_mes24,
            g2i,
            progeny,
            cb_hi=arrs["epi|24h|cb_only"] - arrs["epi|own"],
            cb_lo=arrs["mes|24h|cb_only"] - arrs["mes|own"],
        )
        arm_scores[arm_name] = res

    # Score pre-registered gates G1..G4 for p28_twoway (and p27 comparator)
    verdicts: dict[str, Any] = {}
    base_s = arm_scores["p28_baseline"]
    for arm_name in ("p27_tcr_intracellular", "p28_twoway"):
        s = arm_scores[arm_name]
        e6 = s["epi|6h"]["models"]
        e24 = s["epi|24h"]["models"]
        m24 = s["mes|24h"]["models"]
        b_e6 = base_s["epi|6h"]["models"]["two_way"]
        b_e24 = base_s["epi|24h"]["models"]["two_way"]

        g1 = (
            e6["two_way"]["prec_up_20"] >= 0.25
            and e6["two_way"]["dir_top20"] >= 0.70
            and e6["two_way"]["prec_up_20"] > max(e6["cb_only"]["prec_up_20"], e6["one_way"]["prec_up_20"], b_e6["prec_up_20"], e6["perm_mean"]["prec_up_20"])
            and e6["two_way"]["auprc_up"] > max(e6["cb_only"]["auprc_up"], e6["one_way"]["auprc_up"], b_e6["auprc_up"], e6["perm_mean"]["auprc_up"])
        )
        g2 = (
            e24["two_way"]["prec_up_20"] >= 0.35
            and e24["two_way"]["dir_top20"] >= 0.75
            and e24["two_way"]["progeny_sp"] >= 0.40
            and e24["two_way"]["prec_up_20"] > max(e24["cb_only"]["prec_up_20"], e24["one_way"]["prec_up_20"], b_e24["prec_up_20"], e24["perm_mean"]["prec_up_20"])
            and e24["two_way"]["progeny_sp"] > max(e24["cb_only"]["progeny_sp"], e24["one_way"]["progeny_sp"], b_e24["progeny_sp"], e24["perm_mean"]["progeny_sp"])
        )
        g3 = (
            m24["two_way"]["prec_up_20"] > max(m24["one_way"]["prec_up_20"], m24["cb_only"]["prec_up_20"])
            and m24["two_way"]["progeny_sp"] > max(m24["one_way"]["progeny_sp"], m24["cb_only"]["progeny_sp"])
            and e6["two_way"]["prec_up_20"] > e6["swap"]["prec_up_20"]
            and e24["two_way"]["prec_up_20"] > e24["swap"]["prec_up_20"]
        )
        stab_ok = all(v["contractive"] for v in manifest["stability"][arm_name].values())
        g4 = (
            stab_ok
            and s["epi|6h"]["guardrails"]["all_pass"]
            and s["epi|24h"]["guardrails"]["all_pass"]
            and s["mes|6h"]["guardrails"]["all_pass"]
            and s["mes|24h"]["guardrails"]["all_pass"]
        )
        gates = {
            "G1_Epi_6h_early_twoway_Q1": bool(g1),
            "G2_Epi_24h_twoway_Q1_Q2": bool(g2),
            "G3_Mes_and_Q4_feedback": bool(g3),
            "G4_safety_and_stability": bool(g4),
        }
        verdicts[arm_name] = {"gates": gates, "n_passed": sum(gates.values()), "n_total": len(gates)}

    sec_sup = bool(
        arm_scores["p28_twoway"]["epi|6h"]["models"]["two_way"]["prec_up_20"]
        > arm_scores["p27_tcr_intracellular"]["epi|6h"]["models"]["two_way"]["prec_up_20"]
        or arm_scores["p28_twoway"]["epi|6h"]["models"]["two_way"]["progeny_sp"]
        > arm_scores["p27_tcr_intracellular"]["epi|6h"]["models"]["two_way"]["progeny_sp"]
    )
    out = {
        "accession": "GSE215803",
        "manifest_sha256": args.manifest_sha256,
        "verdicts": verdicts,
        "secondary_p28_gt_p27_6h": sec_sup,
        "arm_scores": arm_scores,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUT_JSON, json.dumps(out, indent=2) + "\n")

    print("\n================ GSE215803 SINGLE-SHOT STAGE-B REVEAL ================", flush=True)
    for arm_name in ("p28_baseline", "p27_tcr_intracellular", "p28_twoway"):
        s = arm_scores[arm_name]
        print(f"\n[{arm_name}]", flush=True)
        for key in ("epi|6h", "epi|24h", "mes|6h", "mes|24h"):
            m = s[key]["models"]["two_way"]
            m1 = s[key]["models"]["one_way"]
            ms = s[key]["models"]["swap"]
            mp = s[key]["models"]["perm_mean"]
            gr = s[key]["guardrails"]
            print(
                f"  {key:8s} | 2w P@20={m['prec_up_20']:.3f} ({m['enr_up_20']:5.1f}x) Dir={m['dir_top20']:.2f} "
                f"AUPRC={m['auprc_up']:.3f} PROG={m['progeny_sp']:+.3f} | 1w={m1['prec_up_20']:.3f} "
                f"swap={ms['prec_up_20']:.3f} perm={mp['prec_up_20']:.3f} | t500_d={gr['top500_delta_vs_cb']:+.4f} ratio={gr['full_mae_ratio']:.4f}"
            )
    print(f"\nVERDICTS: {json.dumps(verdicts, indent=2)}")
    print(f"Secondary p28 > p27 at 6h: {sec_sup}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 28 Prospective Holdout 2 (GSE154040): Hardened Single-Shot Stage-B Reveal Scorer.

Verifies the Stage-A manifest SHA-256, raw counts SHA-256, bundle containment, and NPZ SHA-256
digests via stage_io.verify_stage_b_envelope(...) BEFORE reading any 4h or 8h T-cell outcome column.
Scores all 4 pre-registered primary gates (G1..G4) plus secondary p28_twoway vs p27 superiority
and exploratory sgSTUB1 - sgCTR Q3b contrast.

Zero hardcoded local paths; zero PII.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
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
from benchmarks.phase27_gse255002_stage_a import DEFAULT_ENSG2SYM_TSV, map_ensg_matrix_to_hgnc
from benchmarks.phase28_gse154040_stage_a import GENOTYPES, HORIZONS, LINES, PERM_SEEDS, counts_to_log1p_cpm
from benchmarks.stage_io import (
    atomic_write_text,
    load_tx2gene,
    parse_delimited_sum_duplicates,
    verify_stage_b_envelope,
)

RAW_TXT = REPO / "benchmarks" / "data" / "phase28_holdouts" / "raw" / "GSE154040_GEO_RCdata_o_krijgsman.txt.gz"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase28_frozen"
DEFAULT_MANIFEST = REPO / "benchmarks" / "phase28_frozen" / "gse154040_stage_a_manifest.json"
OUT_JSON = REPO / "benchmarks" / "data" / "phase28_audit" / "gse154040_stage_b_reveal.json"


def load_outcomes_aligned(
    txt_gz: Path,
    genes: list[str],
    sep: str,
    gcol: str | None,
    stage_a_cols: set[str],
    ensg_mapped: bool,
    ensg2sym_path: Path,
) -> dict[tuple[str, str, int], list[np.ndarray]]:
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        header = [h.strip().strip('"') for h in next(csv.reader([fh.readline()], delimiter=sep))]

    groups: dict[tuple[str, str, int], list[str]] = {}
    for col in header[1:]:
        cl = col.lower()
        if "tcell" not in cl:
            continue
        ln_hit = "D10" if "d10" in cl else ("SK-MEL-147" if ("sk-mel-147" in cl or "skmel147" in cl or "sk_mel_147" in cl) else None)
        gt_hit = "sgSTUB1" if "stub1" in cl else ("sgCTR" if "sgctr" in cl else None)
        hr_hit = 4 if ("_4_" in cl or "-4-" in cl or "_4h" in cl) else (8 if ("_8_" in cl or "-8-" in cl or "_8h" in cl) else None)
        if ln_hit and gt_hit and hr_hit:
            groups.setdefault((ln_hit, gt_hit, hr_hit), []).append(col)

    sel_cols: list[str] = []
    for ln in LINES:
        for gt in GENOTYPES:
            for hr in HORIZONS:
                cols = sorted(groups.get((ln, gt, hr), []))
                if len(cols) != 2:
                    raise ValueError(f"Expected 2 Tcells cols for {(ln, gt, hr)}, got {cols} (header={header})")
                sel_cols.extend(cols)
    if set(sel_cols) & stage_a_cols:
        raise RuntimeError("FAIL-CLOSED: Stage-B columns overlap Stage-A inputs!")

    raw_genes, raw_mat = parse_delimited_sum_duplicates(
        txt_gz, gene_col_name=gcol, selected_cols=sel_cols, delimiter=sep
    )
    if ensg_mapped:
        ensg2sym = load_tx2gene(ensg2sym_path)
        mapped_genes, raw_mat, _ = map_ensg_matrix_to_hgnc(raw_genes, raw_mat, ensg2sym)
    else:
        keep = [i for i, g in enumerate(raw_genes) if not g.startswith("__")]
        mapped_genes = [raw_genes[i] for i in keep]
        raw_mat = raw_mat[:, keep]

    log_cpm = counts_to_log1p_cpm(raw_mat)
    mg2i = {g.upper(): i for i, g in enumerate(mapped_genes)}
    aligned = np.zeros((log_cpm.shape[0], len(genes)), dtype=np.float64)
    for j, g in enumerate(genes):
        idx = mg2i.get(g.upper())
        if idx is not None:
            aligned[:, j] = log_cpm[:, idx]

    out: dict[tuple[str, str, int], list[np.ndarray]] = {}
    pos = 0
    for ln in LINES:
        for gt in GENOTYPES:
            for hr in HORIZONS:
                out[(ln, gt, hr)] = [aligned[pos], aligned[pos + 1]]
                pos += 2
    return out


def _avg(items: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([d[k] for d in items])) for k in items[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--manifest-sha256", type=str, required=True)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    ap.add_argument("--ensg2sym-tsv", type=Path, default=DEFAULT_ENSG2SYM_TSV)
    args = ap.parse_args()

    manifest, bundles = verify_stage_b_envelope(
        manifest_path=args.manifest,
        expected_manifest_sha256=args.manifest_sha256,
        raw_paths=RAW_TXT,
        bundle_dir=BUNDLE_DIR,
    )
    genes = [str(g) for g in bundles["p28_twoway"]["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    progeny = load_progeny(args.progeny_tsv)
    outcomes = load_outcomes_aligned(
        RAW_TXT,
        genes,
        manifest["sep"],
        manifest["gene_col_name"],
        set(manifest["stage_a_cols"]),
        bool(manifest.get("ensg_mapped", False)),
        args.ensg2sym_tsv,
    )

    arm_scores: dict[str, Any] = {}
    for arm_name, arrs in bundles.items():
        res: dict[str, Any] = {}
        for gt in GENOTYPES:
            for hr in HORIZONS:
                m_lists: dict[str, list[dict[str, float]]] = {k: [] for k in ("two_way", "one_way", "swap", "cb_only", "perm_mean")}
                grs: list[dict[str, Any]] = []
                for ln in LINES:
                    uk = f"{ln}|{gt}"
                    own = arrs[f"{uk}|own"]
                    p_two = arrs[f"{uk}|{hr}h|two_way"]
                    p_one = arrs[f"{uk}|{hr}h|one_way"]
                    p_swap = arrs[f"{uk}|{hr}h|swap"]
                    p_cb = arrs[f"{uk}|{hr}h|cb_only"]
                    p_perms = [arrs[f"{uk}|{hr}h|perm_{i}"] for i in range(len(PERM_SEEDS))]
                    for obs in outcomes[(ln, gt, hr)]:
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
                res[f"{gt}|{hr}h"] = {
                    "models": {k: _avg(v) for k, v in m_lists.items()},
                    "guardrails": {
                        "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in grs])),
                        "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in grs])),
                        "all_pass": bool(all(g["top500_ok"] and g["non_blowup_ok"] for g in grs)),
                    },
                }
        # Exploratory Q3b sgSTUB1 - sgCTR at 8h averaged over cell lines
        ddx_u = []
        for ln in LINES:
            obs_hi = np.mean(outcomes[(ln, "sgSTUB1", 8)], axis=0) - arrs[f"{ln}|sgSTUB1|own"]
            obs_lo = np.mean(outcomes[(ln, "sgCTR", 8)], axis=0) - arrs[f"{ln}|sgCTR|own"]
            ddx_u.append(
                score_q3b_ddx(
                    arrs[f"{ln}|sgSTUB1|8h|two_way"] - arrs[f"{ln}|sgSTUB1|own"],
                    arrs[f"{ln}|sgCTR|8h|two_way"] - arrs[f"{ln}|sgCTR|own"],
                    obs_hi,
                    obs_lo,
                    g2i,
                    progeny,
                    cb_hi=arrs[f"{ln}|sgSTUB1|8h|cb_only"] - arrs[f"{ln}|sgSTUB1|own"],
                    cb_lo=arrs[f"{ln}|sgCTR|8h|cb_only"] - arrs[f"{ln}|sgCTR|own"],
                )
            )
        res["q3b_stub1_minus_ctr_8h"] = _avg(ddx_u)
        arm_scores[arm_name] = res

    verdicts: dict[str, Any] = {}
    base_s = arm_scores["p28_baseline"]
    for arm_name in ("p27_tcr_intracellular", "p28_twoway"):
        s = arm_scores[arm_name]
        c8 = s["sgCTR|8h"]["models"]
        c4 = s["sgCTR|4h"]["models"]
        st8 = s["sgSTUB1|8h"]["models"]
        b_c8 = base_s["sgCTR|8h"]["models"]["two_way"]
        b_c4 = base_s["sgCTR|4h"]["models"]["two_way"]
        b_st8 = base_s["sgSTUB1|8h"]["models"]["two_way"]

        g1 = (
            c8["two_way"]["prec_up_20"] >= 0.25
            and c8["two_way"]["dir_top20"] >= 0.70
            and c8["two_way"]["prec_up_20"] > max(c8["cb_only"]["prec_up_20"], c8["one_way"]["prec_up_20"], b_c8["prec_up_20"], c8["perm_mean"]["prec_up_20"])
            and c8["two_way"]["auprc_up"] > max(c8["cb_only"]["auprc_up"], c8["one_way"]["auprc_up"], b_c8["auprc_up"], c8["perm_mean"]["auprc_up"])
        )
        g2 = (
            c8["two_way"]["progeny_sp"] >= 0.35
            and c8["two_way"]["progeny_sp"] > max(c8["cb_only"]["progeny_sp"], c8["one_way"]["progeny_sp"], b_c8["progeny_sp"], c8["perm_mean"]["progeny_sp"])
        )
        g3 = (
            c4["two_way"]["prec_up_20"] > max(c4["cb_only"]["prec_up_20"], c4["one_way"]["prec_up_20"], b_c4["prec_up_20"], c4["swap"]["prec_up_20"])
            and c4["two_way"]["progeny_sp"] > max(c4["cb_only"]["progeny_sp"], c4["one_way"]["progeny_sp"], b_c4["progeny_sp"])
            and st8["two_way"]["prec_up_20"] > max(st8["cb_only"]["prec_up_20"], st8["one_way"]["prec_up_20"], b_st8["prec_up_20"], st8["swap"]["prec_up_20"])
            and st8["two_way"]["progeny_sp"] > max(st8["cb_only"]["progeny_sp"], st8["one_way"]["progeny_sp"], b_st8["progeny_sp"])
        )
        stab_ok = all(v["contractive"] for v in manifest["stability"][arm_name].values())
        g4 = (
            stab_ok
            and s["sgCTR|4h"]["guardrails"]["all_pass"]
            and s["sgCTR|8h"]["guardrails"]["all_pass"]
            and s["sgSTUB1|4h"]["guardrails"]["all_pass"]
            and s["sgSTUB1|8h"]["guardrails"]["all_pass"]
        )
        gates = {
            "G1_sgCTR_8h_twoway_Q1": bool(g1),
            "G2_sgCTR_8h_Q2_pathway": bool(g2),
            "G3_ultra_early_4h_and_sgSTUB1": bool(g3),
            "G4_safety_and_stability": bool(g4),
        }
        verdicts[arm_name] = {"gates": gates, "n_passed": sum(gates.values()), "n_total": len(gates)}

    sec_sup = bool(
        arm_scores["p28_twoway"]["sgCTR|4h"]["models"]["two_way"]["prec_up_20"]
        > arm_scores["p27_tcr_intracellular"]["sgCTR|4h"]["models"]["two_way"]["prec_up_20"]
        and arm_scores["p28_twoway"]["sgCTR|8h"]["models"]["two_way"]["prec_up_20"]
        > arm_scores["p27_tcr_intracellular"]["sgCTR|8h"]["models"]["two_way"]["prec_up_20"]
    )
    out = {
        "accession": "GSE154040",
        "manifest_sha256": args.manifest_sha256,
        "verdicts": verdicts,
        "secondary_p28_gt_p27_4h_8h": sec_sup,
        "arm_scores": arm_scores,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUT_JSON, json.dumps(out, indent=2) + "\n")

    print("\n================ GSE154040 SINGLE-SHOT STAGE-B REVEAL ================", flush=True)
    for arm_name in ("p28_baseline", "p27_tcr_intracellular", "p28_twoway"):
        s = arm_scores[arm_name]
        print(f"\n[{arm_name}]", flush=True)
        for key in ("sgCTR|4h", "sgCTR|8h", "sgSTUB1|4h", "sgSTUB1|8h"):
            m = s[key]["models"]["two_way"]
            m1 = s[key]["models"]["one_way"]
            ms = s[key]["models"]["swap"]
            mp = s[key]["models"]["perm_mean"]
            gr = s[key]["guardrails"]
            print(
                f"  {key:10s} | 2w P@20={m['prec_up_20']:.3f} ({m['enr_up_20']:5.1f}x) Dir={m['dir_top20']:.2f} "
                f"AUPRC={m['auprc_up']:.3f} PROG={m['progeny_sp']:+.3f} | 1w={m1['prec_up_20']:.3f} "
                f"swap={ms['prec_up_20']:.3f} perm={mp['prec_up_20']:.3f} | t500_d={gr['top500_delta_vs_cb']:+.4f} ratio={gr['full_mae_ratio']:.4f}"
            )
    print(f"\nVERDICTS: {json.dumps(verdicts, indent=2)}")
    print(f"Secondary p28 > p27 at 4h & 8h: {sec_sup}", flush=True)


if __name__ == "__main__":
    main()

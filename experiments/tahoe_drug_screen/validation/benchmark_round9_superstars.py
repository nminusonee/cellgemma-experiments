"""Cross-reference Round 9 Tahoe-100M Superstar vs. Hard-Negative predictions
(plus prior Rounds 3/4/7 single-drug predictions at 0.5 uM) against real
experimental Tahoe-100M pseudobulk differential expression in A549 (CVCL_0023)
and COLO 205 (CVCL_0218).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return round(num / (dx * dy), 4)


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg_rank
        i = j + 1
    return r


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    return pearson_r(_ranks(xs), _ranks(ys))


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    val_dir = Path(__file__).resolve().parent
    res_dir = val_dir.parent / "results"

    ranking = json.loads((val_dir / "tahoe_all_drugs_mhci_ranking.json").read_text(encoding="utf-8"))
    gt_by_drug: dict[str, dict] = {}
    for entry in ranking.get("top_40", []) + ranking.get("bottom_15", []):
        gt_by_drug[entry["drug"].strip().lower()] = entry

    # Also load cross-tumor + multi-MoA benchmarks for prior-round compounds
    cross = json.loads((val_dir / "tahoe_cross_tumor_benchmark.json").read_text(encoding="utf-8"))
    multi = json.loads((val_dir / "tahoe_multi_moa_benchmark.json").read_text(encoding="utf-8"))

    def lookup_gt(drug_name: str, line_key: str) -> dict | None:
        cid = "CVCL_0023" if line_key == "A549" else "CVCL_0218"
        dlow = drug_name.lower()
        # 1. All-drug mine (exact match or prefix like "tofacitinib")
        for k, entry in gt_by_drug.items():
            if k == dlow or (dlow == "tofacitinib" and k == "tofacitinib"):
                if cid in entry.get("per_line", {}):
                    return entry["per_line"][cid]
        # 2. Multi-MoA benchmark
        for entry in multi:
            if entry["drug"].lower() == dlow and line_key in entry.get("per_line", {}):
                return entry["per_line"][line_key]
        # 3. Cross-tumor benchmark
        if isinstance(cross, dict) and "cell_lines" in cross:
            cl_key = "A549_CVCL_0023" if line_key == "A549" else "COLO205_CVCL_0218"
            cl_map = cross["cell_lines"].get(cl_key, {})
            for k, v in cl_map.items():
                if k.strip().lower() == dlow and isinstance(v, dict):
                    return v
        return None

    r9_rows = load_csv(res_dir / "round9_tahoe_superstars_summary.csv")
    r7_rows = load_csv(res_dir / "round7_cdk46_braf_summary.csv")
    r3_rows = load_csv(res_dir / "round3_ifng_factorial_summary.csv")
    r4_rows = load_csv(res_dir / "round4_colo205_summary.csv")

    all_single_preds: dict[tuple[str, str], dict] = {}
    for src_name, rows in (("R3", r3_rows), ("R4", r4_rows), ("R7", r7_rows), ("R9", r9_rows)):
        for r in rows:
            lbl = r["label"]
            if not lbl.endswith("_0.5uM") or lbl.startswith("Combo_"):
                continue
            drug = lbl[:-len("_0.5uM")]
            line = r["cell_line"]
            if line not in ("A549", "COLO205"):
                continue
            all_single_preds[(line, drug)] = {
                "round": src_name,
                "cell_line": line,
                "drug": drug,
                "truncation_pct": float(r["truncation_pct"]),
                "pred_immune_score": float(r["immune_score"]),
                "pred_B2M": float(r["B2M_mean"]),
                "pred_HLA_A": float(r["HLA-A_mean"]),
                "pred_HLA_B": float(r["HLA-B_mean"]),
                "pred_CD274": float(r["CD274_mean"]),
                "pred_PPP1R15A": float(r["PPP1R15A_mean"]),
            }

    out = {"by_line": {}, "round9_combos": []}

    for line in ("A549", "COLO205"):
        matched = []
        r9_only = []
        for (lkey, drug), p in sorted(all_single_preds.items()):
            if lkey != line:
                continue
            gt = lookup_gt(drug, line)
            if not gt or "B2M" not in gt:
                continue
            gt_b2m = float(gt["B2M"])
            gt_hla_a = float(gt.get("HLA-A", 0.0))
            gt_hla_b = float(gt.get("HLA-B", 0.0))
            gt_mhc = round(gt_b2m + gt_hla_a + gt_hla_b, 4)
            gt_cd274 = float(gt["CD274"]) if "CD274" in gt else None
            gt_ppp = float(gt["PPP1R15A"]) if "PPP1R15A" in gt else None
            pred_mhc = round(p["pred_B2M"] + p["pred_HLA_A"] + p["pred_HLA_B"], 4)
            rec = {
                **p,
                "pred_MHC_sum": pred_mhc,
                "gt_B2M": gt_b2m,
                "gt_HLA_A": gt_hla_a,
                "gt_HLA_B": gt_hla_b,
                "gt_MHC_sum": gt_mhc,
                "gt_CD274": gt_cd274,
                "gt_PPP1R15A": gt_ppp,
                "b2m_sign_match": (p["pred_B2M"] >= 0) == (gt_b2m >= 0),
                "mhc_sign_match": (pred_mhc >= 0) == (gt_mhc >= 0),
            }
            matched.append(rec)
            if p["round"] == "R9":
                r9_only.append(rec)

        def summarize(items: list[dict]) -> dict:
            if not items:
                return {"n": 0}
            return {
                "n": len(items),
                "b2m_pearson_r": pearson_r([x["pred_B2M"] for x in items], [x["gt_B2M"] for x in items]),
                "b2m_spearman_rho": spearman_rho([x["pred_B2M"] for x in items], [x["gt_B2M"] for x in items]),
                "mhc_pearson_r": pearson_r([x["pred_MHC_sum"] for x in items], [x["gt_MHC_sum"] for x in items]),
                "mhc_spearman_rho": spearman_rho([x["pred_MHC_sum"] for x in items], [x["gt_MHC_sum"] for x in items]),
                "b2m_sign_agree_pct": round(100.0 * sum(x["b2m_sign_match"] for x in items) / len(items), 1),
                "mhc_sign_agree_pct": round(100.0 * sum(x["mhc_sign_match"] for x in items) / len(items), 1),
            }

        out["by_line"][line] = {
            "all_rounds_summary": summarize(matched),
            "round9_only_summary": summarize(r9_only),
            "records": sorted(matched, key=lambda x: x["gt_MHC_sum"], reverse=True),
        }

    # Summarize Round 9 combos
    for r in r9_rows:
        if r["label"].startswith("Combo_"):
            out["round9_combos"].append({
                "cell_line": r["cell_line"],
                "label": r["label"],
                "truncation_pct": float(r["truncation_pct"]),
                "immune_score": float(r["immune_score"]),
                "B2M_mean": float(r["B2M_mean"]),
                "B2M_pct_gt_0.05": float(r["B2M_pct_gt_0.05"]),
                "HLA-A_mean": float(r["HLA-A_mean"]),
                "HLA-B_mean": float(r["HLA-B_mean"]),
                "PPP1R15A_mean": float(r["PPP1R15A_mean"]),
                "stress_flagged": r["stress_flagged"] == "True",
            })

    out_path = val_dir / "tahoe_round9_superstars_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved benchmark -> {out_path}\n")
    for line in ("A549", "COLO205"):
        info = out["by_line"][line]
        print(f"=== {line} ALL-ROUNDS ({info['all_rounds_summary']}) ===")
        print(f"=== {line} ROUND-9 ONLY ({info['round9_only_summary']}) ===")
        for x in info["records"]:
            print(
                f"  [{x['round']}] {x['drug']:14s} | trunc={x['truncation_pct']:4.1f}% | "
                f"pred_MHC={x['pred_MHC_sum']:+.3f} vs gt_MHC={x['gt_MHC_sum']:+.3f} | "
                f"pred_B2M={x['pred_B2M']:+.3f} vs gt_B2M={x['gt_B2M']:+.3f} | "
                f"gt_CD274={str(x['gt_CD274']):>7s} | pred_PPP={x['pred_PPP1R15A']:+.3f}"
            )
        print()


if __name__ == "__main__":
    main()

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import time
import urllib.parse
import urllib.request

import numpy as np

VAL_DIR = Path(__file__).resolve().parent
V3_PATH = VAL_DIR.parent / "results" / "round1_a549_results.json"
VAL_PATH = VAL_DIR / "tahoe_a549_validation.json"

BENCHMARK_GENES = [
    "B2M",
    "HLA-A",
    "HLA-B",
    "HLA-C",
    "GPNMB",
    "CD274",
    "PPP1R15A",
    "HSPA5",
]

DRUG_MAP = [
    ("Afatinib", "Afatinib"),
    ("Erlotinib", "Erlotinib"),
    ("Binimetinib", "Binimetinib"),
    ("Trametinib", "Trametinib"),
    ("Cobimetinib", "Cobimetinib"),
    ("Osimertinib", "Osimertinib (mesylate)"),
    ("Panobinostat", "Panobinostat"),
    ("Decitabine", "Decitabine"),
    ("Carfilzomib", None),
    ("Ruxolitinib", None),
]


def query_pb_de(cell_id: str, drug_name: str, gene_name: str, retries: int = 3) -> list[dict]:
    where = f'"Cell_ID_Cellosaur"=\'{cell_id}\' AND "drug"=\'{drug_name}\' AND "gene_name"=\'{gene_name}\''
    url = (
        "https://datasets-server.huggingface.co/filter"
        f"?dataset=tahoebio/Tahoe-100M&config=pseudobulk_differential_expression&split=train"
        f"&where={urllib.parse.quote(where)}&length=20"
    )
    for attempt in range(retries):
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=45).read())
            return [r["row"] for r in data.get("rows", [])]
        except Exception:
            if attempt == retries - 1:
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return round(num / (dx * dy), 4)


def main():
    t0 = time.time()
    v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
    v3_stage_b = {r["compound"]: r for r in v3["stage_b"]["summary"]}
    v3_stage_a = {r["compound"]: r for r in v3["stage_a"]["summary"]}

    existing_val = json.loads(VAL_PATH.read_text(encoding="utf-8")) if VAL_PATH.exists() else {}

    # Query (compound, gene) pairs in parallel for fast $0 validation
    jobs = [
        (comp, tdrug, g)
        for comp, tdrug in DRUG_MAP
        if tdrug is not None
        for g in BENCHMARK_GENES
    ]
    print(f"Querying Tahoe-100M A549 pseudobulk_differential_expression ({len(jobs)} queries)...")

    raw_rows: dict[tuple[str, str], list[dict]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(query_pb_de, "CVCL_0023", tdrug, g): (comp, g)
            for comp, tdrug, g in jobs
        }
        for fut in as_completed(futs):
            comp, g = futs[fut]
            raw_rows[(comp, g)] = fut.result()

    results = []
    for comp, tdrug in DRUG_MAP:
        if tdrug is None:
            results.append({"compound": comp, "found_in_tahoe": False})
            continue

        pred_summary = v3_stage_b.get(comp) or v3_stage_a.get(comp)
        pred_source = "Stage_B" if comp in v3_stage_b else ("Stage_A" if comp in v3_stage_a else "None")

        gene_cmp = {}
        dose_curves = {}
        pred_vals, meas_vals = [], []

        for g in BENCHMARK_GENES:
            rows = raw_rows.get((comp, g), [])
            # Group by nominal concentration (0.05, 0.5, 5.0 uM)
            by_conc: dict[str, list[float]] = {}
            for r in rows:
                c_val = round(float(r.get("concentration", 0.0)), 2)
                c_key = f"{c_val} uM"
                by_conc.setdefault(c_key, []).append(float(r["log2FoldChange"]))
            dose_curves[g] = {
                ck: round(sum(vs) / len(vs), 4) for ck, vs in sorted(by_conc.items())
            }

            # Compare 0.5 uM measured mean log2FC against CellGemma 0.5 uM predicted LFC
            meas_05 = dose_curves[g].get("0.5 uM")
            pred_05 = (
                pred_summary["gene_stats"][g]["cell_level"]["mean"]
                if pred_summary
                else None
            )
            gene_cmp[g] = {
                "measured_log2fc_0.5uM": meas_05,
                "predicted_lfc_0.5uM": pred_05,
            }
            if meas_05 is not None and pred_05 is not None:
                pred_vals.append(pred_05)
                meas_vals.append(meas_05)

        r_val = pearson_r(pred_vals, meas_vals)
        sign_agree = (
            round(
                100.0
                * sum(1 for p, m in zip(pred_vals, meas_vals) if (p >= 0) == (m >= 0))
                / len(pred_vals),
                1,
            )
            if pred_vals
            else None
        )

        print(
            f"  {comp:13s} ({pred_source:7s}): r={r_val} sign={sign_agree}% | "
            f"B2M meas={gene_cmp['B2M']['measured_log2fc_0.5uM']} pred={gene_cmp['B2M']['predicted_lfc_0.5uM']} | "
            f"HLA-A meas={gene_cmp['HLA-A']['measured_log2fc_0.5uM']} | "
            f"CD274 meas={gene_cmp['CD274']['measured_log2fc_0.5uM']} | "
            f"PPP1R15A meas={gene_cmp['PPP1R15A']['measured_log2fc_0.5uM']}"
        )

        results.append({
            "compound": comp,
            "tahoe_drug": tdrug,
            "found_in_tahoe": True,
            "pred_source": pred_source,
            "tracked_pearson_r": r_val,
            "tracked_sign_agreement_pct": sign_agree,
            "gene_comparison_0.5uM": gene_cmp,
            "dose_curves_log2fc": dose_curves,
        })

    # Also compute across-drug correlation on B2M at 0.5 uM
    b2m_pairs = [
        (
            r["gene_comparison_0.5uM"]["B2M"]["predicted_lfc_0.5uM"],
            r["gene_comparison_0.5uM"]["B2M"]["measured_log2fc_0.5uM"],
            r["compound"],
        )
        for r in results
        if r.get("found_in_tahoe")
        and r["gene_comparison_0.5uM"]["B2M"]["predicted_lfc_0.5uM"] is not None
        and r["gene_comparison_0.5uM"]["B2M"]["measured_log2fc_0.5uM"] is not None
    ]
    b2m_cross_r = pearson_r([x[0] for x in b2m_pairs], [x[1] for x in b2m_pairs])
    print(f"\nAcross-drug B2M Pearson r (0.5 uM, n={len(b2m_pairs)} drugs): {b2m_cross_r}")

    existing_val["step1a_ground_truth"] = results
    existing_val["step1a_b2m_across_drug_pearson_r"] = b2m_cross_r
    existing_val["step1a_elapsed_sec"] = round(time.time() - t0, 2)
    VAL_PATH.write_text(json.dumps(existing_val, indent=2), encoding="utf-8")
    print(f"Updated {VAL_PATH} in {existing_val['step1a_elapsed_sec']}s")


if __name__ == "__main__":
    main()

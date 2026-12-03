from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import time
import urllib.parse
import urllib.request

VAL_DIR = Path(__file__).resolve().parent
V4_PATH = VAL_DIR.parent / "results" / "round2_dose_lovo_results.json"
OUT_PATH = VAL_DIR / "tahoe_lovo_validation.json"

BENCHMARK_GENES = [
    "B2M",
    "HLA-A",
    "HLA-B",
    "HLA-C",
    "GPNMB",
    "CD274",
    "STAT1",
    "IRF1",
    "PPP1R15A",
    "HSPA5",
]

DRUGS = ["Binimetinib", "Afatinib", "Trametinib", "Erlotinib", "Ruxolitinib"]


def query_pb_de(cell_id: str, drug_name: str, gene_name: str, retries: int = 3) -> list[dict]:
    where = f'"Cell_ID_Cellosaur"=\'{cell_id}\' AND "drug"=\'{drug_name}\' AND "gene_name"=\'{gene_name}\''
    url = (
        "https://datasets-server.huggingface.co/filter"
        "?dataset=tahoebio/Tahoe-100M&config=pseudobulk_differential_expression&split=train"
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
    v4 = json.loads(V4_PATH.read_text(encoding="utf-8"))
    lovo_preds = {
        r["label"]: r
        for r in v4["summaries"]
        if r["arm"] == "LoVo_generalization"
    }

    jobs = [(d, g) for d in DRUGS for g in BENCHMARK_GENES]
    raw_rows = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(query_pb_de, "CVCL_0399", d, g): (d, g)
            for d, g in jobs
        }
        for fut in as_completed(futs):
            raw_rows[futs[fut]] = fut.result()

    out = []
    for d in DRUGS:
        pred_row = lovo_preds.get(f"{d}_0.5uM")
        if not pred_row:
            continue
        gene_cmp = {}
        pred_vals, meas_vals = [], []
        has_any = False
        for g in BENCHMARK_GENES:
            rows = raw_rows.get((d, g), [])
            vals_05 = [
                float(r["log2FoldChange"])
                for r in rows
                if abs(float(r.get("concentration", 0.0)) - 0.5) < 0.05
            ]
            meas = round(sum(vals_05) / len(vals_05), 4) if vals_05 else None
            if meas is not None:
                has_any = True
            pred = pred_row["gene_stats"].get(g, {}).get("mean")
            gene_cmp[g] = {"measured_0.5uM": meas, "predicted_0.5uM": pred}
            if meas is not None and pred is not None:
                pred_vals.append(pred)
                meas_vals.append(meas)
        out.append({
            "drug": d,
            "found_in_tahoe": has_any,
            "pearson_r": pearson_r(pred_vals, meas_vals),
            "sign_agreement_pct": (
                round(100.0 * sum(1 for p, m in zip(pred_vals, meas_vals) if (p >= 0) == (m >= 0)) / len(pred_vals), 1)
                if pred_vals
                else None
            ),
            "genes": gene_cmp,
        })

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    for item in out:
        print(
            f"{item['drug']:12s}: found={item['found_in_tahoe']} r={item['pearson_r']} "
            f"sign={item['sign_agreement_pct']}% | "
            f"B2M={item['genes']['B2M']} | HLA-A={item['genes']['HLA-A']} | CD274={item['genes']['CD274']}"
        )


if __name__ == "__main__":
    main()

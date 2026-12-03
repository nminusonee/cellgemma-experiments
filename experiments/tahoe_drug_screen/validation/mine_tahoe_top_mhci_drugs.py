"""Mine all 0.5 uM drugs in Tahoe-100M pseudobulk_differential_expression for
experimental MHC-I upregulation (B2M, HLA-A, HLA-B) vs CD274 (PD-L1) and
PPP1R15A (ER stress) selectivity using the HuggingFace datasets-server API.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = (
    "https://datasets-server.huggingface.co/filter"
    "?dataset=tahoebio/Tahoe-100M"
    "&config=pseudobulk_differential_expression"
    "&split=train"
)
TARGET_GENES = ["B2M", "HLA-A", "HLA-B", "CD274", "PPP1R15A"]


def fetch_page(gene: str, offset: int, length: int = 100, retries: int = 4) -> dict:
    where = f'"gene_name"=\'{gene}\' AND "concentration"=0.5'
    url = f"{BASE_URL}&where={urllib.parse.quote(where)}&offset={offset}&length={length}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cellgemma-research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def fetch_all_for_gene(gene: str) -> list[dict]:
    first = fetch_page(gene, offset=0, length=100)
    total = int(first.get("num_rows_total", 0))
    rows = [r["row"] for r in first.get("rows", [])]
    print(f"[{gene}] num_rows_total={total} (page 0: {len(rows)} rows)", flush=True)
    if total <= 100:
        return rows
    offsets = list(range(100, total, 100))
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_page, gene, off, 100): off for off in offsets}
        for fut in as_completed(futs):
            data = fut.result()
            rows.extend(r["row"] for r in data.get("rows", []))
    return rows


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    acc: dict[tuple[str, str, str], list[float]] = {}
    total_scanned = 0

    for gene in TARGET_GENES:
        rows = fetch_all_for_gene(gene)
        total_scanned += len(rows)
        for row in rows:
            drug = str(row.get("drug") or "").strip()
            cid = str(row.get("Cell_ID_Cellosaur") or "").strip()
            lfc = row.get("log2FoldChange")
            if not drug or not cid or lfc is None:
                continue
            acc.setdefault((drug, cid, gene), []).append(float(lfc))

    by_drug: dict[str, dict[str, dict[str, float]]] = {}
    for (drug, cid, gene), vals in acc.items():
        by_drug.setdefault(drug, {}).setdefault(cid, {})[gene] = round(sum(vals) / len(vals), 4)

    ranked = []
    for drug, cmap in by_drug.items():
        if len(cmap) < 2:
            continue
        mhc_scores, b2m_vals, hlab_vals, cd274_vals, ppp_vals = [], [], [], [], []
        for cid, gmap in cmap.items():
            if "B2M" not in gmap:
                continue
            mhc = gmap.get("B2M", 0.0) + gmap.get("HLA-A", 0.0) + gmap.get("HLA-B", 0.0)
            mhc_scores.append(mhc)
            b2m_vals.append(gmap["B2M"])
            if "HLA-B" in gmap:
                hlab_vals.append(gmap["HLA-B"])
            if "CD274" in gmap:
                cd274_vals.append(gmap["CD274"])
            if "PPP1R15A" in gmap:
                ppp_vals.append(gmap["PPP1R15A"])
        if len(mhc_scores) < 2:
            continue
        mean_mhc = round(sum(mhc_scores) / len(mhc_scores), 4)
        mean_b2m = round(sum(b2m_vals) / len(b2m_vals), 4)
        mean_hlab = round(sum(hlab_vals) / len(hlab_vals), 4) if hlab_vals else 0.0
        mean_cd274 = round(sum(cd274_vals) / len(cd274_vals), 4) if cd274_vals else 0.0
        mean_ppp = round(sum(ppp_vals) / len(ppp_vals), 4) if ppp_vals else 0.0
        # Selectivity score: high MHC-I sum, penalize positive CD274 and severe ER stress
        selectivity = round(mean_mhc - max(0.0, mean_cd274), 4)
        ranked.append({
            "drug": drug,
            "n_lines": len(mhc_scores),
            "mean_mhc_sum": mean_mhc,
            "mean_b2m": mean_b2m,
            "mean_hlab": mean_hlab,
            "mean_cd274": mean_cd274,
            "mean_ppp1r15a": mean_ppp,
            "selectivity_score": selectivity,
            "per_line": cmap,
        })

    ranked.sort(key=lambda x: x["selectivity_score"], reverse=True)
    res = {
        "source": "tahoebio/Tahoe-100M pseudobulk_differential_expression (0.5 uM)",
        "scanned_rows": total_scanned,
        "n_drugs": len(ranked),
        "top_40": ranked[:40],
        "bottom_15": ranked[-15:],
    }
    out_path = out_dir / "tahoe_all_drugs_mhci_ranking.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nMined {res['n_drugs']} drugs across {res['scanned_rows']} rows -> {out_path}")
    print("\nTOP 25 EXPERIMENTAL MHC-I UP / PD-L1 LOW DRUGS IN TAHOE-100M (0.5 uM):")
    for i, r in enumerate(res["top_40"][:25], 1):
        print(
            f"  {i:2d}. {r['drug']:32s} | lines={r['n_lines']} | sel={r['selectivity_score']:+.3f} | "
            f"MHC={r['mean_mhc_sum']:+.3f} | B2M={r['mean_b2m']:+.3f} | HLA-B={r['mean_hlab']:+.3f} | "
            f"CD274={r['mean_cd274']:+.3f} | PPP={r['mean_ppp1r15a']:+.3f}"
        )
    print("\nBOTTOM 10 (MHC-I SUPPRESSORS / PD-L1 INDUCERS):")
    for i, r in enumerate(res["bottom_15"][-10:], 1):
        print(
            f"  {i:2d}. {r['drug']:32s} | lines={r['n_lines']} | sel={r['selectivity_score']:+.3f} | "
            f"MHC={r['mean_mhc_sum']:+.3f} | B2M={r['mean_b2m']:+.3f} | CD274={r['mean_cd274']:+.3f}"
        )


if __name__ == "__main__":
    main()

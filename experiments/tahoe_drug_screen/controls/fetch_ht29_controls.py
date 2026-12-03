from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import modal

app = modal.App("fetch-ht29-tahoe")
hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "datasets", "huggingface_hub", "numpy", "pyarrow"
)


@app.function(image=img, volumes={"/root/.cache/huggingface": hf_cache}, timeout=600)
def fetch_ht29_and_check_kg(target_genes: list[str], n_cells: int = 10) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem, hf_hub_download

    kg = json.load(open(hf_hub_download("google/cellgemma-e4b", "kg_sentences.json"), encoding="utf-8"))
    kg_upper = {k.upper() for k in kg}
    cand_crispr = ["ADAR", "KDM1A", "EZH2", "PTPN2", "SETDB1", "EGFR", "TBK1", "SOCS1", "CBLB", "ZC3H12A"]
    kg_check = {g: (g in kg_upper) for g in cand_crispr}
    print("KG check for K562 Round 5 CRISPR candidates:", kg_check, flush=True)

    gm = load_dataset("tahoebio/Tahoe-100M", "gene_metadata", split="train")
    token_to_symbol = {int(r["token_id"]): str(r["gene_symbol"]).upper() for r in gm}
    gene_to_idx = {g.upper(): i for i, g in enumerate(target_genes)}
    n_genes = len(target_genes)

    sm = load_dataset("tahoebio/Tahoe-100M", "sample_metadata", split="train")
    dmso_samples = {
        r["sample"]
        for r in sm
        if "DMSO_TF" in str(r.get("drug", "")) or "DMSO_TF" in str(r.get("drugname_drugconc", ""))
    }

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/tahoebio/Tahoe-100M/data/*.parquet"))
    cells = []
    # Start probing around shard 780 where DMSO_TF was found, then stride across shards
    probe_order = list(range(780, len(files), 15)) + list(range(0, 780, 15))
    for idx in probe_order:
        fpath = files[idx]
        with fs.open(fpath, "rb") as f:
            pf = pq.ParquetFile(f)
            tbl = pf.read_row_group(0, columns=["sample"])
            if not (set(tbl["sample"].to_pylist()) & dmso_samples):
                if pf.num_row_groups > 1:
                    tbl2 = pf.read_row_group(pf.num_row_groups - 1, columns=["sample"])
                    if not (set(tbl2["sample"].to_pylist()) & dmso_samples):
                        continue
            for rg in range(pf.num_row_groups):
                sub = pf.read_row_group(rg, columns=["sample", "cell_line_id", "BARCODE_SUB_LIB_ID", "genes", "expressions"])
                for s, cl, bc, gt, ex in zip(
                    sub["sample"].to_pylist(),
                    sub["cell_line_id"].to_pylist(),
                    sub["BARCODE_SUB_LIB_ID"].to_pylist(),
                    sub["genes"].to_pylist(),
                    sub["expressions"].to_pylist(),
                ):
                    if cl == "CVCL_0320" and s in dmso_samples:
                        vec = np.zeros(n_genes, dtype=np.float32)
                        for tok, val in zip(gt, ex):
                            if val <= 0:
                                continue
                            sym = token_to_symbol.get(int(tok))
                            if sym and sym in gene_to_idx:
                                vec[gene_to_idx[sym]] += float(val)
                        tot = float(vec.sum())
                        if tot <= 0:
                            continue
                        vec = np.log1p(vec * (1543.0 / tot))
                        cells.append({
                            "cell_id": bc,
                            "sample": s,
                            "expression": [round(float(x), 6) for x in vec],
                        })
                        if len(cells) >= n_cells:
                            print(f"Collected {len(cells)} CVCL_0320 (HT-29) cells from shard {idx}!", flush=True)
                            return {
                                "kg_check": kg_check,
                                "controls": {
                                    "source_dataset": "tahoebio/Tahoe-100M",
                                    "cell_line": "HT-29",
                                    "cell_line_id": "CVCL_0320",
                                    "organ": "Bowel",
                                    "vehicle": "DMSO_TF",
                                    "target_sum": 1543.0,
                                    "overlap_pct": 100.0,
                                    "genes": target_genes,
                                    "cells": cells,
                                },
                            }
    raise RuntimeError(f"Only found {len(cells)} CVCL_0320 cells")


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


@app.local_entrypoint()
def main():
    ctrl_dir = Path(__file__).resolve().parent
    val_dir = ctrl_dir.parent / "validation"
    a549 = json.loads((ctrl_dir / "a549_controls.json").read_text(encoding="utf-8"))
    res = fetch_ht29_and_check_kg.remote(a549["genes"], 10)
    (ctrl_dir / "ht29_controls.json").write_text(json.dumps(res["controls"]), encoding="utf-8")
    print("KG check:", res["kg_check"])
    print(f"Saved {len(res['controls']['cells'])} HT-29 cells to ht29_controls.json")

    drugs = ["Binimetinib", "Afatinib", "Trametinib", "Erlotinib", "Decitabine", "Panobinostat"]
    genes = ["B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274", "STAT1", "IRF1", "PPP1R15A", "HSPA5", "MYC"]
    gt_rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(query_pb_de, "CVCL_0320", d, g): (d, g) for d in drugs for g in genes}
        for fut in as_completed(futs):
            for r in fut.result():
                gt_rows.append({
                    "drug": r.get("drug"),
                    "concentration": r.get("concentration"),
                    "gene_name": r.get("gene_name"),
                    "log2FoldChange": r.get("log2FoldChange"),
                    "padj": r.get("padj"),
                })
    (val_dir / "tahoe_ht29_ground_truth.json").write_text(json.dumps(gt_rows, indent=2), encoding="utf-8")
    print(f"Saved {len(gt_rows)} HT-29 ground-truth rows to tahoe_ht29_ground_truth.json")

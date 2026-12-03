from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import modal

app = modal.App("fetch-colo205-tahoe")
hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "datasets", "huggingface_hub", "numpy", "pyarrow"
)

OUT_DIR = Path(__file__).resolve().parent
VAL_DIR = OUT_DIR.parent / "validation"


@app.function(image=img, volumes={"/root/.cache/huggingface": hf_cache}, timeout=600)
def fetch_controls(target_genes: list[str], n_cells: int = 10) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem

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
    print(f"DMSO_TF samples: {len(dmso_samples)}", flush=True)

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/tahoebio/Tahoe-100M/data/*.parquet"))
    print(f"Total expression_data parquet shards: {len(files)}", flush=True)

    # Probe shards sparsely to locate DMSO_TF shards, then collect CVCL_0218 cells
    cells = []
    # DMSO_TF is repeated every ~96 samples (once per plate). Probing stride=15 hits plates quickly.
    for idx in range(0, len(files), 15):
        fpath = files[idx]
        with fs.open(fpath, "rb") as f:
            pf = pq.ParquetFile(f)
            # Check first row group metadata/sample & cell_line
            tbl = pf.read_row_group(0, columns=["sample"])
            samples_in_rg = set(tbl["sample"].to_pylist())
            if not (samples_in_rg & dmso_samples):
                # Also check last row group in case DMSO_TF is at end of shard
                if pf.num_row_groups > 1:
                    tbl2 = pf.read_row_group(pf.num_row_groups - 1, columns=["sample"])
                    if not (set(tbl2["sample"].to_pylist()) & dmso_samples):
                        continue
            # Scan this shard's row groups for CVCL_0218 + DMSO_TF
            for rg in range(pf.num_row_groups):
                sub = pf.read_row_group(rg, columns=["sample", "cell_line_id", "BARCODE_SUB_LIB_ID", "genes", "expressions"])
                s_col = sub["sample"].to_pylist()
                c_col = sub["cell_line_id"].to_pylist()
                b_col = sub["BARCODE_SUB_LIB_ID"].to_pylist()
                g_col = sub["genes"].to_pylist()
                e_col = sub["expressions"].to_pylist()
                for s, cl, bc, gt, ex in zip(s_col, c_col, b_col, g_col, e_col):
                    if cl == "CVCL_0218" and s in dmso_samples:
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
                            print(f"Collected {len(cells)} CVCL_0218 cells from shard {idx}!", flush=True)
                            return {
                                "source_dataset": "tahoebio/Tahoe-100M",
                                "cell_line": "COLO 205",
                                "cell_line_id": "CVCL_0218",
                                "organ": "Bowel",
                                "vehicle": "DMSO_TF",
                                "target_sum": 1543.0,
                                "overlap_pct": 100.0,
                                "genes": target_genes,
                                "cells": cells,
                            }
    raise RuntimeError(f"Only found {len(cells)} CVCL_0218 DMSO_TF cells")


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
    a549 = json.loads((OUT_DIR / "a549_controls.json").read_text(encoding="utf-8"))
    controls = fetch_controls.remote(a549["genes"], 10)
    (OUT_DIR / "colo205_controls.json").write_text(json.dumps(controls), encoding="utf-8")
    print(f"Saved {len(controls['cells'])} COLO 205 cells to colo205_controls.json")

    drugs = ["Binimetinib", "Afatinib", "Trametinib", "Erlotinib", "Decitabine", "Panobinostat"]
    genes = ["B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274", "STAT1", "IRF1", "PPP1R15A", "HSPA5", "MYC"]
    gt_rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(query_pb_de, "CVCL_0218", d, g): (d, g) for d in drugs for g in genes}
        for fut in as_completed(futs):
            for r in fut.result():
                gt_rows.append({
                    "drug": r.get("drug"),
                    "concentration": r.get("concentration"),
                    "gene_name": r.get("gene_name"),
                    "log2FoldChange": r.get("log2FoldChange"),
                    "padj": r.get("padj"),
                })
    (VAL_DIR / "tahoe_colo205_ground_truth.json").write_text(json.dumps(gt_rows, indent=2), encoding="utf-8")
    print(f"Saved {len(gt_rows)} COLO 205 ground-truth rows to tahoe_colo205_ground_truth.json")

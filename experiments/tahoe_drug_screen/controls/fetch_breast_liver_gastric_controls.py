"""Extract 10 real DMSO_TF control cells each for Breast TNBC (HS-578T, CVCL_0332),
Liver HCC (SNU-423, CVCL_0366), and Gastric (KATO III, CVCL_0371) directly from
Tahoe-100M parquet shard 780 (zero GPU cost).
"""
from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("fetch-breast-liver-gastric-tahoe")
hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "datasets", "huggingface_hub", "numpy", "pyarrow"
)

TARGET_LINE_IDS = [
    ("CVCL_0332", "HS-578T", "Breast"),
    ("CVCL_0366", "SNU-423", "Liver"),
    ("CVCL_0371", "KATO III", "Stomach"),
]


@app.function(image=img, volumes={"/root/.cache/huggingface": hf_cache}, timeout=600)
def fetch_three_lines(target_genes: list[str], n_cells: int = 10) -> dict:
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

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/tahoebio/Tahoe-100M/data/*.parquet"))
    targets = {cid: [] for cid, _, _ in TARGET_LINE_IDS}
    info_map = {cid: (name, org) for cid, name, org in TARGET_LINE_IDS}

    # Shard 780 is known to contain >=11 DMSO_TF cells for all 3 lines; fallback to 781 if needed
    for shard_idx in (780, 781, 782):
        if all(len(v) >= n_cells for v in targets.values()):
            break
        with fs.open(files[shard_idx], "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                if all(len(v) >= n_cells for v in targets.values()):
                    break
                sub = pf.read_row_group(
                    rg,
                    columns=["sample", "cell_line_id", "BARCODE_SUB_LIB_ID", "genes", "expressions"],
                )
                for s, cl, bc, gt, ex in zip(
                    sub["sample"].to_pylist(),
                    sub["cell_line_id"].to_pylist(),
                    sub["BARCODE_SUB_LIB_ID"].to_pylist(),
                    sub["genes"].to_pylist(),
                    sub["expressions"].to_pylist(),
                ):
                    if cl in targets and len(targets[cl]) < n_cells and s in dmso_samples:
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
                        targets[cl].append({
                            "cell_id": bc,
                            "sample": s,
                            "expression": [round(float(x), 6) for x in vec],
                        })

    out = {}
    for cid, cells in targets.items():
        cname, org = info_map[cid]
        out[cid] = {
            "source_dataset": "tahoebio/Tahoe-100M",
            "cell_line": cname,
            "cell_line_id": cid,
            "organ": org,
            "vehicle": "DMSO_TF",
            "target_sum": 1543.0,
            "overlap_pct": 100.0,
            "genes": target_genes,
            "cells": cells,
        }
    return out


@app.local_entrypoint()
def main():
    ctrl_dir = Path(__file__).resolve().parent
    a549 = json.loads((ctrl_dir / "a549_controls.json").read_text(encoding="utf-8"))
    res = fetch_three_lines.remote(a549["genes"], 10)
    saved = []
    for cid, payload in res.items():
        slug = payload["cell_line"].lower().replace("-", "_").replace(" ", "_")
        p = ctrl_dir / f"{slug}_controls.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        saved.append((p.name, payload["cell_line"], payload["organ"], len(payload["cells"])))
    print("Saved 3 new organ-lineage controls:", saved)

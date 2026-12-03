import json
from pathlib import Path
import modal

app = modal.App("fetch-mcf7-skmel30-tahoe")
hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "datasets", "huggingface_hub", "numpy", "pyarrow"
)


@app.function(image=img, volumes={"/root/.cache/huggingface": hf_cache}, timeout=600)
def fetch_two_lines(target_genes: list[str], n_cells: int = 10) -> dict:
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
    # First inspect shard 780 directly to see which cell lines are present in DMSO_TF!
    from collections import Counter
    cl_meta = load_dataset("tahoebio/Tahoe-100M", "cell_line_metadata", split="train")
    id_to_info = {}
    for r in cl_meta:
        cid = r.get("Cell_ID_Cellosaur")
        if cid and cid not in id_to_info:
            id_to_info[cid] = (r.get("cell_name"), r.get("Organ"))

    with fs.open(files[780], "rb") as f:
        pf = pq.ParquetFile(f)
        cnt = Counter()
        for rg in range(pf.num_row_groups):
            sub = pf.read_row_group(rg, columns=["sample", "cell_line_id"])
            for s, cl in zip(sub["sample"].to_pylist(), sub["cell_line_id"].to_pylist()):
                if s in dmso_samples:
                    cnt[cl] += 1
        print("Top DMSO_TF cell lines in shard 780:", [(cl, n, id_to_info.get(cl)) for cl, n in cnt.most_common(25)], flush=True)

    # Pick the top non-colon, non-A549 lines present in shard 780 (prefer Breast/Skin/Pancreas/Lung)
    # Try CVCL_0031 (MCF-7) and CVCL_0039 (SK-MEL-30) if >=10 in shard 780; else pick top Pancreas & Lung/Skin/Breast lines from shard 780!
    chosen = []
    for preferred_org in ("Pancreas", "Skin", "Breast", "Lung", "Stomach", "CNS/Brain"):
        for cl, n in cnt.most_common():
            if cl in ("CVCL_0023", "CVCL_0399", "CVCL_0218", "CVCL_0320") or cl in chosen or n < n_cells:
                continue
            info = id_to_info.get(cl, (cl, "Unknown"))
            if info[1] == preferred_org:
                chosen.append(cl)
                break
        if len(chosen) >= 2:
            break
    print("Selected 2 new organ-lineage lines from shard 780:", [(c, id_to_info.get(c)) for c in chosen], flush=True)

    targets = {c: [] for c in chosen}
    with fs.open(files[780], "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            if all(len(v) >= n_cells for v in targets.values()):
                break
            sub = pf.read_row_group(rg, columns=["sample", "cell_line_id", "BARCODE_SUB_LIB_ID", "genes", "expressions"])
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
    for cl in chosen:
        cname, org = id_to_info.get(cl, (cl, "Unknown"))
        out[cl] = {
            "source_dataset": "tahoebio/Tahoe-100M",
            "cell_line": cname,
            "cell_line_id": cl,
            "organ": org,
            "vehicle": "DMSO_TF",
            "target_sum": 1543.0,
            "overlap_pct": 100.0,
            "genes": target_genes,
            "cells": targets[cl],
        }
    return out


@app.local_entrypoint()
def main():
    ctrl_dir = Path(__file__).resolve().parent
    a549 = json.loads((ctrl_dir / "a549_controls.json").read_text(encoding="utf-8"))
    res = fetch_two_lines.remote(a549["genes"], 10)
    saved = []
    for cl, payload in res.items():
        slug = payload["cell_line"].lower().replace("-", "").replace(" ", "_")
        p = ctrl_dir / f"{slug}_controls.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        saved.append((p.name, payload["cell_line"], payload["organ"], len(payload["cells"])))
    print("Saved new lineage controls:", saved)

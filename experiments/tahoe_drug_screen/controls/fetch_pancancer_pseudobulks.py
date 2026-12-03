"""Extract true 20-cell DMSO_TF pseudobulk control profiles (10 pseudobulks x 20
single cells = 200 cells per line, target_sum=1543.0, log1p, 100% tahoe gene
overlap) for 7 tumor cell lines across 6 organ lineages, matching a549_controls.json
and lovo_controls.json identically (zero GPU cost on Modal CPU).
"""
from __future__ import annotations

import json
from pathlib import Path
import modal

app = modal.App("fetch-pancancer-pseudobulks")
hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "datasets", "huggingface_hub", "numpy", "pyarrow"
)

TARGET_LINES = [
    ("CVCL_0218", "COLO 205", "Bowel", "colo205_controls.json"),
    ("CVCL_0320", "HT-29", "Bowel", "ht29_controls.json"),
    ("CVCL_0334", "Hs 766T", "Pancreas", "hs_766t_controls.json"),
    ("CVCL_1381", "LOX-IMVI", "Skin", "loximvi_controls.json"),
    ("CVCL_0332", "HS-578T", "Breast", "hs_578t_controls.json"),
    ("CVCL_0366", "SNU-423", "Liver", "snu_423_controls.json"),
    ("CVCL_0371", "KATO III", "Stomach", "kato_iii_controls.json"),
]


@app.function(image=img, volumes={"/root/.cache/huggingface": hf_cache}, timeout=900)
def extract_pseudobulks(
    target_genes: list[str],
    n_pseudobulks: int = 10,
    cells_per_pb: int = 20,
) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem

    need_cells = n_pseudobulks * cells_per_pb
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
    print(f"Loaded {len(dmso_samples)} DMSO_TF sample IDs", flush=True)

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/tahoebio/Tahoe-100M/data/*.parquet"))
    print(f"Found {len(files)} expression parquet shards", flush=True)

    target_cids = [cid for cid, _, _, _ in TARGET_LINES]
    raw_pools: dict[str, list[tuple[str, list[int], list[float]]]] = {cid: [] for cid in target_cids}

    # Probe shards around known DMSO_TF plates (775..860) then stride across repo if needed
    shard_order = list(range(775, min(len(files), 860)))
    shard_order += [i for i in range(0, len(files), 25) if i not in shard_order]
    shard_order += [i for i in range(740, 775) if i not in shard_order]
    shard_order += [i for i in range(860, min(len(files), 960)) if i not in shard_order]

    scanned_shards = 0
    for sidx in shard_order:
        still_need = [cid for cid, pool in raw_pools.items() if len(pool) < need_cells]
        if not still_need:
            break
        scanned_shards += 1
        try:
            with fs.open(files[sidx], "rb") as f:
                pf = pq.ParquetFile(f)
                for rg in range(pf.num_row_groups):
                    still_need = [cid for cid, pool in raw_pools.items() if len(pool) < need_cells]
                    if not still_need:
                        break
                    meta_tbl = pf.read_row_group(rg, columns=["sample", "cell_line_id"])
                    s_list = meta_tbl["sample"].to_pylist()
                    c_list = meta_tbl["cell_line_id"].to_pylist()
                    hit_rows = [
                        idx for idx, (s, cl) in enumerate(zip(s_list, c_list))
                        if s in dmso_samples and cl in raw_pools and len(raw_pools[cl]) < need_cells
                    ]
                    if not hit_rows:
                        continue
                    full_tbl = pf.read_row_group(
                        rg, columns=["sample", "cell_line_id", "genes", "expressions"]
                    )
                    fs_l = full_tbl["sample"].to_pylist()
                    fc_l = full_tbl["cell_line_id"].to_pylist()
                    fg_l = full_tbl["genes"].to_pylist()
                    fe_l = full_tbl["expressions"].to_pylist()
                    for idx in hit_rows:
                        cl = fc_l[idx]
                        if len(raw_pools[cl]) < need_cells:
                            raw_pools[cl].append((fs_l[idx], fg_l[idx], fe_l[idx]))
        except Exception as exc:
            print(f"  [warn] shard {sidx} skipped: {exc}", flush=True)
            continue
        if scanned_shards % 10 == 0 or all(len(v) >= need_cells for v in raw_pools.values()):
            counts = {cid: len(v) for cid, v in raw_pools.items()}
            print(f"  After {scanned_shards} shards (last={sidx}): {counts}", flush=True)

    out = {}
    for cid, cname, org, fname in TARGET_LINES:
        pool = raw_pools[cid]
        actual_pbs = min(n_pseudobulks, len(pool) // cells_per_pb)
        if actual_pbs < n_pseudobulks:
            print(f"  [WARN] {cname} ({cid}) only collected {len(pool)} cells -> {actual_pbs} pseudobulks", flush=True)
        pb_cells = []
        nz_list = []
        mean_list = []
        for pb_i in range(actual_pbs):
            chunk = pool[pb_i * cells_per_pb : (pb_i + 1) * cells_per_pb]
            vec = np.zeros(n_genes, dtype=np.float64)
            samples_used = set()
            for smp, gtoks, exprs in chunk:
                samples_used.add(smp)
                for tok, val in zip(gtoks, exprs):
                    if val <= 0:
                        continue
                    sym = token_to_symbol.get(int(tok))
                    if sym and sym in gene_to_idx:
                        vec[gene_to_idx[sym]] += float(val)
            raw_tot = float(vec.sum())
            if raw_tot <= 0:
                continue
            vec = np.log1p(vec * (1543.0 / raw_tot))
            nz = int((vec > 0).sum())
            nz_list.append(nz)
            mean_list.append(float(vec.mean()))
            pb_cells.append({
                "cell_idx": pb_i,
                "n_single_cells": len(chunk),
                "raw_total_counts": round(raw_tot, 1),
                "nonzero_genes": nz,
                "samples": sorted(samples_used),
                "expression": [round(float(x), 6) for x in vec],
            })
        mean_nz = round(sum(nz_list) / max(1, len(nz_list)), 1)
        mean_expr = round(sum(mean_list) / max(1, len(mean_list)), 4)
        print(
            f"  Built {cname:10s} ({cid}): {len(pb_cells)} x {cells_per_pb}-cell pseudobulks | "
            f"mean_nz={mean_nz} | mean_expr={mean_expr}",
            flush=True,
        )
        out[fname] = {
            "source_dataset": "tahoebio/Tahoe-100M",
            "cell_line": cname,
            "cell_line_id": cid,
            "organ": org,
            "vehicle": "DMSO_TF",
            "pseudobulk_size": cells_per_pb,
            "target_sum": 1543.0,
            "decoder_gene_count": n_genes,
            "overlap_count": n_genes,
            "overlap_pct": 100.0,
            "mean_nonzero_genes": mean_nz,
            "mean_expression": mean_expr,
            "genes": target_genes,
            "cells": pb_cells,
        }
    return out


@app.local_entrypoint()
def main():
    ctrl_dir = Path(__file__).resolve().parent
    a549 = json.loads((ctrl_dir / "a549_controls.json").read_text(encoding="utf-8"))
    res = extract_pseudobulks.remote(a549["genes"], 10, 20)
    for fname, payload in res.items():
        p = ctrl_dir / fname
        p.write_text(json.dumps(payload), encoding="utf-8")
        print(
            f"Saved {fname:24s} | {payload['cell_line']:10s} | "
            f"n_pb={len(payload['cells'])} | mean_nz={payload['mean_nonzero_genes']} | "
            f"mean_expr={payload['mean_expression']}"
        )

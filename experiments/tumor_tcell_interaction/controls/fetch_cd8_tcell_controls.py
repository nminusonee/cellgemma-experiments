import json
from pathlib import Path
import modal

app = modal.App("fetch-cd8-tcell-controls")
hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "scanpy", "anndata", "huggingface_hub", "safetensors", "torch", "numpy"
)

OUT_DIR = Path(__file__).resolve().parent


@app.function(image=img, volumes={"/root/.cache/huggingface": hf_cache}, timeout=300)
def build_cd8_controls(n_profiles: int = 10, cells_per_pseudobulk: int = 15) -> dict:
    import numpy as np
    import safetensors.torch
    import scanpy as sc
    from huggingface_hub import hf_hub_download

    # 1. Inspect bn0.running_mean[-1] across tahoe & dong to match dong's expression scale
    for name in ("tahoe", "dong", "parse"):
        w = safetensors.torch.load_file(
            hf_hub_download("google/cellgemma-e4b", f"decoders/{name}/model.safetensors")
        )
        ctrl_mean = float(w["bn0.running_mean"][-1])
        ctrl_var = float(w["bn0.running_var"][-1])
        print(f"Decoder [{name}] training ctrl mean={ctrl_mean:.4f}, std={ctrl_var**0.5:.4f}", flush=True)

    dong_md = json.load(
        open(hf_hub_download("google/cellgemma-e4b", "decoders/dong/mean_delta_global.json"), encoding="utf-8")
    )
    dong_genes = list(dong_md.keys())
    dong_upper = [g.upper() for g in dong_genes]
    dong_w = safetensors.torch.load_file(
        hf_hub_download("google/cellgemma-e4b", "decoders/dong/model.safetensors")
    )
    dong_target_ctrl_mean = float(dong_w["bn0.running_mean"][-1])

    # 2. Load 10x Genomics PBMC3k raw counts
    print("Downloading 10x PBMC3k via scanpy...", flush=True)
    adata = sc.datasets.pbmc3k()
    var_upper = [str(g).upper() for g in adata.var_names]
    var_to_idx = {}
    for i, g in enumerate(var_upper):
        if g not in var_to_idx:
            var_to_idx[g] = i

    overlap = [g for g in dong_upper if g in var_to_idx]
    overlap_pct = round(100.0 * len(overlap) / len(dong_upper), 2)
    print(f"PBMC3k vs dong overlap: {len(overlap)}/{len(dong_upper)} ({overlap_pct}%)", flush=True)
    assert overlap_pct >= 90.0, f"Overlap < 90%: {overlap_pct}%"

    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)

    # Identify pure CD8+ T cells: CD3D > 0, (CD8A > 0 or CD8B > 0), CD4 == 0, MS4A1 == 0, LYZ == 0
    cd3d = X[:, var_to_idx["CD3D"]]
    cd8a = X[:, var_to_idx["CD8A"]]
    cd8b = X[:, var_to_idx["CD8B"]]
    cd4 = X[:, var_to_idx["CD4"]]
    ms4a1 = X[:, var_to_idx["MS4A1"]]
    lyz = X[:, var_to_idx["LYZ"]]

    mask = (cd3d > 0) & ((cd8a > 0) | (cd8b > 0)) & (cd4 == 0) & (ms4a1 == 0) & (lyz == 0)
    cd8_indices = np.where(mask)[0]
    print(f"Found {len(cd8_indices)} pure CD8+ T cells in PBMC3k", flush=True)
    assert len(cd8_indices) >= n_profiles * 5, f"Too few CD8+ T cells: {len(cd8_indices)}"

    # Map matrix to exact dong gene order
    col_map = [var_to_idx.get(g, -1) for g in dong_upper]
    mapped = np.zeros((len(cd8_indices), len(dong_upper)), dtype=np.float32)
    for j, src_col in enumerate(col_map):
        if src_col >= 0:
            mapped[:, j] = X[cd8_indices, src_col]

    # Calibrate target_sum on pseudobulks so mean nonzero log1p expression matches dong's bn0 ctrl mean
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(cd8_indices))
    chunk = max(cells_per_pseudobulk, len(cd8_indices) // n_profiles)
    raw_pbs = []
    for i in range(n_profiles):
        start = (i * chunk) % len(cd8_indices)
        idxs = [perm[(start + k) % len(cd8_indices)] for k in range(cells_per_pseudobulk)]
        raw_pbs.append(mapped[idxs].sum(axis=0))

    # Standard 10k normalization check vs dong bn0 ctrl mean
    best_ts, best_diff = 10000.0, 1e9
    for ts in (1000.0, 1543.0, 2000.0, 5000.0, 10000.0, 20000.0):
        vals = []
        for pb in raw_pbs:
            tot = float(pb.sum())
            lp = np.log1p(pb * (ts / tot))
            nz = lp[lp > 0]
            vals.append(float(nz.mean()))
        m = sum(vals) / len(vals)
        print(f"  target_sum={ts:7.1f} -> mean_nonzero_log1p={m:.4f} (dong bn0={dong_target_ctrl_mean:.4f})", flush=True)
        if abs(m - dong_target_ctrl_mean) < best_diff:
            best_diff = abs(m - dong_target_ctrl_mean)
            best_ts = ts

    print(f"Selected calibrated target_sum={best_ts}", flush=True)

    cells = []
    for i, pb in enumerate(raw_pbs):
        tot = float(pb.sum())
        vec = np.log1p(pb * (best_ts / tot))
        cells.append({
            "cell_id": f"pbmc3k_cd8_pb_{i:02d}",
            "cell_type": "CD8+ T cell (pseudobulk n=15)",
            "cd3d_expr": round(float(vec[dong_upper.index("CD3D")]), 4),
            "cd8a_expr": round(float(vec[dong_upper.index("CD8A")]), 4),
            "nkg7_expr": round(float(vec[dong_upper.index("NKG7")]), 4),
            "expression": [round(float(x), 6) for x in vec],
        })

    return {
        "source_dataset": "10x Genomics PBMC3k (scanpy.datasets.pbmc3k)",
        "decoder": "dong",
        "cell_type": "CD8+ T cell",
        "pseudobulk_size": cells_per_pseudobulk,
        "target_sum": best_ts,
        "dong_bn0_ctrl_mean": round(dong_target_ctrl_mean, 4),
        "overlap_pct": overlap_pct,
        "genes": dong_upper,
        "cells": cells,
    }


@app.local_entrypoint()
def main():
    payload = build_cd8_controls.remote(10, 15)
    out_path = OUT_DIR / "cd8_tcell_controls.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"Saved {len(payload['cells'])} CD8+ T-cell pseudobulk controls "
        f"(overlap={payload['overlap_pct']}%, target_sum={payload['target_sum']}) to {out_path}"
    )

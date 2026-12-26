"""Modal GPU (ananimm052) trainer for a strictly zero-leakage CytoSig + PROGENy + OmniPath
graph-propagated cytokine response operator.

Trains ONLY on external public priors (CytoSig centroids, PROGENy pathway footprints,
and OmniPath signaling/CollecTRI edges) — NEVER touches target co-culture studies.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import modal

APP_NAME = "cellduoreplay-cytosig-propagator"
app = modal.App(APP_NAME)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.1",
    "numpy==1.26.4",
    "scipy==1.14.1",
)


@app.function(image=image, gpu="T4", timeout=600)
def train_propagator_gpu(
    cytosig_tsv_bytes: bytes,
    progeny_tsv_bytes: bytes,
    sig_tsv_bytes: bytes,
    grn_tsv_bytes: bytes,
    epochs: int = 200,
    lr: float = 3e-3,
) -> dict:
    """Train a regularized PROGENy + 2-hop OmniPath/CollecTRI propagator on CytoSig genes.

    Uses 5-fold gene cross-validation on CytoSig to verify out-of-gene generalization,
    then fits on all CytoSig genes and predicts calibrated responses for all genes in
    the union of CytoSig, PROGENy, and OmniPath/CollecTRI.
    """
    import numpy as np
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Parse CytoSig centroid matrix (genes x 43 cytokines)
    cyto_reader = csv.reader(io.StringIO(cytosig_tsv_bytes.decode("utf-8", errors="ignore")), delimiter="\t")
    cyto_header = next(cyto_reader)
    cytokines = [c.strip() for c in cyto_header]
    cyto_map: dict[str, np.ndarray] = {}
    for row in cyto_reader:
        if len(row) < len(cytokines) + 1:
            continue
        g = row[0].strip().upper()
        if not g:
            continue
        vals = []
        ok = True
        for v in row[1 : len(cytokines) + 1]:
            try:
                vals.append(float(v))
            except ValueError:
                ok = False
                break
        if ok:
            cyto_map[g] = np.asarray(vals, dtype=np.float32)

    # 2. Parse PROGENy annotations (genes x 14 pathways)
    progeny_records: dict[str, dict[str, str]] = {}
    prog_reader = csv.DictReader(io.StringIO(progeny_tsv_bytes.decode("utf-8", errors="ignore")), delimiter="\t")
    for row in prog_reader:
        rid = row.get("record_id", "")
        g = (row.get("genesymbol") or "").strip().upper()
        if not rid or not g:
            continue
        rec = progeny_records.setdefault(rid, {"gene": g})
        lbl = row.get("label", "")
        if lbl in ("pathway", "weight", "p_value"):
            rec[lbl] = row.get("value", "")

    pathways = sorted({r["pathway"] for r in progeny_records.values() if "pathway" in r})
    p_idx = {p: i for i, p in enumerate(pathways)}
    progeny_map: dict[str, np.ndarray] = {}
    for r in progeny_records.values():
        if "pathway" not in r or "weight" not in r:
            continue
        try:
            w = float(r["weight"])
            pval = float(r.get("p_value", "1.0"))
        except ValueError:
            continue
        if pval > 0.05:
            continue
        g = r["gene"]
        vec = progeny_map.setdefault(g, np.zeros(len(pathways), dtype=np.float32))
        vec[p_idx[r["pathway"]]] = w

    # 3. Parse OmniPath signaling + CollecTRI GRN edges (signed)
    edges: list[tuple[str, str, float]] = []
    for raw_bytes in (sig_tsv_bytes, grn_tsv_bytes):
        reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8", errors="ignore")), delimiter="\t")
        for row in reader:
            src = (row.get("source_genesymbol") or "").strip().upper()
            tgt = (row.get("target_genesymbol") or "").strip().upper()
            if not src or not tgt or src == tgt:
                continue
            stim = row.get("is_stimulation") in ("1", "True", "true")
            inhib = row.get("is_inhibition") in ("1", "True", "true")
            if stim and not inhib:
                edges.append((src, tgt, 1.0))
            elif inhib and not stim:
                edges.append((src, tgt, -1.0))

    # Build unified gene universe
    all_genes = sorted(set(cyto_map.keys()) | set(progeny_map.keys()) | {t for _, t, _ in edges} | {s for s, _, _ in edges})
    g_idx = {g: i for i, g in enumerate(all_genes)}
    n_genes = len(all_genes)
    n_cyto = len(cytokines)
    n_prog = len(pathways)

    # Feature matrix X_prog: (n_genes, n_prog)
    X_prog = np.zeros((n_genes, n_prog), dtype=np.float32)
    for g, vec in progeny_map.items():
        X_prog[g_idx[g]] = vec

    # Normalize incoming graph adjacency A_in: (n_genes, n_genes) sparse
    in_deg = np.zeros(n_genes, dtype=np.float32)
    row_i, col_j, val_e = [], [], []
    for src, tgt, sign in edges:
        ti, si = g_idx[tgt], g_idx[src]
        row_i.append(ti)
        col_j.append(si)
        val_e.append(sign)
        in_deg[ti] += 1.0
    in_deg = np.maximum(in_deg, 1.0)
    norm_vals = [v / np.sqrt(in_deg[r]) for r, v in zip(row_i, val_e)]

    indices = torch.tensor([row_i, col_j], dtype=torch.long, device=device)
    values = torch.tensor(norm_vals, dtype=torch.float32, device=device)
    A_sp = torch.sparse_coo_tensor(indices, values, (n_genes, n_genes), device=device).coalesce()

    # Target matrix Y_cyto for known CytoSig genes
    known_mask = np.array([g in cyto_map for g in all_genes], dtype=bool)
    known_indices = np.where(known_mask)[0]
    Y_full = np.zeros((n_genes, n_cyto), dtype=np.float32)
    for g, vec in cyto_map.items():
        Y_full[g_idx[g]] = vec

    X_t = torch.tensor(X_prog, device=device)
    Y_t = torch.tensor(Y_full, device=device)

    class PropagatorNet(nn.Module):
        def __init__(self, n_p: int, n_c: int, hidden: int = 64):
            super().__init__()
            self.prog_net = nn.Sequential(
                nn.Linear(n_p, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, n_c),
            )
            self.alpha1 = nn.Parameter(torch.tensor(0.25))
            self.alpha2 = nn.Parameter(torch.tensor(0.10))

        def forward(self, x_prog: torch.Tensor, y_seed: torch.Tensor) -> torch.Tensor:
            h0 = self.prog_net(x_prog)
            # 1-hop and 2-hop graph propagation from masked seed + PROGENy features
            prop1 = torch.sparse.mm(A_sp, y_seed + h0)
            prop2 = torch.sparse.mm(A_sp, prop1)
            return h0 + self.alpha1 * prop1 + self.alpha2 * prop2

    # 5-fold cross-validation over CytoSig genes to measure held-out gene R2 & Pearson r
    rng = np.random.default_rng(42)
    perm = rng.permutation(known_indices)
    folds = np.array_split(perm, 5)
    val_corrs = []
    for f_idx, val_idx in enumerate(folds):
        train_mask = known_mask.copy()
        train_mask[val_idx] = False
        seed = torch.zeros_like(Y_t)
        seed[train_mask] = Y_t[train_mask]

        model = PropagatorNet(n_prog, n_cyto).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            # Mask out 20% of training genes each step so the network learns to propagate
            drop = torch.rand(n_genes, device=device) > 0.2
            step_seed = seed * drop.unsqueeze(1).float()
            pred = model(X_t, step_seed)
            loss = torch.mean((pred[train_mask] - Y_t[train_mask]) ** 2)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(X_t, seed)[val_idx].cpu().numpy().ravel()
            true_val = Y_full[val_idx].ravel()
            r = float(np.corrcoef(pred_val, true_val)[0, 1])
            val_corrs.append(r)

    # Fit final model on all CytoSig genes to predict non-CytoSig genes
    seed_all = torch.zeros_like(Y_t)
    seed_all[known_mask] = Y_t[known_mask]
    final_model = PropagatorNet(n_prog, n_cyto).to(device)
    opt = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=1e-2)
    for _ in range(epochs):
        final_model.train()
        opt.zero_grad()
        drop = torch.rand(n_genes, device=device) > 0.2
        step_seed = seed_all * drop.unsqueeze(1).float()
        pred = final_model(X_t, step_seed)
        loss = torch.mean((pred[known_mask] - Y_t[known_mask]) ** 2)
        loss.backward()
        opt.step()

    final_model.eval()
    with torch.no_grad():
        pred_all = final_model(X_t, seed_all).cpu().numpy()

    # Keep exact experimental CytoSig values for known genes; use calibrated predicted values
    # (shrunk by CV correlation for conservative zero-shot uncertainty) for newly imputed genes!
    mean_cv_r = float(np.mean(val_corrs))
    shrink = max(0.0, min(1.0, mean_cv_r))
    expanded = np.where(known_mask[:, None], Y_full, shrink * pred_all)

    # Export as TSV matching CytoSig centroid format
    out_buf = io.StringIO()
    writer = csv.writer(out_buf, delimiter="\t", lineterminator="\n")
    writer.writerow(cytokines)
    n_imputed = 0
    for i, g in enumerate(all_genes):
        row_vals = expanded[i]
        if not known_mask[i] and float(np.max(np.abs(row_vals))) < 0.25:
            continue
        if not known_mask[i]:
            n_imputed += 1
        writer.writerow([g, *(f"{v:.5f}" for v in row_vals)])

    return {
        "device": str(device),
        "n_known_genes": int(known_mask.sum()),
        "n_imputed_genes": int(n_imputed),
        "n_pathways": n_prog,
        "n_edges": len(edges),
        "cv_pearson_folds": [round(r, 4) for r in val_corrs],
        "cv_pearson_mean": round(mean_cv_r, 4),
        "alpha1": round(float(final_model.alpha1.item()), 4),
        "alpha2": round(float(final_model.alpha2.item()), 4),
        "expanded_tsv": out_buf.getvalue(),
    }


@app.local_entrypoint()
def main(
    prior_dir: str,
    species: str = "mouse",
    out_tsv: str = "",
    epochs: int = 200,
):
    pdir = Path(prior_dir)
    cytosig_bytes = (pdir / "cytosig_centroid.tsv").read_bytes()
    progeny_bytes = (pdir / "omnipath_progeny.tsv").read_bytes()
    sig_bytes = (pdir / f"omnipath_sig_{species}.tsv").read_bytes()
    grn_bytes = (pdir / f"omnipath_grn_{species}.tsv").read_bytes()

    res = train_propagator_gpu.remote(
        cytosig_tsv_bytes=cytosig_bytes,
        progeny_tsv_bytes=progeny_bytes,
        sig_tsv_bytes=sig_bytes,
        grn_tsv_bytes=grn_bytes,
        epochs=epochs,
    )
    tsv_text = res.pop("expanded_tsv")
    print(json.dumps(res, indent=2))
    if out_tsv:
        Path(out_tsv).write_text(tsv_text, encoding="utf-8")
        print(f"Wrote expanded CytoSig+PROGENy+OmniPath matrix to {out_tsv}")

"""Modal GPU (ananimm052) zero-leakage calibration for iterative two-way cell-to-cell rollout.

Strictly zero-leakage (never touches GSE264477, GSE168405, or GSE359667):
  1. Trains a 5-fold ensemble PropagatorNet on external CytoSig-expand (51 cytokines, 6,467 genes)
     + PROGENy (14 pathways) + OmniPath/CollecTRI to produce both expanded responses and
     per-gene epistemic uncertainty / confidence weights c_g in [0, 1].
  2. Calibrates physical amplitude (alpha_cal: CytoSig z-score -> log1p(CPM)) and kinetics
     (gamma_cal: relaxation rate in hr^-1) on external 9-timepoint cytokine RNA-seq (GSE129486,
     TNF / TNF+IL17A at 0, 2, 4, 6, 8, 10, 12, 18, 24h).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path

import modal

APP_NAME = "cell-replay-iterative-calibrator"
app = modal.App(APP_NAME)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.1",
    "numpy==1.26.4",
    "scipy==1.14.1",
    "mygene==3.2.2",
)


@app.function(image=image, gpu="T4", timeout=900)
def calibrate_on_gpu(
    cytosig_tsv_bytes: bytes,
    progeny_tsv_bytes: bytes,
    sig_tsv_bytes: bytes,
    grn_tsv_bytes: bytes,
    gse129486_meta_gz: bytes,
    gse129486_counts_gz: bytes,
    epochs: int = 200,
    lr: float = 3e-3,
) -> dict:
    import mygene
    import numpy as np
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Parse CytoSig expanded matrix (genes x 51 cytokines)
    cyto_reader = csv.reader(io.StringIO(cytosig_tsv_bytes.decode("utf-8", errors="ignore")), delimiter="\t")
    cytokines = [c.strip() for c in next(cyto_reader)]
    cyto_map: dict[str, np.ndarray] = {}
    for row in cyto_reader:
        if len(row) < len(cytokines) + 1:
            continue
        g = row[0].strip().upper()
        if not g:
            continue
        try:
            vals = np.asarray([float(v) for v in row[1 : len(cytokines) + 1]], dtype=np.float32)
        except ValueError:
            continue
        cyto_map[g] = vals

    # 2. Parse PROGENy annotations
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
        vec = progeny_map.setdefault(r["gene"], np.zeros(len(pathways), dtype=np.float32))
        vec[p_idx[r["pathway"]]] = w

    # 3. Parse OmniPath signed edges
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

    all_genes = sorted(
        set(cyto_map.keys()) | set(progeny_map.keys()) | {t for _, t, _ in edges} | {s for s, _, _ in edges}
    )
    g_idx = {g: i for i, g in enumerate(all_genes)}
    n_genes = len(all_genes)
    n_cyto = len(cytokines)
    n_prog = len(pathways)

    X_prog = np.zeros((n_genes, n_prog), dtype=np.float32)
    for g, vec in progeny_map.items():
        X_prog[g_idx[g]] = vec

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
                nn.Dropout(0.15),
                nn.Linear(hidden, n_c),
            )
            self.alpha1 = nn.Parameter(torch.tensor(0.25))
            self.alpha2 = nn.Parameter(torch.tensor(0.10))

        def forward(self, x_prog: torch.Tensor, y_seed: torch.Tensor) -> torch.Tensor:
            h0 = self.prog_net(x_prog)
            prop1 = torch.sparse.mm(A_sp, y_seed + h0)
            prop2 = torch.sparse.mm(A_sp, prop1)
            return h0 + self.alpha1 * prop1 + self.alpha2 * prop2

    # 4. 5-fold ensemble for CV correlation + per-gene epistemic uncertainty
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(known_indices), 5)
    val_corrs: list[float] = []
    fold_preds = np.zeros((5, n_genes, n_cyto), dtype=np.float32)
    seed_all = torch.zeros_like(Y_t)
    seed_all[known_mask] = Y_t[known_mask]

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
            drop = torch.rand(n_genes, device=device) > 0.2
            pred = model(X_t, seed * drop.unsqueeze(1).float())
            loss = torch.mean((pred[train_mask] - Y_t[train_mask]) ** 2)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(X_t, seed)[val_idx].cpu().numpy().ravel()
            true_val = Y_full[val_idx].ravel()
            val_corrs.append(float(np.corrcoef(pred_val, true_val)[0, 1]))
            fold_preds[f_idx] = model(X_t, seed_all).cpu().numpy()

    mean_cv_r = float(np.mean(val_corrs))
    ens_mean = fold_preds.mean(axis=0)
    ens_std = fold_preds.std(axis=0)
    # Epistemic confidence per gene: 1.0 for known CytoSig genes; precision-weighted for imputed
    gene_std = ens_std.mean(axis=1)
    imputed_conf = np.clip(mean_cv_r / (1.0 + 2.0 * gene_std), 0.0, 1.0)
    gene_conf = np.where(known_mask, 1.0, imputed_conf).astype(np.float32)
    final_resp = np.where(known_mask[:, None], Y_full, ens_mean).astype(np.float32)

    # Filter to known + meaningful imputed genes
    keep = known_mask | (np.max(np.abs(final_resp), axis=1) >= 0.25)
    kept_genes = [all_genes[i] for i in range(n_genes) if keep[i]]
    kept_resp = final_resp[keep]
    kept_conf = gene_conf[keep]

    # 5. External kinetics & amplitude calibration on GSE129486 (TNF & TNF+IL17A, 0..24h)
    meta_rows = list(csv.DictReader(io.StringIO(gzip.decompress(gse129486_meta_gz).decode("utf-8")), delimiter="\t"))
    counts_text = gzip.decompress(gse129486_counts_gz).decode("utf-8", errors="ignore")
    c_reader = csv.reader(io.StringIO(counts_text), delimiter="\t")
    c_header = next(c_reader)
    s_col = {sid: i for i, sid in enumerate(c_header)}

    ens_ids = []
    raw_rows = []
    for row in c_reader:
        if len(row) < 2:
            continue
        ens_ids.append(row[0].split(".")[0])
        raw_rows.append([float(v) for v in row[1:]])
    raw_mat = np.asarray(raw_rows, dtype=np.float64)  # (G_ens, S)
    # Convert counts -> log1p(CPM)
    col_sums = np.maximum(raw_mat.sum(axis=0, keepdims=True), 1.0)
    log_cpm = np.log1p(raw_mat * (1e6 / col_sums))

    # Map Ensembl IDs to HGNC symbols via mygene (strictly external human reference)
    mg = mygene.MyGeneInfo()
    res_mg = mg.querymany(ens_ids, scopes="ensembl.gene", fields="symbol", species="human", verbose=False)
    ens_to_sym: dict[str, str] = {}
    for item in res_mg:
        sym = item.get("symbol")
        if sym and item.get("query") not in ens_to_sym:
            ens_to_sym[item["query"]] = sym.upper()

    # Align GSE129486 TNF (1) time-course genes with CytoSig TNFA column
    tnfa_col = cytokines.index("TNFA") if "TNFA" in cytokines else None
    alpha_cal = 0.25
    gamma_cal = 0.20  # hr^-1
    cal_r_12h = 0.0
    cal_matched = 0

    if tnfa_col is not None:
        sym_to_kidx = {g: i for i, g in enumerate(kept_genes)}
        matched_ens_rows = []
        matched_cyto_vals = []
        for r_i, eid in enumerate(ens_ids):
            sym = ens_to_sym.get(eid)
            if sym and sym in sym_to_kidx:
                matched_ens_rows.append(r_i)
                matched_cyto_vals.append(float(kept_resp[sym_to_kidx[sym], tnfa_col]))
        cal_matched = len(matched_ens_rows)
        if cal_matched > 100:
            sub_expr = log_cpm[matched_ens_rows]  # (M, S)
            z_tnf = np.asarray(matched_cyto_vals, dtype=np.float64)

            # Group TNF (1) samples by timepoint
            t0_cols = [s_col[r["sample"]] - 1 for r in meta_rows if r["stimulation"] == "None" and r["sample"] in s_col]
            x0 = sub_expr[:, t0_cols].mean(axis=1)

            times_hr = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 18.0, 24.0]
            obs_deltas = []
            valid_times = []
            for t_hr in times_hr:
                cols = [
                    s_col[r["sample"]] - 1
                    for r in meta_rows
                    if r["stimulation"] == "TNF (1)" and float(r["time"]) == t_hr and r["sample"] in s_col
                ]
                if cols:
                    obs_deltas.append(sub_expr[:, cols].mean(axis=1) - x0)
                    valid_times.append(t_hr)
            obs_mat = np.stack(obs_deltas, axis=0)  # (T, M)
            t_arr = np.asarray(valid_times, dtype=np.float64)

            # Fit equilibrium ODE: delta(t) = (1 - exp(-gamma * t)) * alpha * z_tnf
            # using PyTorch on GPU with L1 (MAE) loss matching PROTOCOL.md!
            obs_t = torch.tensor(obs_mat, dtype=torch.float32, device=device)
            z_t = torch.tensor(z_tnf, dtype=torch.float32, device=device)
            time_t = torch.tensor(t_arr, dtype=torch.float32, device=device)

            log_alpha = torch.tensor(np.log(0.25), dtype=torch.float32, device=device, requires_grad=True)
            log_gamma = torch.tensor(np.log(0.20), dtype=torch.float32, device=device, requires_grad=True)
            opt_cal = torch.optim.Adam([log_alpha, log_gamma], lr=0.05)
            # Fit on early/mid timepoints (2..10h), evaluate held-out on 12..24h
            train_t_mask = time_t <= 10.0
            for _ in range(400):
                opt_cal.zero_grad()
                a = torch.exp(log_alpha)
                g = torch.exp(log_gamma)
                pred_d = (1.0 - torch.exp(-g * time_t[:, None])) * (a * z_t[None, :])
                loss = torch.mean(torch.abs(pred_d[train_t_mask] - obs_t[train_t_mask]))
                loss.backward()
                opt_cal.step()

            alpha_cal = float(torch.exp(log_alpha).item())
            gamma_cal = float(torch.exp(log_gamma).item())
            with torch.no_grad():
                pred_12 = ((1.0 - torch.exp(-gamma_cal * torch.tensor(12.0, device=device))) * alpha_cal * z_t).cpu().numpy()
                idx_12 = valid_times.index(12.0) if 12.0 in valid_times else -1
                if idx_12 >= 0:
                    cal_r_12h = float(np.corrcoef(pred_12, obs_mat[idx_12])[0, 1])

    # Serialize calibrated bundle to bytes (.npz)
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        genes=np.asarray(kept_genes),
        cytokines=np.asarray(cytokines),
        response_matrix=kept_resp,
        gene_confidence=kept_conf,
        alpha_cal=np.asarray(alpha_cal, dtype=np.float64),
        gamma_cal_per_hour=np.asarray(gamma_cal, dtype=np.float64),
    )

    return {
        "device": str(device),
        "n_known_genes": int(known_mask.sum()),
        "n_kept_genes": len(kept_genes),
        "n_cytokines": n_cyto,
        "cv_pearson_folds": [round(r, 4) for r in val_corrs],
        "cv_pearson_mean": round(mean_cv_r, 4),
        "gse129486_matched_genes": cal_matched,
        "alpha_cal_log1p_per_z": round(alpha_cal, 4),
        "gamma_cal_per_hour": round(gamma_cal, 4),
        "gse129486_heldout_12h_pearson": round(cal_r_12h, 4),
        "npz_bytes": npz_buf.getvalue(),
    }


@app.local_entrypoint()
def main(
    prior_dir: str,
    calibration_dir: str,
    species: str = "mouse",
    out_npz: str = "",
    epochs: int = 200,
):
    pdir = Path(prior_dir)
    cdir = Path(calibration_dir)
    res = calibrate_on_gpu.remote(
        cytosig_tsv_bytes=(pdir / "cytosig_expand.tsv").read_bytes(),
        progeny_tsv_bytes=(pdir / "omnipath_progeny.tsv").read_bytes(),
        sig_tsv_bytes=(pdir / f"omnipath_sig_{species}.tsv").read_bytes(),
        grn_tsv_bytes=(pdir / f"omnipath_grn_{species}.tsv").read_bytes(),
        gse129486_meta_gz=(cdir / "metadata.tsv.gz").read_bytes(),
        gse129486_counts_gz=(cdir / "gene-counts.tsv.gz").read_bytes(),
        epochs=epochs,
    )
    npz_bytes = res.pop("npz_bytes")
    print(json.dumps(res, indent=2))
    if out_npz:
        Path(out_npz).write_bytes(npz_bytes)
        print(f"Wrote calibrated bundle to {out_npz} ({len(npz_bytes)} bytes)")

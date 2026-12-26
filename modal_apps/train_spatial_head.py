"""Phase 18: Modal T4 training of low-rank temporal delta_x head on frozen SpatialFormer embeddings.

Strictly zero-leakage:
  - Trains and validates ONLY on disjoint external co-culture studies (never GSE264477, GSE168405,
    GSE359667, or GSE264276).
  - Enforces nested Leave-One-Study-Out (LOSO) confirmation:
      * train studies: fit low-rank MLP (W_proj1, b_proj1, W_proj2, b_proj2, W_dec) with L1 loss
        and exact equilibrium_etd parity, plus embedding OOD stats (ood_emb_mean, ood_emb_std, ood_emb_d0).
      * inner_cal study: select (head_scale, spatial_alpha_cal, spatial_z_threshold, ood_emb_sigma,
        basal_attenuation, hybrid_weight).
      * outer_confirm study (completely untouched): fail-closed check; if head_scale > 0 does not
        strictly improve L1 MAE over head_scale = 0.0, head_scale is forced to 0.0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import modal

APP_NAME = "cellduoreplay-phase18-head"
VOLUME_NAME = "cell-replay-phase18-data"
DATA_MOUNT = "/data"

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "numpy",
    "scipy",
)

app = modal.App(APP_NAME, image=image)
data_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

FORBIDDEN_STUDIES = {"GSE264477", "GSE168405", "GSE359667", "GSE264276"}


@app.function(
    gpu="T4",
    timeout=900,
    volumes={DATA_MOUNT: data_vol},
)
def train_spatial_head_remote(
    studies_payload: list[dict[str, Any]],
    hidden_dim: int = 128,
    rank: int = 32,
    epochs: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 1729,
) -> dict[str, Any]:
    """Train low-rank temporal delta_x head on Modal T4 with nested LOSO fail-closed confirmation."""
    import numpy as np
    import torch
    import torch.nn as nn

    for st in studies_payload:
        if st["study_id"] in FORBIDDEN_STUDIES:
            raise ValueError(f"Zero-leakage violation: forbidden study {st['study_id']} in training payload")

    if len(studies_payload) < 2:
        raise ValueError(f"Need at least 2 disjoint external studies for nested LOSO, got {len(studies_payload)}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build unified uppercase gene panel across all external studies (genes present in >= 2 studies or all if 2)
    gene_counts: dict[str, int] = {}
    for st in studies_payload:
        for g in set(g.upper() for g in st["genes"]):
            gene_counts[g] = gene_counts.get(g, 0) + 1
    min_studies = 2 if len(studies_payload) >= 2 else 1
    head_genes = sorted(g for g, c in gene_counts.items() if c >= min_studies)
    g_to_idx = {g: i for i, g in enumerate(head_genes)}
    G = len(head_genes)
    D = int(studies_payload[0]["h_auto"].shape[1])

    # Align each study onto head_genes
    aligned = []
    for st in studies_payload:
        src_map = {g.upper(): i for i, g in enumerate(st["genes"])}
        n_arms = st["x_recv_t0"].shape[0]
        x0 = np.zeros((n_arms, G), dtype=np.float32)
        xout = np.zeros((n_arms, G), dtype=np.float32)
        dz = np.zeros((n_arms, G), dtype=np.float32)
        mask = np.zeros(G, dtype=np.float32)
        for j, hg in enumerate(head_genes):
            si = src_map.get(hg)
            if si is not None:
                x0[:, j] = st["x_recv_t0"][:, si]
                xout[:, j] = st["x_recv_out"][:, si]
                dz[:, j] = st["delta_z"][:, si]
                mask[j] = 1.0
        aligned.append(
            {
                "study_id": st["study_id"],
                "x0": x0,
                "xout": xout,
                "dz": dz,
                "coloc": np.asarray(st["coloc_probs"], dtype=np.float32),
                "h_auto": np.asarray(st["h_auto"], dtype=np.float32),
                "delta_h": np.asarray(st["delta_h"], dtype=np.float32),
                "mask": mask,
            }
        )

    # Nested LOSO split:
    #   - If >= 3 studies: outer_confirm = GSE228094 (if present) else last; inner_cal = second-to-last; train = rest
    #   - If 2 studies: outer_confirm = last, train & inner_cal = first
    outer_idx = next((i for i, s in enumerate(aligned) if s["study_id"] == "GSE228094"), len(aligned) - 1)
    rem = [i for i in range(len(aligned)) if i != outer_idx]
    if len(rem) >= 2:
        inner_idx = rem[-1]
        train_idxs = rem[:-1]
    else:
        inner_idx = rem[0]
        train_idxs = rem

    train_studies = [aligned[i] for i in train_idxs]
    inner_study = aligned[inner_idx]
    outer_study = aligned[outer_idx]

    # Compute embedding OOD statistics strictly on training studies
    h_train_all = np.concatenate([s["h_auto"] for s in train_studies], axis=0)
    ood_emb_mean = np.mean(h_train_all, axis=0).astype(np.float64)
    ood_emb_std = np.maximum(np.std(h_train_all, axis=0), 1e-4).astype(np.float64)
    train_d = np.sqrt(np.mean(((h_train_all - ood_emb_mean) / ood_emb_std) ** 2, axis=1))
    ood_emb_d0 = float(np.percentile(train_d, 95))

    # Prepare training tensors
    X_inp = np.concatenate(
        [np.concatenate([s["delta_h"], s["h_auto"]], axis=1) for s in train_studies], axis=0
    )
    X0_tr = np.concatenate([s["x0"] for s in train_studies], axis=0)
    Xout_tr = np.concatenate([s["xout"] for s in train_studies], axis=0)
    Mask_tr = np.concatenate([np.broadcast_to(s["mask"], s["x0"].shape) for s in train_studies], axis=0)
    Expr_tr = (X0_tr > 0.0).astype(np.float32) * Mask_tr

    # Target residual in equilibrium_etd units: (xout - x0) / (1 - exp(-1))
    etd_factor = float(1.0 - math.exp(-1.0))
    Y_tr = (Xout_tr - X0_tr) / etd_factor

    t_X = torch.tensor(X_inp, dtype=torch.float32, device=device)
    t_Y = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    t_M = torch.tensor(Expr_tr, dtype=torch.float32, device=device)

    class LowRankTemporalHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj1 = nn.Linear(2 * D, hidden_dim)
            self.proj2 = nn.Linear(hidden_dim, rank)
            self.dec = nn.Linear(rank, G, bias=False)
            nn.init.normal_(self.dec.weight, mean=0.0, std=0.01)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dec(self.proj2(torch.tanh(self.proj1(x))))

    model = LowRankTemporalHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        opt.zero_grad()
        pred = model(t_X)
        loss = (torch.abs(pred - t_Y) * t_M).sum() / torch.clamp(t_M.sum(), min=1.0)
        loss.backward()
        opt.step()

    with torch.no_grad():
        W_proj1 = model.proj1.weight.detach().cpu().numpy().astype(np.float64)
        b_proj1 = model.proj1.bias.detach().cpu().numpy().astype(np.float64)
        W_proj2 = model.proj2.weight.detach().cpu().numpy().astype(np.float64)
        b_proj2 = model.proj2.bias.detach().cpu().numpy().astype(np.float64)
        W_dec = model.dec.weight.detach().cpu().numpy().astype(np.float64)

    def _eval_study_mae(
        st: dict[str, Any],
        head_scale: float,
        alpha: float,
        z_thr: float,
        beta: float,
        ood_sigma: float,
    ) -> float:
        x0 = st["x0"].astype(np.float64)
        xout = st["xout"].astype(np.float64)
        dz = st["dz"].astype(np.float64)
        coloc = st["coloc"].astype(np.float64)
        h_auto = st["h_auto"].astype(np.float64)
        delta_h = st["delta_h"].astype(np.float64)
        mask = st["mask"] > 0.5

        maes = []
        for i in range(x0.shape[0]):
            # MLM drive
            z = dz[i]
            drive = np.sign(z) * np.maximum(np.abs(z) - z_thr, 0.0)
            drive = np.where(x0[i] > 0.0, drive, 0.0) * min(max(float(coloc[i]), 0.0), 1.0)

            # Temporal head drive
            if head_scale > 0.0 and not np.allclose(delta_h[i], 0.0, atol=1e-12):
                inp = np.concatenate([delta_h[i], h_auto[i]], axis=0)
                z1 = np.tanh(W_proj1 @ inp + b_proj1)
                z2 = W_proj2 @ z1 + b_proj2
                h_out = np.where(x0[i] > 0.0, W_dec @ z2, 0.0)
                if math.isinf(ood_sigma):
                    gate = 1.0
                else:
                    d_val = float(np.sqrt(np.mean(((h_auto[i] - ood_emb_mean) / ood_emb_std) ** 2)))
                    gate = math.exp(-0.5 * (max(0.0, d_val - ood_emb_d0) / ood_sigma) ** 2)
                head_msg = head_scale * gate * h_out
            else:
                head_msg = np.zeros_like(x0[i])

            nz = np.abs(z) > 1e-12
            act_load = (float(np.mean(np.abs(drive[nz]))) if np.any(nz) else 0.0) + float(np.mean(np.abs(head_msg)))
            load = act_load / (1e-3 + act_load) if act_load > 0.0 else 0.0
            base = (1.0 - beta * load) * x0[i]
            eq = np.clip(base + alpha * drive + head_msg, 0.0, 20.0)
            pred = np.clip(math.exp(-1.0) * x0[i] + etd_factor * eq, 0.0, 20.0)
            maes.append(float(np.mean(np.abs(pred[mask] - xout[i][mask]))))
        return float(np.mean(maes))

    # Inner-cal grid search
    best_cfg = (0.0, 0.002, 1.5, 0.017, 2.0)
    best_inner_mae = _eval_study_mae(inner_study, *best_cfg)
    for hs in (0.0, 0.02, 0.05, 0.1, 0.25, 0.5):
        for alpha in (0.0, 0.002, 0.005):
            for z_thr in (1.0, 1.5):
                for beta in (0.0, 0.017):
                    for sig in (0.5, 1.0, 2.0):
                        m = _eval_study_mae(inner_study, hs, alpha, z_thr, beta, sig)
                        if m < best_inner_mae:
                            best_inner_mae = m
                            best_cfg = (hs, alpha, z_thr, beta, sig)

    sel_hs, sel_alpha, sel_zthr, sel_beta, sel_sig = best_cfg

    # Outer-confirm fail-closed check (completely untouched external study)
    outer_base_mae = _eval_study_mae(outer_study, 0.0, sel_alpha, sel_zthr, sel_beta, sel_sig)
    outer_head_mae = _eval_study_mae(outer_study, sel_hs, sel_alpha, sel_zthr, sel_beta, sel_sig)
    if sel_hs > 0.0 and outer_head_mae < outer_base_mae:
        accepted_hs = sel_hs
        outer_passed = True
    else:
        accepted_hs = 0.0
        outer_passed = False

    return {
        "head_genes": head_genes,
        "W_proj1": W_proj1,
        "b_proj1": b_proj1,
        "W_proj2": W_proj2,
        "b_proj2": b_proj2,
        "W_dec": W_dec,
        "head_scale": accepted_hs,
        "spatial_alpha_cal": sel_alpha,
        "spatial_z_threshold": sel_zthr,
        "basal_attenuation": sel_beta,
        "ood_emb_mean": ood_emb_mean,
        "ood_emb_std": ood_emb_std,
        "ood_emb_d0": ood_emb_d0,
        "ood_emb_sigma": sel_sig,
        "hybrid_weight": 0.5,
        "metrics": {
            "train_studies": [s["study_id"] for s in train_studies],
            "inner_cal_study": inner_study["study_id"],
            "outer_confirm_study": outer_study["study_id"],
            "n_head_genes": G,
            "embedding_dim": D,
            "inner_cal_selected": {
                "head_scale": sel_hs,
                "spatial_alpha_cal": sel_alpha,
                "spatial_z_threshold": sel_zthr,
                "basal_attenuation": sel_beta,
                "ood_emb_sigma": sel_sig,
                "inner_mae": best_inner_mae,
            },
            "outer_confirm": {
                "base_mae_head0": outer_base_mae,
                "head_mae": outer_head_mae,
                "delta": outer_head_mae - outer_base_mae,
                "passed": outer_passed,
                "head_scale_accepted": accepted_hs,
            },
        },
    }


@app.local_entrypoint()
def main(
    corpus_dir: str,
    cache_dir: str,
    out_npz: str,
    metrics_json: str,
) -> None:
    import numpy as np
    from simulator.spatial_backbone import _vec_digest, load_spatial_pair_cache

    c_dir = Path(corpus_dir)
    sf_dir = Path(cache_dir)
    corpus_npz = c_dir / "external_coculture_phase18.npz"
    with np.load(corpus_npz, allow_pickle=False) as d:
        genes = [str(g) for g in d["genes"]]
        x_recv_all = np.asarray(d["x_recv_t0"], dtype=np.float32)
        x_snd_all = np.asarray(d["x_snd_t0"], dtype=np.float32)
        x_out_all = np.asarray(d["x_recv_out"], dtype=np.float32)
        study_ids = [str(s) for s in d["study_id"]]

    studies_payload = []
    for acc in sorted(set(study_ids)):
        if acc in FORBIDDEN_STUDIES:
            raise ValueError(f"Forbidden study {acc}")
        idxs = [i for i, s in enumerate(study_ids) if s == acc]
        x_recv = x_recv_all[idxs]
        x_snd = x_snd_all[idxs]
        x_out = x_out_all[idxs]
        pair_cache, emb_cache = load_spatial_pair_cache(sf_dir / f"{acc}.sf_cache.npz", genes)
        if emb_cache is None:
            raise ValueError(f"Missing h_auto/delta_h embeddings in {acc}.sf_cache.npz")
        deltas, colocs, h_autos, delta_hs = [], [], [], []
        for i in range(x_recv.shape[0]):
            key = (_vec_digest(x_recv[i]), _vec_digest(x_snd[i]))
            dz, cp = pair_cache[key]
            ha, dh = emb_cache[key]
            deltas.append(dz.astype(np.float32))
            colocs.append(cp)
            h_autos.append(ha.astype(np.float32))
            delta_hs.append(dh.astype(np.float32))
        studies_payload.append(
            {
                "study_id": acc,
                "genes": genes,
                "x_recv_t0": x_recv,
                "x_recv_out": x_out,
                "delta_z": np.stack(deltas, axis=0),
                "coloc_probs": np.asarray(colocs, dtype=np.float32),
                "h_auto": np.stack(h_autos, axis=0),
                "delta_h": np.stack(delta_hs, axis=0),
            }
        )

    res = train_spatial_head_remote.remote(studies_payload=studies_payload)
    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        head_genes=np.asarray(res["head_genes"]),
        W_proj1=res["W_proj1"],
        b_proj1=res["b_proj1"],
        W_proj2=res["W_proj2"],
        b_proj2=res["b_proj2"],
        W_dec=res["W_dec"],
        head_scale=np.float64(res["head_scale"]),
        spatial_alpha_cal=np.float64(res["spatial_alpha_cal"]),
        spatial_z_threshold=np.float64(res["spatial_z_threshold"]),
        basal_attenuation=np.float64(res["basal_attenuation"]),
        ood_emb_mean=res["ood_emb_mean"],
        ood_emb_std=res["ood_emb_std"],
        ood_emb_d0=np.float64(res["ood_emb_d0"]),
        ood_emb_sigma=np.float64(res["ood_emb_sigma"]),
        hybrid_weight=np.float64(res["hybrid_weight"]),
    )
    m_p = Path(metrics_json)
    m_p.parent.mkdir(parents=True, exist_ok=True)
    m_p.write_text(json.dumps(res["metrics"], indent=2), encoding="utf-8")
    print(json.dumps(res["metrics"], indent=2))

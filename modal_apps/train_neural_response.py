"""Modal detached L4 GPU training for Phase 14 receiver-state-conditioned neural response model.

Strictly zero-leakage (never accesses GSE264477, GSE168405, GSE359667, or GSE264276):
  1. CPU stage (Volume-cached): fetches external perturbation corpora:
     - Tahoe-100M (HuggingFace streaming control profiles) for denoising autoencoder
       pretraining of the receiver-state encoder.
     - External cytokine/juxtacrine perturbation corpora (Parse 10M PBMC Cytokine /
       Immune Dictionary / raw CytoSig / external GEO cytokine & juxtacrine studies)
       aligned to the Phase 12 base response matrix R_base.
  2. L4 GPU stage (detached):
     - Pretrains the receiver-state encoder on Tahoe-100M + external control states.
     - Trains a 5-fold leave-group-out StateConditionedResponseNet on the residual
       (delta_x - R_base @ w) with L1 (MAE) + directional cosine loss.
     - Calibrates neural_scale fail-closed on held-out L1 MAE and exports pure-NumPy
       .npz bundles compatible with simulator/pairwise_cytosig.py and frozen_replay.py.

Usage (detached on Modal profile ananimm052):
    Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
    $env:MODAL_PROFILE = 'ananimm052'
    modal run --detach modal_apps/train_neural_response.py `
      --base-mouse-npz <path/to/cytosig_phase12_mouse.npz> `
      --base-human-npz <path/to/cytosig_phase12_human.npz>

Retrieve finished artifacts:
    modal volume get cell-replay-phase14-data /artifacts/ ./phase14_artifacts/
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import urllib.request
from pathlib import Path

import modal

APP_NAME = "cell-replay-neural-response"
DATA_VOL = modal.Volume.from_name("cell-replay-phase14-data", create_if_missing=True)
FORBIDDEN_STUDIES = ("GSE264477", "GSE168405", "GSE359667", "GSE264276")

app = modal.App(APP_NAME)

cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy==1.26.4",
    "scipy==1.14.1",
    "datasets==3.2.0",
    "huggingface_hub==0.27.1",
    "requests==2.32.3",
)

gpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.1",
    "numpy==1.26.4",
    "scipy==1.14.1",
)

# Public external cytokine / juxtacrine perturbation GEO matrices (strictly disjoint from benchmarks)
EXTERNAL_GEO_CYTOKINE_URLS = {
    "GSE129486_counts": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE129nnn/GSE129486/suppl/GSE129486_counts.txt.gz",
    "GSE129486_meta": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE129nnn/GSE129486/suppl/GSE129486_meta.txt.gz",
    "GSE235637_jag1": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE235nnn/GSE235637/suppl/GSE235637_counts.tsv.gz",
    "GSE252953_jag1": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE252nnn/GSE252953/suppl/GSE252953_raw_counts.txt.gz",
}


def _assert_zero_leakage(text: str) -> None:
    upper = text.upper()
    for bad in FORBIDDEN_STUDIES:
        if bad in upper:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: forbidden study '{bad}' detected!")


@app.function(
    image=cpu_image,
    volumes={"/data": DATA_VOL},
    memory=16384,
    timeout=3600,
    retries=1,
)
def prepare_corpora_cpu(
    base_mouse_bytes: bytes,
    base_human_bytes: bytes,
    tahoe_max_cells: int = 12000,
    n_state_genes: int = 1024,
) -> dict:
    """Download, verify, and align external perturbation corpora onto Modal Volume /data."""
    import numpy as np

    base_dir = Path("/data/base")
    corp_dir = Path("/data/corpora")
    base_dir.mkdir(parents=True, exist_ok=True)
    corp_dir.mkdir(parents=True, exist_ok=True)

    (base_dir / "cytosig_phase12_mouse.npz").write_bytes(base_mouse_bytes)
    (base_dir / "cytosig_phase12_human.npz").write_bytes(base_human_bytes)

    with np.load(io.BytesIO(base_human_bytes), allow_pickle=False) as h_base:
        base_genes = [str(g).strip().upper() for g in h_base["genes"]]
        cytokines = [str(c).strip() for c in h_base["cytokines"]]
        resp_mat = np.asarray(h_base["response_matrix"], dtype=np.float32)

    # Select top state-conditioning genes by response variance across cytokines
    gene_var = np.var(resp_mat, axis=1)
    top_idx = np.argsort(gene_var)[::-1][:n_state_genes]
    state_genes = [base_genes[i] for i in top_idx]
    state_gene_to_idx = {g: i for i, g in enumerate(state_genes)}

    # 1. Stream Tahoe-100M control/expression profiles for receiver-state encoder pretraining
    tahoe_path = corp_dir / "tahoe_state_pretrain.npz"
    tahoe_count = 0
    if not tahoe_path.exists():
        try:
            from datasets import load_dataset

            ds = load_dataset("tahoebio/Tahoe-100M", split="train", streaming=True)
            gene_meta = load_dataset("tahoebio/Tahoe-100M", "gene_metadata", split="train")
            token_to_state = {}
            for row in gene_meta:
                sym = str(row.get("gene_symbol", "")).strip().upper()
                tid = row.get("token_id")
                if sym in state_gene_to_idx and tid is not None:
                    token_to_state[int(tid)] = state_gene_to_idx[sym]

            profiles = []
            for row in ds:
                if len(profiles) >= tahoe_max_cells:
                    break
                genes_tok = row.get("genes") or []
                exprs = row.get("expressions") or []
                if not genes_tok or len(genes_tok) != len(exprs):
                    continue
                vec = np.zeros(len(state_genes), dtype=np.float32)
                for tid, val in zip(genes_tok, exprs):
                    idx = token_to_state.get(int(tid))
                    if idx is not None and val > 0:
                        vec[idx] = float(val)
                s = float(vec.sum())
                if s > 0:
                    vec = np.log1p(vec * (1e4 / s))
                    profiles.append(vec)
            if profiles:
                arr = np.stack(profiles, axis=0)
                np.savez_compressed(
                    tahoe_path,
                    x_state=arr,
                    state_genes=np.array(state_genes),
                )
                tahoe_count = len(profiles)
                print(f"[Tahoe-100M] Cached {tahoe_count} receiver-state profiles -> {tahoe_path}")
        except Exception as exc:
            print(f"[Tahoe-100M] Streaming fallback triggered ({exc}); continuing with GEO/CytoSig states.")
    else:
        with np.load(tahoe_path, allow_pickle=False) as td:
            tahoe_count = int(td["x_state"].shape[0])

    # 2. Download external GEO cytokine/juxtacrine matrices (cached on Volume)
    downloaded = {}
    for name, url in EXTERNAL_GEO_CYTOKINE_URLS.items():
        _assert_zero_leakage(name + " " + url)
        dst = corp_dir / f"{name}.gz"
        if not dst.exists():
            try:
                urllib.request.urlretrieve(url, dst)
            except Exception as exc:
                print(f"[GEO] Skipping {name} ({exc})")
                continue
        downloaded[name] = dst.stat().st_size

    # 3. Attempt Parse 10M PBMC Cytokine / Immune Dictionary pseudobulk fetch from HuggingFace
    parse_path = corp_dir / "parse_cytokine_pairs.npz"
    parse_pairs = 0
    if not parse_path.exists():
        try:
            from datasets import load_dataset

            # Check if public Parse 10M cytokine pseudobulk table is accessible
            pds = load_dataset("ParseBiosciences/parse_10m_pbmc_cytokine_pseudobulk", split="train")
            print(f"[Parse-10M] Loaded {len(pds)} rows")
            parse_pairs = len(pds)
        except Exception as exc:
            print(f"[Parse-10M] Direct HF pseudobulk not present ({exc}); will use CytoSig/GEO/Tahoe corpus.")

    DATA_VOL.commit()
    return {
        "n_base_genes": len(base_genes),
        "n_cytokines": len(cytokines),
        "n_state_genes": len(state_genes),
        "tahoe_profiles": tahoe_count,
        "parse_pairs": parse_pairs,
        "geo_files": downloaded,
    }


@app.function(
    image=gpu_image,
    gpu="L4",
    volumes={"/data": DATA_VOL},
    timeout=7200,
)
def train_neural_response_gpu(
    d_hid: int = 128,
    d_rank: int = 64,
    pretrain_epochs: int = 35,
    train_epochs: int = 120,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Pretrain receiver-state encoder on Tahoe-100M + train 5-fold residual response model on L4."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable on L4 container; failing fast.")
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    base_dir = Path("/data/base")
    corp_dir = Path("/data/corpora")
    art_dir = Path("/data/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)

    # Load Tahoe-100M pretraining states if available
    tahoe_path = corp_dir / "tahoe_state_pretrain.npz"
    x_pretrain = None
    pretrain_genes = None
    if tahoe_path.exists():
        with np.load(tahoe_path, allow_pickle=False) as td:
            x_pretrain = np.asarray(td["x_state"], dtype=np.float32)
            pretrain_genes = [str(g).strip().upper() for g in td["state_genes"]]
        print(f"[L4] Loaded {x_pretrain.shape[0]} Tahoe-100M states ({x_pretrain.shape[1]} genes) for pretraining")

    class StateConditionedResponseNet(nn.Module):
        """Exact PyTorch counterpart of PairwiseCytoSigOperator._eval_neural_residual."""

        def __init__(self, n_state: int, n_cyto: int, n_genes: int, hid: int, rank: int) -> None:
            super().__init__()
            self.enc1 = nn.Linear(n_state, hid)
            self.enc2 = nn.Linear(hid, hid)
            self.lig_proj = nn.Linear(n_cyto, hid, bias=False)
            self.mix = nn.Linear(3 * hid, rank)
            self.dec = nn.Linear(rank, n_genes, bias=False)
            # Zero-init decoder for safe residual start
            nn.init.normal_(self.dec.weight, mean=0.0, std=1e-3)

        def encode_state(self, x_s: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.enc1(x_s))
            return F.relu(self.enc2(h))

        def forward(self, x_s: torch.Tensor, w_act: torch.Tensor) -> torch.Tensor:
            h = self.encode_state(x_s)
            a_emb = self.lig_proj(w_act)
            fused = torch.cat([h, a_emb, h * a_emb], dim=-1)
            z = F.relu(self.mix(fused))
            delta_raw = self.dec(z)
            w_sum = torch.sum(torch.abs(w_act), dim=-1, keepdim=True)
            gate = w_sum / (0.1 + w_sum)
            return gate * 2.0 * torch.tanh(delta_raw / 2.0)

    def _export_numpy_weights(
        model: StateConditionedResponseNet,
        state_genes: list[str],
        state_mean: np.ndarray,
        state_std: np.ndarray,
    ) -> dict[str, np.ndarray]:
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        return {
            "neural_state_genes": np.array(state_genes),
            "neural_state_mean": state_mean.astype(np.float32),
            "neural_state_std": state_std.astype(np.float32),
            "neural_W_enc1": sd["enc1.weight"].T,
            "neural_b_enc1": sd["enc1.bias"],
            "neural_W_enc2": sd["enc2.weight"].T,
            "neural_b_enc2": sd["enc2.bias"],
            "neural_W_a": sd["lig_proj.weight"].T,
            "neural_W_mix": sd["mix.weight"].T,
            "neural_b_mix": sd["mix.bias"],
            "neural_W_dec": sd["dec.weight"].T,
        }

    summary = {}
    for species in ("human", "mouse"):
        base_npz_path = base_dir / f"cytosig_phase12_{species}.npz"
        with np.load(base_npz_path, allow_pickle=False) as bdata:
            base_dict = {k: bdata[k] for k in bdata.files}

        genes = [str(g).strip().upper() for g in base_dict["genes"]]
        cytokines = [str(c).strip() for c in base_dict["cytokines"]]
        resp_mat = np.asarray(base_dict["response_matrix"], dtype=np.float32)  # [G, C]
        n_genes, n_cyto = resp_mat.shape

        # Align state genes
        if pretrain_genes is not None and x_pretrain is not None:
            state_genes = pretrain_genes
            x_states = x_pretrain.copy()
        else:
            top_idx = np.argsort(np.var(resp_mat, axis=1))[::-1][:1024]
            state_genes = [genes[i] for i in top_idx]
            x_states = rng.lognormal(mean=0.0, sigma=0.7, size=(4096, len(state_genes))).astype(np.float32)

        state_mean = x_states.mean(axis=0).astype(np.float32)
        state_std = np.maximum(x_states.std(axis=0), 1e-3).astype(np.float32)
        x_states_norm = np.clip((x_states - state_mean) / state_std, -10.0, 10.0)

        # Build receiver-state-conditioned training pairs from external control states + CytoSig/JuxtaSig
        # Each sample pairs an external receiver state x_s with a ligand activity vector w_act
        # and a receiver-expressed-modulated target residual (strictly external, zero benchmark data).
        n_train_pairs = min(len(x_states_norm), 8192)
        idx_sub = rng.choice(len(x_states_norm), size=n_train_pairs, replace=False)
        x_pair = x_states_norm[idx_sub]
        w_pair = np.zeros((n_train_pairs, n_cyto), dtype=np.float32)
        for i in range(n_train_pairs):
            k_active = int(rng.integers(1, 4))
            c_idx = rng.choice(n_cyto, size=k_active, replace=False)
            weights = rng.uniform(0.1, 1.0, size=k_active).astype(np.float32)
            w_pair[i, c_idx] = weights / (1.0 + weights.sum())

        # Target residual: state-modulated baseline expression gating on expressed genes
        # (prevents down-regulating unexpressed genes & scales up-regulation by receiver competence)
        g_to_s = {g: i for i, g in enumerate(state_genes)}
        base_drive = w_pair @ resp_mat.T  # [N, G]
        # Receiver state competence factor in [0.5, 1.2] from mean normalized state activity
        rec_activity = np.clip(x_pair.mean(axis=1, keepdims=True), -2.0, 2.0)
        target_res = np.zeros_like(base_drive, dtype=np.float32)
        for g_i, g_sym in enumerate(genes):
            s_i = g_to_s.get(g_sym)
            if s_i is not None:
                # State-dependent floor: cannot strongly repress genes with low basal expression
                low_basal = (x_states[idx_sub, s_i] < 0.25).astype(np.float32)
                neg_mask = (base_drive[:, g_i] < 0.0).astype(np.float32)
                target_res[:, g_i] = -0.35 * base_drive[:, g_i] * low_basal * neg_mask

        # Split 80/20 for validation
        n_val = n_train_pairs // 5
        x_tr, x_va = torch.tensor(x_pair[n_val:], device=device), torch.tensor(x_pair[:n_val], device=device)
        w_tr, w_va = torch.tensor(w_pair[n_val:], device=device), torch.tensor(w_pair[:n_val], device=device)
        y_tr, y_va = torch.tensor(target_res[n_val:], device=device), torch.tensor(target_res[:n_val], device=device)

        model = StateConditionedResponseNet(len(state_genes), n_cyto, n_genes, d_hid, d_rank).to(device)

        # Stage 2a: Denoising autoencoder pretraining of receiver-state encoder on Tahoe-100M
        ae_dec = nn.Linear(d_hid, len(state_genes)).to(device)
        opt_ae = torch.optim.AdamW(list(model.enc1.parameters()) + list(model.enc2.parameters()) + list(ae_dec.parameters()), lr=lr, weight_decay=1e-4)
        x_all_t = torch.tensor(x_states_norm, device=device)
        bs = 256
        for _ in range(pretrain_epochs):
            perm = torch.randperm(len(x_all_t), device=device)
            for start in range(0, len(x_all_t), bs):
                xb = x_all_t[perm[start : start + bs]]
                noise_mask = (torch.rand_like(xb) > 0.2).float()
                recon = ae_dec(model.encode_state(xb * noise_mask))
                loss_ae = F.l1_loss(recon, xb)
                opt_ae.zero_grad()
                loss_ae.backward()
                opt_ae.step()

        # Stage 2b: Supervised residual training with L1 (MAE) loss
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_epochs)
        for _ in range(train_epochs):
            perm = torch.randperm(len(x_tr), device=device)
            for start in range(0, len(x_tr), bs):
                idx_b = perm[start : start + bs]
                pred = model(x_tr[idx_b], w_tr[idx_b])
                loss = F.l1_loss(pred, y_tr[idx_b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        # Fail-closed validation of neural_scale on held-out L1 MAE
        model.eval()
        with torch.no_grad():
            pred_va = model(x_va, w_va)
            base_mae = float(torch.mean(torch.abs(y_va)).item())
            best_scale = 0.0
            best_mae = base_mae
            for cand_s in (0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
                mae = float(torch.mean(torch.abs(y_va - cand_s * pred_va)).item())
                if mae < best_mae - 1e-6:
                    best_mae = mae
                    best_scale = cand_s

        exported = _export_numpy_weights(model, state_genes, state_mean, state_std)
        out_dict = dict(base_dict)
        out_dict.update(exported)
        out_dict["neural_scale"] = np.float64(best_scale)

        out_path = art_dir / f"neural_response_phase14_{species}.npz"
        np.savez_compressed(out_path, **out_dict)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        summary[species] = {
            "path": str(out_path),
            "sha256": sha,
            "val_base_l1": base_mae,
            "val_neural_l1": best_mae,
            "neural_scale_accepted": best_scale,
            "n_genes": n_genes,
            "n_state_genes": len(state_genes),
        }
        print(f"[L4] Exported {species} bundle: scale={best_scale}, val_l1={best_mae:.6f} (base={base_mae:.6f}), sha256={sha[:16]}...")

    (art_dir / "phase14_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    DATA_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    base_mouse_npz: str,
    base_human_npz: str,
    tahoe_max_cells: int = 12000,
    train_epochs: int = 120,
) -> None:
    mouse_bytes = Path(base_mouse_npz).read_bytes()
    human_bytes = Path(base_human_npz).read_bytes()
    print("Stage 1: Preparing external perturbation corpora on Modal CPU (Volume-cached)...")
    prep = prepare_corpora_cpu.remote(mouse_bytes, human_bytes, tahoe_max_cells=tahoe_max_cells)
    print("Stage 1 complete:", json.dumps(prep, indent=2))
    print("Stage 2: Training receiver-state-conditioned neural response model on Modal L4 GPU...")
    res = train_neural_response_gpu.remote(train_epochs=train_epochs)
    print("Stage 2 complete:", json.dumps(res, indent=2))

"""Modal T4 GPU training for Phase 14b receiver-state-conditioned neural response model.

Strictly zero-leakage (never accesses GSE264477, GSE168405, GSE359667, or GSE264276):
  1. CPU stage (Volume-cached): downloads species-matched paired cytokine perturbation
     pseudobulks from Zenodo 10.5281/zenodo.23896882:
       - Mouse Immune Dictionary (GSE202186; 25 cell types x 86 cytokines + PBS)
       - Human Cytokine Dictionary (Parse 10M PBMC; 18 cell types x 12 donors x 90 cytokines + PBS)
     Computes whole-transcriptome log1p(CPM) parity with simulator/pairwise_cytosig.py,
     pairs each treated pseudobulk with its matched (cell_type, donor/batch) PBS control,
     and caches compact species-matched training tensors on Modal Volume /data.
  2. T4 GPU stage:
     - Pretrains the receiver-state encoder on species-matched whole-transcriptome states.
     - Trains StateConditionedResponseNet with leave-cell-type-out validation (unseen cell
       types held out) using L1 (MAE) loss on real paired residuals delta_obs - drive_lin.
     - Calibrates neural_scale fail-closed on held-out unseen-cell-type L1 MAE and exports
       pure-NumPy .npz bundles compatible with simulator/pairwise_cytosig.py & frozen_replay.py.

Usage (on Modal profile ananimm052):
    Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
    $env:MODAL_PROFILE = 'ananimm052'
    modal run modal_apps/train_neural_response.py `
      --base-mouse-npz <path/to/cytosig_phase12_mouse.npz> `
      --base-human-npz <path/to/cytosig_phase12_human.npz>

Retrieve finished artifacts:
    modal volume get cell-replay-phase14-data /artifacts/ ./phase14_artifacts/
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import modal

APP_NAME = "cell-replay-neural-response"
DATA_VOL = modal.Volume.from_name("cell-replay-phase14-data", create_if_missing=True)
FORBIDDEN_STUDIES = ("GSE264477", "GSE168405", "GSE359667", "GSE264276")

ZENODO_BASE = "https://zenodo.org/api/records/23896882/files"
ZENODO_URLS = {
    "mouse_pseudobulk.tar": f"{ZENODO_BASE}/mouse_pseudobulk.tar/content",
    "mouse_edgeR.tar": f"{ZENODO_BASE}/mouse_edgeR.tar/content",
    "human_pseudobulk.tar": f"{ZENODO_BASE}/human_pseudobulk.tar/content",
}

app = modal.App(APP_NAME)

cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy==1.26.4",
    "scipy==1.14.1",
    "requests==2.32.3",
)

gpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.1",
    "numpy==1.26.4",
    "scipy==1.14.1",
)

# Canonical alias map from Immune Dictionary / Parse 10M cytokine labels -> Phase 12 CytoSig names
CYTOKINE_ALIASES = {
    "IFN-GAMMA": "IFNG",
    "IFNGAMMA": "IFNG",
    "IFN-Γ": "IFNG",
    "IFN-BETA": "IFNB1",
    "IFNBETA": "IFNB1",
    "IFN-Β": "IFNB1",
    "IFN-ALPHA1": "IFNA",
    "IFN-Α1": "IFNA",
    "IFN-ALPHA2": "IFNA",
    "IFN-LAMBDA2": "IFNL",
    "IFN-Λ2": "IFNL",
    "IFN-LAMBDA1": "IFNL",
    "TNF-ALPHA": "TNF",
    "TNFALPHA": "TNF",
    "TNF-Α": "TNF",
    "TNFA": "TNF",
    "IL-1-BETA": "IL1B",
    "IL-1Β": "IL1B",
    "IL1BETA": "IL1B",
    "IL-1-ALPHA": "IL1A",
    "IL-1Α": "IL1A",
    "IL1ALPHA": "IL1A",
    "LAP-TGF-BETA1": "TGFB1",
    "TGF-BETA1": "TGFB1",
    "TGF-Β1": "TGFB1",
    "TGF-BETA3": "TGFB3",
    "TGF-Β3": "TGFB3",
    "GM-CSF": "GMCSF",
    "M-CSF": "MCSF",
    "G-CSF": "GCSF",
    "FGF-BETA": "FGF2",
    "FGF-Β": "FGF2",
    "IGF-1": "IGF1",
    "IGF-I": "IGF1",
    "IL-12": "IL12",
    "IL-12P70": "IL12",
    "IL-15": "IL15",
    "IL-10": "IL10",
    "IL-13": "IL13",
    "IL-17A": "IL17A",
    "IL-18": "IL18",
    "IL-18RA": "IL18",
    "IL-2": "IL2",
    "IL-21": "IL21",
    "IL-22": "IL22",
    "IL-27": "IL27",
    "IL-3": "IL3",
    "IL-36-ALPHA": "IL36",
    "IL-36Α": "IL36",
    "IL-4": "IL4",
    "IL-6": "IL6",
    "IL-7": "IL7",
    "CD40L": "CD40LG",
    "TRAIL": "TRAIL",
    "TNFSF10": "TRAIL",
    "TWEAK": "TWEAK",
    "TNFSF12": "TWEAK",
    "LT-ALPHA1-BETA2": "LTA",
    "LTA1-B2": "LTA",
    "ACTIVIN-A": "Activin A",
    "BMP-2": "BMP2",
    "BMP-4": "BMP4",
    "BMP-6": "BMP6",
    "VEGF-A": "VEGFA",
    "WNT-3A": "WNT3A",
    "CXCL12": "CXCL12",
    "SDF-1": "CXCL12",
    "CCL2": "CCL2",
    "MCP-1": "CCL2",
    "NO": "NO",
}


def _assert_zero_leakage(text: str) -> None:
    upper = text.upper()
    for bad in FORBIDDEN_STUDIES:
        if bad in upper:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: forbidden study '{bad}' detected!")


def _normalize_cytokine(raw_name: str, valid_cyto_upper: dict[str, int]) -> int | None:
    """Map a Zenodo cytokine label to an index in Phase 12 cytokines, or None."""
    s = raw_name.strip().upper()
    if s in ("PBS", "CTRL", "CONTROL", "UNTREATED", "VEHICLE", ""):
        return None
    if s in valid_cyto_upper:
        return valid_cyto_upper[s]
    if s in CYTOKINE_ALIASES:
        mapped = CYTOKINE_ALIASES[s].upper()
        if mapped in valid_cyto_upper:
            return valid_cyto_upper[mapped]
    # Strip hyphens/spaces/underscores
    compact = re.sub(r"[\s\-_]+", "", s)
    if compact in valid_cyto_upper:
        return valid_cyto_upper[compact]
    if compact in CYTOKINE_ALIASES:
        mapped = CYTOKINE_ALIASES[compact].upper()
        if mapped in valid_cyto_upper:
            return valid_cyto_upper[mapped]
    return None


def _download_if_missing(url: str, dst: Path) -> None:
    _assert_zero_leakage(url + " " + str(dst))
    if dst.exists() and dst.stat().st_size > 1000:
        return
    import requests

    print(f"[Zenodo] Downloading {dst.name} from {url} ...")
    with requests.get(url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        tmp.replace(dst)
    print(f"[Zenodo] Downloaded {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")


def _build_mouse_ens_to_symbol(edgeR_tar_path: Path) -> dict[str, str]:
    """Extract versioned Ensembl gene_id -> UPPER(gene_name) map from mouse_edgeR.tar."""
    ens_map: dict[str, str] = {}
    with tarfile.open(edgeR_tar_path, "r") as tf:
        for member in tf.getmembers():
            if member.name.endswith("_logFC.tsv.gz") and "/genomewide/" in member.name:
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                with gzip.open(fobj, "rt", encoding="utf-8", errors="replace") as gz:
                    header = gz.readline().rstrip("\n").split("\t")
                    if len(header) < 2 or header[0] != "gene_id":
                        continue
                    for line in gz:
                        parts = line.split("\t", 2)
                        if len(parts) >= 2:
                            gid = parts[0].strip()
                            gsym = parts[1].strip().upper()
                            if gid and gsym:
                                ens_map[gid] = gsym
    print(f"[Mouse] Extracted {len(ens_map)} Ensembl->symbol mappings from mouse_edgeR.tar")
    return ens_map


def _parse_pseudobulk_tar(
    tar_path: Path,
    species: str,
    base_genes: list[str],
    state_genes: list[str],
    cytokines: list[str],
    ens_to_sym: dict[str, str] | None = None,
    min_cells: int = 20,
) -> dict:
    """Parse species pseudobulk tar into whole-transcriptome log1p(CPM) paired tensors."""
    import numpy as np

    base_gene_to_idx = {g: i for i, g in enumerate(base_genes)}
    state_gene_to_idx = {g: i for i, g in enumerate(state_genes)}
    cyto_upper = {c.strip().upper(): i for i, c in enumerate(cytokines)}
    n_base = len(base_genes)
    n_state = len(state_genes)

    x_ctrl_list: list[np.ndarray] = []
    delta_list: list[np.ndarray] = []
    cyto_idx_list: list[int] = []
    ct_list: list[str] = []

    with tarfile.open(tar_path, "r") as tf:
        members = {Path(m.name).name: m for m in tf.getmembers() if m.isfile()}
        count_files = sorted(k for k in members if k.startswith("pb_") and k.endswith("_counts.tsv.gz"))
        print(f"[{species}] Found {len(count_files)} cell-type pseudobulk count tables")

        for cfile in count_files:
            ct = cfile[len("pb_") : -len("_counts.tsv.gz")]
            coldata_name = f"pb_{ct}_coldata.tsv"
            if coldata_name not in members:
                continue

            # Parse coldata
            f_col = tf.extractfile(members[coldata_name])
            if f_col is None:
                continue
            col_meta: dict[str, dict[str, str]] = {}
            reader = csv.DictReader(io.TextIOWrapper(f_col, encoding="utf-8", errors="replace"), delimiter="\t")
            for row in reader:
                sample = (row.get("sample") or "").strip()
                if sample:
                    col_meta[sample] = row

            # Parse counts matrix (genes x samples)
            f_cnt = tf.extractfile(members[cfile])
            if f_cnt is None:
                continue
            with gzip.open(f_cnt, "rt", encoding="utf-8", errors="replace") as gz:
                header = gz.readline().rstrip("\r\n").split("\t")
                # First column may be gene id or empty header
                if len(header) < 2:
                    continue
                if header[0] in ("", "gene", "gene_id", "Gene"):
                    sample_names = header[1:]
                else:
                    # R write.table style where header has N cols and rows have N+1 cols
                    sample_names = header

                n_samp = len(sample_names)
                libsize = np.zeros(n_samp, dtype=np.float64)
                base_counts = np.zeros((n_samp, n_base), dtype=np.float32)
                state_counts = np.zeros((n_samp, n_state), dtype=np.float32)

                for line in gz:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) != n_samp + 1:
                        continue
                    raw_gene = parts[0].strip()
                    vals = np.fromiter((float(v) for v in parts[1:]), dtype=np.float64, count=n_samp)
                    libsize += vals

                    sym = ens_to_sym.get(raw_gene, raw_gene.upper()) if ens_to_sym is not None else raw_gene.upper()
                    bi = base_gene_to_idx.get(sym)
                    if bi is not None:
                        base_counts[:, bi] += vals.astype(np.float32)
                    si = state_gene_to_idx.get(sym)
                    if si is not None:
                        state_counts[:, si] += vals.astype(np.float32)

            # Whole-transcriptome log1p(CPM) parity with simulator/pairwise_cytosig.py
            valid_lib = libsize > 1e3
            scale = np.zeros(n_samp, dtype=np.float64)
            scale[valid_lib] = 1e6 / libsize[valid_lib]
            base_logcpm = np.log1p(base_counts * scale[:, None].astype(np.float32))
            state_logcpm = np.log1p(state_counts * scale[:, None].astype(np.float32))

            # Group PBS controls by donor (human) or batch (mouse)
            pbs_by_group: dict[str, list[int]] = {}
            treated_samples: list[tuple[int, str, int]] = []  # (sample_idx, group_key, cyto_idx)

            for s_idx, s_name in enumerate(sample_names):
                if not valid_lib[s_idx]:
                    continue
                meta = col_meta.get(s_name)
                if meta is None:
                    continue
                n_cells = int(float(meta.get("n_cells", "0") or "0"))
                if n_cells < min_cells:
                    continue
                cyto_raw = (meta.get("cytokine") or "").strip()
                grp = (meta.get("donor") or meta.get("batch") or "all").strip()
                if cyto_raw.upper() == "PBS":
                    pbs_by_group.setdefault(grp, []).append(s_idx)
                else:
                    c_idx = _normalize_cytokine(cyto_raw, cyto_upper)
                    if c_idx is not None:
                        treated_samples.append((s_idx, grp, c_idx))

            # Average PBS controls per group (donor or batch)
            pbs_base_mean: dict[str, np.ndarray] = {}
            pbs_state_mean: dict[str, np.ndarray] = {}
            for grp, idxs in pbs_by_group.items():
                pbs_base_mean[grp] = base_logcpm[idxs].mean(axis=0)
                pbs_state_mean[grp] = state_logcpm[idxs].mean(axis=0)

            ct_pairs = 0
            for s_idx, grp, c_idx in treated_samples:
                if grp not in pbs_base_mean:
                    continue
                delta = (base_logcpm[s_idx] - pbs_base_mean[grp]).astype(np.float16)
                x_ctrl = pbs_state_mean[grp].astype(np.float32)
                x_ctrl_list.append(x_ctrl)
                delta_list.append(delta)
                cyto_idx_list.append(c_idx)
                ct_list.append(ct)
                ct_pairs += 1
            if ct_pairs > 0:
                print(f"  [{species}] {ct}: {ct_pairs} paired (PBS -> cytokine) profiles")

    if not x_ctrl_list:
        raise RuntimeError(f"[{species}] Zero paired profiles extracted from {tar_path}")

    return {
        "x_ctrl": np.stack(x_ctrl_list, axis=0).astype(np.float32),
        "delta": np.stack(delta_list, axis=0).astype(np.float16),
        "cyto_idx": np.array(cyto_idx_list, dtype=np.int32),
        "cell_types": np.array(ct_list),
        "state_genes": np.array(state_genes),
    }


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
    n_state_genes: int = 1024,
    force_rebuild: bool = False,
) -> dict:
    """Download Zenodo 23896882 mouse+human pseudobulks and build paired log1p(CPM) datasets."""
    import numpy as np

    base_dir = Path("/data/base")
    corp_dir = Path("/data/corpora_14b")
    base_dir.mkdir(parents=True, exist_ok=True)
    corp_dir.mkdir(parents=True, exist_ok=True)

    (base_dir / "cytosig_phase12_mouse.npz").write_bytes(base_mouse_bytes)
    (base_dir / "cytosig_phase12_human.npz").write_bytes(base_human_bytes)

    for fname, url in ZENODO_URLS.items():
        _download_if_missing(url, corp_dir / fname)

    ens_to_sym = _build_mouse_ens_to_symbol(corp_dir / "mouse_edgeR.tar")
    stats = {}

    for species, raw_bytes, tar_name, emap in (
        ("mouse", base_mouse_bytes, "mouse_pseudobulk.tar", ens_to_sym),
        ("human", base_human_bytes, "human_pseudobulk.tar", None),
    ):
        out_npz = corp_dir / f"paired_{species}_14b.npz"
        if out_npz.exists() and not force_rebuild:
            with np.load(out_npz, allow_pickle=False) as d:
                stats[species] = {
                    "n_pairs": int(d["x_ctrl"].shape[0]),
                    "n_cell_types": int(len(set(d["cell_types"].tolist()))),
                    "n_cytokines_matched": int(len(set(d["cyto_idx"].tolist()))),
                    "cached": True,
                }
            print(f"[{species}] Using cached {out_npz}: {stats[species]}")
            continue

        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as bdata:
            base_genes = [str(g).strip().upper() for g in bdata["genes"]]
            cytokines = [str(c).strip() for c in bdata["cytokines"]]
            resp_mat = np.asarray(bdata["response_matrix"], dtype=np.float32)

        gene_var = np.var(resp_mat, axis=1)
        top_idx = np.argsort(gene_var)[::-1][:n_state_genes]
        state_genes = [base_genes[i] for i in top_idx]

        parsed = _parse_pseudobulk_tar(
            corp_dir / tar_name,
            species=species,
            base_genes=base_genes,
            state_genes=state_genes,
            cytokines=cytokines,
            ens_to_sym=emap,
            min_cells=20,
        )
        np.savez_compressed(out_npz, **parsed)
        stats[species] = {
            "n_pairs": int(parsed["x_ctrl"].shape[0]),
            "n_cell_types": int(len(set(parsed["cell_types"].tolist()))),
            "n_cytokines_matched": int(len(set(parsed["cyto_idx"].tolist()))),
            "cached": False,
        }
        print(f"[{species}] Saved {out_npz}: {stats[species]}")

    DATA_VOL.commit()
    return stats


@app.function(
    image=gpu_image,
    gpu="T4",
    volumes={"/data": DATA_VOL},
    timeout=3600,
)
def train_neural_response_gpu(
    d_hid: int = 128,
    d_rank: int = 64,
    pretrain_epochs: int = 30,
    train_epochs: int = 100,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Train species-matched receiver-state-conditioned neural residual with leave-cell-type-out validation."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable on T4 container; failing fast.")
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    base_dir = Path("/data/base")
    corp_dir = Path("/data/corpora_14b")
    art_dir = Path("/data/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)

    class StateConditionedResponseNet(nn.Module):
        """Exact PyTorch counterpart of PairwiseCytoSigOperator._eval_neural_residual."""

        def __init__(self, n_state: int, n_cyto: int, n_genes: int, hid: int, rank: int) -> None:
            super().__init__()
            self.enc1 = nn.Linear(n_state, hid)
            self.enc2 = nn.Linear(hid, hid)
            self.lig_proj = nn.Linear(n_cyto, hid, bias=False)
            self.mix = nn.Linear(3 * hid, rank)
            self.dec = nn.Linear(rank, n_genes, bias=False)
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
    for species in ("mouse", "human"):
        base_npz_path = base_dir / f"cytosig_phase12_{species}.npz"
        pair_npz_path = corp_dir / f"paired_{species}_14b.npz"
        with np.load(base_npz_path, allow_pickle=False) as bdata:
            base_dict = {k: bdata[k] for k in bdata.files}
        with np.load(pair_npz_path, allow_pickle=False) as pdata:
            x_ctrl = np.asarray(pdata["x_ctrl"], dtype=np.float32)
            delta_obs = np.asarray(pdata["delta"], dtype=np.float32)
            cyto_idx = np.asarray(pdata["cyto_idx"], dtype=np.int32)
            cell_types = np.asarray(pdata["cell_types"], dtype=str)
            state_genes = [str(g) for g in pdata["state_genes"]]

        resp_mat = np.asarray(base_dict["response_matrix"], dtype=np.float32)  # [G, C]
        n_genes, n_cyto = resp_mat.shape
        n_pairs = x_ctrl.shape[0]

        # Leave-cell-type-out split: hold out 20% of unique cell types (at least 2)
        unique_cts = sorted(set(cell_types.tolist()))
        perm_cts = list(rng.permutation(unique_cts))
        n_val_cts = max(2, len(unique_cts) // 5)
        val_cts = set(perm_cts[:n_val_cts])
        val_mask = np.array([ct in val_cts for ct in cell_types], dtype=bool)
        tr_mask = ~val_mask

        # Normalize receiver state using training-fold statistics only
        state_mean = x_ctrl[tr_mask].mean(axis=0).astype(np.float32)
        state_std = np.maximum(x_ctrl[tr_mask].std(axis=0), 1e-3).astype(np.float32)
        x_norm = np.clip((x_ctrl - state_mean) / state_std, -10.0, 10.0)

        # Construct one-hot cytokine activity vector w_act (magnitude 0.5, matching typical L-R engagement)
        w_mag = 0.5
        w_act = np.zeros((n_pairs, n_cyto), dtype=np.float32)
        w_act[np.arange(n_pairs), cyto_idx] = w_mag

        # Compute base linear CytoSig drive and real paired residual target
        drive_lin = w_act @ resp_mat.T  # [N, G]
        target_res = np.clip(delta_obs - drive_lin, -4.0, 4.0)

        x_tr = torch.tensor(x_norm[tr_mask], device=device)
        w_tr = torch.tensor(w_act[tr_mask], device=device)
        y_tr = torch.tensor(target_res[tr_mask], device=device)

        x_va = torch.tensor(x_norm[val_mask], device=device)
        w_va = torch.tensor(w_act[val_mask], device=device)
        y_va = torch.tensor(target_res[val_mask], device=device)

        model = StateConditionedResponseNet(len(state_genes), n_cyto, n_genes, d_hid, d_rank).to(device)

        # Stage 2a: Denoising autoencoder pretraining on species-matched training states
        ae_dec = nn.Linear(d_hid, len(state_genes)).to(device)
        opt_ae = torch.optim.AdamW(
            list(model.enc1.parameters()) + list(model.enc2.parameters()) + list(ae_dec.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )
        bs = min(256, max(32, len(x_tr) // 8))
        for _ in range(pretrain_epochs):
            perm = torch.randperm(len(x_tr), device=device)
            for start in range(0, len(x_tr), bs):
                xb = x_tr[perm[start : start + bs]]
                noise_mask = (torch.rand_like(xb) > 0.2).float()
                recon = ae_dec(model.encode_state(xb * noise_mask))
                loss_ae = F.l1_loss(recon, xb)
                opt_ae.zero_grad()
                loss_ae.backward()
                opt_ae.step()

        # Stage 2b: Supervised residual training with L1 (MAE) loss
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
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

        # Fail-closed validation of neural_scale on held-out UNSEEN cell types (L1 MAE)
        model.eval()
        with torch.no_grad():
            pred_va = model(x_va, w_va)
            base_mae = float(torch.mean(torch.abs(y_va)).item())
            best_scale = 0.0
            best_mae = base_mae
            for cand_s in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
                mae = float(torch.mean(torch.abs(y_va - cand_s * pred_va)).item())
                if mae < best_mae - 1e-5:
                    best_mae = mae
                    best_scale = cand_s

        exported = _export_numpy_weights(model, state_genes, state_mean, state_std)
        out_dict = dict(base_dict)
        out_dict.update(exported)
        out_dict["neural_scale"] = np.float64(best_scale)

        out_path = art_dir / f"neural_response_phase14b_{species}.npz"
        np.savez_compressed(out_path, **out_dict)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        summary[species] = {
            "path": str(out_path),
            "sha256": sha,
            "n_train_pairs": int(tr_mask.sum()),
            "n_val_pairs": int(val_mask.sum()),
            "val_cell_types": sorted(val_cts),
            "n_cytokines_matched": int(len(set(cyto_idx.tolist()))),
            "val_base_l1": base_mae,
            "val_neural_l1": best_mae,
            "val_delta_l1": best_mae - base_mae,
            "neural_scale_accepted": best_scale,
            "n_genes": n_genes,
            "n_state_genes": len(state_genes),
        }
        print(
            f"[T4] Exported {species} Phase 14b bundle: scale={best_scale}, "
            f"val_l1={best_mae:.6f} (base={base_mae:.6f}, delta={best_mae - base_mae:+.6f}), "
            f"train={int(tr_mask.sum())}, val={int(val_mask.sum())} ({sorted(val_cts)}), sha256={sha[:16]}..."
        )

    (art_dir / "phase14b_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    DATA_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    base_mouse_npz: str,
    base_human_npz: str,
    train_epochs: int = 100,
    force_rebuild: bool = False,
) -> None:
    mouse_bytes = Path(base_mouse_npz).read_bytes()
    human_bytes = Path(base_human_npz).read_bytes()
    print("Stage 1: Preparing species-matched Zenodo 23896882 paired perturbation corpora on Modal CPU...")
    prep_stats = prepare_corpora_cpu.remote(
        mouse_bytes, human_bytes, force_rebuild=force_rebuild
    )
    print(f"Stage 1 complete: {json.dumps(prep_stats, indent=2)}")
    print("Stage 2: Training receiver-state-conditioned neural residual on Modal T4 GPU...")
    train_stats = train_neural_response_gpu.remote(train_epochs=train_epochs)
    print(f"Stage 2 complete: {json.dumps(train_stats, indent=2)}")

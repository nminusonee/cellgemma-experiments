"""Modal GPU worker for zero-shot paired SpatialFormer cell-to-cell interaction inference.

Targets Modal workspace `ananimm052`. Uses SpatialFormer (`pair_input_checkpoint_5k`,
pretrained on 700M spatially co-localized cell pairs) to compute heterotypic-minus-autocrine
pairwise transcriptional drive for any pair of cell states (receiver, sender):
    delta_logp(j -> i) = mean_pos(log_softmax(MLM(x_i | x_j))) - mean_pos(log_softmax(MLM(x_i | x_i)))

Strictly zero-leakage: only receives t=0 initial profiles and public design metadata.

Usage (PowerShell):
    Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
    $env:MODAL_PROFILE = 'ananimm052'
    modal run modal_apps/cellduoreplay_worker.py --study GSE168405 --data-dir <dir> --output <score.tsv>
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import modal

APP_NAME = "cellduoreplay-spatialformer"
VOLUME_NAME = "cell-replay-hf-cache"
CACHE_MOUNT = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "scipy",
        "anndata",
        "scanpy",
        "huggingface_hub",
        "spatialformer",
    )
    .env({
        "HF_HOME": f"{CACHE_MOUNT}/huggingface",
        "SPATIALFORMER_CACHE_DIR": f"{CACHE_MOUNT}/spatialformer",
    })
)

app = modal.App(APP_NAME, image=image)
cache_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    gpu="T4",
    timeout=600,
    volumes={CACHE_MOUNT: cache_vol},
)
def infer_spatialformer_deltas(
    gene_names: list[str],
    profiles: dict[str, list[float]],
    directed_pairs: list[tuple[str, str]],
    tissue: str = "Colon",
    condition: str = "Disease",
    assay: str = "Xenium",
    return_embeddings: bool = False,
) -> dict[str, Any]:
    """Run paired SpatialFormer on GPU for each (receiver_id, sender_id) pair.

    Returns per-pair heterotypic-minus-autocrine MLM log-prob deltas mapped back
    to the input gene_names order, plus pair co-localization probabilities.
    When return_embeddings=True, also returns receiver-segment mean-pooled hidden
    states (h_auto, delta_h = h_het - h_auto) for downstream temporal head training.
    """
    import anndata as ad
    import numpy as np
    import pandas as pd
    import spatialformer as sp
    import torch
    import torch.nn.functional as F
    import inspect
    from huggingface_hub import hf_hub_download

    embed_mod = inspect.getmodule(sp.tl.embed_data)
    get_file_path = embed_mod.get_file_path
    manual_train_fm = embed_mod.manual_train_fm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = hf_hub_download(
        repo_id="TerminatorJ/SpatialFormer",
        filename="pair_input_checkpoint_5k.ckpt",
    )
    config_path = get_file_path("config", "_config_train_large_pair.json")
    token_path = get_file_path("tokenizer", "tokenv5.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(token_path, "r", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)

    pkg_root = os.path.dirname(sp.__file__)
    config["embedding_path"] = os.path.join(
        pkg_root, "spatial_embeddings/xenium_5k_pandavid_gene_embeddings.pkl"
    )
    model = manual_train_fm(config=config, use_flash_attn=False)
    model.input_type = "pair"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    cache_vol.commit()

    # Map input genes (uppercased for mouse->human ortholog matching) to SpatialFormer vocab
    upper_to_indices: dict[str, list[int]] = {}
    for idx, g in enumerate(gene_names):
        upper_to_indices.setdefault(g.upper(), []).append(idx)

    # Keep only genes present in vocab for AnnData input
    kept_vocab_genes = [g for g in vocab if g in upper_to_indices]
    cell_ids = list(profiles.keys())
    mat = np.zeros((len(cell_ids), len(kept_vocab_genes)), dtype=np.float32)
    for r_i, cid in enumerate(cell_ids):
        vec = profiles[cid]
        for c_j, vg in enumerate(kept_vocab_genes):
            # Convert log1p back to linear scale (SpatialFormer expects raw/linear counts)
            mat[r_i, c_j] = float(np.expm1(max(vec[upper_to_indices[vg][0]], 0.0)))

    adata = ad.AnnData(
        X=mat,
        obs=pd.DataFrame(index=cell_ids),
        var=pd.DataFrame({"gene_name": kept_vocab_genes}, index=kept_vocab_genes),
    )

    # Build paired batch containing both heterotypic (rec, snd) and autocrine (rec, rec)
    left_cells: list[str] = []
    right_cells: list[str] = []
    for rec, snd in directed_pairs:
        left_cells.extend([rec, rec])
        right_cells.extend([snd, rec])
    pair_labels = [1] * len(left_cells)

    loader = sp.tl.embed_data(
        adata=adata,
        tissue=tissue,
        condition=condition,
        assay=assay,
        model_ckp_path=ckpt_path,
        batch_size=2,
        mode="pair",
        only_loader=True,
        left_cell=left_cells,
        right_cell=right_cells,
        pair_label=pair_labels,
        num_workers=1,
        max_len=500,
        use_flash_attn=False,
    )

    all_rec_logp: list[np.ndarray] = []
    all_pair_prob: list[float] = []
    all_rec_emb: list[np.ndarray] = []

    captured_hidden: list[torch.Tensor] = []
    hook_handle = None
    if return_embeddings:
        # Capture the pre-MLM [B, L, D] hidden states via a forward pre-hook on the MLM projection head
        target_mod = None
        vocab_size = len(vocab)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear) and mod.out_features >= vocab_size:
                target_mod = mod
        if target_mod is not None:
            def _pre_hook(_module, inputs):
                if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].ndim == 3:
                    captured_hidden.append(inputs[0].detach())
            hook_handle = target_mod.register_forward_pre_hook(_pre_hook)

    try:
        with torch.no_grad():
            for batch in loader:
                captured_hidden.clear()
                x = batch["indices"].to(device)
                adjmtx = batch.get("adjmtx")
                if adjmtx is not None:
                    adjmtx = adjmtx.to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_type_ids = batch["token_type_ids"].to(device)
                sequence_length = batch["sequence_length"].to(device)

                out = model(x, adjmtx, attention_mask, token_type_ids, sequence_length)
                mlm_logits = out["mlm_prediction"]  # [B, L, V]
                logp = F.log_softmax(mlm_logits.float(), dim=-1)

                pair_logits = out.get("pair_prediction")  # [B, 2] or None
                if pair_logits is not None:
                    pair_probs = F.softmax(pair_logits.float(), dim=-1)[:, 1].cpu().numpy()
                else:
                    pair_probs = np.full(x.shape[0], np.nan)

                hidden_tensor = None
                if return_embeddings:
                    for key in ("last_hidden_state", "hidden_states", "embeddings"):
                        cand = out.get(key)
                        if isinstance(cand, torch.Tensor) and cand.ndim == 3:
                            hidden_tensor = cand.float()
                            break
                    if hidden_tensor is None and captured_hidden:
                        hidden_tensor = captured_hidden[-1].float()

                bsz = x.shape[0]
                for b in range(bsz):
                    # Receiver cell tokens are the first segment (token_type_ids == 1, excluding CLS/meta)
                    l1 = int(sequence_length[b, 0].item())
                    # Average log-prob distribution over receiver gene token positions
                    seg = logp[b, : max(l1, 1), :]  # [L1, V]
                    all_rec_logp.append(seg.mean(dim=0).cpu().numpy())
                    all_pair_prob.append(float(pair_probs[b]))
                    if return_embeddings and hidden_tensor is not None:
                        h_seg = hidden_tensor[b, : max(l1, 1), :]  # [L1, D]
                        all_rec_emb.append(h_seg.mean(dim=0).cpu().numpy())
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    results: dict[str, Any] = {
        "matched_vocab_genes": len(kept_vocab_genes),
        "embedding_dim": int(all_rec_emb[0].shape[0]) if all_rec_emb else 0,
        "pairs": {},
    }
    for p_idx, (rec, snd) in enumerate(directed_pairs):
        het_lp = all_rec_logp[2 * p_idx]
        auto_lp = all_rec_logp[2 * p_idx + 1]
        diff = het_lp - auto_lp  # [V]

        # Map vocab deltas back to gene_names
        delta_by_gene = np.zeros(len(gene_names), dtype=np.float64)
        active_vals = []
        for vg in kept_vocab_genes:
            tid = vocab[vg]
            if tid < diff.shape[0]:
                val = float(diff[tid])
                active_vals.append(val)
                for g_idx in upper_to_indices[vg]:
                    delta_by_gene[g_idx] = val

        std = float(np.std(active_vals)) if active_vals else 1.0
        mean_v = float(np.mean(active_vals)) if active_vals else 0.0
        if std > 1e-8:
            # Z-score only matched vocab genes so unmatched genes stay at 0
            for vg in kept_vocab_genes:
                for g_idx in upper_to_indices[vg]:
                    delta_by_gene[g_idx] = (delta_by_gene[g_idx] - mean_v) / std

        pair_entry: dict[str, Any] = {
            "het_pair_prob": all_pair_prob[2 * p_idx],
            "auto_pair_prob": all_pair_prob[2 * p_idx + 1],
            "delta_z": delta_by_gene.tolist(),
        }
        if return_embeddings and all_rec_emb:
            h_het = all_rec_emb[2 * p_idx]
            h_auto = all_rec_emb[2 * p_idx + 1]
            delta_h = np.zeros_like(h_auto) if rec == snd else (h_het - h_auto)
            pair_entry["h_auto"] = h_auto.tolist()
            pair_entry["delta_h"] = delta_h.tolist()
        results["pairs"][f"{rec}<-{snd}"] = pair_entry
    return results


@app.local_entrypoint()
def main(
    study: str = "GSE168405",
    data_dir: str = "",
    output: str = "",
    predictions_out: str = "",
    cache_json: str = "",
    model_name: str = "spatialformer_pair_v2",
    step_scale: float = 0.05,
    z_threshold: float = 1.5,
    expressed_only: bool = True,
    homeostatic: bool = True,
) -> None:
    import numpy as np

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from benchmarks.diagnostics import load_matrix_tsv

    study_cfg = {
        "GSE264477": {
            "units": "RPKM",
            "populations": ("CD8", "melanoma"),
            "patient_specific": False,
            "tissue": "Skin",
            "samples_path": repo_root / "benchmarks" / "GSE264477.samples.tsv",
        },
        "GSE168405": {
            "units": "counts",
            "populations": ("epithelial", "stromal"),
            "patient_specific": True,
            "tissue": "Colon",
            "samples_path": Path(data_dir) / "samples.tsv",
        },
    }[study]

    d_dir = Path(data_dir)
    with study_cfg["samples_path"].open("r", encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))

    init_genes, init_ids, init_mat = load_matrix_tsv(d_dir / "initial.tsv", units=study_cfg["units"])
    out_genes, out_ids, out_mat = load_matrix_tsv(d_dir / "outcome.tsv", units=study_cfg["units"])
    if init_genes != out_genes:
        raise ValueError("Gene panel mismatch")

    init_idx = {sid: i for i, sid in enumerate(init_ids)}
    out_idx = {sid: i for i, sid in enumerate(out_ids)}
    init_samples = [s for s in samples if s["role"] == "initial"]
    outcome_samples = [s for s in samples if s["role"] == "outcome"]
    pop0, pop1 = study_cfg["populations"]

    # Population initial gene-wise medians for homeostatic relaxation (exact PROTOCOL.md rule)
    pop_medians: dict[tuple[str, str], np.ndarray] = {}
    for arm in sorted({s["arm"] for s in outcome_samples}):
        for pop in (pop0, pop1):
            matched = [
                init_idx[s["sample_id"]]
                for s in init_samples
                if s["population"] == pop and s["arm"] == arm
            ]
            if not matched:
                matched = [init_idx[s["sample_id"]] for s in init_samples if s["population"] == pop]
            pop_medians[arm, pop] = np.median(init_mat[matched], axis=0)

    keys = sorted({
        (s["arm"], s.get("patient", "") if study_cfg["patient_specific"] else "")
        for s in outcome_samples
    })

    profiles: dict[str, list[float]] = {}
    directed_pairs: list[tuple[str, str]] = []
    start_vecs: dict[tuple[str, str, str], np.ndarray] = {}

    for arm, pat in keys:
        ids_for_pair = []
        for pop in (pop0, pop1):
            matched = [
                init_idx[s["sample_id"]]
                for s in init_samples
                if s["population"] == pop
                and (not pat or s.get("patient", "") == pat)
                and s["arm"] == arm
            ]
            if not matched:
                matched = [
                    init_idx[s["sample_id"]]
                    for s in init_samples
                    if s["population"] == pop and (not pat or s.get("patient", "") == pat)
                ]
            vec = init_mat[matched].mean(axis=0)
            cid = f"{arm}|{pat}|{pop}"
            profiles[cid] = vec.tolist()
            start_vecs[arm, pat, pop] = vec
            ids_for_pair.append(cid)
        directed_pairs.append((ids_for_pair[0], ids_for_pair[1]))
        directed_pairs.append((ids_for_pair[1], ids_for_pair[0]))

    cache_path = Path(cache_json) if cache_json else None
    if cache_path and cache_path.exists():
        remote_res = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[{study}] Loaded cached SpatialFormer deltas from {cache_path}", file=sys.stderr)
    else:
        remote_res = infer_spatialformer_deltas.remote(
            gene_names=init_genes,
            profiles=profiles,
            directed_pairs=directed_pairs,
            tissue=study_cfg["tissue"],
        )
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(remote_res), encoding="utf-8")

    print(
        f"[{study}] SpatialFormer matched {remote_res['matched_vocab_genes']} / {len(init_genes)} genes",
        file=sys.stderr,
    )

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_vectors: list[np.ndarray] = []
    max_hours = max(int(s["time_hours"]) for s in outcome_samples)

    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["population", "arm", "hours", "model", "sample", "genes", "mae"])
        for s in outcome_samples:
            sid = s["sample_id"]
            pop = s["population"]
            arm = s["arm"]
            hours = int(s["time_hours"])
            pat = s.get("patient", "") if study_cfg["patient_specific"] else ""
            partner = pop1 if pop == pop0 else pop0
            pair_key = f"{arm}|{pat}|{pop}<-{arm}|{pat}|{partner}"
            delta_z = np.asarray(remote_res["pairs"][pair_key]["delta_z"], dtype=np.float64)

            time_frac = hours / max_hours
            x0 = start_vecs[arm, pat, pop]
            if homeostatic:
                med = pop_medians[arm, pop]
                base = med + np.exp(-time_frac) * (x0 - med)
            else:
                base = x0

            # Sparse confidence gating: only move high-confidence genes (and optionally expressed genes)
            gate = np.abs(delta_z) >= z_threshold
            if expressed_only:
                gate = gate & (x0 > 0.0)
            drive = np.where(gate, np.tanh(delta_z), 0.0)

            pred = np.clip(base + step_scale * time_frac * drive, 0.0, 20.0)
            pred_vectors.append(pred)

            truth = out_mat[out_idx[sid]]
            mae = float(np.mean(np.abs(pred - truth)))
            writer.writerow([pop, arm, hours, model_name, sid, len(init_genes), f"{mae:.8f}"])

    if predictions_out:
        p_path = Path(predictions_out)
        p_path.parent.mkdir(parents=True, exist_ok=True)
        with p_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["Geneid", *(s["sample_id"] for s in outcome_samples)])
            for g_idx, gene in enumerate(init_genes):
                writer.writerow([gene, *(f"{p[g_idx]:.6f}" for p in pred_vectors)])

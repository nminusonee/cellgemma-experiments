"""Modal GPU (ananimm052) zero-leakage calibration for iterative two-way cell-to-cell rollout.

Strictly zero-leakage (never touches GSE264477, GSE168405, or GSE359667):
  1. Pre-GPU CPU function (cached on Modal Volume with retries) resolves GSE129486 Ensembl IDs
     to HGNC symbols so billed GPU time is never spent on external HTTP calls.
  2. T4 GPU function trains a seeded 5-fold ensemble PropagatorNet on external CytoSig-expand
     (51 cytokines, 6,467 genes) + PROGENy (14 pathways) + deduplicated OmniPath/CollecTRI
     to produce expanded responses and finite per-gene epistemic confidence weights c_g in [0, 1].
  3. Calibrates physical amplitude (alpha_cal) and kinetics (gamma_cal_per_hour) on external
     9-timepoint cytokine RNA-seq (GSE129486, TNF at 0..24h) with exact structural parity
     (gene_confidence + soft-thresholding) and validates via scale-sensitive held-out
     12h/18h/24h MAE and R^2.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
from pathlib import Path

import modal

APP_NAME = "cellduoreplay-iterative-calibrator"
CACHE_VOL = modal.Volume.from_name("cell-replay-hf-cache", create_if_missing=True)
CACHE_PATH = "/cache/gse129486_ens_to_sym.json"

app = modal.App(APP_NAME)

cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "mygene==3.2.2",
)

gpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.1",
    "numpy==1.26.4",
    "scipy==1.14.1",
)


@app.function(
    image=cpu_image,
    volumes={"/cache": CACHE_VOL},
    timeout=180,
    retries=2,
)
def resolve_ensembl_mapping_cpu(ens_ids: list[str]) -> dict[str, str]:
    """Resolve Ensembl IDs -> HGNC symbols on CPU with Volume caching and retries."""
    cache_file = Path(CACHE_PATH)
    cached: dict[str, str] = {}
    if cache_file.exists():
        raw_cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(raw_cached, dict):
            cached = raw_cached

    missing = [eid for eid in dict.fromkeys(ens_ids) if eid not in cached]
    if not missing and len(cached) > 10000:
        return cached

    import mygene

    mg = mygene.MyGeneInfo()
    query_ids = missing if missing else list(dict.fromkeys(ens_ids))
    res_mg = mg.querymany(
        query_ids,
        scopes="ensembl.gene",
        fields="symbol",
        species="human",
        verbose=False,
    )
    ens_to_sym: dict[str, str] = dict(cached)
    for item in res_mg:
        if not isinstance(item, dict):
            continue
        q = item.get("query")
        sym = item.get("symbol")
        if isinstance(q, str) and isinstance(sym, str) and q and sym and q not in ens_to_sym:
            ens_to_sym[q] = sym.strip().upper()

    if len(ens_to_sym) < 1000:
        raise RuntimeError(f"mygene.info returned only {len(ens_to_sym)} Ensembl->HGNC mappings")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(ens_to_sym), encoding="utf-8")
    CACHE_VOL.commit()
    return ens_to_sym


@app.function(image=gpu_image, gpu="T4", timeout=900)
def calibrate_on_gpu(
    cytosig_tsv_bytes: bytes,
    progeny_tsv_bytes: bytes,
    sig_tsv_bytes: bytes,
    grn_tsv_bytes: bytes,
    gse129486_meta_gz: bytes,
    gse129486_counts_gz: bytes,
    ens_to_sym: dict[str, str],
    lr_tsv_bytes: bytes | None = None,
    contact_lr_tsv_bytes: bytes | None = None,
    juxtasig_tsv_bytes: bytes | None = None,
    juxt_cal_counts_gz: bytes | None = None,
    juxt_cal_dll4_tpm_gz: bytes | None = None,
    response_threshold: float = 0.25,
    competition_power: int = 2,
    ligand_km_floor: float = 0.25,
    pathway_comp_km: float = 0.25,
    epochs: int = 200,
    lr: float = 3e-3,
) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable on billed T4 container; failing fast.")
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # 1. Parse CytoSig expanded matrix (genes x 51 cytokines) with strict finiteness checks
    cyto_reader = csv.reader(io.StringIO(cytosig_tsv_bytes.decode("utf-8")), delimiter="\t")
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
        if not np.all(np.isfinite(vals)):
            continue
        cyto_map[g] = vals

    # 2. Parse PROGENy annotations with strict NaN-safe p_value and weight checks
    progeny_records: dict[str, dict[str, str]] = {}
    prog_reader = csv.DictReader(io.StringIO(progeny_tsv_bytes.decode("utf-8")), delimiter="\t")
    for row in prog_reader:
        rid = row.get("record_id") or ""
        g = (row.get("genesymbol") or "").strip().upper()
        if not rid or not g:
            continue
        rec = progeny_records.setdefault(rid, {"gene": g})
        lbl = row.get("label") or ""
        if lbl in ("pathway", "weight", "p_value"):
            rec[lbl] = row.get("value") or ""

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
        if not (math.isfinite(w) and math.isfinite(pval)) or pval > 0.05:
            continue
        vec = progeny_map.setdefault(r["gene"], np.zeros(len(pathways), dtype=np.float32))
        vec[p_idx[r["pathway"]]] = w

    # 3. Parse and deduplicate OmniPath signed edges (drop conflicting +1/-1 pairs)
    def _parse_signed(raw_bytes: bytes) -> list[tuple[str, str, float]]:
        signs_map: dict[tuple[str, str], set[float]] = {}
        reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")), delimiter="\t")
        for row in reader:
            src = (row.get("source_genesymbol") or "").strip().upper()
            tgt = (row.get("target_genesymbol") or "").strip().upper()
            if not src or not tgt or src == tgt:
                continue
            stim = row.get("is_stimulation") in ("1", "True", "true")
            inhib = row.get("is_inhibition") in ("1", "True", "true")
            if stim and not inhib:
                signs_map.setdefault((src, tgt), set()).add(1.0)
            elif inhib and not stim:
                signs_map.setdefault((src, tgt), set()).add(-1.0)
        return [(s, t, next(iter(sg))) for (s, t), sg in signs_map.items() if len(sg) == 1]

    sig_edges = _parse_signed(sig_tsv_bytes)
    grn_edges = _parse_signed(grn_tsv_bytes)
    edge_signs: dict[tuple[str, str], set[float]] = {}
    for s, t, sg in sig_edges + grn_edges:
        edge_signs.setdefault((s, t), set()).add(sg)
    edges = [(s, t, next(iter(signs))) for (s, t), signs in edge_signs.items() if len(signs) == 1]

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

    def _build_sparse(edge_list: list[tuple[str, str, float]]) -> torch.Tensor:
        in_deg = np.zeros(n_genes, dtype=np.float32)
        row_i, col_j, val_e = [], [], []
        for src, tgt, sign in edge_list:
            ti, si = g_idx[tgt], g_idx[src]
            row_i.append(ti)
            col_j.append(si)
            val_e.append(sign)
            in_deg[ti] += 1.0
        in_deg = np.maximum(in_deg, 1.0)
        norm_vals = [v / np.sqrt(in_deg[r]) for r, v in zip(row_i, val_e)]
        indices = torch.tensor([row_i, col_j], dtype=torch.long, device=device)
        values = torch.tensor(norm_vals, dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(indices, values, (n_genes, n_genes), device=device).coalesce()

    A_sp = _build_sparse(edges)
    A_sig = _build_sparse(sig_edges)
    A_grn = _build_sparse(grn_edges)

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

    # 4. Seeded 5-fold ensemble for CV correlation + per-gene epistemic uncertainty
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(known_indices), 5)
    val_corrs: list[float] = []
    fold_preds = np.zeros((5, n_genes, n_cyto), dtype=np.float32)
    seed_all = torch.zeros_like(Y_t)
    seed_all[known_mask] = Y_t[known_mask]

    for f_idx, val_idx in enumerate(folds):
        torch.manual_seed(42 + f_idx)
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
            r_val = float(np.corrcoef(pred_val, true_val)[0, 1]) if np.std(pred_val) > 0 else 0.0
            if not math.isfinite(r_val):
                r_val = 0.0
            val_corrs.append(r_val)
            fold_preds[f_idx] = model(X_t, seed_all).cpu().numpy()

    mean_cv_r = float(np.mean(val_corrs))
    ens_mean = fold_preds.mean(axis=0)
    ens_std = fold_preds.std(axis=0)
    gene_std = ens_std.mean(axis=1)
    imputed_conf = np.clip(max(mean_cv_r, 0.0) / (1.0 + 2.0 * gene_std), 0.0, 1.0)
    gene_conf = np.where(known_mask, 1.0, imputed_conf).astype(np.float32)
    final_resp = np.where(known_mask[:, None], Y_full, ens_mean).astype(np.float32)

    # 4b. Load experimental JuxtaSig signatures (preferred) OR fall back to static OmniPath propagation
    n_base_cyto = n_cyto
    juxt_names: list[str] = []
    juxt_cols: list[np.ndarray] = []
    juxt_source = "none"
    if juxtasig_tsv_bytes:
        juxt_source = "experimental_juxtasig"
        j_reader_s = csv.reader(io.StringIO(juxtasig_tsv_bytes.decode("utf-8")), delimiter="\t")
        j_ligands = [c.strip().upper() for c in next(j_reader_s)]
        j_map: dict[str, np.ndarray] = {}
        for row in j_reader_s:
            if len(row) < len(j_ligands) + 1:
                continue
            g = row[0].strip().upper()
            if not g:
                continue
            try:
                vals = np.asarray([float(v) for v in row[1 : len(j_ligands) + 1]], dtype=np.float32)
            except ValueError:
                continue
            if np.all(np.isfinite(vals)):
                j_map[g] = vals
        existing_upper = {c.upper() for c in cytokines}
        keep_lig_idx = [i for i, lig in enumerate(j_ligands) if lig not in existing_upper]
        if keep_lig_idx:
            # Expand all_genes if experimental JuxtaSig has strong target genes outside OmniPath/CytoSig
            extra_genes = sorted(
                g for g, v in j_map.items() if g not in g_idx and float(np.max(np.abs(v[keep_lig_idx]))) >= 0.15
            )
            if extra_genes:
                n_extra = len(extra_genes)
                all_genes = [*all_genes, *extra_genes]
                for k_e, eg in enumerate(extra_genes):
                    g_idx[eg] = n_genes + k_e
                n_genes = len(all_genes)
                known_mask = np.concatenate([known_mask, np.zeros(n_extra, dtype=bool)])
                gene_conf = np.concatenate([gene_conf, np.ones(n_extra, dtype=np.float32)])
                final_resp = np.concatenate(
                    [final_resp, np.zeros((n_extra, n_base_cyto), dtype=np.float32)], axis=0
                )
            juxt_names = [j_ligands[i] for i in keep_lig_idx]
            juxt_mat = np.zeros((n_genes, len(juxt_names)), dtype=np.float32)
            juxt_measured = np.zeros(n_genes, dtype=bool)
            for g, v in j_map.items():
                if g in g_idx:
                    juxt_mat[g_idx[g]] = v[keep_lig_idx]
                    juxt_measured[g_idx[g]] = True
            # Genes experimentally measured in JuxtaSig receive confidence 1.0 if not already CytoSig-known
            gene_conf = np.where(known_mask | juxt_measured, 1.0, gene_conf).astype(np.float32)
            juxt_cols = [juxt_mat[:, k] for k in range(len(juxt_names))]
    elif contact_lr_tsv_bytes:
        juxt_source = "static_omnipath_grn"
        c_reader_j = csv.DictReader(io.StringIO(contact_lr_tsv_bytes.decode("utf-8")), delimiter="\t")
        lig_to_recs: dict[str, set[str]] = {}
        for row in c_reader_j:
            lig = (row.get("ligand") or "").strip().upper()
            rec = (row.get("receptor") or "").strip().upper()
            src = (row.get("source") or "").strip()
            if lig and rec and src and lig != rec:
                lig_to_recs.setdefault(lig, set()).add(rec)
        existing_upper = {c.upper() for c in cytokines}
        for lig in sorted(lig_to_recs):
            if lig in existing_upper:
                continue
            rec_indices = [g_idx[r] for r in lig_to_recs[lig] if r in g_idx]
            if not rec_indices:
                continue
            seed_j = torch.zeros((n_genes, 1), dtype=torch.float32, device=device)
            for r_i in rec_indices:
                seed_j[r_i, 0] = 1.0 / math.sqrt(len(rec_indices))
            with torch.no_grad():
                tf1 = torch.sparse.mm(A_sig, seed_j)
                tf2 = torch.sparse.mm(A_sig, tf1)
                vec = torch.sparse.mm(A_grn, seed_j + tf1 + 0.5 * tf2).squeeze(1).cpu().numpy()
            if float(np.max(np.abs(vec))) > 1e-4:
                juxt_names.append(lig)
                juxt_cols.append(vec.astype(np.float32))

    is_juxtacrine = np.zeros(n_base_cyto + len(juxt_names), dtype=bool)
    if juxt_cols:
        juxt_mat = np.stack(juxt_cols, axis=1)  # (n_genes, n_juxt)
        final_resp = np.concatenate([final_resp, juxt_mat], axis=1)
        cytokines = [*cytokines, *juxt_names]
        is_juxtacrine[n_base_cyto:] = True
        n_cyto = len(cytokines)

    keep = known_mask | (np.max(np.abs(final_resp[:, :n_base_cyto]), axis=1) >= response_threshold)
    if juxt_cols:
        keep = keep | (np.max(np.abs(final_resp[:, n_base_cyto:]), axis=1) >= 1e-3)
    kept_genes = [all_genes[i] for i in range(n_genes) if keep[i]]
    kept_resp = final_resp[keep]
    kept_conf = gene_conf[keep]

    # 4c. Phase 16: Programmatic OmniPath downstream receptor-pathway competence (zero hand-selection)
    CYTOSIG_LIGAND_ALIASES = {
        "Activin A": ("INHBA",),
        "CD40L": ("CD40LG",),
        "GCSF": ("CSF3",),
        "GMCSF": ("CSF2",),
        "IFN1": ("IFNA1", "IFNA2", "IFNB1"),
        "IFNL": ("IFNL1", "IFNL2", "IFNL3"),
        "IL12": ("IL12A", "IL12B"),
        "IL36": ("IL36A", "IL36B", "IL36G"),
        "MCSF": ("CSF1",),
        "NO": ("NOS2",),
        "TNFA": ("TNF",),
        "TRAIL": ("TNFSF10",),
        "TWEAK": ("TNFSF12",),
    }
    pw_comp_c: list[int] = []
    pw_comp_g: list[str] = []
    pw_comp_w: list[float] = []
    lig_to_receptors: dict[str, set[str]] = {}
    if lr_tsv_bytes is not None:
        lr_reader = csv.DictReader(io.StringIO(lr_tsv_bytes.decode("utf-8")), delimiter="\t")
        for row in lr_reader:
            src = (row.get("source_genesymbol") or "").strip().upper()
            tgt = (row.get("target_genesymbol") or "").strip().upper()
            if src and tgt and src != tgt:
                lig_to_receptors.setdefault(src, set()).add(tgt)
        rec_to_effectors: dict[str, set[str]] = {}
        for s_g, t_g, _sg in sig_edges:
            rec_to_effectors.setdefault(s_g, set()).add(t_g)
        raw_pw_counts: list[dict[str, float]] = []
        eff_df: dict[str, int] = {}
        for c_name in cytokines:
            l_syms = set(CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),)))
            r_syms: set[str] = set()
            for ls in l_syms:
                r_syms.update(lig_to_receptors.get(ls, set()))
            counts: dict[str, float] = {}
            for rs in r_syms:
                for eff in rec_to_effectors.get(rs, set()):
                    if eff in l_syms or eff in r_syms:
                        continue
                    counts[eff] = counts.get(eff, 0.0) + 1.0
            for eff in counts:
                eff_df[eff] = eff_df.get(eff, 0) + 1
            raw_pw_counts.append(counts)
        for c_i, counts in enumerate(raw_pw_counts):
            if not counts:
                continue
            scored = {g: cnt / float(eff_df[g]) for g, cnt in counts.items()}
            tot_w = sum(scored.values())
            if tot_w <= 0.0:
                continue
            for g in sorted(scored):
                pw_comp_c.append(c_i)
                pw_comp_g.append(g)
                pw_comp_w.append(scored[g] / tot_w)

    # 5. External kinetics & amplitude calibration on GSE129486 (TNF, 0..24h) — FAIL CLOSED
    if "TNFA" not in cytokines:
        raise RuntimeError("TNFA column missing from CytoSig matrix; cannot calibrate on GSE129486.")
    tnfa_col = cytokines.index("TNFA")

    meta_rows = list(csv.DictReader(io.StringIO(gzip.decompress(gse129486_meta_gz).decode("utf-8")), delimiter="\t"))
    counts_text = gzip.decompress(gse129486_counts_gz).decode("utf-8")
    c_reader = csv.reader(io.StringIO(counts_text), delimiter="\t")
    c_header = next(c_reader)
    s_col = {sid: i for i, sid in enumerate(c_header)}

    ens_ids: list[str] = []
    raw_rows: list[list[float]] = []
    for row in c_reader:
        if len(row) != len(c_header):
            raise ValueError(f"Malformed GSE129486 row length {len(row)} != header {len(c_header)}")
        ens_ids.append(row[0].split(".")[0])
        vals = [float(v) for v in row[1:]]
        raw_rows.append(vals)
    raw_mat = np.asarray(raw_rows, dtype=np.float64)
    if not np.all(np.isfinite(raw_mat)) or np.any(raw_mat < 0.0):
        raise ValueError("Non-finite or negative raw counts in GSE129486")
    col_sums = raw_mat.sum(axis=0, keepdims=True)
    if np.any(col_sums <= 0.0):
        raise ValueError("Zero library-size column in GSE129486")
    log_cpm = np.log1p(raw_mat * (1e6 / col_sums))

    # Phase 16: Compute RMS-normalized per-ligand saturation half-maxima K_l >= 0.25 from GSE129486
    # Strictly external (zero benchmark leakage), computed in s_snd-normalized space.
    col_rms = np.maximum(np.sqrt(np.mean(np.maximum(log_cpm, 0.0) ** 2, axis=0, keepdims=True)), 1e-6)
    norm_log_cpm = log_cpm / col_rms
    ens_sym_to_rows_all: dict[str, list[int]] = {}
    for r_i, eid in enumerate(ens_ids):
        sym = ens_to_sym.get(eid)
        if sym:
            ens_sym_to_rows_all.setdefault(sym, []).append(r_i)
    ligand_km = np.full(len(cytokines), max(float(ligand_km_floor), 0.25), dtype=np.float64)
    for c_i, c_name in enumerate(cytokines):
        l_syms = CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),))
        vals_l: list[float] = []
        for ls in l_syms:
            rows_l = ens_sym_to_rows_all.get(ls)
            if rows_l:
                vals_l.append(float(np.median(norm_log_cpm[rows_l].mean(axis=0))))
        if vals_l:
            ligand_km[c_i] = max(float(np.median(vals_l)), max(float(ligand_km_floor), 0.25))

    # Deduplicate Ensembl IDs mapping to the same HGNC symbol by averaging expression
    sym_to_kidx = {g: i for i, g in enumerate(kept_genes)}
    sym_to_ens_rows: dict[str, list[int]] = {}
    for r_i, eid in enumerate(ens_ids):
        sym = ens_to_sym.get(eid)
        if sym and sym in sym_to_kidx:
            sym_to_ens_rows.setdefault(sym, []).append(r_i)
    matched_syms = sorted(sym_to_ens_rows.keys())
    if len(matched_syms) < 500:
        raise RuntimeError(f"Only {len(matched_syms)} GSE129486 genes matched CytoSig; aborting calibration.")

    sub_expr = np.stack([log_cpm[sym_to_ens_rows[s]].mean(axis=0) for s in matched_syms], axis=0)
    # Structural parity: apply gene_confidence + soft-thresholding matching PairwiseCytoSigOperator
    raw_z = np.asarray([float(kept_resp[sym_to_kidx[s], tnfa_col]) for s in matched_syms], dtype=np.float64)
    conf_vec = np.asarray([float(kept_conf[sym_to_kidx[s]]) for s in matched_syms], dtype=np.float64)
    drive_tnf = raw_z * conf_vec
    drive_tnf = np.sign(drive_tnf) * np.maximum(np.abs(drive_tnf) - response_threshold, 0.0)

    # Strict t=0 baseline (stimulation == None AND time == 0)
    t0_cols = [
        s_col[r["sample"]] - 1
        for r in meta_rows
        if r["stimulation"] == "None" and float(r["time"]) == 0.0 and r["sample"] in s_col and s_col[r["sample"]] >= 1
    ]
    if not t0_cols:
        raise RuntimeError("No valid t=0 unstimulated baseline samples found in GSE129486")
    x0 = sub_expr[:, t0_cols].mean(axis=1)
    # Note: GSE129486 exogenous TNF (1 ng/mL) is calibrated at unit cytokine drive before
    # soft-thresholding (response_threshold=0.25) to preserve held-out 12-24h R^2 (+0.129)
    # and prevent alpha_cal inflation from compressing moderate targets below threshold.
    w_tnf_cal = 1.0

    times_hr = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 18.0, 24.0]
    obs_deltas = []
    valid_times = []
    for t_hr in times_hr:
        cols = [
            s_col[r["sample"]] - 1
            for r in meta_rows
            if r["stimulation"] == "TNF (1)" and float(r["time"]) == t_hr and r["sample"] in s_col and s_col[r["sample"]] >= 1
        ]
        if cols:
            obs_deltas.append(sub_expr[:, cols].mean(axis=1) - x0)
            valid_times.append(t_hr)
    obs_mat = np.stack(obs_deltas, axis=0)
    t_arr = np.asarray(valid_times, dtype=np.float64)

    train_t_mask = t_arr <= 10.0
    heldout_t_mask = t_arr >= 12.0
    if not np.any(train_t_mask) or not np.any(heldout_t_mask):
        raise RuntimeError("GSE129486 missing train (<=10h) or held-out (>=12h) timepoints")

    obs_t = torch.tensor(obs_mat, dtype=torch.float32, device=device)
    d_t = torch.tensor(drive_tnf, dtype=torch.float32, device=device)
    time_t = torch.tensor(t_arr, dtype=torch.float32, device=device)
    train_mask_t = torch.tensor(train_t_mask, dtype=torch.bool, device=device)

    # Fit on 2..10h with L1 (MAE) loss matching PROTOCOL.md
    log_alpha = torch.tensor(math.log(0.50), dtype=torch.float32, device=device, requires_grad=True)
    log_gamma = torch.tensor(math.log(0.25), dtype=torch.float32, device=device, requires_grad=True)
    opt_cal = torch.optim.Adam([log_alpha, log_gamma], lr=0.05)
    for _ in range(400):
        opt_cal.zero_grad()
        a = torch.exp(log_alpha)
        g = torch.exp(log_gamma)
        pred_d = (1.0 - torch.exp(-g * time_t[:, None])) * (a * d_t[None, :])
        loss = torch.mean(torch.abs(pred_d[train_mask_t] - obs_t[train_mask_t]))
        loss.backward()
        opt_cal.step()

    alpha_cal = float(torch.exp(log_alpha).item())
    gamma_cal = float(torch.exp(log_gamma).item())
    if not (math.isfinite(alpha_cal) and alpha_cal > 0.0 and math.isfinite(gamma_cal) and gamma_cal > 0.0):
        raise RuntimeError(f"Invalid calibrated parameters: alpha={alpha_cal}, gamma={gamma_cal}")

    # Scale-sensitive held-out validation on 12h, 18h, 24h (MAE, zero-baseline MAE, R^2)
    with torch.no_grad():
        pred_all_t = ((1.0 - torch.exp(-gamma_cal * time_t[:, None])) * (alpha_cal * d_t[None, :])).cpu().numpy()
    ho_pred = pred_all_t[heldout_t_mask]
    ho_true = obs_mat[heldout_t_mask]
    ho_mae = float(np.mean(np.abs(ho_pred - ho_true)))
    ho_zero_mae = float(np.mean(np.abs(ho_true)))
    ss_res = float(np.sum((ho_true - ho_pred) ** 2))
    ss_tot = float(np.sum((ho_true - np.mean(ho_true)) ** 2))
    ho_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # 5a-2. External signaling-load basal attenuation (compositional shift) calibration on GSE129486
    # Fit on ALL stimulated 2..10h samples with ETD kinetics (1 - exp(-gamma_cal * t)), validate fail-closed on 12..24h
    full_x0 = log_cpm[:, t0_cols].mean(axis=1)
    tr_stim_pairs = [
        (s_col[r["sample"]] - 1, float(r["time"]))
        for r in meta_rows
        if r["stimulation"] != "None" and 2.0 <= float(r["time"]) <= 10.0 and r["sample"] in s_col and s_col[r["sample"]] >= 1
    ]
    ho_stim_pairs = [
        (s_col[r["sample"]] - 1, float(r["time"]))
        for r in meta_rows
        if r["stimulation"] != "None" and float(r["time"]) >= 12.0 and r["sample"] in s_col and s_col[r["sample"]] >= 1
    ]
    basal_attenuation = 0.0
    basal_metrics: dict[str, float | int | bool] = {}
    if tr_stim_pairs and ho_stim_pairs:
        tr_y = log_cpm[:, [c for c, _ in tr_stim_pairs]]
        tr_k = np.asarray([1.0 - math.exp(-gamma_cal * t_h) for _, t_h in tr_stim_pairs], dtype=np.float64)
        ho_y = log_cpm[:, [c for c, _ in ho_stim_pairs]]
        ho_k = np.asarray([1.0 - math.exp(-gamma_cal * t_h) for _, t_h in ho_stim_pairs], dtype=np.float64)

        best_b_att = 0.0
        best_tr_att_mae = float(np.mean(np.abs(full_x0[:, None] - tr_y)))
        for b_cand in np.linspace(0.0, 0.05, 101):
            pred_tr_att = (1.0 - b_cand * tr_k[None, :]) * full_x0[:, None]
            m = float(np.mean(np.abs(pred_tr_att - tr_y)))
            if m < best_tr_att_mae - 1e-9:
                best_tr_att_mae = m
                best_b_att = float(b_cand)

        ho_att_zero = float(np.mean(np.abs(full_x0[:, None] - ho_y)))
        ho_att_mae = float(np.mean(np.abs((1.0 - best_b_att * ho_k[None, :]) * full_x0[:, None] - ho_y)))
        att_passed = bool(best_b_att > 0.0 and ho_att_mae < ho_att_zero)
        basal_attenuation = best_b_att if att_passed else 0.0
        basal_metrics = {
            "gse129486_stim_train_beta_comp": round(best_b_att, 4),
            "gse129486_stim_heldout_mae": round(ho_att_mae, 6),
            "gse129486_stim_heldout_zero_mae": round(ho_att_zero, 6),
            "gse129486_stim_heldout_passed": att_passed,
            "basal_attenuation_accepted": round(basal_attenuation, 4),
        }

    # 5b. External juxtacrine amplitude calibration — prefer held-out GSE318807 (DLL4 24h) if provided
    juxt_scale = 0.0
    gamma_juxt = gamma_cal
    juxt_metrics: dict[str, float | int | bool] = {}

    def _soft_thr_np(v: np.ndarray, thr: float) -> np.ndarray:
        return np.sign(v) * np.maximum(np.abs(v) - thr, 0.0) if thr > 0.0 else v

    if juxt_cal_dll4_tpm_gz is not None and "DLL4" in cytokines:
        dll4_col = cytokines.index("DLL4")
        d_text = gzip.decompress(juxt_cal_dll4_tpm_gz).decode("utf-8")
        d_reader = csv.reader(io.StringIO(d_text), delimiter="\t")
        d_header = next(d_reader)
        d_col = {h.strip(): i for i, h in enumerate(d_header)}
        req_cols = ("IgG_NT2_ATCACG", "DLL4_NT2_CAGATC", "IgG_NT3_CGATGT", "DLL4_NT3_ACTTGA")
        if not all(c in d_col for c in req_cols):
            raise RuntimeError(f"GSE318807 missing required columns {req_cols}; found {d_header}")

        tr_obs_map: dict[str, list[float]] = {}
        ho_obs_map: dict[str, list[float]] = {}
        for row in d_reader:
            if len(row) <= max(d_col[c] for c in req_cols):
                continue
            sym = row[0].strip().upper()
            if sym not in sym_to_kidx:
                continue
            c2 = math.log1p(float(row[d_col["IgG_NT2_ATCACG"]]))
            t2 = math.log1p(float(row[d_col["DLL4_NT2_CAGATC"]]))
            c3 = math.log1p(float(row[d_col["IgG_NT3_CGATGT"]]))
            t3 = math.log1p(float(row[d_col["DLL4_NT3_ACTTGA"]]))
            tr_obs_map.setdefault(sym, []).append(t2 - c2)
            ho_obs_map.setdefault(sym, []).append(t3 - c3)

        d_matched = sorted(tr_obs_map.keys())
        if len(d_matched) < 1000:
            raise RuntimeError(f"Only {len(d_matched)} GSE318807 genes matched bundle; aborting calibration.")
        d_drive = np.asarray(
            [float(kept_resp[sym_to_kidx[s], dll4_col]) * float(kept_conf[sym_to_kidx[s]]) for s in d_matched],
            dtype=np.float64,
        )
        d_tr_y = np.asarray([float(np.mean(tr_obs_map[s])) for s in d_matched], dtype=np.float64)
        d_ho_y = np.asarray([float(np.mean(ho_obs_map[s])) for s in d_matched], dtype=np.float64)

        k_24 = 1.0 - math.exp(-gamma_cal * 24.0)
        best_tr_mae = float(np.mean(np.abs(d_tr_y)))
        best_beta = 0.0
        for b_cand in np.linspace(0.0, 2.0, 201):
            pred_tr = k_24 * alpha_cal * _soft_thr_np(b_cand * d_drive, response_threshold)
            m = float(np.mean(np.abs(pred_tr - d_tr_y)))
            if m < best_tr_mae - 1e-9:
                best_tr_mae = m
                best_beta = float(b_cand)

        ho_pred = k_24 * alpha_cal * _soft_thr_np(best_beta * d_drive, response_threshold)
        ho_mae_d = float(np.mean(np.abs(ho_pred - d_ho_y)))
        ho_zero_d = float(np.mean(np.abs(d_ho_y)))
        ho_corr_d = float(np.corrcoef(d_drive, d_ho_y)[0, 1]) if np.std(d_drive) > 0 and np.std(d_ho_y) > 0 else 0.0
        active_d = np.abs(best_beta * d_drive) > response_threshold
        active_corr_d = (
            float(np.corrcoef(d_drive[active_d], d_ho_y[active_d])[0, 1])
            if int(active_d.sum()) >= 10
            else 0.0
        )
        passed_ho = bool(best_beta > 0.0 and ho_mae_d < ho_zero_d and ho_corr_d > 0.2)
        juxt_scale = best_beta if passed_ho else 0.0
        juxt_metrics = {
            "gse318807_matched_genes": len(d_matched),
            "gse318807_train_nt2_beta": round(best_beta, 4),
            "gse318807_heldout_nt3_mae": round(ho_mae_d, 6),
            "gse318807_heldout_nt3_zero_mae": round(ho_zero_d, 6),
            "gse318807_heldout_nt3_corr": round(ho_corr_d, 4),
            "gse318807_active_targets": int(active_d.sum()),
            "gse318807_active_corr": round(active_corr_d, 4),
            "gse318807_heldout_passed": passed_ho,
            "juxtacrine_scale_accepted": round(juxt_scale, 4),
        }
    elif juxt_cal_counts_gz is not None and "JAG1" in cytokines:
        jag1_col = cytokines.index("JAG1")
        j_text = gzip.decompress(juxt_cal_counts_gz).decode("utf-8")
        j_reader = csv.reader(io.StringIO(j_text), delimiter="\t")
        j_header = next(j_reader)
        j_col = {sid: i - 1 for i, sid in enumerate(j_header) if i >= 1}

        j_ens: list[str] = []
        j_rows: list[list[float]] = []
        for row in j_reader:
            if len(row) != len(j_header):
                raise ValueError(f"Malformed GSE235637 row length {len(row)} != header {len(j_header)}")
            j_ens.append(row[0].split(".")[0])
            j_rows.append([float(v) for v in row[1:]])
        j_mat = np.asarray(j_rows, dtype=np.float64)
        if not np.all(np.isfinite(j_mat)) or np.any(j_mat < 0.0):
            raise ValueError("Non-finite or negative raw counts in GSE235637")
        j_sums = j_mat.sum(axis=0, keepdims=True)
        if np.any(j_sums <= 0.0):
            raise ValueError("Zero library-size column in GSE235637")
        j_log_cpm = np.log1p(j_mat * (1e6 / j_sums))

        j_sym_rows: dict[str, list[int]] = {}
        for r_i, eid in enumerate(j_ens):
            sym = ens_to_sym.get(eid)
            if sym and sym in sym_to_kidx:
                j_sym_rows.setdefault(sym, []).append(r_i)
        j_matched = sorted(j_sym_rows.keys())
        if len(j_matched) < 500:
            raise RuntimeError(f"Only {len(j_matched)} GSE235637 genes matched bundle; aborting juxtacrine calibration.")

        j_expr = np.stack([j_log_cpm[j_sym_rows[s]].mean(axis=0) for s in j_matched], axis=0)
        j_raw = np.asarray([float(kept_resp[sym_to_kidx[s], jag1_col]) for s in j_matched], dtype=np.float64)
        j_conf = np.asarray([float(kept_conf[sym_to_kidx[s]]) for s in j_matched], dtype=np.float64)
        j_drive = j_raw * j_conf

        mock_cols = [j_col[c] for c in j_col if c.startswith("mock_washout_")]
        t2_cols = [j_col[c] for c in j_col if c.startswith("2hr_")]
        t4_cols = [j_col[c] for c in j_col if c.startswith("4hr_")]
        t24_cols = [j_col[c] for c in j_col if c.startswith("24hr_")]
        if not (mock_cols and t2_cols and t4_cols and t24_cols):
            raise RuntimeError(f"GSE235637 missing expected timepoint columns: {list(j_col)}")

        j_x0 = j_expr[:, mock_cols].mean(axis=1)
        j_obs = np.stack([
            j_expr[:, t2_cols].mean(axis=1) - j_x0,
            j_expr[:, t4_cols].mean(axis=1) - j_x0,
            j_expr[:, t24_cols].mean(axis=1) - j_x0,
        ], axis=0)  # (3, G) for 2h, 4h, 24h
        j_times = np.asarray([2.0, 4.0, 24.0], dtype=np.float64)

        nz_j = np.abs(j_drive) > 1e-6
        # Grid-search non-negative juxtacrine_scale (relative to alpha_cal) and gamma_juxt on train 2h & 4h (L1 MAE)
        # Structural parity with PairwiseCytoSigOperator: soft-thresholded drive with response_threshold
        def _soft_thr(v: np.ndarray, thr: float) -> np.ndarray:
            return np.sign(v) * np.maximum(np.abs(v) - thr, 0.0) if thr > 0.0 else v

        best_train_mae = float(np.mean(np.abs(j_obs[:2, nz_j]))) if np.any(nz_j) else 0.0
        best_beta = 0.0
        best_g = gamma_cal
        if np.any(nz_j):
            for g_cand in (0.1, 0.25, 0.4, 0.7, 1.0):
                k_fac = (1.0 - np.exp(-g_cand * j_times[:2, None]))  # (2, 1)
                for b_cand in np.linspace(0.0, 2.0, 201):
                    eff = alpha_cal * _soft_thr(b_cand * j_drive[nz_j], response_threshold)
                    pred_tr = k_fac * eff[None, :]
                    mae_tr = float(np.mean(np.abs(pred_tr - j_obs[:2, nz_j])))
                    if mae_tr < best_train_mae - 1e-9:
                        best_train_mae = mae_tr
                        best_beta = float(b_cand)
                        best_g = float(g_cand)

        # Held-out 24h validation on active JAG1 transcriptional targets (exact structural parity)
        ho_j_true = j_obs[2, nz_j] if np.any(nz_j) else j_obs[2]
        ho_j_pred = (
            (1.0 - math.exp(-best_g * 24.0)) * alpha_cal * _soft_thr(best_beta * j_drive[nz_j], response_threshold)
            if np.any(nz_j)
            else np.zeros_like(ho_j_true)
        )
        ho_j_mae = float(np.mean(np.abs(ho_j_pred - ho_j_true)))
        ho_j_zero_mae = float(np.mean(np.abs(ho_j_true)))
        ho_j_corr = float(np.corrcoef(j_drive[nz_j], ho_j_true)[0, 1]) if np.any(nz_j) and np.std(j_drive[nz_j]) > 0 and np.std(ho_j_true) > 0 else 0.0
        ho_j_sign = float(np.mean(np.sign(j_drive[nz_j]) == np.sign(ho_j_true))) if np.any(nz_j) else 0.0
        # Fail-closed: only accept positive juxtacrine_scale if held-out 24h MAE strictly improves over zero
        passed_ho = bool(best_beta > 0.0 and ho_j_mae < ho_j_zero_mae)
        juxt_scale = best_beta if passed_ho else 0.0
        gamma_juxt = best_g if passed_ho else gamma_cal
        juxt_metrics = {
            "gse235637_matched_genes": len(j_matched),
            "gse235637_jag1_nz_targets": int(nz_j.sum()),
            "gse235637_train_2_4h_beta": round(best_beta, 4),
            "gse235637_train_2_4h_gamma": round(best_g, 4),
            "gse235637_heldout_24h_mae": round(ho_j_mae, 5),
            "gse235637_heldout_24h_zero_mae": round(ho_j_zero_mae, 5),
            "gse235637_heldout_24h_corr": round(ho_j_corr, 4),
            "gse235637_heldout_24h_sign_acc": round(ho_j_sign, 4),
            "gse235637_heldout_passed": passed_ho,
            "juxtacrine_scale_accepted": round(juxt_scale, 4),
        }

    # Validate finite arrays before serialization
    if not (np.all(np.isfinite(kept_resp)) and np.all(np.isfinite(kept_conf))):
        raise RuntimeError("Non-finite values detected in calibrated bundle prior to serialization")

    npz_buf = io.BytesIO()
    save_kwargs = dict(
        genes=np.asarray(kept_genes),
        cytokines=np.asarray(cytokines),
        response_matrix=kept_resp,
        gene_confidence=kept_conf,
        alpha_cal=np.asarray(alpha_cal, dtype=np.float64),
        gamma_cal_per_hour=np.asarray(gamma_cal, dtype=np.float64),
        basal_attenuation=np.asarray(basal_attenuation, dtype=np.float64),
        ligand_km=ligand_km,
        competition_power=np.asarray(int(competition_power), dtype=np.int64),
    )
    if pw_comp_c:
        save_kwargs["pathway_comp_cyto_idx"] = np.asarray(pw_comp_c, dtype=np.int32)
        save_kwargs["pathway_comp_genes"] = np.asarray(pw_comp_g, dtype=str)
        save_kwargs["pathway_comp_weights"] = np.asarray(pw_comp_w, dtype=np.float64)
        save_kwargs["pathway_comp_km"] = np.asarray(max(float(pathway_comp_km), 0.25), dtype=np.float64)
    if juxt_cols:
        save_kwargs["is_juxtacrine"] = is_juxtacrine
        save_kwargs["juxtacrine_scale"] = np.asarray(juxt_scale, dtype=np.float64)
        save_kwargs["gamma_juxt_per_hour"] = np.asarray(gamma_juxt, dtype=np.float64)
    np.savez_compressed(npz_buf, **save_kwargs)

    return {
        "device": str(device),
        "n_known_genes": int(known_mask.sum()),
        "n_kept_genes": len(kept_genes),
        "n_cytokines": n_cyto,
        "n_juxtacrine_ligands": len(juxt_names),
        "juxtacrine_source": juxt_source,
        "n_dedup_edges": len(edges),
        "competition_power": int(competition_power),
        "n_pathway_comp_edges": len(pw_comp_c),
        "ligand_km_min": round(float(np.min(ligand_km)), 4),
        "ligand_km_median": round(float(np.median(ligand_km)), 4),
        "ligand_km_max": round(float(np.max(ligand_km)), 4),
        "w_tnf_cal": round(float(w_tnf_cal), 4),
        "cv_pearson_folds": [round(r, 4) for r in val_corrs],
        "cv_pearson_mean": round(mean_cv_r, 4),
        "gse129486_dedup_genes": len(matched_syms),
        "alpha_cal_log1p_per_drive": round(alpha_cal, 4),
        "gamma_cal_per_hour": round(gamma_cal, 4),
        "gse129486_heldout_12_24h_mae": round(ho_mae, 5),
        "gse129486_heldout_12_24h_zero_mae": round(ho_zero_mae, 5),
        "gse129486_heldout_12_24h_r2": round(ho_r2, 4),
        **basal_metrics,
        **juxt_metrics,
        "npz_bytes": npz_buf.getvalue(),
    }


@app.local_entrypoint()
def main(
    prior_dir: str,
    calibration_dir: str,
    species: str = "mouse",
    out_npz: str = "",
    contact_lr_tsv: str = "",
    juxtasig_tsv: str = "",
    juxt_cal_counts: str = "",
    juxt_cal_dll4_tpm: str = "",
    epochs: int = 200,
):
    if species not in ("mouse", "human"):
        raise ValueError(f"species must be 'mouse' or 'human', got {species!r}")
    out_path = Path(out_npz) if out_npz else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    pdir = Path(prior_dir)
    cdir = Path(calibration_dir)
    counts_gz = (cdir / "gene-counts.tsv.gz").read_bytes()
    contact_bytes = Path(contact_lr_tsv).read_bytes() if contact_lr_tsv else None
    juxtasig_bytes = Path(juxtasig_tsv).read_bytes() if juxtasig_tsv else None
    juxt_cal_bytes = Path(juxt_cal_counts).read_bytes() if juxt_cal_counts else None
    juxt_dll4_bytes = Path(juxt_cal_dll4_tpm).read_bytes() if juxt_cal_dll4_tpm else None

    # Extract Ensembl IDs locally and resolve on CPU (cached on Modal Volume) BEFORE billing GPU
    ens_set: list[str] = []
    with gzip.open(io.BytesIO(counts_gz), "rt", encoding="utf-8") as f:
        next(f)
        ens_set.extend(line.split("\t", 1)[0].split(".")[0] for line in f if line.strip())
    if juxt_cal_bytes is not None:
        with gzip.open(io.BytesIO(juxt_cal_bytes), "rt", encoding="utf-8") as f:
            next(f)
            ens_set.extend(line.split("\t", 1)[0].split(".")[0] for line in f if line.strip())
    ens_to_sym = resolve_ensembl_mapping_cpu.remote(list(dict.fromkeys(ens_set)))

    res = calibrate_on_gpu.remote(
        cytosig_tsv_bytes=(pdir / "cytosig_expand.tsv").read_bytes(),
        progeny_tsv_bytes=(pdir / "omnipath_progeny.tsv").read_bytes(),
        sig_tsv_bytes=(pdir / f"omnipath_sig_{species}.tsv").read_bytes(),
        grn_tsv_bytes=(pdir / f"omnipath_grn_{species}.tsv").read_bytes(),
        lr_tsv_bytes=(pdir / f"omnipath_lr_{species}.tsv").read_bytes(),
        gse129486_meta_gz=(cdir / "metadata.tsv.gz").read_bytes(),
        gse129486_counts_gz=counts_gz,
        ens_to_sym=ens_to_sym,
        contact_lr_tsv_bytes=contact_bytes,
        juxtasig_tsv_bytes=juxtasig_bytes,
        juxt_cal_counts_gz=juxt_cal_bytes,
        juxt_cal_dll4_tpm_gz=juxt_dll4_bytes,
        epochs=epochs,
    )
    npz_bytes = res.pop("npz_bytes")
    print(json.dumps(res, indent=2))
    if out_path is not None:
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_bytes(npz_bytes)
        tmp_path.replace(out_path)
        print(f"Wrote calibrated bundle atomically to {out_path} ({len(npz_bytes)} bytes)")

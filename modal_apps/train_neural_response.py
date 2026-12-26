"""Modal T4 GPU training for Phase 15 receiver-state-conditioned neural response model.

Strictly zero-leakage (never accesses GSE264477, GSE168405, GSE359667, or GSE264276):
  1. CPU stage (Volume-cached under /data/corpora_15/ with SHA-256 manifest):
     - Reuses Zenodo 23896882 immune pseudobulks (mouse 13 cell types, human 18 cell types).
     - Adds non-immune solid-tissue paired perturbations in whole-transcriptome log1p(CPM):
         * Human: GSE147405 (Cook et al. EMT epithelial lines A549/DU145/MCF7/OVCA420
           stimulated with EGF, TGFB1, TNF; streamed row-by-row for <2 GB RAM).
         * Mouse: GehringPachter2019.h5ad (Zenodo 13350497 scPerturb mouse neural stem
           cells stimulated with EGF/FGF2/BMP4; read via h5py CSR chunks).
     - Caches human external regression guards uploaded from local caches:
         * Gate B: GSE129486 human synovial fibroblast time-course (12h-24h TNF / TNF+IL17).
         * Gate C: GSE318807 NT3 24h DLL4 juxtacrine non-interference guard.
  2. T4 GPU stage (mini-batched float16 -> float32):
     - Exact equilibrium_etd amplitude parity (alpha_cal, gene_confidence, soft_threshold).
     - Explicitly zeroes W_a[c, :] = 0.0 for all untrained cytokines (including JuxtaSig).
     - Nested cross-lineage validation (train / inner-cal / outer-confirm) + unclipped
       d_rms OOD gate (neural_ood_d0, neural_ood_sigma) + fail-closed fallback (scale=0.0).

Usage (on Modal profile ananimm052):
    Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
    $env:MODAL_PROFILE = 'ananimm052'
    modal run modal_apps/train_neural_response.py `
      --base-mouse-npz <path/to/cytosig_phase12_mouse.npz> `
      --base-human-npz <path/to/cytosig_phase12_human.npz> `
      --gse129486-dir <path/to/GSE129486> `
      --gse318807-tpm <path/to/GSE318807_TPM.by_symbol.all_samples.txt.gz>
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import re
import tarfile
from pathlib import Path

import modal

APP_NAME = "cellduoreplay-neural-response"
DATA_VOL = modal.Volume.from_name("cell-replay-phase14-data", create_if_missing=True)
CACHE_VOL = modal.Volume.from_name("cell-replay-hf-cache", create_if_missing=True)
FORBIDDEN_STUDIES = ("GSE264477", "GSE168405", "GSE359667", "GSE264276")
SCHEMA_VERSION = "phase15_v1"

ZENODO_23896882_BASE = "https://zenodo.org/api/records/23896882/files"
ZENODO_URLS = {
    "mouse_pseudobulk.tar": f"{ZENODO_23896882_BASE}/mouse_pseudobulk.tar/content",
    "mouse_edgeR.tar": f"{ZENODO_23896882_BASE}/mouse_edgeR.tar/content",
    "human_pseudobulk.tar": f"{ZENODO_23896882_BASE}/human_pseudobulk.tar/content",
}
GEHRING_H5AD_URL = "https://zenodo.org/api/records/13350497/files/GehringPachter2019.h5ad/content"
GSE147405_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE147nnn/GSE147405/suppl"
GSE147405_ARMS = (
    ("A549", "EGF"),
    ("A549", "TGFB1"),
    ("A549", "TNF"),
    ("DU145", "EGF"),
    ("DU145", "TGFB1"),
    ("DU145", "TNF"),
    ("MCF7", "EGF"),
    ("MCF7", "TGFB1"),
    ("MCF7", "TNF"),
    ("OVCA420", "EGF"),
    ("OVCA420", "TGFB1"),
    ("OVCA420", "TNF"),
)

app = modal.App(APP_NAME)

cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy==1.26.4",
    "scipy==1.14.1",
    "requests==2.32.3",
    "h5py==3.12.1",
    "pandas==2.2.3",
)

gpu_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.4.1",
    "numpy==1.26.4",
    "scipy==1.14.1",
)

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
    "BFGF": "FGF2",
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
    "EGF": "EGF",
    "NO": "NO",
}


def _assert_zero_leakage(text: str) -> None:
    upper = text.upper()
    for bad in FORBIDDEN_STUDIES:
        if bad in upper:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: forbidden study '{bad}' detected!")


def _atomic_savez(dst: Path, **arrays) -> None:
    import numpy as np

    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
        tmp.replace(dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _atomic_write_bytes(dst: Path, payload: bytes) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        tmp.write_bytes(payload)
        tmp.replace(dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _normalize_cytokine(raw_name: str, valid_cyto_upper: dict[str, int]) -> int | None:
    s = raw_name.strip().upper()
    if s in ("PBS", "CTRL", "CONTROL", "UNTREATED", "VEHICLE", ""):
        return None
    if s in valid_cyto_upper:
        return valid_cyto_upper[s]
    if s in CYTOKINE_ALIASES:
        mapped = CYTOKINE_ALIASES[s].upper()
        if mapped in valid_cyto_upper:
            return valid_cyto_upper[mapped]
    compact = re.sub(r"[\s\-_]+", "", s)
    if compact in valid_cyto_upper:
        return valid_cyto_upper[compact]
    if compact in CYTOKINE_ALIASES:
        mapped = CYTOKINE_ALIASES[compact].upper()
        if mapped in valid_cyto_upper:
            return valid_cyto_upper[mapped]
    return None


def _download_if_missing(url: str, dst: Path) -> bool:
    _assert_zero_leakage(url + " " + str(dst))
    if dst.exists() and dst.stat().st_size > 1000:
        return True
    import requests

    tmp = dst.with_name(dst.name + ".tmp")
    try:
        print(f"[Download] Fetching {dst.name} from {url} ...")
        with requests.get(url, stream=True, timeout=600) as resp:
            if resp.status_code == 404:
                print(f"[Download] 404 for {dst.name}, skipping.")
                return False
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(dst)
        print(f"[Download] Saved {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        print(f"[Download] Failed {dst.name}: {exc}")
        return False


def _cell_type_to_lineage(ct: str) -> str:
    u = ct.upper()
    if any(k in u for k in ("A549", "DU145", "MCF7", "OVCA420", "EPI", "KERATIN")):
        return "epithelial"
    if any(k in u for k in ("NEURAL", "GEHRING", "NSC")):
        return "neural"
    if any(k in u for k in ("MONO", "MACRO", "DC", "LANGERHANS", "NEUTRO", "MAST", "BASO")):
        return "myeloid"
    if any(k in u for k in ("HSPC", "PLASMA", "ILC")):
        return "progenitor"
    return "lymphoid"


def _parse_gse147405_human(
    corp_dir: Path,
    base_genes: list[str],
    state_genes: list[str],
    cytokines: list[str],
    min_cells: int = 20,
) -> tuple[list, list, list, list[str], list[str]]:
    """Stream GSE147405 Cook et al. EMT epithelial time-course UMI CSVs into log1p(CPM) pairs."""
    import numpy as np

    base_to_idx = {g: i for i, g in enumerate(base_genes)}
    state_to_idx = {g: i for i, g in enumerate(state_genes)}
    cyto_upper = {c.strip().upper(): i for i, c in enumerate(cytokines)}
    n_base = len(base_genes)
    n_state = len(state_genes)
    n_cyto = len(cytokines)

    x_ctrl_list: list[np.ndarray] = []
    delta_list: list[np.ndarray] = []
    w_act_list: list[np.ndarray] = []
    ct_list: list[str] = []
    lin_list: list[str] = []

    gse_dir = corp_dir / "gse147405"
    gse_dir.mkdir(parents=True, exist_ok=True)

    for cell_line, ligand in GSE147405_ARMS:
        c_idx = _normalize_cytokine(ligand, cyto_upper)
        if c_idx is None:
            continue
        umi_name = f"GSE147405_{cell_line}_{ligand}_TimeCourse_UMI_matrix.csv.gz"
        meta_name = f"GSE147405_{cell_line}_{ligand}_TimeCourse_metadata.csv.gz"
        umi_path = gse_dir / umi_name
        meta_path = gse_dir / meta_name
        if not _download_if_missing(f"{GSE147405_BASE}/{umi_name}", umi_path):
            continue
        if not _download_if_missing(f"{GSE147405_BASE}/{meta_name}", meta_path):
            continue

        # Parse metadata: map cell barcode -> timepoint
        cell_to_tp: dict[str, str] = {}
        with gzip.open(meta_path, "rt", encoding="utf-8", errors="replace") as gz:
            reader = csv.DictReader(gz)
            cols = reader.fieldnames or []
            tp_col = next((c for c in cols if "time" in c.lower()), None)
            id_col = cols[0] if cols else ""
            if tp_col is None:
                continue
            for row in reader:
                cid = (row.get(id_col) or "").strip().strip('"')
                tp = (row.get(tp_col) or "").strip().strip('"')
                if cid and tp:
                    cell_to_tp[cid] = tp

        # Stream UMI matrix row-by-row (genes x cells) -> accumulate per-timepoint pseudobulks
        with gzip.open(umi_path, "rt", encoding="utf-8", errors="replace") as gz:
            header_line = gz.readline().rstrip("\r\n")
            raw_cols = [c.strip().strip('"') for c in header_line.split(",")]
            cell_ids = raw_cols[1:] if (raw_cols[0] == "" or raw_cols[0] not in cell_to_tp) else raw_cols
            n_cells = len(cell_ids)
            if n_cells < min_cells:
                continue

            tp_names = sorted({cell_to_tp[c] for c in cell_ids if c in cell_to_tp})
            # Identify 0h control and treated timepoints (8h, 1d, 3d)
            ctrl_tps = [t for t in tp_names if t.lower() in ("0d", "0h", "0", "untreated")]
            treat_tps = [t for t in tp_names if t.lower() in ("8h", "1d", "3d", "24h", "72h")]
            if not ctrl_tps or not treat_tps:
                continue

            used_tps = ctrl_tps + treat_tps
            tp_to_g = {t: i for i, t in enumerate(used_tps)}
            n_grp = len(used_tps)
            cell_grp = np.full(n_cells, -1, dtype=np.int32)
            grp_counts = np.zeros(n_grp, dtype=np.int32)
            for ci, cid in enumerate(cell_ids):
                tp = cell_to_tp.get(cid)
                if tp in tp_to_g:
                    gi = tp_to_g[tp]
                    cell_grp[ci] = gi
                    grp_counts[gi] += 1

            valid_cell_mask = cell_grp >= 0
            valid_grps = cell_grp[valid_cell_mask]
            if not np.any(valid_cell_mask):
                continue

            libsize = np.zeros(n_grp, dtype=np.float64)
            base_sums = np.zeros((n_grp, n_base), dtype=np.float32)
            state_sums = np.zeros((n_grp, n_state), dtype=np.float32)

            for line in gz:
                comma = line.find(",")
                if comma <= 0:
                    continue
                gene_sym = line[:comma].strip().strip('"').upper()
                vals = np.fromstring(line[comma + 1 :], sep=",", dtype=np.float64)
                if vals.size != n_cells:
                    continue
                v_sub = vals[valid_cell_mask]
                g_add = np.bincount(valid_grps, weights=v_sub, minlength=n_grp)
                libsize += g_add
                bi = base_to_idx.get(gene_sym)
                if bi is not None:
                    base_sums[:, bi] += g_add.astype(np.float32)
                si = state_to_idx.get(gene_sym)
                if si is not None:
                    state_sums[:, si] += g_add.astype(np.float32)

        valid_lib = (libsize > 1e3) & (grp_counts >= min_cells)
        scale = np.zeros(n_grp, dtype=np.float64)
        scale[valid_lib] = 1e6 / libsize[valid_lib]
        base_logcpm = np.log1p(base_sums * scale[:, None].astype(np.float32))
        state_logcpm = np.log1p(state_sums * scale[:, None].astype(np.float32))

        ctrl_gi = tp_to_g[ctrl_tps[0]]
        if not valid_lib[ctrl_gi]:
            continue
        x_ctrl = state_logcpm[ctrl_gi].astype(np.float32)
        base_ctrl = base_logcpm[ctrl_gi]

        arm_pairs = 0
        for t_tp in treat_tps:
            t_gi = tp_to_g[t_tp]
            if not valid_lib[t_gi]:
                continue
            delta = (base_logcpm[t_gi] - base_ctrl).astype(np.float16)
            w = np.zeros(n_cyto, dtype=np.float32)
            w[c_idx] = 0.5
            x_ctrl_list.append(x_ctrl)
            delta_list.append(delta)
            w_act_list.append(w)
            ct_list.append(f"GSE147405_{cell_line}")
            lin_list.append("epithelial")
            arm_pairs += 1
        print(f"  [GSE147405] {cell_line} + {ligand}: {arm_pairs} epithelial paired profiles")

    return x_ctrl_list, delta_list, w_act_list, ct_list, lin_list


def _parse_gehring_mouse_h5ad(
    h5ad_path: Path,
    base_genes: list[str],
    state_genes: list[str],
    cytokines: list[str],
    min_cells: int = 20,
) -> tuple[list, list, list, list[str], list[str]]:
    """Read GehringPachter2019.h5ad via h5py CSR chunks into mouse neural log1p(CPM) pairs."""
    import h5py
    import numpy as np

    base_to_idx = {g: i for i, g in enumerate(base_genes)}
    state_to_idx = {g: i for i, g in enumerate(state_genes)}
    cyto_upper = {c.strip().upper(): i for i, c in enumerate(cytokines)}
    n_base = len(base_genes)
    n_state = len(state_genes)
    n_cyto = len(cytokines)

    def _read_obs_col(obs_grp: h5py.Group, col: str) -> list[str]:
        obj = obs_grp[col]
        if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
            cats = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in obj["categories"][:]]
            codes = obj["codes"][:]
            return [cats[int(k)] if 0 <= int(k) < len(cats) else "" for k in codes]
        raw = obj[:]
        return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in raw]

    with h5py.File(h5ad_path, "r") as hf:
        # Gene symbols from var/_index or var/gene_name
        var = hf["var"]
        if "gene_name" in var:
            var_genes = [g.upper() for g in _read_obs_col(var, "gene_name")]
        elif "_index" in var:
            var_genes = [g.upper() for g in _read_obs_col(var, "_index")]
        else:
            return [], [], [], [], []

        obs = hf["obs"]
        pert_col = next((k for k in ("perturbation", "condition", "cytokine") if k in obs), None)
        if pert_col is None:
            return [], [], [], [], []
        perts = _read_obs_col(obs, pert_col)
        _assert_zero_leakage(" ".join(set(perts)))

        # Map each perturbation string -> (is_control, list[cyto_idx])
        unique_perts = sorted(set(perts))
        ctrl_labels = {p for p in unique_perts if p.strip().lower() in ("control", "ctrl", "pbs", "untreated", "none")}
        pert_to_cyto: dict[str, list[int]] = {}
        for p in unique_perts:
            if p in ctrl_labels:
                continue
            tokens = re.split(r"[+_/,;]+", p)
            matched = []
            for tok in tokens:
                ci = _normalize_cytokine(tok, cyto_upper)
                if ci is not None and ci not in matched:
                    matched.append(ci)
            if matched:
                pert_to_cyto[p] = matched

        if not ctrl_labels or not pert_to_cyto:
            print(f"  [GehringPachter2019] No matched control/cytokine labels (sample: {unique_perts[:8]})")
            return [], [], [], [], []

        used_labels = sorted(ctrl_labels) + sorted(pert_to_cyto.keys())
        lbl_to_g = {l: i for i, l in enumerate(used_labels)}
        n_grp = len(used_labels)
        n_cells = len(perts)

        # Map var gene indices -> base_idx / state_idx
        var_to_base = np.array([base_to_idx.get(g, -1) for g in var_genes], dtype=np.int32)
        var_to_state = np.array([state_to_idx.get(g, -1) for g in var_genes], dtype=np.int32)

        x_obj = hf["X"]
        is_csr = isinstance(x_obj, h5py.Group) and "indptr" in x_obj
        libsize = np.zeros(n_grp, dtype=np.float64)
        grp_counts = np.zeros(n_grp, dtype=np.int32)
        base_sums = np.zeros((n_grp, n_base), dtype=np.float32)
        state_sums = np.zeros((n_grp, n_state), dtype=np.float32)

        if is_csr:
            indptr = x_obj["indptr"][:]
            indices_ds = x_obj["indices"]
            data_ds = x_obj["data"]
            chunk = 4096
            for start in range(0, n_cells, chunk):
                end = min(n_cells, start + chunk)
                p0, p1 = int(indptr[start]), int(indptr[end])
                c_idx = indices_ds[p0:p1]
                c_dat = np.asarray(data_ds[p0:p1], dtype=np.float64)
                if np.any(c_dat < 0):
                    raise ValueError("Negative counts in GehringPachter2019.h5ad")
                for row in range(start, end):
                    gi = lbl_to_g.get(perts[row], -1)
                    if gi < 0:
                        continue
                    r0, r1 = int(indptr[row]) - p0, int(indptr[row + 1]) - p0
                    cols = c_idx[r0:r1]
                    vals = c_dat[r0:r1]
                    libsize[gi] += float(vals.sum())
                    grp_counts[gi] += 1
                    bi = var_to_base[cols]
                    m_b = bi >= 0
                    if np.any(m_b):
                        np.add.at(base_sums[gi], bi[m_b], vals[m_b].astype(np.float32))
                    si = var_to_state[cols]
                    m_s = si >= 0
                    if np.any(m_s):
                        np.add.at(state_sums[gi], si[m_s], vals[m_s].astype(np.float32))
        else:
            return [], [], [], [], []

    valid_lib = (libsize > 1e3) & (grp_counts >= min_cells)
    scale = np.zeros(n_grp, dtype=np.float64)
    scale[valid_lib] = 1e6 / libsize[valid_lib]
    base_logcpm = np.log1p(base_sums * scale[:, None].astype(np.float32))
    state_logcpm = np.log1p(state_sums * scale[:, None].astype(np.float32))

    ctrl_idxs = [lbl_to_g[l] for l in ctrl_labels if valid_lib[lbl_to_g[l]]]
    if not ctrl_idxs:
        return [], [], [], [], []
    x_ctrl = state_logcpm[ctrl_idxs].mean(axis=0).astype(np.float32)
    base_ctrl = base_logcpm[ctrl_idxs].mean(axis=0)

    x_ctrl_list, delta_list, w_act_list, ct_list, lin_list = [], [], [], [], []
    for p, c_list in pert_to_cyto.items():
        gi = lbl_to_g[p]
        if not valid_lib[gi]:
            continue
        delta = (base_logcpm[gi] - base_ctrl).astype(np.float16)
        w = np.zeros(n_cyto, dtype=np.float32)
        for ci in c_list:
            w[ci] = 0.5 / len(c_list)
        x_ctrl_list.append(x_ctrl)
        delta_list.append(delta)
        w_act_list.append(w)
        ct_list.append("Gehring_NSC")
        lin_list.append("neural")

    print(f"  [GehringPachter2019] Extracted {len(x_ctrl_list)} mouse neural stem cell paired profiles")
    return x_ctrl_list, delta_list, w_act_list, ct_list, lin_list


def _build_human_external_holds(
    gse129486_meta_bytes: bytes | None,
    gse129486_counts_bytes: bytes | None,
    gse318807_tpm_bytes: bytes | None,
    ens_to_sym_path: Path,
    base_genes: list[str],
    state_genes: list[str],
    cytokines: list[str],
) -> dict:
    """Build Gate B (GSE129486 12-24h) and Gate C (GSE318807 NT3 24h DLL4) holdout tensors."""
    import numpy as np

    base_to_idx = {g: i for i, g in enumerate(base_genes)}
    state_to_idx = {g: i for i, g in enumerate(state_genes)}
    cyto_upper = {c.strip().upper(): i for i, c in enumerate(cytokines)}
    n_base = len(base_genes)
    n_state = len(state_genes)
    n_cyto = len(cytokines)

    holds: dict[str, object] = {}

    # Gate B: GSE129486 human synovial fibroblasts (12h-24h TNF / TNF+IL17)
    if gse129486_meta_bytes and gse129486_counts_bytes and ens_to_sym_path.exists():
        ens_to_sym = json.loads(ens_to_sym_path.read_text(encoding="utf-8"))
        with gzip.open(io.BytesIO(gse129486_meta_bytes), "rt", encoding="utf-8", errors="replace") as gz:
            meta_rows = list(csv.DictReader(gz, delimiter="\t"))
        sample_meta = {r["sample"]: r for r in meta_rows if "sample" in r}

        with gzip.open(io.BytesIO(gse129486_counts_bytes), "rt", encoding="utf-8", errors="replace") as gz:
            header = gz.readline().rstrip("\r\n").split("\t")
            samp_names = header[1:]
            n_s = len(samp_names)
            libsize = np.zeros(n_s, dtype=np.float64)
            base_c = np.zeros((n_s, n_base), dtype=np.float32)
            state_c = np.zeros((n_s, n_state), dtype=np.float32)
            for line in gz:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) != n_s + 1:
                    continue
                ens = parts[0].split(".")[0].strip()
                vals = np.fromiter((float(v) for v in parts[1:]), dtype=np.float64, count=n_s)
                libsize += vals
                sym = str(ens_to_sym.get(ens, "")).upper()
                bi = base_to_idx.get(sym)
                if bi is not None:
                    base_c[:, bi] += vals.astype(np.float32)
                si = state_to_idx.get(sym)
                if si is not None:
                    state_c[:, si] += vals.astype(np.float32)

        scale = np.where(libsize > 1e3, 1e6 / np.maximum(libsize, 1.0), 0.0)
        b_log = np.log1p(base_c * scale[:, None].astype(np.float32))
        s_log = np.log1p(state_c * scale[:, None].astype(np.float32))

        # Pair 12h/18h/24h stimulated samples with donor-matched 0h/None controls
        ctrl_by_donor: dict[str, list[int]] = {}
        for i, sn in enumerate(samp_names):
            m = sample_meta.get(sn)
            if not m:
                continue
            stim = (m.get("stimulation") or "").strip()
            tp = (m.get("timepoint") or "").strip()
            donor = (m.get("donor") or "all").strip()
            if stim == "None" or tp in ("0", "0h"):
                ctrl_by_donor.setdefault(donor, []).append(i)

        gx, gd, gw = [], [], []
        tnf_i = cyto_upper.get("TNF")
        il17_i = cyto_upper.get("IL17A")
        for i, sn in enumerate(samp_names):
            m = sample_meta.get(sn)
            if not m:
                continue
            stim = (m.get("stimulation") or "").strip()
            tp = (m.get("timepoint") or "").strip().replace("h", "")
            donor = (m.get("donor") or "all").strip()
            if stim == "None" or tp not in ("12", "18", "24") or donor not in ctrl_by_donor:
                continue
            c_idxs = ctrl_by_donor[donor]
            w = np.zeros(n_cyto, dtype=np.float32)
            if "TNF" in stim and tnf_i is not None:
                w[tnf_i] = 0.5
            if "IL17" in stim and il17_i is not None:
                w[il17_i] = 0.25
            if w.sum() <= 0:
                continue
            gx.append(s_log[c_idxs].mean(axis=0).astype(np.float32))
            gd.append((b_log[i] - b_log[c_idxs].mean(axis=0)).astype(np.float16))
            gw.append(w)
        if gx:
            holds["gate_b_x"] = np.stack(gx, axis=0)
            holds["gate_b_delta"] = np.stack(gd, axis=0)
            holds["gate_b_w"] = np.stack(gw, axis=0)
            print(f"[Gate B] Cached {len(gx)} GSE129486 12-24h human fibroblast holdout pairs")

    # Gate C: GSE318807 NT3 24h DLL4 juxtacrine non-interference guard
    if gse318807_tpm_bytes:
        with gzip.open(io.BytesIO(gse318807_tpm_bytes), "rt", encoding="utf-8", errors="replace") as gz:
            header = gz.readline().rstrip("\r\n").split("\t")
            cols = header[1:]
            nt3_ctrl = [i for i, c in enumerate(cols) if "NT3" in c and ("BSA" in c or "Ctrl" in c or "Fc" in c)]
            nt3_dll4 = [i for i, c in enumerate(cols) if "NT3" in c and "DLL4" in c]
            if nt3_ctrl and nt3_dll4:
                n_s = len(cols)
                base_t = np.zeros((n_s, n_base), dtype=np.float32)
                state_t = np.zeros((n_s, n_state), dtype=np.float32)
                for line in gz:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) != n_s + 1:
                        continue
                    sym = parts[0].strip().upper()
                    bi = base_to_idx.get(sym)
                    si = state_to_idx.get(sym)
                    if bi is None and si is None:
                        continue
                    vals = np.fromiter((float(v) for v in parts[1:]), dtype=np.float32, count=n_s)
                    if bi is not None:
                        base_t[:, bi] = np.log1p(np.maximum(vals, 0.0))
                    if si is not None:
                        state_t[:, si] = np.log1p(np.maximum(vals, 0.0))
                dll4_i = cyto_upper.get("DLL4")
                if dll4_i is not None:
                    w = np.zeros((1, n_cyto), dtype=np.float32)
                    w[0, dll4_i] = 0.5
                    holds["gate_c_x"] = state_t[nt3_ctrl].mean(axis=0, keepdims=True).astype(np.float32)
                    holds["gate_c_delta"] = (
                        base_t[nt3_dll4].mean(axis=0, keepdims=True)
                        - base_t[nt3_ctrl].mean(axis=0, keepdims=True)
                    ).astype(np.float16)
                    holds["gate_c_w"] = w
                    print("[Gate C] Cached GSE318807 NT3 24h DLL4 juxtacrine holdout")

    return holds


@app.function(
    image=cpu_image,
    volumes={"/data": DATA_VOL, "/cache": CACHE_VOL},
    memory=16384,
    timeout=3600,
    retries=1,
)
def prepare_corpora_cpu(
    base_mouse_bytes: bytes,
    base_human_bytes: bytes,
    gse129486_meta_bytes: bytes | None = None,
    gse129486_counts_bytes: bytes | None = None,
    gse318807_tpm_bytes: bytes | None = None,
    force_rebuild: bool = False,
    phase_tag: str = "phase15",
) -> dict:
    """Build Phase 15 multi-lineage paired corpora + external regression guards on Modal CPU."""
    import numpy as np

    base_dir = Path(f"/data/base_{phase_tag}")
    corp_14b = Path("/data/corpora_14b")
    corp_15 = Path("/data/corpora_15")
    base_dir.mkdir(parents=True, exist_ok=True)
    corp_15.mkdir(parents=True, exist_ok=True)

    mouse_sha = hashlib.sha256(base_mouse_bytes).hexdigest()
    human_sha = hashlib.sha256(base_human_bytes).hexdigest()
    _atomic_write_bytes(base_dir / f"cytosig_{phase_tag}_mouse.npz", base_mouse_bytes)
    _atomic_write_bytes(base_dir / f"cytosig_{phase_tag}_human.npz", base_human_bytes)

    # Download GehringPachter2019.h5ad (mouse neural stem cells) if missing
    gehring_path = corp_15 / "GehringPachter2019.h5ad"
    _download_if_missing(GEHRING_H5AD_URL, gehring_path)
    DATA_VOL.commit()

    stats = {}
    for species, raw_bytes, b_sha in (
        ("mouse", base_mouse_bytes, mouse_sha),
        ("human", base_human_bytes, human_sha),
    ):
        out_npz = corp_15 / f"paired_{species}_15.npz"
        man_path = corp_15 / f"paired_{species}_15.manifest.json"
        if out_npz.exists() and man_path.exists() and not force_rebuild:
            man = json.loads(man_path.read_text(encoding="utf-8"))
            if man.get("base_sha256") == b_sha and man.get("schema_version") == SCHEMA_VERSION:
                stats[species] = man
                print(f"[{species}] Using verified Phase 15 cache: {man}")
                continue

        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as bdata:
            base_genes = [str(g).strip().upper() for g in bdata["genes"]]
            cytokines = [str(c).strip() for c in bdata["cytokines"]]
        n_cyto = len(cytokines)

        # Load Phase 14b immune pseudobulk pairs
        p14b_path = corp_14b / f"paired_{species}_14b.npz"
        if not p14b_path.exists():
            raise RuntimeError(f"Missing Phase 14b cached immune corpus: {p14b_path}")
        with np.load(p14b_path, allow_pickle=False) as p14:
            x_ctrl_imm = np.asarray(p14["x_ctrl"], dtype=np.float32)
            delta_imm = np.asarray(p14["delta"], dtype=np.float16)
            cyto_idx_imm = np.asarray(p14["cyto_idx"], dtype=np.int32)
            ct_imm = [str(c) for c in p14["cell_types"]]
            state_genes = [str(g) for g in p14["state_genes"]]

        w_imm = np.zeros((len(x_ctrl_imm), n_cyto), dtype=np.float32)
        w_imm[np.arange(len(x_ctrl_imm)), cyto_idx_imm] = 0.5
        lin_imm = [_cell_type_to_lineage(c) for c in ct_imm]

        # Append species-matched non-immune solid-tissue perturbations
        if species == "human":
            ex_x, ex_d, ex_w, ex_ct, ex_lin = _parse_gse147405_human(
                corp_15, base_genes, state_genes, cytokines
            )
        else:
            ex_x, ex_d, ex_w, ex_ct, ex_lin = (
                _parse_gehring_mouse_h5ad(gehring_path, base_genes, state_genes, cytokines)
                if gehring_path.exists()
                else ([], [], [], [], [])
            )

        if ex_x:
            x_all = np.concatenate([x_ctrl_imm, np.stack(ex_x, axis=0)], axis=0).astype(np.float32)
            d_all = np.concatenate([delta_imm, np.stack(ex_d, axis=0)], axis=0).astype(np.float16)
            w_all = np.concatenate([w_imm, np.stack(ex_w, axis=0)], axis=0).astype(np.float32)
            ct_all = ct_imm + ex_ct
            lin_all = lin_imm + ex_lin
        else:
            x_all, d_all, w_all, ct_all, lin_all = x_ctrl_imm, delta_imm, w_imm, ct_imm, lin_imm

        payload: dict[str, object] = {
            "x_ctrl": x_all,
            "delta": d_all,
            "w_act": w_all,
            "cell_types": np.array(ct_all),
            "lineages": np.array(lin_all),
            "state_genes": np.array(state_genes),
        }

        if species == "human":
            holds = _build_human_external_holds(
                gse129486_meta_bytes,
                gse129486_counts_bytes,
                gse318807_tpm_bytes,
                Path("/cache/gse129486_ens_to_sym.json"),
                base_genes,
                state_genes,
                cytokines,
            )
            payload.update(holds)

        _atomic_savez(out_npz, **payload)
        man = {
            "schema_version": SCHEMA_VERSION,
            "base_sha256": b_sha,
            "n_pairs": int(x_all.shape[0]),
            "n_non_immune_pairs": int(len(ex_x)),
            "lineages": sorted(set(lin_all)),
            "n_cell_types": int(len(set(ct_all))),
            "has_gate_b": "gate_b_x" in payload,
            "has_gate_c": "gate_c_x" in payload,
        }
        _atomic_write_bytes(man_path, json.dumps(man, indent=2).encode("utf-8"))
        stats[species] = man
        print(f"[{species}] Saved Phase 15 corpus: {man}")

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
    pretrain_epochs: int = 25,
    train_epochs: int = 90,
    lr: float = 1e-3,
    seed: int = 42,
    phase_tag: str = "phase15",
) -> dict:
    """Train neural residual with ETD parity, zero untrained W_a, and nested OOD gating."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    DATA_VOL.reload()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable on T4 container; failing fast.")
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    base_dir = Path(f"/data/base_{phase_tag}")
    corp_dir = Path("/data/corpora_15")
    art_dir = Path("/data/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)

    class StateConditionedResponseNet(nn.Module):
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

    def _soft_threshold(x: torch.Tensor, thr: float = 0.25) -> torch.Tensor:
        return torch.sign(x) * torch.clamp(torch.abs(x) - thr, min=0.0)

    def _predict_etd_delta(
        w_b: torch.Tensor,
        x_b: torch.Tensor,
        d_rms_b: torch.Tensor,
        resp_t: torch.Tensor,
        conf_t: torch.Tensor,
        alpha_cal: float,
        model: StateConditionedResponseNet,
        neural_scale: float,
        ood_d0: float,
        ood_sigma: float,
    ) -> torch.Tensor:
        drive = w_b @ resp_t.T
        if neural_scale > 0.0:
            res = model(x_b, w_b)
            if math.isfinite(ood_sigma):
                excess = torch.clamp(d_rms_b - ood_d0, min=0.0)
                ood_g = torch.exp(-0.5 * (excess / ood_sigma) ** 2).unsqueeze(-1)
                res = res * ood_g
            drive = drive + neural_scale * res
        drive = _soft_threshold(drive * conf_t, thr=0.25)
        return alpha_cal * drive

    def _eval_mae_batched(
        x_np: np.ndarray,
        w_np: np.ndarray,
        d_np: np.ndarray,
        d_rms_np: np.ndarray,
        resp_t: torch.Tensor,
        conf_t: torch.Tensor,
        alpha_cal: float,
        model: StateConditionedResponseNet,
        neural_scale: float,
        ood_d0: float,
        ood_sigma: float,
        bs: int = 128,
    ) -> float:
        total_err = 0.0
        total_n = 0
        with torch.no_grad():
            for s in range(0, len(x_np), bs):
                xb = torch.tensor(x_np[s : s + bs], dtype=torch.float32, device=device)
                wb = torch.tensor(w_np[s : s + bs], dtype=torch.float32, device=device)
                db = torch.tensor(d_np[s : s + bs], dtype=torch.float32, device=device)
                rb = torch.tensor(d_rms_np[s : s + bs], dtype=torch.float32, device=device)
                pred = _predict_etd_delta(
                    wb, xb, rb, resp_t, conf_t, alpha_cal, model, neural_scale, ood_d0, ood_sigma
                )
                total_err += float(torch.sum(torch.abs(db - pred)).item())
                total_n += db.numel()
        return total_err / max(total_n, 1)

    summary = {}
    for species in ("mouse", "human"):
        base_npz_path = base_dir / f"cytosig_{phase_tag}_{species}.npz"
        pair_npz_path = corp_dir / f"paired_{species}_15.npz"
        with np.load(base_npz_path, allow_pickle=False) as bdata:
            base_dict = {k: bdata[k] for k in bdata.files}
        with np.load(pair_npz_path, allow_pickle=False) as pdata:
            x_ctrl = np.asarray(pdata["x_ctrl"], dtype=np.float32)
            delta_obs = np.asarray(pdata["delta"], dtype=np.float16)
            w_act = np.asarray(pdata["w_act"], dtype=np.float32)
            cell_types = np.asarray(pdata["cell_types"], dtype=str)
            state_genes = [str(g) for g in pdata["state_genes"]]
            gate_b = (
                (
                    np.asarray(pdata["gate_b_x"], dtype=np.float32),
                    np.asarray(pdata["gate_b_w"], dtype=np.float32),
                    np.asarray(pdata["gate_b_delta"], dtype=np.float16),
                )
                if "gate_b_x" in pdata
                else None
            )
            gate_c = (
                (
                    np.asarray(pdata["gate_c_x"], dtype=np.float32),
                    np.asarray(pdata["gate_c_w"], dtype=np.float32),
                    np.asarray(pdata["gate_c_delta"], dtype=np.float16),
                )
                if "gate_c_x" in pdata
                else None
            )

        resp_mat = np.asarray(base_dict["response_matrix"], dtype=np.float32)
        gene_conf = np.asarray(
            base_dict.get("gene_confidence", np.ones(resp_mat.shape[0], dtype=np.float32)),
            dtype=np.float32,
        )
        alpha_cal = float(base_dict.get("alpha_cal", 1.0))
        n_genes, n_cyto = resp_mat.shape

        # Nested cross-lineage split: train / inner-cal / outer-confirm
        unique_cts = sorted(set(cell_types.tolist()))
        epi_cts = [c for c in unique_cts if c.startswith("GSE147405_")]
        imm_cts = [c for c in unique_cts if not c.startswith("GSE147405_")]
        perm_imm = list(rng.permutation(imm_cts))
        n_cal_imm = max(1, len(perm_imm) // 6)
        n_conf_imm = max(1, len(perm_imm) // 6)
        cal_cts = set(perm_imm[:n_cal_imm])
        conf_cts = set(perm_imm[n_cal_imm : n_cal_imm + n_conf_imm])
        if len(epi_cts) >= 3:
            perm_epi = list(rng.permutation(epi_cts))
            cal_cts.add(perm_epi[0])
            conf_cts.add(perm_epi[1])

        cal_mask = np.array([ct in cal_cts for ct in cell_types], dtype=bool)
        conf_mask = np.array([ct in conf_cts for ct in cell_types], dtype=bool)
        tr_mask = ~(cal_mask | conf_mask)

        # Normalize receiver state using training fold only; unclipped d_rms for OOD gate
        state_mean = x_ctrl[tr_mask].mean(axis=0).astype(np.float32)
        state_std = np.maximum(x_ctrl[tr_mask].std(axis=0), 1e-3).astype(np.float32)
        z_raw_all = (x_ctrl - state_mean) / state_std
        d_rms_all = np.sqrt(np.mean(z_raw_all * z_raw_all, axis=1)).astype(np.float32)
        x_norm_all = np.clip(z_raw_all, -10.0, 10.0).astype(np.float32)
        ood_d0 = float(np.percentile(d_rms_all[tr_mask], 95.0))

        # Track trained cytokines so untrained rows of W_a are explicitly zeroed
        trained_cyto_mask = (np.abs(w_act[tr_mask]).sum(axis=0) > 0.0)

        resp_t = torch.tensor(resp_mat, dtype=torch.float32, device=device)
        conf_t = torch.tensor(gene_conf, dtype=torch.float32, device=device)
        model = StateConditionedResponseNet(len(state_genes), n_cyto, n_genes, d_hid, d_rank).to(device)

        # Stage 2a: Denoising autoencoder pretraining on training states
        ae_dec = nn.Linear(d_hid, len(state_genes)).to(device)
        opt_ae = torch.optim.AdamW(
            list(model.enc1.parameters()) + list(model.enc2.parameters()) + list(ae_dec.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )
        tr_idx = np.flatnonzero(tr_mask)
        bs = min(128, max(32, len(tr_idx) // 8))
        for _ in range(pretrain_epochs):
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), bs):
                xb = torch.tensor(x_norm_all[perm[s : s + bs]], dtype=torch.float32, device=device)
                mask = (torch.rand_like(xb) > 0.2).float()
                loss_ae = F.l1_loss(ae_dec(model.encode_state(xb * mask)), xb)
                opt_ae.zero_grad()
                loss_ae.backward()
                opt_ae.step()

        # Stage 2b: Supervised residual training with exact ETD amplitude parity (scale=0.1)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_epochs)
        for _ in range(train_epochs):
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), bs):
                ib = perm[s : s + bs]
                xb = torch.tensor(x_norm_all[ib], dtype=torch.float32, device=device)
                wb = torch.tensor(w_act[ib], dtype=torch.float32, device=device)
                db = torch.tensor(delta_obs[ib], dtype=torch.float32, device=device)
                rb = torch.tensor(d_rms_all[ib], dtype=torch.float32, device=device)
                pred = _predict_etd_delta(
                    wb, xb, rb, resp_t, conf_t, alpha_cal, model, 0.1, ood_d0, math.inf
                )
                loss = F.l1_loss(pred, db)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        # Explicitly zero untrained W_a rows (including all JuxtaSig ligands like DLL4)
        with torch.no_grad():
            untrained = torch.tensor(~trained_cyto_mask, device=device)
            model.lig_proj.weight[:, untrained] = 0.0

        model.eval()

        # Prepare Gate B & Gate C normalized states (human only)
        gb_prep = None
        if gate_b is not None:
            gb_z = (gate_b[0] - state_mean) / state_std
            gb_prep = (
                np.clip(gb_z, -10.0, 10.0).astype(np.float32),
                gate_b[1],
                gate_b[2],
                np.sqrt(np.mean(gb_z * gb_z, axis=1)).astype(np.float32),
            )
        gc_prep = None
        if gate_c is not None:
            gc_z = (gate_c[0] - state_mean) / state_std
            gc_prep = (
                np.clip(gc_z, -10.0, 10.0).astype(np.float32),
                gate_c[1],
                gate_c[2],
                np.sqrt(np.mean(gc_z * gc_z, axis=1)).astype(np.float32),
            )

        base_cal_l1 = _eval_mae_batched(
            x_norm_all[cal_mask], w_act[cal_mask], delta_obs[cal_mask], d_rms_all[cal_mask],
            resp_t, conf_t, alpha_cal, model, 0.0, ood_d0, math.inf,
        )
        base_conf_l1 = _eval_mae_batched(
            x_norm_all[conf_mask], w_act[conf_mask], delta_obs[conf_mask], d_rms_all[conf_mask],
            resp_t, conf_t, alpha_cal, model, 0.0, ood_d0, math.inf,
        )
        base_gb_l1 = (
            _eval_mae_batched(*gb_prep, resp_t, conf_t, alpha_cal, model, 0.0, ood_d0, math.inf)
            if gb_prep is not None
            else None
        )
        base_gc_l1 = (
            _eval_mae_batched(*gc_prep, resp_t, conf_t, alpha_cal, model, 0.0, ood_d0, math.inf)
            if gc_prep is not None
            else None
        )

        # Select (neural_scale, finite ood_sigma) on inner-cal + Gates B/C regression guards
        best_scale = 0.0
        best_sigma = math.inf
        best_cal_l1 = base_cal_l1
        for cand_s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5):
            for cand_sig in (0.5, 1.0, 2.0, 4.0):
                cal_l1 = _eval_mae_batched(
                    x_norm_all[cal_mask], w_act[cal_mask], delta_obs[cal_mask], d_rms_all[cal_mask],
                    resp_t, conf_t, alpha_cal, model, cand_s, ood_d0, cand_sig,
                )
                if cal_l1 >= best_cal_l1 - 1e-5:
                    continue
                if gb_prep is not None and base_gb_l1 is not None:
                    gb_l1 = _eval_mae_batched(*gb_prep, resp_t, conf_t, alpha_cal, model, cand_s, ood_d0, cand_sig)
                    if gb_l1 > base_gb_l1 + 1e-6:
                        continue
                if gc_prep is not None and base_gc_l1 is not None:
                    gc_l1 = _eval_mae_batched(*gc_prep, resp_t, conf_t, alpha_cal, model, cand_s, ood_d0, cand_sig)
                    if gc_l1 > base_gc_l1 + 1e-6:
                        continue
                best_cal_l1 = cal_l1
                best_scale = cand_s
                best_sigma = cand_sig

        # Outer-confirm gate (untouched during grid search): fail closed if it doesn't improve!
        outer_l1 = _eval_mae_batched(
            x_norm_all[conf_mask], w_act[conf_mask], delta_obs[conf_mask], d_rms_all[conf_mask],
            resp_t, conf_t, alpha_cal, model, best_scale, ood_d0, best_sigma,
        )
        all_gates_passed = (best_scale > 0.0) and (outer_l1 < base_conf_l1 - 1e-5)
        if not all_gates_passed:
            best_scale = 0.0
            best_sigma = math.inf
            outer_l1 = base_conf_l1

        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        out_dict = dict(base_dict)
        out_dict.update(
            {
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
                "neural_scale": np.float64(best_scale),
                "neural_ood_d0": np.float64(ood_d0),
                "neural_ood_sigma": np.float64(best_sigma),
            }
        )
        out_path = art_dir / f"neural_response_{phase_tag}_{species}.npz"
        _atomic_savez(out_path, **out_dict)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        summary[species] = {
            "path": str(out_path),
            "sha256": sha,
            "all_gates_passed": all_gates_passed,
            "neural_scale_accepted": best_scale,
            "neural_ood_d0": ood_d0,
            "neural_ood_sigma": "inf" if math.isinf(best_sigma) else best_sigma,
            "n_trained_cytokines": int(trained_cyto_mask.sum()),
            "cal_cell_types": sorted(cal_cts),
            "confirm_cell_types": sorted(conf_cts),
            "cal_base_l1": base_cal_l1,
            "cal_best_l1": best_cal_l1,
            "confirm_base_l1": base_conf_l1,
            "confirm_neural_l1": outer_l1,
            "confirm_delta_l1": outer_l1 - base_conf_l1,
            "gate_b_base_l1": base_gb_l1,
            "gate_c_base_l1": base_gc_l1,
        }
        print(
            f"[T4] {phase_tag} {species}: passed={all_gates_passed}, scale={best_scale}, "
            f"ood=(d0={ood_d0:.2f}, sig={best_sigma}), confirm_l1={outer_l1:.6f} "
            f"(base={base_conf_l1:.6f}, delta={outer_l1 - base_conf_l1:+.6f}), sha256={sha[:16]}..."
        )

    _atomic_write_bytes(art_dir / f"{phase_tag}_metrics.json", json.dumps(summary, indent=2).encode("utf-8"))
    DATA_VOL.commit()
    return summary


@app.local_entrypoint()
def main(
    base_mouse_npz: str,
    base_human_npz: str,
    gse129486_dir: str = "",
    gse318807_tpm: str = "",
    train_epochs: int = 90,
    force_rebuild: bool = False,
    phase_tag: str = "phase16",
) -> None:
    mouse_bytes = Path(base_mouse_npz).read_bytes()
    human_bytes = Path(base_human_npz).read_bytes()
    g129_meta = (Path(gse129486_dir) / "metadata.tsv.gz").read_bytes() if gse129486_dir else None
    g129_cnts = (Path(gse129486_dir) / "gene-counts.tsv.gz").read_bytes() if gse129486_dir else None
    g318_tpm = Path(gse318807_tpm).read_bytes() if gse318807_tpm else None

    print(f"Stage 1: Preparing {phase_tag} multi-lineage corpora + external regression guards on Modal CPU...")
    prep_stats = prepare_corpora_cpu.remote(
        mouse_bytes,
        human_bytes,
        gse129486_meta_bytes=g129_meta,
        gse129486_counts_bytes=g129_cnts,
        gse318807_tpm_bytes=g318_tpm,
        force_rebuild=force_rebuild,
        phase_tag=phase_tag,
    )
    print(f"Stage 1 complete: {json.dumps(prep_stats, indent=2)}")
    print(f"Stage 2: Training {phase_tag} neural residual + nested OOD gating on Modal T4 GPU...")
    train_stats = train_neural_response_gpu.remote(train_epochs=train_epochs, phase_tag=phase_tag)
    print(f"Stage 2 complete: {json.dumps(train_stats, indent=2)}")

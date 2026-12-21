"""Build an experimental juxtacrine perturbation signature matrix (JuxtaSig) from public GEO RNA-seq.

Strictly zero-leakage:
  - Uses only public immobilized / recombinant juxtacrine ligand perturbation RNA-seq studies
    (GSE252953, GSE183631, GSE163568, GSE318807, GSE223734, GSE122149, GSE174860, GSE352080, GSE191040).
  - Keeps GSE235637 (immobilized JAG1 0/2/4/24h time-series) strictly HELD OUT for external
    cross-study calibration & validation of juxtacrine_scale in modal_apps/calibrate_iterative_operator.py.
  - Never accesses any target benchmark study (GSE264477, GSE168405, GSE359667, GSE264276).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

# Match CytoSig-expand (6,466 x 51) empirical scale: std=0.1458, max=4.6588
TARGET_RMS = 0.15
MAX_ABS_CLIP = 5.0
MIN_KEEP_ABS = 0.01


def _read_xlsx_rows(path: Path) -> list[list[str]]:
    """Read the first worksheet of an .xlsx workbook using Python stdlib only."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheet_names = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_names:
            raise ValueError(f"No worksheet found in {path}")
        rows: list[list[str]] = []
        with zf.open(sheet_names[0]) as sf:
            for _, elem in ET.iterparse(sf, events=("end",)):
                if elem.tag.endswith("}row"):
                    vals: list[str] = []
                    for c in elem:
                        t = c.attrib.get("t")
                        v = c.find("s:v", ns)
                        if v is not None and v.text is not None:
                            vals.append(shared[int(v.text)] if t == "s" else v.text)
                        else:
                            is_el = c.find("s:is", ns)
                            vals.append(
                                "".join(x.text or "" for x in is_el.findall(".//s:t", ns))
                                if is_el is not None
                                else ""
                            )
                    rows.append(vals)
                    elem.clear()
        return rows


def _to_log_scale(mat: np.ndarray, mode: str) -> np.ndarray:
    """Convert expression matrix (G, S) to log1p scale."""
    mat = np.asarray(mat, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise ValueError("Non-finite values in expression matrix")
    if mode == "already_log":
        return mat
    if np.any(mat < 0.0):
        raise ValueError(f"Negative values in non-log expression matrix (mode={mode})")
    if mode == "raw_counts":
        col_sums = mat.sum(axis=0, keepdims=True)
        if np.any(col_sums <= 0.0):
            raise ValueError("Zero library size column in raw counts")
        return np.log1p(mat * (1e6 / col_sums))
    if mode == "norm_linear":
        return np.log1p(mat)
    raise ValueError(f"Unknown transform mode: {mode!r}")


def _moderated_signature(
    genes: list[str],
    ctrl_mat: np.ndarray,
    trt_mat: np.ndarray,
    mode: str,
) -> dict[str, float]:
    """Compute empirical-Bayes moderated differential signature scaled to CytoSig RMS."""
    full = np.concatenate([ctrl_mat, trt_mat], axis=1)
    log_full = _to_log_scale(full, mode)
    n_c = ctrl_mat.shape[1]
    n_t = trt_mat.shape[1]
    c_log = log_full[:, :n_c]
    t_log = log_full[:, n_c:]

    delta = t_log.mean(axis=1) - c_log.mean(axis=1)
    var_c = c_log.var(axis=1, ddof=1) if n_c > 1 else np.zeros_like(delta)
    var_t = t_log.var(axis=1, ddof=1) if n_t > 1 else np.zeros_like(delta)
    sd_pool = np.sqrt(0.5 * (var_c + var_t))

    expressed = log_full.mean(axis=1) > 0.5
    s0 = float(np.median(sd_pool[expressed])) if np.any(expressed) else 0.1
    if not math.isfinite(s0) or s0 < 0.05:
        s0 = 0.05

    se = np.sqrt((var_c / max(n_c, 1)) + (var_t / max(n_t, 1)) + (s0 * s0) * (1.0 / n_c + 1.0 / n_t))
    z = delta / np.maximum(se, 1e-6)
    # Zero out unexpressed / silent genes where both conditions have ~0 signal
    silent = (c_log.max(axis=1) < 0.1) & (t_log.max(axis=1) < 0.1)
    z = np.where(silent, 0.0, z)

    # Deduplicate symbols by averaging z
    by_sym: dict[str, list[float]] = {}
    for g, val in zip(genes, z):
        sym = g.strip().upper()
        if not sym or sym.startswith("ENSG") or sym.startswith("ENSMUSG") or not math.isfinite(float(val)):
            continue
        by_sym.setdefault(sym, []).append(float(val))
    dedup = {sym: float(np.mean(vs)) for sym, vs in by_sym.items()}

    arr = np.asarray(list(dedup.values()), dtype=np.float64)
    active = arr[np.abs(arr) > 1e-9]
    rms = float(np.sqrt(np.mean(active * active))) if active.size > 0 else 1.0
    scale = TARGET_RMS / max(rms, 1e-6)
    return {sym: float(np.clip(val * scale, -MAX_ABS_CLIP, MAX_ABS_CLIP)) for sym, val in dedup.items()}


def _load_delimited_contrast(
    path: Path,
    gene_col: int,
    ctrl_names: list[str],
    trt_names: list[str],
    *,
    mode: str,
    delimiter: str | None = "\t",
) -> dict[str, float]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        hdr_line = f.readline().rstrip("\r\n")
        hdr = hdr_line.split() if delimiter is None else hdr_line.split(delimiter)
        col_map = {h.strip(): i for i, h in enumerate(hdr)}
        c_idx = [col_map[c] for c in ctrl_names]
        t_idx = [col_map[c] for c in trt_names]
        genes: list[str] = []
        c_rows: list[list[float]] = []
        t_rows: list[list[float]] = []
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split() if delimiter is None else line.split(delimiter)
            if len(parts) <= max(gene_col, *c_idx, *t_idx):
                continue
            try:
                cv = [float(parts[i]) for i in c_idx]
                tv = [float(parts[i]) for i in t_idx]
            except ValueError:
                continue
            genes.append(parts[gene_col])
            c_rows.append(cv)
            t_rows.append(tv)
    return _moderated_signature(genes, np.asarray(c_rows), np.asarray(t_rows), mode=mode)


def _load_gse223734_contrasts(geo_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load mouse MEEC rDLL4 and rJAG1 vs DMSO using Ensembl->Symbol mapping from NormCounts_1."""
    ens_to_sym: dict[str, str] = {}
    with gzip.open(geo_dir / "GSE223734_NormCounts_1.txt.gz", "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2 and parts[0] and parts[1] and not parts[1].startswith("ENSMUSG"):
                ens_to_sym[parts[0].strip()] = parts[1].strip().upper()

    with gzip.open(geo_dir / "GSE223734_NormCounts_3.txt.gz", "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        col = {h.strip(): i for i, h in enumerate(hdr)}
        ctrl_i = [col[f"MEEC+DMSO.{k}"] for k in (1, 2, 3)]
        dll4_i = [col[f"MEEC+rDLL4.{k}"] for k in (1, 2, 3)]
        jag1_i = [col[f"MEEC+rJAG1.{k}"] for k in (1, 2, 3)]
        genes, c_rows, d_rows, j_rows = [], [], [], []
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            sym = ens_to_sym.get(parts[0].strip())
            if not sym or len(parts) <= max(*ctrl_i, *dll4_i, *jag1_i):
                continue
            genes.append(sym)
            c_rows.append([float(parts[i]) for i in ctrl_i])
            d_rows.append([float(parts[i]) for i in dll4_i])
            j_rows.append([float(parts[i]) for i in jag1_i])

    c_mat = np.asarray(c_rows, dtype=np.float64)
    sig_dll4 = _moderated_signature(genes, c_mat, np.asarray(d_rows, dtype=np.float64), mode="norm_linear")
    sig_jag1 = _moderated_signature(genes, c_mat, np.asarray(j_rows, dtype=np.float64), mode="norm_linear")
    return sig_dll4, sig_jag1


def _load_gse191040_contrasts(geo_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load human Naive CD4+ T cell ICOSLG (B7h-Fc) and CD80 (B7.1-Fc) vs CD3."""
    rows = _read_xlsx_rows(geo_dir / "GSE191040_Normalized_Counts.xlsx")
    hdr = rows[0]  # 9 sample names; data rows have gene symbol in col 0 + 9 values
    col = {h.strip(): i + 1 for i, h in enumerate(hdr)}
    c_i = [col[f"CD3_{k}"] for k in (1, 2, 3)]
    icos_i = [col[f"ICOS_{k}"] for k in (1, 2, 3)]
    cd28_i = [col[f"CD28_{k}"] for k in (1, 2, 3)]
    genes, c_rows, ic_rows, c28_rows = [], [], [], []
    for r in rows[1:]:
        if len(r) <= max(*c_i, *icos_i, *cd28_i):
            continue
        try:
            cv = [float(r[i]) for i in c_i]
            iv = [float(r[i]) for i in icos_i]
            dv = [float(r[i]) for i in cd28_i]
        except ValueError:
            continue
        genes.append(r[0])
        c_rows.append(cv)
        ic_rows.append(iv)
        c28_rows.append(dv)
    c_mat = np.asarray(c_rows, dtype=np.float64)
    sig_icoslg = _moderated_signature(genes, c_mat, np.asarray(ic_rows, dtype=np.float64), mode="norm_linear")
    sig_cd80 = _moderated_signature(genes, c_mat, np.asarray(c28_rows, dtype=np.float64), mode="norm_linear")
    return sig_icoslg, sig_cd80


def _load_gse174860_contrasts(geo_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Load human CD4+ T cell PD-L1 (CD274) and PD-L2 (PDCD1LG2) vs anti-CD3/28."""
    rows = _read_xlsx_rows(geo_dir / "GSE174860_Norm_Count_all_genes_all_samples.xlsx")
    hdr = rows[0]
    col = {h.strip(): i for i, h in enumerate(hdr)}
    c_i = [i for h, i in col.items() if h.endswith(("_3_28_d1", "_3_28_d2", "_3_28_d3"))]
    l1_i = [i for h, i in col.items() if "_3_28_L1_d" in h]
    l2_i = [i for h, i in col.items() if "_3_28_L2_d" in h]
    genes, c_rows, l1_rows, l2_rows = [], [], [], []
    for r in rows[4:]:
        if len(r) <= max(*c_i, *l1_i, *l2_i):
            continue
        try:
            cv = [float(r[i]) for i in c_i]
            v1 = [float(r[i]) for i in l1_i]
            v2 = [float(r[i]) for i in l2_i]
        except ValueError:
            continue
        genes.append(r[0])
        c_rows.append(cv)
        l1_rows.append(v1)
        l2_rows.append(v2)
    c_mat = np.asarray(c_rows, dtype=np.float64)
    sig_cd274 = _moderated_signature(genes, c_mat, np.asarray(l1_rows, dtype=np.float64), mode="norm_linear")
    sig_pdcd1lg2 = _moderated_signature(genes, c_mat, np.asarray(l2_rows, dtype=np.float64), mode="norm_linear")
    return sig_cd274, sig_pdcd1lg2


def _load_gse352080_pdl1(geo_dir: Path) -> dict[str, float]:
    """Load human CD8+ T cell PD-L1-Fc vs PBS (24h)."""
    rows = _read_xlsx_rows(geo_dir / "GSE352080_RNAseq_.xlsx")
    hdr = rows[0]
    col = {h.strip(): i for i, h in enumerate(hdr)}
    c_i = [col[f"PBS-{k} CD8+ T"] for k in (1, 2, 3)]
    t_i = [col[f"PD-L1-Fc-{k} CD8+ T"] for k in (1, 2, 3)]
    genes, c_rows, t_rows = [], [], []
    for r in rows[1:]:
        if len(r) <= max(*c_i, *t_i):
            continue
        try:
            cv = [float(r[i]) for i in c_i]
            tv = [float(r[i]) for i in t_i]
        except ValueError:
            continue
        genes.append(r[1])
        c_rows.append(cv)
        t_rows.append(tv)
    return _moderated_signature(genes, np.asarray(c_rows), np.asarray(t_rows), mode="norm_linear")


def _load_gse122149_pdl1(geo_dir: Path) -> dict[str, float]:
    """Load human CD8+ T cell PD-L1-Fc vs ACT (24h + 48h)."""
    path = geo_dir / "GSE122149_Smanes_normalized_counts.txt.gz"
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        c_i = [i for i, h in enumerate(hdr) if ("24hACT" in h or "48hACT" in h) and "SINACT" not in h]
        t_i = [i for i, h in enumerate(hdr) if ("24hPDL1" in h or "48hPDL1" in h)]
        genes, c_rows, t_rows = [], [], []
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(1, *c_i, *t_i):
                continue
            try:
                cv = [float(parts[i]) for i in c_i]
                tv = [float(parts[i]) for i in t_i]
            except ValueError:
                continue
            genes.append(parts[1])
            c_rows.append(cv)
            t_rows.append(tv)
    c_mat = np.asarray(c_rows, dtype=np.float64)
    t_mat = np.asarray(t_rows, dtype=np.float64)
    mode = "already_log" if float(max(c_mat.max(), t_mat.max())) <= 30.0 else "norm_linear"
    return _moderated_signature(genes, c_mat, t_mat, mode=mode)


def _merge_consensus(study_sigs: list[tuple[str, dict[str, float]]]) -> tuple[dict[str, float], dict[str, float]]:
    """Average standardized signatures across independent studies and compute pairwise correlations."""
    all_genes = sorted({g for _, s in study_sigs for g in s})
    merged: dict[str, float] = {}
    for g in all_genes:
        vals = [s[g] for _, s in study_sigs if g in s]
        merged[g] = float(np.mean(vals))

    corrs: dict[str, float] = {}
    for i in range(len(study_sigs)):
        for j in range(i + 1, len(study_sigs)):
            n1, s1 = study_sigs[i]
            n2, s2 = study_sigs[j]
            common = sorted(set(s1) & set(s2))
            if len(common) >= 100:
                v1 = np.asarray([s1[g] for g in common], dtype=np.float64)
                v2 = np.asarray([s2[g] for g in common], dtype=np.float64)
                r = float(np.corrcoef(v1, v2)[0, 1]) if np.std(v1) > 0 and np.std(v2) > 0 else 0.0
                corrs[f"{n1}_vs_{n2}"] = round(r, 4)
    return merged, corrs


def _load_gse226507_sema6d_and_ens_map(p11_dir: Path) -> tuple[dict[str, float], dict[str, str]]:
    """Load human WT microglia SEMA6D vs control and extract 58k ENSG -> HGNC symbol map."""
    path = p11_dir / "GSE226507_gene_count.tsv.gz"
    ens_to_sym: dict[str, str] = {}
    genes, c_rows, t_rows = [], [], []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        col = {h.strip(): i for i, h in enumerate(hdr)}
        c_i = [col[f"WC{k}"] for k in (1, 2, 3)]
        t_i = [col[f"WSD{k}"] for k in (1, 2, 3)]
        gid_i = col["gene_id"]
        gname_i = col["gene_name"]
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(gid_i, gname_i, *c_i, *t_i):
                continue
            eid = parts[gid_i].strip().split(".")[0]
            sym = parts[gname_i].strip().upper()
            if eid and sym and not sym.startswith("ENSG"):
                ens_to_sym[eid] = sym
            if not sym or sym.startswith("ENSG"):
                continue
            try:
                cv = [float(parts[i]) for i in c_i]
                tv = [float(parts[i]) for i in t_i]
            except ValueError:
                continue
            genes.append(sym)
            c_rows.append(cv)
            t_rows.append(tv)
    sig = _moderated_signature(genes, np.asarray(c_rows), np.asarray(t_rows), mode="raw_counts")
    return sig, ens_to_sym


def _load_htseq_dir_contrast(
    folder: Path,
    ctrl_globs: list[str],
    trt_globs: list[str],
    ens_to_sym: dict[str, str],
) -> dict[str, float]:
    """Load 2-column headerless HTSeq raw count .txt.gz files for ctrl vs trt."""
    ctrl_files = [sorted(folder.glob(pat))[0] for pat in ctrl_globs]
    trt_files = [sorted(folder.glob(pat))[0] for pat in trt_globs]

    def _read_one(p: Path) -> dict[str, float]:
        out: dict[str, float] = {}
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 2 or parts[0].startswith("__"):
                    continue
                out[parts[0].strip().split(".")[0]] = float(parts[1])
        return out

    c_maps = [_read_one(p) for p in ctrl_files]
    t_maps = [_read_one(p) for p in trt_files]
    eids = sorted(set(c_maps[0]).intersection(*(m.keys() for m in c_maps[1:] + t_maps)))
    genes, c_rows, t_rows = [], [], []
    for eid in eids:
        sym = ens_to_sym.get(eid)
        if not sym:
            continue
        genes.append(sym)
        c_rows.append([m[eid] for m in c_maps])
        t_rows.append([m[eid] for m in t_maps])
    return _moderated_signature(genes, np.asarray(c_rows), np.asarray(t_rows), mode="raw_counts")


def _load_gse165911_efna5(p11_dir: Path) -> dict[str, float]:
    """Load mouse cerebellar efnA5-Fc vs control-FC (limma-voom log2 counts)."""
    path = p11_dir / "GSE165911_processed_counts_-_CB_cells_control-FC_vs_efnA5-FC.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        hdr = [h.strip() for h in next(reader)]
        col = {h: i for i, h in enumerate(hdr)}
        c_i = [col["E22"], col["E32"], col["E52"]]
        t_i = [col["F22"], col["F32"], col["F52"]]
        genes, c_rows, t_rows = [], [], []
        for row in reader:
            if len(row) <= max(*c_i, *t_i):
                continue
            try:
                cv = [float(row[i]) for i in c_i]
                tv = [float(row[i]) for i in t_i]
            except ValueError:
                continue
            genes.append(row[0])
            c_rows.append(cv)
            t_rows.append(tv)
    return _moderated_signature(genes, np.asarray(c_rows), np.asarray(t_rows), mode="already_log")


def build_juxtasig(
    juxt_geo_dir: Path,
    gse252953_path: Path,
    out_tsv: Path,
    out_qc_json: Path | None = None,
    juxt_geo_p11_dir: Path | None = None,
    prune_noisy_efna5: bool = False,
    single_study_weight: float = 1.0,
) -> dict:
    """Build JuxtaSig experimental juxtacrine signature matrix (GSE235637 strictly held out)."""
    sig_jag1_252953 = _load_delimited_contrast(
        gse252953_path,
        gene_col=0,
        ctrl_names=["hdLEC_Fc_1", "hdLEC_Fc_2", "hdLEC_Fc_3"],
        trt_names=["hdLEC_JAG1_1", "hdLEC_JAG1_2", "hdLEC_JAG1_3"],
        mode="raw_counts",
        delimiter="\t",
    )
    sig_dll4_223734, sig_jag1_223734 = _load_gse223734_contrasts(juxt_geo_dir)

    sig_dll4_183631 = _load_delimited_contrast(
        juxt_geo_dir / "GSE183631_hdLEC_DLL4_counts.txt.gz",
        gene_col=0,
        ctrl_names=["hdLEC_Fc_1.bam", "hdLEC_Fc_2.bam", "hdLEC_Fc_3.bam"],
        trt_names=["hdLEC_DLL4_1.bam", "hdLEC_DLL4_2.bam", "hdLEC_DLL4_3.bam"],
        mode="raw_counts",
        delimiter="\t",
    )
    sig_dll4_hrec = _load_delimited_contrast(
        juxt_geo_dir / "GSE163568_TLA-HRECcounts.txt.gz",
        gene_col=0,
        ctrl_names=["Fc1", "Fc2", "Fc3"],
        trt_names=["DLL4_1", "DLL4_2", "DLL4_3"],
        mode="raw_counts",
        delimiter=None,
    )
    sig_dll4_huvec = _load_delimited_contrast(
        juxt_geo_dir / "GSE163568_TLA_HUVEC_SE_counts.txt.gz",
        gene_col=0,
        ctrl_names=["Fc1", "Fc2", "Fc3"],
        trt_names=["DLL4_1", "DLL4_2", "DLL4_3"],
        mode="raw_counts",
        delimiter=None,
    )
    sig_dll4_318807 = _load_delimited_contrast(
        juxt_geo_dir / "GSE318807_TPM.by_symbol.all_samples.txt.gz",
        gene_col=0,
        ctrl_names=["IgG_NT2_ATCACG", "IgG_NT3_CGATGT"],
        trt_names=["DLL4_NT2_CAGATC", "DLL4_NT3_ACTTGA"],
        mode="norm_linear",
        delimiter="\t",
    )

    sig_cd274_122149 = _load_gse122149_pdl1(juxt_geo_dir)
    sig_cd274_174860, sig_pdcd1lg2_174860 = _load_gse174860_contrasts(juxt_geo_dir)
    sig_icoslg_191040, sig_cd80_191040 = _load_gse191040_contrasts(juxt_geo_dir)

    ligand_studies: dict[str, list[tuple[str, dict[str, float]]]] = {
        "JAG1": [
            ("GSE252953_hdLEC", sig_jag1_252953),
            ("GSE223734_MEEC", sig_jag1_223734),
        ],
        "DLL4": [
            ("GSE183631_hdLEC", sig_dll4_183631),
            ("GSE163568_HREC", sig_dll4_hrec),
            ("GSE163568_HUVEC", sig_dll4_huvec),
            ("GSE223734_MEEC", sig_dll4_223734),
        ],
        # Exclude GSE352080 (unstimulated PBS vs PD-L1-Fc without TCR activation, r=-0.10 vs activated studies)
        "CD274": [
            ("GSE122149_CD8", sig_cd274_122149),
            ("GSE174860_CD4", sig_cd274_174860),
        ],
        "PDCD1LG2": [("GSE174860_CD4", sig_pdcd1lg2_174860)],
        "ICOSLG": [("GSE191040_CD4", sig_icoslg_191040)],
        "CD80": [("GSE191040_CD4", sig_cd80_191040)],
    }

    if juxt_geo_p11_dir is not None:
        sig_sema6d_226507, ens_to_sym = _load_gse226507_sema6d_and_ens_map(juxt_geo_p11_dir)
        sig_efna5_165911 = _load_gse165911_efna5(juxt_geo_p11_dir)
        efna5_studies: list[tuple[str, dict[str, float]]] = [
            ("GSE165911_CB", sig_efna5_165911),
        ]
        if not prune_noisy_efna5:
            sig_efna5_u3013 = _load_htseq_dir_contrast(
                juxt_geo_p11_dir / "GSE138620",
                ["*U3013_ctrl_1.txt.gz", "*U3013_ctrl_2.txt.gz", "*U3013_ctrl_3.txt.gz"],
                ["*U3013_treatment_1.txt.gz", "*U3013_treatment_2.txt.gz", "*U3013_treatment_3.txt.gz"],
                ens_to_sym,
            )
            sig_efna5_mda = _load_htseq_dir_contrast(
                juxt_geo_p11_dir / "GSE138620",
                ["*MDA_ctrl_1.txt.gz", "*MDA_ctrl_2.txt.gz", "*MDA_ctrl_3.txt.gz"],
                ["*MDA_treatment_1.txt.gz", "*MDA_treatment_2.txt.gz", "*MDA_treatment_3.txt.gz"],
                ens_to_sym,
            )
            sig_efna5_nc0 = _load_htseq_dir_contrast(
                juxt_geo_p11_dir / "GSE138622",
                ["*NC-Empty_1.txt.gz", "*NC-Empty_2.txt.gz", "*NC-Empty_3.txt.gz", "*NC-Empty_4.txt.gz"],
                ["*NC-0_1.txt.gz", "*NC-0_2.txt.gz", "*NC-0_3.txt.gz", "*NC-0_4.txt.gz"],
                ens_to_sym,
            )
            efna5_studies.extend([
                ("GSE138620_U3013", sig_efna5_u3013),
                ("GSE138620_MDA", sig_efna5_mda),
                ("GSE138622_NC0", sig_efna5_nc0),
            ])
        ligand_studies["EFNA5"] = efna5_studies
        ligand_studies["SEMA6D"] = [
            ("GSE226507_iMGL", sig_sema6d_226507),
        ]

    ligands = list(ligand_studies.keys())
    merged_by_lig: dict[str, dict[str, float]] = {}
    qc: dict[str, dict] = {}
    for lig, studies in ligand_studies.items():
        merged, corrs = _merge_consensus(studies)
        weight = single_study_weight if len(studies) == 1 else 1.0
        if weight != 1.0:
            merged = {g: v * weight for g, v in merged.items()}
        merged_by_lig[lig] = merged
        top_up = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:5]
        qc[lig] = {
            "n_studies": len(studies),
            "confidence_weight": round(weight, 4),
            "studies": [n for n, _ in studies],
            "n_genes": len(merged),
            "pairwise_pearson": corrs,
            "top5_up": [(g, round(v, 3)) for g, v in top_up],
        }

    all_genes = sorted({g for m in merged_by_lig.values() for g in m})
    kept_rows: list[tuple[str, list[float]]] = []
    for g in all_genes:
        vals = [merged_by_lig[lig].get(g, 0.0) for lig in ligands]
        if max(abs(v) for v in vals) >= MIN_KEEP_ABS:
            kept_rows.append((g, vals))

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(ligands)
        for g, vals in kept_rows:
            writer.writerow([g, *(f"{v:.6f}" for v in vals)])

    summary = {
        "n_genes": len(kept_rows),
        "ligands": ligands,
        "held_out_calibration_study": "GSE235637",
        "prune_noisy_efna5": prune_noisy_efna5,
        "single_study_weight": single_study_weight,
        "per_ligand_qc": qc,
    }
    if out_qc_json is not None:
        out_qc_json.parent.mkdir(parents=True, exist_ok=True)
        out_qc_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--juxt-geo-dir", type=Path, required=True)
    p.add_argument("--gse252953", type=Path, required=True)
    p.add_argument("--juxt-geo-p11-dir", type=Path, default=None)
    p.add_argument("--prune-noisy-efna5", action="store_true", help="Exclude noisy 30-min EFNA5 studies (GSE138620, GSE138622)")
    p.add_argument("--single-study-weight", type=float, default=1.0, help="Confidence weight applied to single-study ligands")
    p.add_argument("--out-tsv", type=Path, required=True)
    p.add_argument("--out-qc-json", type=Path, default=None)
    args = p.parse_args()
    summary = build_juxtasig(
        args.juxt_geo_dir,
        args.gse252953,
        args.out_tsv,
        args.out_qc_json,
        juxt_geo_p11_dir=args.juxt_geo_p11_dir,
        prune_noisy_efna5=args.prune_noisy_efna5,
        single_study_weight=args.single_study_weight,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

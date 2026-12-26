"""Modal CPU extractor for Phase 23 zero-fit ligand-induction priors (zero GPU).

Extracts two species-native (mouse & human) compact (L, C) ligand-induction priors:
  - 23a_cytokine_dict: median experimental delta_x[L] per cytokine from cached Zenodo 23896882
    immune cytokine dictionaries on Modal Volume `cell-replay-phase14-data:/corpora_14b/paired_{species}_14b.npz`.
  - 23b_nichenet_v2: NicheNet v2 `ligand_target_matrix_nsga2r_final{_mouse,}.rds` (Zenodo 7074291),
    MD5-verified, restricted to canonical ligands L x CytoSig cytokines C, with pre-registered
    zero-fit sign-gating (OmniPath Sig->GRN sign -> Cytokine Dictionary sign -> +1.0 fallback).

Usage (Modal profile ananimm052):
    Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
    $env:MODAL_PROFILE = 'ananimm052'
    modal run modal_apps/extract_phase23_priors.py `
      --mouse-npz <path/to/neural_response_phase16_mouse.npz> `
      --human-npz <path/to/neural_response_phase16_human.npz> `
      --priors-dir <path/to/omnipath_priors_dir> `
      --out-dir benchmarks/data/phase23_priors
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

APP_NAME = "cellduoreplay-phase23-priors"
DATA_VOL = modal.Volume.from_name("cell-replay-phase14-data", create_if_missing=False)

NICHENET_ZENODO = {
    "mouse": {
        "filename": "ligand_target_matrix_nsga2r_final_mouse.rds",
        "url": "https://zenodo.org/api/records/7074291/files/ligand_target_matrix_nsga2r_final_mouse.rds/content",
        "md5": "ac80d846fe0bfc4879a5b52ca85ffeb9",
    },
    "human": {
        "filename": "ligand_target_matrix_nsga2r_final.rds",
        "url": "https://zenodo.org/api/records/7074291/files/ligand_target_matrix_nsga2r_final.rds/content",
        "md5": "b09606b04b2d4490418d9028c0e58b9f",
    },
}

CYTOSIG_LIGAND_ALIASES: dict[str, tuple[str, ...]] = {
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

app = modal.App(APP_NAME)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("r-base-core")
    .pip_install("numpy==1.26.4", "requests==2.32.3")
)


def _file_hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def _download_verified(url: str, dst: Path, expected_md5: str) -> tuple[str, str]:
    import requests

    if dst.exists():
        got_md5, got_sha = _file_hashes(dst)
        if got_md5 == expected_md5:
            return got_md5, got_sha
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    got_md5, got_sha = _file_hashes(tmp)
    if got_md5 != expected_md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {dst.name}: expected {expected_md5}, got {got_md5}")
    tmp.replace(dst)
    return got_md5, got_sha


@app.function(
    image=cpu_image,
    volumes={"/data": DATA_VOL},
    timeout=900,
    memory=8192,
    cpu=2.0,
)
def extract_species_priors(
    species: str,
    base_genes: list[str],
    cytokines: list[str],
    ligand_symbols: list[str],
    omni_sign_matrix: list[list[float]],
    target_norm: float,
) -> dict:
    """Extract 23a (Cytokine Dictionary) and 23b (NicheNet v2) compact (L, C) matrices on Modal CPU."""
    import numpy as np

    if species not in ("mouse", "human"):
        raise ValueError(f"Unsupported species: {species!r}")

    n_lig = len(ligand_symbols)
    n_cyto = len(cytokines)
    lig_upper = [g.strip().upper() for g in ligand_symbols]
    base_upper = [g.strip().upper() for g in base_genes]
    base_gene_to_idx: dict[str, int] = {}
    for idx, g in enumerate(base_upper):
        base_gene_to_idx.setdefault(g, idx)

    # ------------------------------------------------------------------
    # 1. Arm 23a: Cytokine Dictionary (Zenodo 23896882 cached on Volume)
    # ------------------------------------------------------------------
    p14b_path = Path(f"/data/corpora_14b/paired_{species}_14b.npz")
    if not p14b_path.exists():
        raise RuntimeError(f"Missing cached Phase 14b corpus: {p14b_path}")
    _, p14b_sha = _file_hashes(p14b_path)

    with np.load(p14b_path, allow_pickle=False) as p14:
        delta_imm = np.asarray(p14["delta"], dtype=np.float32)  # [N_pairs, G_base]
        cyto_idx_imm = np.asarray(p14["cyto_idx"], dtype=np.int32)
        cell_types = [str(c) for c in p14["cell_types"]]

    if delta_imm.shape[1] != len(base_upper):
        raise RuntimeError(
            f"[{species}] paired_14b delta shape {delta_imm.shape} does not match base_genes ({len(base_upper)})"
        )
    if cyto_idx_imm.size == 0 or int(cyto_idx_imm.max()) >= n_cyto or int(cyto_idx_imm.min()) < 0:
        raise RuntimeError(f"[{species}] Invalid cyto_idx range in {p14b_path}")

    b_dict_raw = np.zeros((n_lig, n_cyto), dtype=np.float64)
    dict_pair_counts = np.zeros(n_cyto, dtype=np.int32)
    lig_base_idx = [base_gene_to_idx.get(g, -1) for g in lig_upper]
    valid_lig_pos = [i for i, bi in enumerate(lig_base_idx) if bi >= 0]
    valid_base_idx = [lig_base_idx[i] for i in valid_lig_pos]

    for c_i in range(n_cyto):
        rows = np.where(cyto_idx_imm == c_i)[0]
        dict_pair_counts[c_i] = int(rows.size)
        if rows.size == 0:
            continue
        sub = delta_imm[np.ix_(rows, valid_base_idx)]  # [n_rows, n_valid_lig]
        med = np.median(sub, axis=0).astype(np.float64)
        for p_idx, val in zip(valid_lig_pos, med.tolist()):
            b_dict_raw[p_idx, c_i] = val

    if not np.all(np.isfinite(b_dict_raw)):
        raise RuntimeError(f"[{species}] Non-finite values in 23a b_dict_raw")

    b_dict_scaled = np.zeros_like(b_dict_raw)
    for c_i in range(n_cyto):
        nrm = float(np.linalg.norm(b_dict_raw[:, c_i]))
        if nrm > 1e-12:
            b_dict_scaled[:, c_i] = b_dict_raw[:, c_i] * (target_norm / nrm)

    # ------------------------------------------------------------------
    # 2. Arm 23b: NicheNet v2 (Zenodo 7074291, MD5-verified)
    # ------------------------------------------------------------------
    nn_info = NICHENET_ZENODO[species]
    rds_path = Path("/data/nichenet_v2") / nn_info["filename"]
    nn_md5, nn_sha = _download_verified(nn_info["url"], rds_path, nn_info["md5"])
    DATA_VOL.commit()

    # Build list of uppercase symbols to request as columns from NicheNet RDS
    cyto_to_syms = [
        [s.upper() for s in CYTOSIG_LIGAND_ALIASES.get(c, (c.upper(),))]
        for c in cytokines
    ]
    req_cols = sorted({s for syms in cyto_to_syms for s in syms})

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rows_txt = td_p / "req_rows.txt"
        cols_txt = td_p / "req_cols.txt"
        out_tsv = td_p / "nn_sub.tsv"
        r_script = td_p / "extract.R"

        rows_txt.write_text("\n".join(lig_upper) + "\n", encoding="utf-8")
        cols_txt.write_text("\n".join(req_cols) + "\n", encoding="utf-8")
        r_script.write_text(
            """
args <- commandArgs(trailingOnly = TRUE)
rds_path <- args[1]
rows_path <- args[2]
cols_path <- args[3]
out_path <- args[4]

m <- readRDS(rds_path)
req_rows <- readLines(rows_path)
req_cols <- readLines(cols_path)

rn_up <- toupper(rownames(m))
cn_up <- toupper(colnames(m))

r_idx <- match(req_rows, rn_up)
c_idx <- match(req_cols, cn_up)

valid_r <- !is.na(r_idx)
valid_c <- !is.na(c_idx)

out <- matrix(0.0, nrow = length(req_rows), ncol = length(req_cols))
if (any(valid_r) && any(valid_c)) {
  out[valid_r, valid_c] <- as.matrix(m[r_idx[valid_r], c_idx[valid_c], drop = FALSE])
}
rownames(out) <- req_rows
colnames(out) <- req_cols

con <- file(out_path, "wt")
writeLines(paste(c("GENE", req_cols), collapse = "\\t"), con)
for (i in seq_len(nrow(out))) {
  writeLines(paste(c(req_rows[i], sprintf("%.10g", out[i, ])), collapse = "\\t"), con)
}
close(con)
cat(sprintf("NicheNet RDS dim: %d x %d; matched rows: %d/%d; matched cols: %d/%d\\n",
            nrow(m), ncol(m), sum(valid_r), length(req_rows), sum(valid_c), length(req_cols)))
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["Rscript", str(r_script), str(rds_path), str(rows_txt), str(cols_txt), str(out_tsv)],
            capture_output=True,
            text=True,
            check=True,
        )
        r_log = proc.stdout.strip()
        print(f"[{species}] {r_log}", flush=True)

        lines = out_tsv.read_text(encoding="utf-8").splitlines()
        hdr = lines[0].split("\t")[1:]
        col_map = {c: j for j, c in enumerate(hdr)}
        nn_sub = np.zeros((n_lig, len(hdr)), dtype=np.float64)
        for i, line in enumerate(lines[1:]):
            parts = line.split("\t")
            if parts[0] != lig_upper[i]:
                raise RuntimeError(f"Row mismatch in R output: {parts[0]} != {lig_upper[i]}")
            nn_sub[i, :] = [float(x) for x in parts[1:]]

    # Collapse subunit/isoform columns by averaging matched NicheNet columns
    b_nn_mag = np.zeros((n_lig, n_cyto), dtype=np.float64)
    nn_matched_cols = 0
    for c_i, syms in enumerate(cyto_to_syms):
        cols = [nn_sub[:, col_map[s]] for s in syms if s in col_map and np.any(nn_sub[:, col_map[s]] > 0.0)]
        if cols:
            b_nn_mag[:, c_i] = np.mean(cols, axis=0)
            nn_matched_cols += 1

    # Pre-registered zero-fit sign-gating:
    #   1. OmniPath Sig->GRN sign where |B_omni| > 1e-12
    #   2. Cytokine Dictionary sign where B_omni == 0 and |B_dict| > 1e-12
    #   3. +1.0 fallback where both are 0
    omni_mat = np.asarray(omni_sign_matrix, dtype=np.float64)
    if omni_mat.shape != (n_lig, n_cyto):
        raise RuntimeError(f"omni_sign_matrix shape mismatch: {omni_mat.shape} vs {(n_lig, n_cyto)}")

    b_nn_signed_raw = np.zeros_like(b_nn_mag)
    sign_src_counts = {"omnipath": 0, "cytokine_dict": 0, "positive_fallback": 0}
    nz_mask = b_nn_mag > 1e-12
    for i in range(n_lig):
        for c_i in range(n_cyto):
            if not nz_mask[i, c_i]:
                continue
            if abs(omni_mat[i, c_i]) > 1e-12:
                sgn = 1.0 if omni_mat[i, c_i] > 0.0 else -1.0
                sign_src_counts["omnipath"] += 1
            elif abs(b_dict_raw[i, c_i]) > 1e-12:
                sgn = 1.0 if b_dict_raw[i, c_i] > 0.0 else -1.0
                sign_src_counts["cytokine_dict"] += 1
            else:
                sgn = 1.0
                sign_src_counts["positive_fallback"] += 1
            b_nn_signed_raw[i, c_i] = sgn * b_nn_mag[i, c_i]

    b_nn_scaled = np.zeros_like(b_nn_signed_raw)
    for c_i in range(n_cyto):
        nrm = float(np.linalg.norm(b_nn_signed_raw[:, c_i]))
        if nrm > 1e-12:
            b_nn_scaled[:, c_i] = b_nn_signed_raw[:, c_i] * (target_norm / nrm)

    def _pack_npz(raw_mat: np.ndarray, scaled_mat: np.ndarray, source_meta: dict) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            ligand_symbols=np.asarray(lig_upper, dtype=str),
            cytokines=np.asarray(cytokines, dtype=str),
            ligand_induction_matrix=raw_mat.astype(np.float64),
            ligand_induction_matrix_scaled=scaled_mat.astype(np.float64),
            metadata=json.dumps(source_meta, sort_keys=True),
        )
        return buf.getvalue()

    def _audit_matrix(mat: np.ndarray) -> dict:
        nz = np.abs(mat) > 1e-12
        col_nz = np.any(nz, axis=0)
        omni_nz = np.abs(omni_mat) > 1e-12
        both_nz = nz & omni_nz
        sign_agree_omni = (
            float(np.mean(np.sign(mat[both_nz]) == np.sign(omni_mat[both_nz])))
            if np.any(both_nz)
            else None
        )
        return {
            "shape": list(mat.shape),
            "nonzero_cols": int(col_nz.sum()),
            "total_cols": int(mat.shape[1]),
            "nonzero_entries": int(nz.sum()),
            "pos_entries": int((mat > 1e-12).sum()),
            "neg_entries": int((mat < -1e-12).sum()),
            "overlap_with_22b_entries": int(both_nz.sum()),
            "sign_agreement_with_22b": sign_agree_omni,
        }

    meta_23a = {
        "arm": "23a_cytokine_dict",
        "species": species,
        "source": f"Zenodo 23896882 ({p14b_path.name})",
        "source_sha256": p14b_sha,
        "n_pairs": int(delta_imm.shape[0]),
        "n_cell_types": int(len(set(cell_types))),
        "target_norm_base": float(target_norm),
        "audit": _audit_matrix(b_dict_raw),
    }
    meta_23b = {
        "arm": "23b_nichenet_v2",
        "species": species,
        "source": f"Zenodo 7074291 ({nn_info['filename']})",
        "source_md5": nn_md5,
        "source_sha256": nn_sha,
        "r_log": r_log,
        "matched_cyto_cols": int(nn_matched_cols),
        "sign_source_counts": sign_src_counts,
        "target_norm_base": float(target_norm),
        "audit": _audit_matrix(b_nn_signed_raw),
    }

    return {
        "species": species,
        "23a_bytes": _pack_npz(b_dict_raw, b_dict_scaled, meta_23a),
        "23b_bytes": _pack_npz(b_nn_signed_raw, b_nn_scaled, meta_23b),
        "23a_meta": meta_23a,
        "23b_meta": meta_23b,
    }


@app.local_entrypoint()
def main(
    mouse_npz: str,
    human_npz: str,
    priors_dir: str,
    out_dir: str = "benchmarks/data/phase23_priors",
) -> None:
    import numpy as np

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from simulator.pairwise_cytosig import CytoSigPriors

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pdir = Path(priors_dir)
    manifest: dict = {}

    for species, npz_str in (("mouse", mouse_npz), ("human", human_npz)):
        npz_p = Path(npz_str)
        lr_p = pdir / f"omnipath_lr_{species}.tsv"
        sig_p = pdir / f"omnipath_sig_{species}.tsv"
        grn_p = pdir / f"omnipath_grn_{species}.tsv"

        with np.load(npz_p, allow_pickle=False) as z:
            base_genes = [str(g).strip() for g in z["genes"]]
        priors = CytoSigPriors.from_npz(
            base_genes, npz_p, lr_p, omnipath_sig_path=sig_p, omnipath_grn_path=grn_p
        )
        lig_idx = priors.ligand_induction_gene_idx
        omni_mat = priors.ligand_induction_matrix
        assert lig_idx is not None and omni_mat is not None
        ligand_symbols = [priors.genes[int(i)].strip().upper() for i in lig_idx.tolist()]

        resp_lig = priors.response_matrix[lig_idx]
        if priors.gene_confidence is not None:
            resp_lig = resp_lig * priors.gene_confidence[lig_idx][:, None]
        col_norms = np.linalg.norm(resp_lig, axis=0)
        nz = col_norms[col_norms > 1e-12]
        target_norm = float(np.median(nz)) if nz.size > 0 else 1.0

        print(
            f"[{species}] Dispatching Modal CPU extraction: {len(ligand_symbols)} ligands x {len(priors.cytokines)} cytokines (s_R={target_norm:.4f}) ...",
            flush=True,
        )
        res = extract_species_priors.remote(
            species=species,
            base_genes=base_genes,
            cytokines=list(priors.cytokines),
            ligand_symbols=ligand_symbols,
            omni_sign_matrix=omni_mat.tolist(),
            target_norm=target_norm,
        )

        manifest[species] = {}
        for arm_key, fname in (
            ("23a", f"ligand_induction_23a_cytokine_dict_{species}.npz"),
            ("23b", f"ligand_induction_23b_nichenet_v2_{species}.npz"),
        ):
            payload = res[f"{arm_key}_bytes"]
            dst = out_path / fname
            dst.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            meta = res[f"{arm_key}_meta"]
            meta["npz_filename"] = fname
            meta["npz_sha256"] = digest
            manifest[species][arm_key] = meta
            aud = meta["audit"]
            print(
                f"  [{species} {arm_key}] saved {dst} (sha={digest[:12]}..) | "
                f"cols={aud['nonzero_cols']}/{aud['total_cols']} | nz={aud['nonzero_entries']} "
                f"(+{aud['pos_entries']}/-{aud['neg_entries']}) | 22b_overlap={aud['overlap_with_22b_entries']} "
                f"sign_agree={aud['sign_agreement_with_22b']}",
                flush=True,
            )
            if arm_key == "23b":
                print(f"    sign_sources={meta['sign_source_counts']}", flush=True)

    man_path = out_path / "phase23_priors_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 23 priors manifest to {man_path}", flush=True)

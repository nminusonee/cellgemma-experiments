"""Download, SHA-256 verify, and preprocess Phase 20 external context-varying RNA-seq studies.

Fetches 3 disjoint Homo sapiens GEO bulk RNA-seq studies into
`benchmarks/data/phase20_context/` (gitignored via `benchmarks/data/`):
  1. GSE223987: cognate + antigen dose titration + both monocultures
     (arms: noTcells, Tcellsonly, noPeptide, 1ng, 10ng, 100ng)
  2. GSE314128: direct contact vs transwell + monolayer
     (arms: monolayer, transwell, direct)
  3. GSE186650: matched CD14+ monocyte slice across 6 HEK constructs
     (arms: CD14p.cult.alone, CD14p.TW.coculture.HEK, CD14p.coculture.HEK)

Outputs:
  - GSE223987.npz, GSE314128.npz, GSE186650.npz
    each containing: genes (<U), expr (float32[N, G]), sample_id (<U), arm (<U), condition (<U)
  - manifest.json with SHA-256 hashes of all downloaded files and per-arm sample counts.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import http.client
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable, IO

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FORBIDDEN_STUDIES: frozenset[str] = frozenset(
    {"GSE264477", "GSE168405", "GSE359667", "GSE264276"}
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "data" / "phase20_context"
DEFAULT_ENS_TO_SYM = Path(
    (os.environ.get("CELLDUOREPLAY_ENS_TO_SYM") or os.environ.get("CELL_REPLAY_ENS_TO_SYM", str(DEFAULT_OUT_DIR / "ens_to_sym.json")))
)

STUDY_URLS: dict[str, dict[str, str]] = {
    "GSE223987": {
        "matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223987/suppl/GSE223987_Delacher-RNA-Seq2021-MRC5_Seq-RawCounts.table.csv.gz",
        "series_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223987/matrix/GSE223987_series_matrix.txt.gz",
    },
    "GSE314128": {
        "matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE314nnn/GSE314128/suppl/GSE314128_counts.csv.gz",
        "series_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE314nnn/GSE314128/matrix/GSE314128_series_matrix.txt.gz",
    },
    "GSE186650": {
        "matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186650/suppl/GSE186650_Genes_count_table.tsv.gz",
        "series_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/GSE186650/matrix/GSE186650_series_matrix.txt.gz",
    },
}

PINNED_SHA256: dict[str, str] = {
    "GSE223987_Delacher-RNA-Seq2021-MRC5_Seq-RawCounts.table.csv.gz": "a860580ce9d1c20d4773a2f775fef28a7bdd9e7ab2203f2d127899613f47f0c5",
    "GSE223987_series_matrix.txt.gz": "2f405ddb496eb6b3178cd68368ada549cfd278364c4ab2889ce049955ba13ef9",
    "GSE314128_counts.csv.gz": "072364a48775abfc4e9edbf759a8d07d6f78171284b2fe0f613394531cc0acf6",
    "GSE314128_series_matrix.txt.gz": "0d2742adcce4a44c00de09a301d1070c15f111ab00b8608072adf8c5926b7f2c",
    "GSE186650_Genes_count_table.tsv.gz": "b5c3eee7568c4f4e07bd6bfcee1293fbc13f6b6633b16bc8eafbb2365491c179",
    "GSE186650_series_matrix.txt.gz": "8fb3cbe69afd7cc6be5e1f1773b691ee07907ca5cf62f1b56afa1b96b3ff73b8",
}


def assert_not_forbidden(text: str) -> None:
    """Raise ValueError if text references any forbidden benchmark study accession."""
    upper = str(text).upper()
    for bad in sorted(FORBIDDEN_STUDIES):
        if bad in upper:
            raise ValueError(
                f"ZERO-LEAKAGE GUARD: forbidden study '{bad}' encountered in '{text}'"
            )


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_needed(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    max_attempts: int = 3,
) -> dict[str, str | int]:
    """Download URL to dest if missing, empty, or SHA-256 mismatched, and verify SHA-256."""
    assert_not_forbidden(url)
    assert_not_forbidden(str(dest))
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    expected = (expected_sha256 or PINNED_SHA256.get(dest.name) or "").strip().lower()
    if not expected:
        raise ValueError(f"No pinned SHA-256 digest available for '{dest.name}'")

    dest.parent.mkdir(parents=True, exist_ok=True)
    source = "existing"
    need_download = True
    actual_sha256 = ""
    if dest.exists() and dest.stat().st_size > 0:
        actual_sha256 = sha256_file(dest).lower()
        if actual_sha256 == expected:
            need_download = False
        else:
            print(
                f"[WARN] Cached {dest.name} SHA-256 mismatch "
                f"(expected {expected}, got {actual_sha256}); re-downloading.",
                file=sys.stderr,
                flush=True,
            )

    if need_download:
        for attempt in range(1, max_attempts + 1):
            req = urllib.request.Request(url, headers={"User-Agent": "CellduoReplay-phase20/1.0"})
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                    out.flush()
                    os.fsync(out.fileno())
                actual_sha256 = sha256_file(tmp).lower()
                if actual_sha256 != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for downloaded {dest.name}: "
                        f"expected {expected}, got {actual_sha256}"
                    )
                os.replace(tmp, dest)
                source = f"downloaded:{url}"
                break
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead):
                if attempt >= max_attempts:
                    raise
                time.sleep(2 ** (attempt - 1))
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    return {
        "filename": dest.name,
        "url": url,
        "size_bytes": dest.stat().st_size,
        "sha256": actual_sha256,
        "source": source,
    }


def load_ens_to_sym(path: Path) -> dict[str, str]:
    """Load Ensembl-to-HGNC symbol map and uppercase target symbols."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k).strip().split(".")[0]: str(v).strip().upper() for k, v in raw.items() if str(v).strip()}


def parse_series_matrix(series_gz: Path) -> list[dict[str, str]]:
    """Parse per-sample metadata records from a GEO series_matrix.txt.gz file."""
    assert_not_forbidden(str(series_gz))
    rows_by_key: dict[str, list[list[str]]] = {}
    series_accessions: list[str] = []
    with gzip.open(series_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Series_"):
                assert_not_forbidden(line)
                if line.startswith("!Series_geo_accession"):
                    parts = line.rstrip("\r\n").split("\t")
                    series_accessions.extend(
                        v.strip('"').strip() for v in parts[1:] if v.strip('"').strip()
                    )
            elif line.startswith("!Sample_"):
                assert_not_forbidden(line)
                parts = line.rstrip("\r\n").split("\t")
                key = parts[0]
                vals = [v.strip('"') for v in parts[1:]]
                rows_by_key.setdefault(key, []).append(vals)

    if not series_accessions:
        raise ValueError(f"Missing !Series_geo_accession in {series_gz}")

    titles = rows_by_key.get("!Sample_title", [[]])[0]
    gsms = rows_by_key.get("!Sample_geo_accession", [[]])[0]
    n = max(len(titles), len(gsms))
    records: list[dict[str, str]] = []
    for i in range(n):
        rec: dict[str, str] = {
            "title": titles[i] if i < len(titles) else "",
            "geo_accession": gsms[i] if i < len(gsms) else "",
        }
        for char_row in rows_by_key.get("!Sample_characteristics_ch1", []):
            if i < len(char_row) and ":" in char_row[i]:
                ck, cv = char_row[i].split(":", 1)
                rec[ck.strip().lower()] = cv.strip()
        for desc_idx, desc_row in enumerate(rows_by_key.get("!Sample_description", [])):
            if i < len(desc_row) and desc_row[i]:
                rec[f"description_{desc_idx}"] = desc_row[i]
        records.append(rec)
    return records


def counts_to_log1p_cpm(
    sym_counts: dict[str, np.ndarray],
    n_samples: int,
) -> tuple[list[str], np.ndarray]:
    """Normalize symbol-summed counts (G x N) to float32 log1p(CPM) (N x G)."""
    genes = sorted(sym_counts.keys())
    if len(genes) < 5000:
        raise ValueError(f"Unexpectedly small mapped gene count: {len(genes)}")
    mat_ng = np.stack([sym_counts[g] for g in genes], axis=1)  # (N, G)
    if mat_ng.shape != (n_samples, len(genes)):
        raise ValueError(f"Shape mismatch: {mat_ng.shape} vs expected ({n_samples}, {len(genes)})")
    if not np.all(np.isfinite(mat_ng)):
        raise ValueError("Non-finite values in raw count matrix")
    if np.any(mat_ng < 0.0):
        raise ValueError("Negative counts encountered before log1p(CPM)")

    pos_counts = np.where(mat_ng > 0.0, mat_ng, 0.0)
    totals = pos_counts.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("Zero or non-positive total positive count in a sample")
    log_cpm = np.log1p(mat_ng / totals * 1e6).astype(np.float32)
    if not np.all(np.isfinite(log_cpm)):
        raise ValueError("Non-finite values after log1p(CPM)")
    return genes, log_cpm


def _accumulate_symbol_counts(
    sym_counts: dict[str, np.ndarray],
    raw_id: str,
    vals: np.ndarray,
    ens_to_sym: dict[str, str],
) -> None:
    """Resolve gene symbol (via HGNC or Ensembl map) and accumulate duplicate counts."""
    token = raw_id.strip().strip('"')
    if not token:
        return
    if token.upper().startswith("ENSG"):
        sym = ens_to_sym.get(token.split(".")[0], "")
    else:
        sym = token.upper()
    if not sym or sym in {"NA", "NAN", "NONE", "-"} or sym.startswith("ENSG"):
        return
    if sym in sym_counts:
        sym_counts[sym] += vals
    else:
        sym_counts[sym] = vals


def _atomic_write(
    dest: Path,
    writer: Callable[[IO[Any]], None],
    *,
    mode: str = "wb",
    encoding: str | None = None,
) -> None:
    """Atomically write to dest via a temp file in the same directory and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode,
            encoding=encoding,
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _save_study_npz(
    out_path: Path,
    genes: list[str],
    expr: np.ndarray,
    sample_ids: list[str],
    arms: list[str],
    conditions: list[str],
) -> dict[str, object]:
    """Validate arrays, atomically save standard .npz, and return summary metadata."""
    n = len(sample_ids)
    if expr.dtype != np.float32:
        raise ValueError(f"Expected float32 expr dtype for {out_path.name}, got {expr.dtype}")
    if expr.shape != (n, len(genes)):
        raise ValueError(
            f"Expected expr shape ({n}, {len(genes)}) for {out_path.name}, got {expr.shape}"
        )
    if len(arms) != n or len(conditions) != n:
        raise ValueError(
            f"Metadata length mismatch for {out_path.name}: "
            f"n={n}, len(arms)={len(arms)}, len(conditions)={len(conditions)}"
        )
    if not np.all(np.isfinite(expr)):
        raise ValueError(f"Non-finite values in expr for {out_path.name}")

    _atomic_write(
        out_path,
        lambda fh: np.savez(
            fh,
            genes=np.asarray(genes, dtype=str),
            expr=expr,
            sample_id=np.asarray(sample_ids, dtype=str),
            arm=np.asarray(arms, dtype=str),
            condition=np.asarray(conditions, dtype=str),
        ),
    )

    arm_counts = dict(sorted(Counter(arms).items()))
    cond_counts = dict(sorted(Counter(conditions).items()))
    return {
        "npz_file": out_path.name,
        "npz_sha256": sha256_file(out_path),
        "n_samples": n,
        "n_genes": len(genes),
        "arm_counts": arm_counts,
        "condition_counts": cond_counts,
    }


def process_gse223987(
    matrix_gz: Path,
    series_gz: Path,
    ens_to_sym: dict[str, str],
    out_npz: Path,
) -> dict[str, object]:
    """Preprocess GSE223987 (MRC-5 + T-cell cognate/dose-titration + monocultures)."""
    assert_not_forbidden("GSE223987")
    records = parse_series_matrix(series_gz)
    meta_by_desc = {r.get("description_0", ""): r for r in records if r.get("description_0")}
    treatment_to_arm = {
        "noTcells": ("noTcells", "MRC5_monoculture"),
        "Tcellsonly": ("Tcellsonly", "Tcell_monoculture"),
        "noPeptide": ("noPeptide", "non_cognate_noPeptide"),
        "1ngPeptide": ("1ng", "cognate_1ngPeptide"),
        "10ngPeptide": ("10ng", "cognate_10ngPeptide"),
        "100ngPeptide": ("100ng", "cognate_100ngPeptide"),
    }

    with gzip.open(matrix_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        sample_ids = header[2:]
        arms: list[str] = []
        conditions: list[str] = []
        for sid in sample_ids:
            rec = meta_by_desc.get(sid)
            if rec is None:
                raise ValueError(f"GSE223987 sample '{sid}' missing from series matrix")
            trt = rec.get("treatment", "")
            if trt not in treatment_to_arm:
                raise ValueError(f"GSE223987 unexpected treatment '{trt}' for '{sid}'")
            arm, cond = treatment_to_arm[trt]
            arms.append(arm)
            conditions.append(cond)

        sym_counts: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            eid, sym = row[0].strip(), row[1].strip()
            raw_id = sym if sym and sym.upper() not in {"NA", "NAN"} else eid
            vals = np.asarray([float(v) for v in row[2:]], dtype=np.float64)
            _accumulate_symbol_counts(sym_counts, raw_id, vals, ens_to_sym)

    genes, expr = counts_to_log1p_cpm(sym_counts, len(sample_ids))
    return _save_study_npz(out_npz, genes, expr, sample_ids, arms, conditions)


def process_gse314128(
    matrix_gz: Path,
    series_gz: Path,
    ens_to_sym: dict[str, str],
    out_npz: Path,
) -> dict[str, object]:
    """Preprocess GSE314128 (endothelial monolayer, transwell, direct co-culture)."""
    assert_not_forbidden("GSE314128")
    records = parse_series_matrix(series_gz)
    meta_by_lib: dict[str, dict[str, str]] = {}
    for rec in records:
        desc = rec.get("description_0", "")
        if desc.startswith("Library name:"):
            lib = desc.split(":", 1)[1].strip()
            meta_by_lib[lib] = rec

    treatment_to_arm = {
        "Monolayer": ("monolayer", "Monolayer"),
        "No-contact Coculture": ("transwell", "No-contact Coculture"),
        "Contact Coculture": ("direct", "Contact Coculture"),
    }

    with gzip.open(matrix_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip().strip('"') for h in next(reader)]
        sample_ids = header[1:]
        arms: list[str] = []
        conditions: list[str] = []
        for sid in sample_ids:
            rec = meta_by_lib.get(sid)
            if rec is None:
                raise ValueError(f"GSE314128 sample '{sid}' missing from series matrix")
            trt = rec.get("treatment", "")
            if trt not in treatment_to_arm:
                raise ValueError(f"GSE314128 unexpected treatment '{trt}' for '{sid}'")
            arm, cond = treatment_to_arm[trt]
            arms.append(arm)
            conditions.append(cond)

        sym_counts: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            vals = np.asarray([float(v) for v in row[1:]], dtype=np.float64)
            _accumulate_symbol_counts(sym_counts, row[0], vals, ens_to_sym)

    genes, expr = counts_to_log1p_cpm(sym_counts, len(sample_ids))
    return _save_study_npz(out_npz, genes, expr, sample_ids, arms, conditions)


def process_gse186650(
    matrix_gz: Path,
    series_gz: Path,
    ens_to_sym: dict[str, str],
    out_npz: Path,
) -> dict[str, object]:
    """Preprocess matched CD14+ monocyte slice of GSE186650 (alone, TW HEK, direct HEK)."""
    assert_not_forbidden("GSE186650")
    records = parse_series_matrix(series_gz)
    known_titles = {r["title"].replace("#", ".") for r in records if r.get("title")}

    with gzip.open(matrix_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = [h.strip() for h in next(reader)]
        cols = header[1:]

        # Discover the 6 constructs present in CD14p.TW.coculture.HEK.<construct>.<rep>
        tw_prefix = "CD14p.TW.coculture.HEK."
        direct_prefix = "CD14p.coculture.HEK."
        alone_prefix = "CD14p.cult.alone."

        tw_constructs: set[str] = set()
        for col in cols:
            if col.startswith(tw_prefix):
                construct = col[len(tw_prefix):].rsplit(".", 1)[0]
                tw_constructs.add(construct)
        if len(tw_constructs) != 6:
            raise ValueError(f"Expected 6 HEK constructs in TW arm, found {sorted(tw_constructs)}")

        keep_indices: list[int] = []
        sample_ids: list[str] = []
        arms: list[str] = []
        conditions: list[str] = []

        for col_idx, col in enumerate(cols):
            arm = ""
            cond = ""
            if col.startswith(alone_prefix):
                arm = "CD14p.cult.alone"
                cond = "cult.alone"
            elif col.startswith(tw_prefix):
                construct = col[len(tw_prefix):].rsplit(".", 1)[0]
                if construct in tw_constructs:
                    arm = "CD14p.TW.coculture.HEK"
                    cond = f"HEK.{construct}"
            elif col.startswith(direct_prefix):
                construct = col[len(direct_prefix):].rsplit(".", 1)[0]
                if construct in tw_constructs:
                    arm = "CD14p.coculture.HEK"
                    cond = f"HEK.{construct}"

            if arm:
                if col not in known_titles:
                    raise ValueError(f"GSE186650 column '{col}' missing from series matrix titles")
                keep_indices.append(col_idx + 1)
                sample_ids.append(col)
                arms.append(arm)
                conditions.append(cond)

        sym_counts: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            vals = np.asarray([float(row[i]) for i in keep_indices], dtype=np.float64)
            _accumulate_symbol_counts(sym_counts, row[0], vals, ens_to_sym)

    genes, expr = counts_to_log1p_cpm(sym_counts, len(sample_ids))
    return _save_study_npz(out_npz, genes, expr, sample_ids, arms, conditions)


def verify_npz(npz_path: Path) -> dict[str, object]:
    """Load saved .npz and verify required keys, dtypes, shapes, and finiteness."""
    required = {"genes", "expr", "sample_id", "arm", "condition"}
    with np.load(npz_path, allow_pickle=False) as data:
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{npz_path.name} missing keys: {sorted(missing)}")
        genes = data["genes"]
        expr = data["expr"]
        sample_id = data["sample_id"]
        arm = data["arm"]
        condition = data["condition"]
        if expr.dtype != np.float32:
            raise ValueError(f"{npz_path.name} invalid expr dtype={expr.dtype}")
        if expr.ndim != 2:
            raise ValueError(f"{npz_path.name} expected 2D expr, got shape={expr.shape}")
        n, g = expr.shape
        for name, arr, expected_len in (
            ("genes", genes, g),
            ("sample_id", sample_id, n),
            ("arm", arm, n),
            ("condition", condition, n),
        ):
            if arr.dtype.kind != "U":
                raise ValueError(f"{npz_path.name} invalid {name} dtype={arr.dtype}")
            if arr.shape != (expected_len,):
                raise ValueError(
                    f"{npz_path.name} invalid {name} shape={arr.shape}, expected ({expected_len},)"
                )
        if np.isnan(expr).any():
            raise ValueError(f"NaN found in {npz_path.name}")
        if not np.isfinite(expr).all():
            raise ValueError(f"Non-finite values in {npz_path.name}")
        return {
            "n_samples": int(n),
            "n_genes": int(g),
            "min": float(expr.min()),
            "max": float(expr.max()),
            "arm_counts": dict(sorted(Counter(arm.tolist()).items())),
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ens-to-sym", type=Path, default=DEFAULT_ENS_TO_SYM)
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    raw_dir = out_dir / "raw"
    assert_not_forbidden(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    ens_to_sym = load_ens_to_sym(args.ens_to_sym)

    processors = {
        "GSE223987": process_gse223987,
        "GSE314128": process_gse314128,
        "GSE186650": process_gse186650,
    }

    manifest: dict[str, object] = {
        "forbidden_studies": sorted(FORBIDDEN_STUDIES),
        "out_dir": str(out_dir),
        "ens_to_sym_path": str(args.ens_to_sym),
        "ens_to_sym_sha256": sha256_file(args.ens_to_sym),
        "studies": {},
    }

    for gse, urls in STUDY_URLS.items():
        assert_not_forbidden(gse)
        downloads = {}
        for kind, url in urls.items():
            dest = raw_dir / url.rsplit("/", 1)[-1]
            downloads[kind] = download_if_needed(
                url, dest, expected_sha256=PINNED_SHA256.get(dest.name)
            )

        matrix_gz = raw_dir / urls["matrix"].rsplit("/", 1)[-1]
        series_gz = raw_dir / urls["series_matrix"].rsplit("/", 1)[-1]
        out_npz = out_dir / f"{gse}.npz"

        study_meta = processors[gse](matrix_gz, series_gz, ens_to_sym, out_npz)
        verified = verify_npz(out_npz)
        study_meta["downloads"] = downloads
        study_meta["verified"] = verified
        manifest["studies"][gse] = study_meta
        print(
            f"[{gse}] samples={verified['n_samples']}, genes={verified['n_genes']}, "
            f"range=[{verified['min']:.3f}, {verified['max']:.3f}], arms={verified['arm_counts']}",
            flush=True,
        )

    manifest_path = out_dir / "manifest.json"
    _atomic_write(
        manifest_path,
        lambda fh: fh.write(json.dumps(manifest, indent=2)),
        mode="w",
        encoding="utf-8",
    )
    print(f"Wrote manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

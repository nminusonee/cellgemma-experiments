"""Build a disjoint multi-study external bulk RNA-seq co-culture corpus (Phase 18 Step 18.1).

Fetches (or verifies local cached copies), SHA-256 verifies, symbol-maps, and transforms
to log1p(CPM) a multi-study 2-population co-culture corpus strictly disjoint from all
benchmark studies (FORBIDDEN_STUDIES = {"GSE264477", "GSE168405", "GSE359667", "GSE264276"}).

Included external studies (all with monoculture baselines for BOTH populations + sorted/transwell outcomes):
  - GSE228094 (Human: iPSC adipocytes + M1/M2 macrophages, 2d transwell, STAR raw counts)
  - GSE326562 (Human: endometrial epithelial organoids + primary stromal / ICE7, raw counts)
  - GSE313826 (Human: PDAC patient-derived organoids + autologous CAFs, FACS-sorted Matrigel, counts)
  - GSE186235 (Human: LUAD HCC827 + NFs/TAFs/TCFs primary fibroblasts, MACS-sorted, TPM->CPM)
  - GSE278522 (Human: blood basophils + Tregs, 18h FACS-sorted vehicle arm, raw counts)
  - GSE298358 (Human: Gb7 glioblastoma stem cells + HUVEC endothelial, 48h FACS-sorted, TPM->CPM)

Outputs under benchmarks/data/external_coculture_phase18/:
  - external_coculture_phase18.npz (genes, x_recv_t0, x_snd_t0, x_recv_out, arm_id, study_id, ...)
  - manifest.json (SHA-256 hashes of every raw file, study metadata, pair counts, external corpus notes)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.diagnostics import transform_log1p
from benchmarks.validate_partner_specificity import GSE228094_ARMS, load_gse228094_log_cpm

FORBIDDEN_STUDIES: frozenset[str] = frozenset(
    {"GSE264477", "GSE168405", "GSE359667", "GSE264276"}
)
DEFAULT_STUDIES: tuple[str, ...] = (
    "GSE228094",
    "GSE326562",
    "GSE313826",
    "GSE186235",
    "GSE278522",
    "GSE298358",
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "data" / "external_coculture_phase18"
DEFAULT_MODAL_VOLUME = "cell-replay-phase18-data"
DEFAULT_MODAL_PROFILE = "ananimm052"

# Optional read-only local caches via environment variables (used if present, else fetched from GEO)
KNOWN_GSE228094_CACHE = Path(
    (os.environ.get("CELLDUOREPLAY_GSE228094_CACHE") or os.environ.get("CELL_REPLAY_GSE228094_CACHE", str(DEFAULT_OUT_DIR / "cache" / "GSE228094")))
)
KNOWN_GSE129486_CACHE = Path(
    (os.environ.get("CELLDUOREPLAY_GSE129486_CACHE") or os.environ.get("CELL_REPLAY_GSE129486_CACHE", str(DEFAULT_OUT_DIR / "cache" / "GSE129486")))
)


@dataclass(frozen=True)
class CoCulturePairSpec:
    arm_id: str
    donor_id: str
    recv_pop: str
    snd_pop: str
    recv_t0_samples: tuple[str, ...]
    snd_t0_samples: tuple[str, ...]
    recv_out_sample: str
    assay_format: str


def assert_not_forbidden(text: str) -> None:
    """Raise ValueError if text references any forbidden benchmark study accession."""
    upper = str(text).upper()
    for bad in sorted(FORBIDDEN_STUDIES):
        if bad in upper:
            raise ValueError(
                f"ZERO-LEAKAGE GUARD: forbidden study '{bad}' encountered in '{text}'"
            )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gse_prefix(acc: str) -> str:
    assert_not_forbidden(acc)
    num = acc[3:]
    return "GSEnnn" if len(num) <= 3 else f"GSE{num[:-3]}nnn"


def _fetch_or_copy(
    url: str,
    dest: Path,
    local_cache_candidates: tuple[Path, ...] = (),
) -> dict[str, str | int]:
    """Ensure dest exists by copying from local cache or downloading from GEO, and return SHA-256 metadata."""
    assert_not_forbidden(url)
    assert_not_forbidden(str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = "existing"
    if not dest.exists() or dest.stat().st_size == 0:
        copied = False
        for cand in local_cache_candidates:
            assert_not_forbidden(str(cand))
            if cand.exists() and cand.is_file() and cand.stat().st_size > 0:
                shutil.copy2(cand, dest)
                source = f"local_cache:{cand}"
                copied = True
                break
        if not copied:
            req = urllib.request.Request(url, headers={"User-Agent": "CellduoReplay-phase18/1.0"})
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dest)
            source = f"downloaded:{url}"
    digest = sha256_file(dest)
    return {
        "filename": dest.name,
        "url": url,
        "size_bytes": dest.stat().st_size,
        "sha256": digest,
        "source": source,
    }


def _norm_abundance_to_log1p_cpm(raw_by_sym: dict[str, np.ndarray], units: str) -> tuple[list[str], np.ndarray]:
    """Convert symbol-summed (G, S) matrix to (S, G) log1p(CPM)."""
    genes = sorted(raw_by_sym.keys())
    if len(genes) < 5000:
        raise ValueError(f"Unexpectedly small mapped gene count: {len(genes)}")
    mat_sg = np.stack([raw_by_sym[g] for g in genes], axis=1)  # (S, G)
    if not np.all(np.isfinite(mat_sg)):
        raise ValueError("Non-finite values in raw expression matrix")
    if np.any(mat_sg < 0.0):
        raise ValueError("Negative expression values encountered before log1p(CPM)")
    if units in ("counts", "tpm"):
        # For both raw counts and TPMs, library-normalizing each sample to 1e6 yields CPM/TPM
        log_cpm = transform_log1p(mat_sg, "counts")
    else:
        raise ValueError(f"Unsupported expression units: {units!r}")
    if not np.all(np.isfinite(log_cpm)):
        raise ValueError("Non-finite values after log1p(CPM) transform")
    return genes, log_cpm


def _parse_gse326562(counts_gz: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Parse GSE326562 HTSeq raw counts (gene_id, gene_name, samples...)."""
    assert_not_forbidden(str(counts_gz))
    with gzip.open(counts_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = [h.strip() for h in next(reader)]
        sample_ids = header[2:]
        sym_counts: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            sym = row[1].strip().upper()
            if not sym or sym.startswith(("ENSG", "NA")):
                continue
            vals = np.asarray([float(v) for v in row[2:]], dtype=np.float64)
            if sym in sym_counts:
                sym_counts[sym] += vals
            else:
                sym_counts[sym] = vals
    genes, log_cpm = _norm_abundance_to_log1p_cpm(sym_counts, "counts")
    return genes, dict(zip(sample_ids, log_cpm))


def _parse_gse313826(counts_csv_gz: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Parse GSE313826 Salmon gene counts (skips title banner row 0)."""
    assert_not_forbidden(str(counts_csv_gz))
    with gzip.open(counts_csv_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        first = next(reader)
        header = next(reader) if len(first) <= 2 else first
        header = [h.strip() for h in header]
        sample_ids = header[1:]
        sym_counts: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            sym = row[0].strip().upper()
            if not sym:
                continue
            vals = np.asarray([float(v) for v in row[1:]], dtype=np.float64)
            if sym in sym_counts:
                sym_counts[sym] += vals
            else:
                sym_counts[sym] = vals
    genes, log_cpm = _norm_abundance_to_log1p_cpm(sym_counts, "counts")
    return genes, dict(zip(sample_ids, log_cpm))


def _parse_gse186235(tpm_csv_gz: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Parse GSE186235 Salmon TPM table and re-normalize to exact 1e6 CPM before log1p."""
    assert_not_forbidden(str(tpm_csv_gz))
    with gzip.open(tpm_csv_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        sample_ids = header[1:]
        sym_tpms: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            sym = row[0].strip().upper()
            if not sym:
                continue
            vals = np.asarray([float(v) for v in row[1:]], dtype=np.float64)
            if sym in sym_tpms:
                sym_tpms[sym] += vals
            else:
                sym_tpms[sym] = vals
    genes, log_cpm = _norm_abundance_to_log1p_cpm(sym_tpms, "tpm")
    return genes, dict(zip(sample_ids, log_cpm))


def _parse_gse278522(
    baso_gz: Path,
    treg_gz: Path,
    ens_to_sym: dict[str, str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Parse GSE278522 basophil + Treg Ensembl raw counts, map to HGNC, transform to log1p(CPM)."""
    assert_not_forbidden(str(baso_gz))
    assert_not_forbidden(str(treg_gz))
    sym_counts: dict[str, np.ndarray] = {}
    sample_ids: list[str] = []

    def _read_table(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            hdr = [c.strip() for c in fh.readline().rstrip("\r\n").split("\t")]
            sids = hdr[1:]
            tbl: dict[str, np.ndarray] = {}
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) != len(sids) + 1:
                    continue
                eid = parts[0].strip().split(".")[0]
                sym = ens_to_sym.get(eid)
                if not sym:
                    continue
                sym = sym.strip().upper()
                vals = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
                if sym in tbl:
                    tbl[sym] += vals
                else:
                    tbl[sym] = vals
            return sids, tbl

    b_sids, b_tbl = _read_table(baso_gz)
    t_sids, t_tbl = _read_table(treg_gz)
    common_syms = sorted(set(b_tbl.keys()) & set(t_tbl.keys()))
    sample_ids = b_sids + t_sids
    for sym in common_syms:
        sym_counts[sym] = np.concatenate([b_tbl[sym], t_tbl[sym]], axis=0)
    genes, log_cpm = _norm_abundance_to_log1p_cpm(sym_counts, "counts")
    return genes, dict(zip(sample_ids, log_cpm))


def _parse_gse298358(tpm_txt_gz: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Parse GSE298358 TPM table and re-normalize to 1e6 CPM before log1p."""
    assert_not_forbidden(str(tpm_txt_gz))
    with gzip.open(tpm_txt_gz, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = [h.strip() for h in next(reader)]
        sample_ids = header[3:]
        sym_tpms: dict[str, np.ndarray] = {}
        for row in reader:
            if len(row) != len(header):
                continue
            sym = row[1].strip().strip("'").strip('"').upper()
            if not sym:
                continue
            vals = np.asarray([float(v) for v in row[3:]], dtype=np.float64)
            if sym in sym_tpms:
                sym_tpms[sym] += vals
            else:
                sym_tpms[sym] = vals
    genes, log_cpm = _norm_abundance_to_log1p_cpm(sym_tpms, "tpm")
    return genes, dict(zip(sample_ids, log_cpm))


def _pairs_gse228094() -> list[CoCulturePairSpec]:
    a_ctrl = GSE228094_ARMS["Acontrol"]
    m1_ctrl = GSE228094_ARMS["M1control"]
    m2_ctrl = GSE228094_ARMS["M2control"]
    pairs: list[CoCulturePairSpec] = []
    for arm, recv_p, snd_p, recv_s, snd_s in (
        ("ACoM1", "Adipocyte", "M1_Macrophage", a_ctrl, m1_ctrl),
        ("ACoM2", "Adipocyte", "M2_Macrophage", a_ctrl, m2_ctrl),
        ("M1CoA", "M1_Macrophage", "Adipocyte", m1_ctrl, a_ctrl),
        ("M2CoA", "M2_Macrophage", "Adipocyte", m2_ctrl, a_ctrl),
    ):
        for sid in GSE228094_ARMS[arm]:
            pairs.append(
                CoCulturePairSpec(
                    arm_id=arm,
                    donor_id="WTC11",
                    recv_pop=recv_p,
                    snd_pop=snd_p,
                    recv_t0_samples=recv_s,
                    snd_t0_samples=snd_s,
                    recv_out_sample=sid,
                    assay_format="transwell_48h",
                )
            )
    return pairs


def _pairs_gse326562() -> list[CoCulturePairSpec]:
    pairs: list[CoCulturePairSpec] = []
    # Complete donor biopsies having all 3 monocultures (ORG, ESTROMA, ICE7) + both co-cultures
    for donor in ("BT2", "BT7", "BT8", "BT9", "BT12"):
        pairs.extend([
            CoCulturePairSpec(
                arm_id="ORG_Co_ESTROMA",
                donor_id=donor,
                recv_pop="Endometrial_Organoid",
                snd_pop="Primary_Stromal",
                recv_t0_samples=(f"{donor}-ORG",),
                snd_t0_samples=(f"{donor}-ESTROMA",),
                recv_out_sample=f"{donor}-ORGCo2",
                assay_format="direct_organoid_coculture",
            ),
            CoCulturePairSpec(
                arm_id="ESTROMA_Co_ORG",
                donor_id=donor,
                recv_pop="Primary_Stromal",
                snd_pop="Endometrial_Organoid",
                recv_t0_samples=(f"{donor}-ESTROMA",),
                snd_t0_samples=(f"{donor}-ORG",),
                recv_out_sample=f"{donor}-ESTROMACo2",
                assay_format="direct_organoid_coculture",
            ),
            CoCulturePairSpec(
                arm_id="ORG_Co_ICE7",
                donor_id=donor,
                recv_pop="Endometrial_Organoid",
                snd_pop="ICE7_Stromal",
                recv_t0_samples=(f"{donor}-ORG",),
                snd_t0_samples=(f"{donor}-ICE7",),
                recv_out_sample=f"{donor}-ORGCo1",
                assay_format="direct_organoid_coculture",
            ),
            CoCulturePairSpec(
                arm_id="ICE7_Co_ORG",
                donor_id=donor,
                recv_pop="ICE7_Stromal",
                snd_pop="Endometrial_Organoid",
                recv_t0_samples=(f"{donor}-ICE7",),
                snd_t0_samples=(f"{donor}-ORG",),
                recv_out_sample=f"{donor}-ICE7Co1",
                assay_format="direct_organoid_coculture",
            ),
        ])
    return pairs


def _pairs_gse313826() -> list[CoCulturePairSpec]:
    patient_cols = [
        ("JHH352", "JHH352Org", "JHH352CAF", "mix_JHH352CoOrg", "JHH352CoCAF"),
        ("JHH357", "mix_JHH357Org", "JHH357CAF", "mix_JHH357CoOrg", "JHH357CoCAF"),
        ("JHH368", "mix_JHH368Org", "JHH368CAF", "mix_JHH368CoOrg", "JHH368CoCAF"),
        ("JHH369", "JHH369Org", "JHH369CAF", "mix_JHH369CoOrg", "JHH369CoCAF"),
        ("JHH372", "JHH372Org", "JHH372CAF", "mix_JHH372CoOrg", "JHH372CoCAF"),
        ("JHH383", "mix_JHH383Org", "JHH383CAF", "mix_JHH383CoOrg", "mix_JHH383CoCAF"),
        ("JHH387", "JHH387Org", "JHH387CAF", "JHH387CoOrg", "mix_JHH387CoCAF"),
        ("JHH390", "mix_JHH390Org", "JHH390CAF", None, "mix_JHH390CoCAF"),
    ]
    pairs: list[CoCulturePairSpec] = []
    for pid, org_mc, caf_mc, org_co, caf_co in patient_cols:
        if org_co is not None:
            pairs.append(
                CoCulturePairSpec(
                    arm_id="Org_Co_CAF",
                    donor_id=pid,
                    recv_pop="PDAC_Organoid",
                    snd_pop="Autologous_CAF",
                    recv_t0_samples=(org_mc,),
                    snd_t0_samples=(caf_mc,),
                    recv_out_sample=org_co,
                    assay_format="facs_sorted_matrigel",
                )
            )
        if caf_co is not None:
            pairs.append(
                CoCulturePairSpec(
                    arm_id="CAF_Co_Org",
                    donor_id=pid,
                    recv_pop="Autologous_CAF",
                    snd_pop="PDAC_Organoid",
                    recv_t0_samples=(caf_mc,),
                    snd_t0_samples=(org_mc,),
                    recv_out_sample=caf_co,
                    assay_format="facs_sorted_matrigel",
                )
            )
    return pairs


def _pairs_gse186235() -> list[CoCulturePairSpec]:
    pairs: list[CoCulturePairSpec] = []
    for fib in ("TCFs", "NFs", "TAFs"):
        fib_sing = fib[:-1]
        for rep in (1, 2, 3):
            pairs.append(
                CoCulturePairSpec(
                    arm_id=f"{fib_sing}_Co_HCC827",
                    donor_id=f"rep{rep}",
                    recv_pop=f"Lung_Fibroblast_{fib_sing}",
                    snd_pop="LUAD_HCC827",
                    recv_t0_samples=(f"{fib} CTL {rep}",),
                    snd_t0_samples=(f"HCC827 CTL ({fib}) {rep}",),
                    recv_out_sample=f"{fib} Co-culture {rep}",
                    assay_format="macs_sorted_24h",
                )
            )
            pairs.append(
                CoCulturePairSpec(
                    arm_id=f"HCC827_Co_{fib_sing}",
                    donor_id=f"rep{rep}",
                    recv_pop="LUAD_HCC827",
                    snd_pop=f"Lung_Fibroblast_{fib_sing}",
                    recv_t0_samples=(f"HCC827 CTL ({fib}) {rep}",),
                    snd_t0_samples=(f"{fib} CTL {rep}",),
                    recv_out_sample=f"HCC827 Co-culture ({fib}) {rep}",
                    assay_format="macs_sorted_24h",
                )
            )
    return pairs


def _pairs_gse278522() -> list[CoCulturePairSpec]:
    # Vehicle (drug-free) donor-matched basophil + Treg 18h FACS-sorted co-culture
    return [
        CoCulturePairSpec(
            arm_id="Treg_Co_Baso",
            donor_id=f"D{d}",
            recv_pop="Treg",
            snd_pop="Basophil",
            recv_t0_samples=(f"T_D{d}",),
            snd_t0_samples=(f"B_D{d}",),
            recv_out_sample=f"TB_D{d}",
            assay_format="facs_sorted_18h",
        )
        for d in (1, 2, 3)
    ]


def _pairs_gse298358() -> list[CoCulturePairSpec]:
    pairs: list[CoCulturePairSpec] = []
    for rep in (1, 2, 3):
        pairs.append(
            CoCulturePairSpec(
                arm_id="Gb7_Co_HUVEC",
                donor_id=f"rep{rep}",
                recv_pop="GBM_Gb7",
                snd_pop="Endothelial_HUVEC",
                recv_t0_samples=(f"Gb7_alone{rep} TPM",),
                snd_t0_samples=(f"HUVEC_alone{rep} TPM",),
                recv_out_sample=f"Gb7_cocul{rep} TPM",
                assay_format="facs_sorted_48h",
            )
        )
        pairs.append(
            CoCulturePairSpec(
                arm_id="HUVEC_Co_Gb7",
                donor_id=f"rep{rep}",
                recv_pop="Endothelial_HUVEC",
                snd_pop="GBM_Gb7",
                recv_t0_samples=(f"HUVEC_alone{rep} TPM",),
                snd_t0_samples=(f"Gb7_alone{rep} TPM",),
                recv_out_sample=f"HUVEC_cocul{rep} TPM",
                assay_format="facs_sorted_48h",
            )
        )
    return pairs


@dataclass(frozen=True)
class StudySpec:
    accession: str
    species: str
    tissue: str
    cell_types: tuple[str, ...]
    units: str
    suppl_files: tuple[str, ...]
    pair_builder: Callable[[], list[CoCulturePairSpec]]


STUDY_REGISTRY: dict[str, StudySpec] = {
    "GSE228094": StudySpec(
        accession="GSE228094",
        species="Homo sapiens",
        tissue="Adipose_MPS",
        cell_types=("Adipocyte", "M1_Macrophage", "M2_Macrophage"),
        units="counts_to_log1p_cpm",
        suppl_files=("GSE228094_counts.STAR.HUMAN.txt.gz",),
        pair_builder=_pairs_gse228094,
    ),
    "GSE326562": StudySpec(
        accession="GSE326562",
        species="Homo sapiens",
        tissue="Endometrium",
        cell_types=("Endometrial_Organoid", "Primary_Stromal", "ICE7_Stromal"),
        units="counts_to_log1p_cpm",
        suppl_files=("GSE326562_raw_counts.tsv.gz",),
        pair_builder=_pairs_gse326562,
    ),
    "GSE313826": StudySpec(
        accession="GSE313826",
        species="Homo sapiens",
        tissue="Pancreas_PDAC",
        cell_types=("PDAC_Organoid", "Autologous_CAF"),
        units="counts_to_log1p_cpm",
        suppl_files=("GSE313826_SG_Novogene_Counts_corrected_forGEO_FINAL_.csv.gz",),
        pair_builder=_pairs_gse313826,
    ),
    "GSE186235": StudySpec(
        accession="GSE186235",
        species="Homo sapiens",
        tissue="Lung_LUAD",
        cell_types=("LUAD_HCC827", "Lung_Fibroblast_NF", "Lung_Fibroblast_TAF", "Lung_Fibroblast_TCF"),
        units="tpm_to_log1p_cpm",
        suppl_files=("GSE186235_RNAseq_data_Bouchard_et_al_GEO.csv.gz",),
        pair_builder=_pairs_gse186235,
    ),
    "GSE278522": StudySpec(
        accession="GSE278522",
        species="Homo sapiens",
        tissue="Peripheral_Blood",
        cell_types=("Basophil", "Treg"),
        units="counts_to_log1p_cpm",
        suppl_files=("GSE278522_baso_raw_counts.txt.gz", "GSE278522_treg_raw_counts.txt.gz"),
        pair_builder=_pairs_gse278522,
    ),
    "GSE298358": StudySpec(
        accession="GSE298358",
        species="Homo sapiens",
        tissue="Glioblastoma_Vascular",
        cell_types=("GBM_Gb7", "Endothelial_HUVEC"),
        units="tpm_to_log1p_cpm",
        suppl_files=("GSE298358_TPMs_Allsamples.txt.gz",),
        pair_builder=_pairs_gse298358,
    ),
}


def _ensure_ens_to_sym(raw_dir: Path, cache_dir: Path | None) -> tuple[dict[str, str], dict[str, str | int] | None]:
    """Load/cache ens_to_sym.json, reusing local cache or building from GSE326562 + mygene fallback."""
    dest = raw_dir / "ens_to_sym.json"
    candidates = []
    if cache_dir is not None:
        candidates.append(cache_dir / "ens_to_sym.json")
    candidates.append(KNOWN_GSE228094_CACHE / "ens_to_sym.json")

    for cand in candidates:
        assert_not_forbidden(str(cand))
        if cand.exists() and cand.stat().st_size > 0:
            if not dest.exists():
                shutil.copy2(cand, dest)
            return json.loads(dest.read_text(encoding="utf-8")), {
                "filename": dest.name,
                "size_bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "source": f"local_cache:{cand}",
            }

    if dest.exists() and dest.stat().st_size > 0:
        return json.loads(dest.read_text(encoding="utf-8")), {
            "filename": dest.name,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "source": "existing",
        }

    # Self-contained fallback: extract Ensembl->HGNC from GSE326562_raw_counts.tsv.gz
    g326 = raw_dir / "GSE326562" / "GSE326562_raw_counts.tsv.gz"
    if not g326.exists():
        raise FileNotFoundError(
            "ens_to_sym.json not found locally and GSE326562_raw_counts.tsv.gz unavailable for fallback"
        )
    ens_map: dict[str, str] = {}
    with gzip.open(g326, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        for row in reader:
            if len(row) >= 2:
                eid = row[0].strip().split(".")[0]
                sym = row[1].strip().upper()
                if eid.startswith("ENSG") and sym and not sym.startswith("ENSG"):
                    ens_map[eid] = sym
    dest.write_text(json.dumps(ens_map), encoding="utf-8")
    return ens_map, {
        "filename": dest.name,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "source": "derived_from:GSE326562_raw_counts.tsv.gz",
    }


def upload_to_modal_volume(
    out_dir: Path,
    npz_path: Path,
    manifest_path: Path,
    volume_name: str = DEFAULT_MODAL_VOLUME,
    profile: str = DEFAULT_MODAL_PROFILE,
) -> dict[str, str]:
    """Upload the unified corpus .npz and manifest.json to Modal Volume using the specified profile."""
    os.environ.pop("MODAL_TOKEN_ID", None)
    os.environ.pop("MODAL_TOKEN_SECRET", None)
    os.environ["MODAL_PROFILE"] = profile

    import modal

    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(npz_path), f"/{npz_path.name}")
        batch.put_file(str(manifest_path), f"/{manifest_path.name}")
    return {
        "volume": volume_name,
        "profile": profile,
        "uploaded_files": [f"/{npz_path.name}", f"/{manifest_path.name}"],
        "status": "uploaded",
    }


def build_external_coculture_corpus(
    studies: tuple[str, ...] = DEFAULT_STUDIES,
    out_dir: Path = DEFAULT_OUT_DIR,
    gse228094_cache_dir: Path | None = KNOWN_GSE228094_CACHE,
    upload_modal: bool = False,
    modal_volume: str = DEFAULT_MODAL_VOLUME,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
) -> dict:
    """Download, verify, align, and save the Phase 18 external co-culture corpus."""
    for acc in studies:
        assert_not_forbidden(acc)
        if acc not in STUDY_REGISTRY:
            raise ValueError(f"Unknown external study '{acc}'. Known: {sorted(STUDY_REGISTRY)}")
    assert_not_forbidden(str(out_dir))

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Fetch raw supplementary + series_matrix files for all requested studies
    raw_files_meta: dict[str, list[dict[str, str | int]]] = {}
    for acc in studies:
        spec = STUDY_REGISTRY[acc]
        pref = _gse_prefix(acc)
        study_raw = raw_dir / acc
        study_raw.mkdir(parents=True, exist_ok=True)
        files_meta: list[dict[str, str | int]] = []

        mat_name = f"{acc}_series_matrix.txt.gz"
        mat_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{acc}/matrix/{mat_name}"
        cands = (gse228094_cache_dir / mat_name,) if (acc == "GSE228094" and gse228094_cache_dir) else ()
        files_meta.append(_fetch_or_copy(mat_url, study_raw / mat_name, cands))

        for fname in spec.suppl_files:
            sup_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{acc}/suppl/{fname}"
            cands = (gse228094_cache_dir / fname,) if (acc == "GSE228094" and gse228094_cache_dir) else ()
            files_meta.append(_fetch_or_copy(sup_url, study_raw / fname, cands))

        raw_files_meta[acc] = files_meta

    ens_to_sym: dict[str, str] = {}
    ens_meta = None
    if any(s in studies for s in ("GSE228094", "GSE278522")):
        ens_to_sym, ens_meta = _ensure_ens_to_sym(raw_dir, gse228094_cache_dir)

    # Parse each study to symbol -> log1p(CPM)
    parsed_studies: dict[str, tuple[list[str], dict[str, np.ndarray]]] = {}
    for acc in studies:
        sraw = raw_dir / acc
        if acc == "GSE228094":
            parsed_studies[acc] = load_gse228094_log_cpm(
                sraw / "GSE228094_counts.STAR.HUMAN.txt.gz", ens_to_sym
            )
        elif acc == "GSE326562":
            parsed_studies[acc] = _parse_gse326562(sraw / "GSE326562_raw_counts.tsv.gz")
        elif acc == "GSE313826":
            parsed_studies[acc] = _parse_gse313826(
                sraw / "GSE313826_SG_Novogene_Counts_corrected_forGEO_FINAL_.csv.gz"
            )
        elif acc == "GSE186235":
            parsed_studies[acc] = _parse_gse186235(
                sraw / "GSE186235_RNAseq_data_Bouchard_et_al_GEO.csv.gz"
            )
        elif acc == "GSE278522":
            parsed_studies[acc] = _parse_gse278522(
                sraw / "GSE278522_baso_raw_counts.txt.gz",
                sraw / "GSE278522_treg_raw_counts.txt.gz",
                ens_to_sym,
            )
        elif acc == "GSE298358":
            parsed_studies[acc] = _parse_gse298358(sraw / "GSE298358_TPMs_Allsamples.txt.gz")

    # Compute common HGNC symbol intersection across all included studies
    common_set = set.intersection(*(set(g for g in parsed_studies[acc][0]) for acc in studies))
    common_genes = sorted(common_set)
    if len(common_genes) < 5000:
        raise ValueError(f"Common gene intersection too small: {len(common_genes)}")

    x_recv_t0_list: list[np.ndarray] = []
    x_snd_t0_list: list[np.ndarray] = []
    x_recv_out_list: list[np.ndarray] = []
    study_ids: list[str] = []
    arm_ids: list[str] = []
    sample_ids: list[str] = []
    donor_ids: list[str] = []
    species_list: list[str] = []
    recv_pops: list[str] = []
    snd_pops: list[str] = []
    assay_formats: list[str] = []
    source_units: list[str] = []

    study_summaries: list[dict] = []
    for acc in studies:
        spec = STUDY_REGISTRY[acc]
        s_genes, s_data = parsed_studies[acc]
        g_idx = {g: i for i, g in enumerate(s_genes)}
        slice_idx = np.asarray([g_idx[g] for g in common_genes], dtype=np.int64)
        pair_specs = spec.pair_builder()

        for ps in pair_specs:
            for req_sid in (*ps.recv_t0_samples, *ps.snd_t0_samples, ps.recv_out_sample):
                if req_sid not in s_data:
                    raise KeyError(f"Missing sample '{req_sid}' in {acc}")
            recv_t0 = np.mean([s_data[sid][slice_idx] for sid in ps.recv_t0_samples], axis=0)
            snd_t0 = np.mean([s_data[sid][slice_idx] for sid in ps.snd_t0_samples], axis=0)
            recv_out = s_data[ps.recv_out_sample][slice_idx]
            x_recv_t0_list.append(recv_t0)
            x_snd_t0_list.append(snd_t0)
            x_recv_out_list.append(recv_out)
            study_ids.append(acc)
            arm_ids.append(ps.arm_id)
            sample_ids.append(ps.recv_out_sample)
            donor_ids.append(ps.donor_id)
            species_list.append(spec.species)
            recv_pops.append(ps.recv_pop)
            snd_pops.append(ps.snd_pop)
            assay_formats.append(ps.assay_format)
            source_units.append(spec.units)

        study_summaries.append({
            "accession": acc,
            "species": spec.species,
            "tissue": spec.tissue,
            "cell_types": list(spec.cell_types),
            "units": spec.units,
            "n_study_genes": len(s_genes),
            "n_pairs": len(pair_specs),
            "arms": sorted({ps.arm_id for ps in pair_specs}),
            "raw_files": raw_files_meta[acc],
        })

    x_recv_t0 = np.stack(x_recv_t0_list, axis=0).astype(np.float32)
    x_snd_t0 = np.stack(x_snd_t0_list, axis=0).astype(np.float32)
    x_recv_out = np.stack(x_recv_out_list, axis=0).astype(np.float32)
    for arr_name, arr in (("x_recv_t0", x_recv_t0), ("x_snd_t0", x_snd_t0), ("x_recv_out", x_recv_out)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in {arr_name}")

    npz_path = out_dir / "external_coculture_phase18.npz"
    np.savez_compressed(
        npz_path,
        genes=np.asarray(common_genes),
        x_recv_t0=x_recv_t0,
        x_snd_t0=x_snd_t0,
        x_recv_out=x_recv_out,
        study_id=np.asarray(study_ids),
        arm_id=np.asarray(arm_ids),
        sample_id=np.asarray(sample_ids),
        donor_id=np.asarray(donor_ids),
        species=np.asarray(species_list),
        recv_pop=np.asarray(recv_pops),
        snd_pop=np.asarray(snd_pops),
        assay_format=np.asarray(assay_formats),
        source_units=np.asarray(source_units),
    )

    manifest = {
        "schema_version": "phase18_external_coculture_v1",
        "forbidden_studies": sorted(FORBIDDEN_STUDIES),
        "npz_file": str(npz_path),
        "npz_sha256": sha256_file(npz_path),
        "n_studies": len(studies),
        "n_pairs": int(x_recv_t0.shape[0]),
        "n_genes": int(x_recv_t0.shape[1]),
        "ens_to_sym": ens_meta,
        "studies": study_summaries,
        "external_perturbation_corpora_inventory": {
            "Zenodo_23896882": {
                "modal_volume": "cell-replay-phase14-data",
                "paths": [
                    "corpora_14b/human_pseudobulk.tar",
                    "corpora_14b/mouse_pseudobulk.tar",
                    "corpora_14b/mouse_edgeR.tar",
                    "corpora_15/paired_human_15.npz",
                    "corpora_15/paired_mouse_15.npz",
                ],
            },
            "GSE147405": {
                "modal_volume": "cell-replay-phase14-data",
                "paths": [
                    "corpora_15/gse147405/",
                    "corpora_15/paired_human_15.npz",
                ],
            },
            "GSE129486": {
                "local_cache_dir": str(KNOWN_GSE129486_CACHE),
                "local_cache_present": KNOWN_GSE129486_CACHE.exists(),
                "files": ["gene-counts.tsv.gz", "metadata.tsv.gz"],
            },
        },
    }

    manifest_path = out_dir / "manifest.json"
    if upload_modal:
        manifest["modal_upload"] = {
            "volume": modal_volume,
            "profile": modal_profile,
            "remote_files": [f"/{npz_path.name}", f"/{manifest_path.name}"],
            "status": "uploading",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        upload_res = upload_to_modal_volume(
            out_dir, npz_path, manifest_path, volume_name=modal_volume, profile=modal_profile
        )
        manifest["modal_upload"] = upload_res
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--studies", nargs="+", default=list(DEFAULT_STUDIES))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--gse228094-cache-dir", type=Path, default=KNOWN_GSE228094_CACHE)
    ap.add_argument("--upload-modal", action="store_true")
    ap.add_argument("--modal-volume", default=DEFAULT_MODAL_VOLUME)
    ap.add_argument("--modal-profile", default=DEFAULT_MODAL_PROFILE)
    args = ap.parse_args()

    manifest = build_external_coculture_corpus(
        studies=tuple(args.studies),
        out_dir=args.out_dir,
        gse228094_cache_dir=args.gse228094_cache_dir,
        upload_modal=args.upload_modal,
        modal_volume=args.modal_volume,
        modal_profile=args.modal_profile,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

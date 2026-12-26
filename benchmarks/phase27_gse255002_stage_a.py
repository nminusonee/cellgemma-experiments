"""Phase 27 Prospective Holdout 1 (GSE255002): Hardened Stage-A Frozen Forecast Generator.

ZERO-LEAKAGE GUARANTEE:
  - Enforces study_guard.assert_prospective_eligible("GSE255002") and clean-git provenance via
    stage_io.build_stage_a_provenance(..., allow_dirty=args.allow_dirty).
  - Inspects ONLY the header row of GSE255002_Appelbaum_DARIC33_JCI_TPM.csv.gz to locate the gene
    symbol column and match the 32 Unstimulated 24h baseline columns:
      {D732, D932, D1173, D2172} x {Untransduced/UTD, DARIC33} x {CD4, CD8}
      x {rapamycin/rapa, media/norapa} x Unstimulated/nostim x 24h
    strictly REJECTING any column containing MV4, AML, CD33+, stim (other than unstim/nostim),
    target, or 168h.
  - Parses ONLY those 32 whitelisted columns via stage_io.parse_delimited_sum_duplicates (summing
    duplicate HGNC rows) and transforms with log1p(TPM).
  - Uses ONLY locked Phase 27 parameters from benchmarks/phase27_frozen/phase27_calibration_manifest.json
    (p27_baseline, p27_ext_eff c=4.0 gamma=3, p27_tcr_intracellular c=10.0 gamma=3).
  - Verifies fail-closed TCR/CD3 gate (min g_eff_geom >= 0.50 across all 4 donors) and true coupled
    stability (op.check_rollout_stability at both t0 and t_end: max_rho_off < 1.0 and
    max_real_eig_total < 1.0) for every arm.
  - Saves compressed bundles via atomic_savez_compressed to benchmarks/data/phase27_frozen/ and writes
    benchmarks/phase27_frozen/gse255002_stage_a_manifest.json via atomic_write_text.

Zero hardcoded local paths; zero PII.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.calibrate_phase26_gse284664 import tcr_gate_geom
from benchmarks.calibrate_phase27_tcr_program import (
    MHC_I_TARGET_GENES,
    TCR_FLOOR,
    TGT_FLOOR,
    attach_phase27_synapse,
)
from benchmarks.stage_io import (
    atomic_savez_compressed,
    atomic_write_text,
    build_stage_a_provenance,
    fetch_with_retry,
    load_tx2gene,
    parse_delimited_sum_duplicates,
    sha256_file,
    validate_tx2gene_mapping,
)
from benchmarks.study_guard import assert_prospective_eligible
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

GSE255002_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE255nnn/GSE255002/suppl/"
    "GSE255002_Appelbaum_DARIC33_JCI_TPM.csv.gz"
)
GSE255002_SOFT_URL = (
    "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE255002&targ=gsm&form=text&view=brief"
)
RAW_DIR = REPO / "benchmarks" / "data" / "phase27_holdouts" / "raw"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase27_frozen"
MANIFEST_DIR = REPO / "benchmarks" / "phase27_frozen"
DEFAULT_CAL_MANIFEST = MANIFEST_DIR / "phase27_calibration_manifest.json"
DEFAULT_P27_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase27_priors"
DEFAULT_ENSG2SYM_TSV = DEFAULT_P27_PRIORS_DIR / "hgnc_ensg2symbol.tsv"


def map_ensg_matrix_to_hgnc(
    raw_genes: list[str],
    raw_mat: np.ndarray,
    ensg2sym: dict[str, str],
) -> tuple[list[str], np.ndarray, float]:
    """Map versioned/unversioned ENSG IDs to HGNC symbols, summing TPMs per symbol."""
    sym_acc: dict[str, np.ndarray] = {}
    total_tpm = float(np.sum(np.maximum(raw_mat, 0.0)))
    mapped_tpm = 0.0
    for gi, gid in enumerate(raw_genes):
        gu = gid.strip().upper()
        sym = ensg2sym.get(gu) or ensg2sym.get(gu.split(".")[0])
        if not sym:
            continue
        col_vals = np.maximum(raw_mat[:, gi], 0.0)
        mapped_tpm += float(np.sum(col_vals))
        if sym in sym_acc:
            sym_acc[sym] = sym_acc[sym] + col_vals
        else:
            sym_acc[sym] = col_vals.copy()
    genes = sorted(sym_acc.keys())
    mat = np.zeros((raw_mat.shape[0], len(genes)), dtype=np.float64)
    for i, g in enumerate(genes):
        mat[:, i] = sym_acc[g]
    req_markers = ("CD3D", "CD3E", "CD3G", "CD247", "B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP")
    mapped_frac = validate_tx2gene_mapping(
        mapped_tpm, total_tpm, genes, required_markers=req_markers, min_mapped_fraction=0.90
    )
    return genes, mat, mapped_frac

DONORS: tuple[str, ...] = ("D732", "D932", "D1173", "D2172")
CONSTRUCTS: tuple[str, ...] = ("UTD", "DARIC33")
LINEAGES: tuple[str, ...] = ("CD4", "CD8")
DRUGS: tuple[str, ...] = ("rapa", "media")
DARIC_168H_DONORS: tuple[str, ...] = ("D932", "D1173", "D2172")

STEPS = 4
TAU_HOURS = 24.0
RELAXATION_RATE_24H = 24.0 / TAU_HOURS  # 1.0
RELAXATION_RATE_168H = 168.0 / TAU_HOURS  # 7.0
COGNATE_NONCOGNATE = 0.300
PERM_SEEDS: tuple[int, ...] = (1729, 1730, 1731, 1732, 1733)

GENE_HEADER_CANDIDATES = frozenset(
    {
        "",
        "gene",
        "gene_symbol",
        "genesymbol",
        "gene_name",
        "symbol",
        "hgnc_symbol",
        "external_gene_name",
        "gene_id",
        "geneid",
        "hgnc",
        "id",
    }
)


def make_unit_key(donor: str, construct: str, lineage: str, drug: str) -> str:
    """Canonical unit key used across Stage-A bundles and Stage-B reveal."""
    return f"{donor}_{construct}_{lineage}_{drug}"


def _has_forbidden_coculture_token(col_name: str) -> bool:
    """Return True if column name contains any co-culture / stimulated / 168h token."""
    cl = col_name.strip().lower()
    if any(tok in cl for tok in ("mv4", "aml", "cd33", "target", "168h", "168_h", "168hr")):
        return True
    stripped = re.sub(r"(?:unstimulated|unstim|nostim)", "", cl)
    return "stim" in stripped


def _classify_baseline_column(col_name: str) -> tuple[str, str, str, str] | None:
    """Classify a Stage-A Unstimulated 24h column into (donor, construct, lineage, drug), or None."""
    if _has_forbidden_coculture_token(col_name):
        return None
    cl = col_name.strip().lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", cl) if t]
    tok_set = set(tokens)

    # Require explicit unstimulated / nostim marker and 24h marker
    has_unstim = ("unstimulated" in tok_set or "unstim" in tok_set or "nostim" in tok_set
                  or "unstimulated" in cl or "nostim" in cl)
    has_24h = bool(re.search(r"(?:^|[^0-9])24\s*_?\s*hr?(?:$|[^a-z0-9])", cl))
    if not (has_unstim and has_24h):
        return None

    donors_hit = [d for d in DONORS if d.lower() in tok_set or re.search(rf"(?:^|[^a-z0-9]){d.lower()}(?:$|[^0-9])", cl)]
    if len(donors_hit) != 1:
        return None

    is_utd = "untransduced" in tok_set or "utd" in tok_set
    is_daric = "daric33" in tok_set or "daric" in tok_set
    if is_utd == is_daric:
        return None
    construct = "UTD" if is_utd else "DARIC33"

    is_cd4 = "cd4" in tok_set
    is_cd8 = "cd8" in tok_set
    if is_cd4 == is_cd8:
        return None
    lineage = "CD4" if is_cd4 else "CD8"

    is_norapa = ("norapa" in tok_set or "media" in tok_set
                 or re.search(r"\bno[\s._-]*rapa", cl) is not None)
    is_rapa = (not is_norapa) and ("rapamycin" in tok_set or "rapa" in tok_set or "rapamycin" in cl)
    if is_norapa == is_rapa:
        return None
    drug = "rapa" if is_rapa else "media"

    return (donors_hit[0], construct, lineage, drug)


def _locate_gene_col_from_header(header: list[str]) -> str | None:
    """Identify the gene column name from the header row alone, or None if R-style rownames."""
    for h in header:
        hl = h.strip().lower()
        if any(d.lower() in hl for d in DONORS):
            continue
        if hl in GENE_HEADER_CANDIDATES:
            return h.strip()
    if header and not any(d.lower() in header[0].lower() for d in DONORS):
        return header[0].strip()
    return None


def fetch_and_parse_well_map() -> tuple[Path, str, dict[str, str]]:
    """Fetch official GEO GSM SOFT metadata (zero expression data) and map plate well -> Sample_title."""
    soft_path, soft_sha = fetch_with_retry(
        GSE255002_SOFT_URL,
        RAW_DIR / "GSE255002_gsm_metadata.soft",
    )
    well_to_title: dict[str, str] = {}
    cur_title: str | None = None
    cur_well: str | None = None

    def _flush() -> None:
        nonlocal cur_title, cur_well
        if cur_title and cur_well:
            if cur_well in well_to_title and well_to_title[cur_well] != cur_title:
                raise ValueError(f"Duplicate well {cur_well} in GEO metadata")
            well_to_title[cur_well] = cur_title
        cur_title = None
        cur_well = None

    for line in soft_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("^SAMPLE"):
            _flush()
        elif line.startswith("!Sample_title = "):
            cur_title = line.split(" = ", 1)[1].strip()
        elif line.startswith("!Sample_description = "):
            val = line.split(" = ", 1)[1].strip()
            if re.match(r"^[A-F](?:[1-9]|1[0-2])$", val):
                cur_well = val
    _flush()
    if len(well_to_title) < 70:
        raise ValueError(f"Expected 70 plate wells in GSE255002 GEO SOFT metadata, parsed {len(well_to_title)}")
    return soft_path, soft_sha, well_to_title


def inspect_header_and_select_baseline(
    csv_gz: Path, well_to_title: dict[str, str] | None = None
) -> tuple[str | None, list[tuple[str, str]]]:
    """Inspect ONLY the CSV header row (plus GEO well->title map) to match the 32 Unstimulated 24h cols."""
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        raw_header = next(reader, None)
        if not raw_header:
            raise ValueError(f"Empty header in {csv_gz}")
    header = [h.strip() for h in raw_header]
    print(f"GSE255002 header ({len(header)} cols): {header}", flush=True)

    gene_col_name = _locate_gene_col_from_header(header)
    print(f"GSE255002 detected gene_col_name={gene_col_name!r}", flush=True)

    by_unit: dict[tuple[str, str, str, str], list[str]] = {}
    rejected_cols: list[str] = []
    for col in header:
        if gene_col_name is not None and col == gene_col_name:
            continue
        label = well_to_title.get(col, col) if well_to_title is not None else col
        if _has_forbidden_coculture_token(label):
            rejected_cols.append(col)
            continue
        key = _classify_baseline_column(label)
        if key is not None:
            by_unit.setdefault(key, []).append(col)

    expected_units = [
        (d, c, lin, dr)
        for d in DONORS
        for c in CONSTRUCTS
        for lin in LINEAGES
        for dr in DRUGS
    ]
    missing: list[tuple[str, str, str, str]] = []
    ambiguous: list[tuple[tuple[str, str, str, str], list[str]]] = []
    ordered_pairs: list[tuple[str, str]] = []
    for u in expected_units:
        matches = by_unit.get(u, [])
        if len(matches) == 0:
            missing.append(u)
        elif len(matches) > 1:
            ambiguous.append((u, matches))
        else:
            ordered_pairs.append((make_unit_key(*u), matches[0]))

    if missing or ambiguous:
        raise ValueError(
            f"GSE255002 Stage-A header match failed: missing={missing}, ambiguous={ambiguous}"
        )

    selected_col_names = [col for _, col in ordered_pairs]
    if len(selected_col_names) != 32 or len(set(selected_col_names)) != 32:
        raise ValueError(f"Expected 32 unique Stage-A baseline columns, got {len(selected_col_names)}")
    overlap = set(selected_col_names) & set(rejected_cols)
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED: Stage-A column overlaps rejected co-culture columns: {sorted(overlap)}")

    print(f"Matched 32 Stage-A baseline columns (0 overlap with {len(rejected_cols)} co-culture cols):", flush=True)
    for ukey, cname in ordered_pairs:
        print(f"  {ukey:26s} <- {cname}", flush=True)
    return gene_col_name, ordered_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--cal-manifest", type=Path, default=DEFAULT_CAL_MANIFEST)
    ap.add_argument("--p27-priors-dir", type=Path, default=DEFAULT_P27_PRIORS_DIR)
    ap.add_argument("--ensg2symbol-tsv", type=Path, default=DEFAULT_ENSG2SYM_TSV)
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree (testing only).")
    args = ap.parse_args()

    # 1. Fail-closed burn-table guard & Stage-A git/code/prior provenance
    assert_prospective_eligible("GSE255002")

    cal = json.loads(args.cal_manifest.read_text(encoding="utf-8"))
    if not cal.get("calibration_valid", False):
        raise RuntimeError(f"Phase 27 calibration manifest is invalid: {args.cal_manifest}")

    ext_info = cal["priors"]["p27_ext_eff"]
    intra_info = cal["priors"]["p27_tcr_intracellular"]
    ext_h_npz = args.p27_priors_dir / ext_info["human_npz"]
    intra_h_npz = args.p27_priors_dir / intra_info["human_npz"]

    if sha256_file(ext_h_npz) != str(ext_info["human_sha256"]).lower():
        raise RuntimeError(f"SHA-256 mismatch for {ext_h_npz}")
    if sha256_file(intra_h_npz) != str(intra_info["human_sha256"]).lower():
        raise RuntimeError(f"SHA-256 mismatch for {intra_h_npz}")

    provenance = build_stage_a_provenance(
        REPO,
        Path(__file__),
        {
            "p16_human_npz": args.p16_human_npz,
            "lr_human_tsv": args.lr_human_tsv,
            "cal_manifest": args.cal_manifest,
            "p27_ext_eff_human": ext_h_npz,
            "p27_tcr_intracellular_human": intra_h_npz,
        },
        tx2gene_path=args.ensg2symbol_tsv,
        allow_dirty=args.allow_dirty,
    )

    c_ext = float(cal["p27_ext_eff"]["selected"]["c_syn"])
    g_ext = int(cal["p27_ext_eff"]["selected"]["gamma_syn"])
    c_intra = float(cal["p27_tcr_intracellular"]["selected"]["c_syn"])
    g_intra = int(cal["p27_tcr_intracellular"]["selected"]["gamma_syn"])
    tgt_floor = float(cal.get("tgt_floor", TGT_FLOOR))
    tcr_floor = float(cal.get("tcr_floor", TCR_FLOOR))
    use_gene_conf = bool(cal.get("synapse_use_gene_confidence", False))
    print(
        f"Loaded locked Phase 27 calibration: p27_ext_eff=(c={c_ext}, gamma={g_ext}), "
        f"p27_tcr_intracellular=(c={c_intra}, gamma={g_intra}), tgt_floor={tgt_floor}, "
        f"use_gene_confidence={use_gene_conf}",
        flush=True,
    )

    # 2. Fetch raw TPM CSV & parse ONLY the 32 Unstimulated 24h columns
    raw_dest = RAW_DIR / "GSE255002_Appelbaum_DARIC33_JCI_TPM.csv.gz"
    csv_gz, raw_sha = fetch_with_retry(GSE255002_URL, raw_dest)
    print(f"Fetched {csv_gz.name} sha256={raw_sha} bytes={csv_gz.stat().st_size}", flush=True)

    _, soft_sha, well_to_title = fetch_and_parse_well_map()
    gene_col_name, ordered_pairs = inspect_header_and_select_baseline(csv_gz, well_to_title=well_to_title)
    selected_cols = [col for _, col in ordered_pairs]
    raw_genes, raw_mat = parse_delimited_sum_duplicates(
        csv_gz,
        gene_col_name=gene_col_name,
        selected_cols=selected_cols,
        delimiter=",",
        compressed=True,
    )
    ensg2sym = load_tx2gene(args.ensg2symbol_tsv)
    genes, hgnc_mat, mapped_frac = map_ensg_matrix_to_hgnc(raw_genes, raw_mat, ensg2sym)
    log_mat = np.log1p(np.maximum(hgnc_mat, 0.0))
    unit_profiles: dict[str, np.ndarray] = {
        ukey: log_mat[idx] for idx, (ukey, _) in enumerate(ordered_pairs)
    }
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    print(
        f"Loaded {len(unit_profiles)} baseline profiles x {len(genes)} mapped HGNC genes "
        f"(mapped TPM fraction={mapped_frac:.4f} >= 0.90 PASS).",
        flush=True,
    )

    # 3. Fail-closed TCR/CD3 gate check across all 4 donors (and log all 32 units)
    donor_gates: dict[str, dict[str, Any]] = {}
    unit_gates: dict[str, float] = {}
    for ukey, vec in unit_profiles.items():
        ge, _ = tcr_gate_geom(vec, g2i, floor=tcr_floor)
        unit_gates[ukey] = ge
    min_donor_g_eff = 1.0
    for d in DONORS:
        d_mean = np.mean([unit_profiles[ukey] for ukey in unit_profiles if ukey.startswith(f"{d}_")], axis=0)
        ge, ratios = tcr_gate_geom(d_mean, g2i, floor=tcr_floor)
        min_donor_g_eff = min(min_donor_g_eff, ge)
        donor_gates[d] = {"g_eff_geom": ge, "subunit_rms_ratios": ratios}
        print(
            f"  Gate [{d}]: g_eff={ge:.6f} | " + ", ".join(f"{k}={v:.2f}x" for k, v in ratios.items()),
            flush=True,
        )
    if min_donor_g_eff < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: min donor g_eff_geom={min_donor_g_eff:.6f} < 0.50")

    # 4. Minimal canonical human MHC-I target probe
    x_probe = np.zeros(len(genes), dtype=np.float64)
    for m in MHC_I_TARGET_GENES["human"]:
        if m not in g2i:
            raise ValueError(f"Required human MHC-I target marker {m!r} missing from GSE255002 panel")
        x_probe[g2i[m]] = 1.0

    # 5. Build operators for cb_only and the 3 Phase 27 arms
    priors_base = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv)
    p_ext, _ = attach_phase27_synapse(
        priors_base,
        ext_h_npz,
        "human",
        c_syn=c_ext,
        gamma_syn=g_ext,
        tgt_floor=tgt_floor,
        use_gene_confidence=use_gene_conf,
    )
    p_intra, _ = attach_phase27_synapse(
        priors_base,
        intra_h_npz,
        "human",
        c_syn=c_intra,
        gamma_syn=g_intra,
        tgt_floor=tgt_floor,
        use_gene_confidence=use_gene_conf,
    )

    cfg_base = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors_base.alpha_cal,
        competition_power=priors_base.competition_power,
        synapse_activation_mode="none",
    )
    op_cb = PairwiseCytoSigOperator(
        replace(priors_base, response_matrix=np.zeros_like(priors_base.response_matrix), basal_attenuation=0.017),
        cfg_base,
    )
    arms_ops = {
        "p27_baseline": PairwiseCytoSigOperator(replace(priors_base, basal_attenuation=0.017), cfg_base),
        "p27_ext_eff": PairwiseCytoSigOperator(
            replace(p_ext, basal_attenuation=0.017),
            replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
        ),
        "p27_tcr_intracellular": PairwiseCytoSigOperator(
            replace(p_intra, basal_attenuation=0.017),
            replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands"),
        ),
    }

    adj2_two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    ones2 = np.ones((2, 2), dtype=np.float64)
    ctx_on = EdgeContext(contact=ones2, soluble=ones2, cognate=ones2)
    ctx_off = EdgeContext(contact=ones2, soluble=ones2, cognate=np.full((2, 2), COGNATE_NONCOGNATE))
    perm_indices = [np.random.default_rng(s).permutation(len(genes)) for s in PERM_SEEDS]

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "phase": "27",
        "study": "GSE255002",
        "prereg_doc": "benchmarks/PHASE27_PREREG.md",
        "raw_url": GSE255002_URL,
        "raw_sha256": raw_sha,
        "soft_metadata_sha256": soft_sha,
        "provenance": provenance,
        "gene_col_name": gene_col_name,
        "stage_a_input_columns": {ukey: col for ukey, col in ordered_pairs},
        "n_genes": len(genes),
        "steps": STEPS,
        "relaxation_rate_24h": RELAXATION_RATE_24H,
        "relaxation_rate_168h": RELAXATION_RATE_168H,
        "cognate_noncognate": COGNATE_NONCOGNATE,
        "perm_seeds": list(PERM_SEEDS),
        "calibration_params": {
            "p27_ext_eff": {"c_syn": c_ext, "gamma_syn": g_ext},
            "p27_tcr_intracellular": {"c_syn": c_intra, "gamma_syn": g_intra},
            "tgt_floor": tgt_floor,
            "tcr_floor": tcr_floor,
            "synapse_use_gene_confidence": use_gene_conf,
        },
        "gates": {
            "min_donor_g_eff_geom": min_donor_g_eff,
            "donor_gates": donor_gates,
            "min_unit_g_eff_geom": float(min(unit_gates.values())),
        },
        "bundles": {},
    }

    # Precompute cb_only rollouts once (shared reference across all arms)
    cb_cache_24: dict[str, np.ndarray] = {}
    cb_cache_168: dict[str, np.ndarray] = {}
    for d in DONORS:
        for construct in CONSTRUCTS:
            for lineage in LINEAGES:
                for drug in DRUGS:
                    ukey = make_unit_key(d, construct, lineage, drug)
                    x0 = unit_profiles[ukey]
                    st = np.stack([x0, x_probe])
                    ctx = ctx_on if (construct == "DARIC33" and drug == "rapa") else ctx_off
                    cb_cache_24[ukey] = op_cb.rollout(
                        st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                        relaxation_rate=RELAXATION_RATE_24H, edge_context=ctx,
                    )[0]
                    if construct == "DARIC33" and drug == "rapa" and d in DARIC_168H_DONORS:
                        cb_cache_168[ukey] = op_cb.rollout(
                            st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                            relaxation_rate=RELAXATION_RATE_168H, edge_context=ctx,
                        )[0]

    for arm_name, op in arms_ops.items():
        arrays: dict[str, np.ndarray] = {"genes": np.asarray(genes, dtype=str)}
        max_rho_off = 0.0
        max_real_eig = -1e9
        all_contractive = True

        for d in DONORS:
            for construct in CONSTRUCTS:
                for lineage in LINEAGES:
                    for drug in DRUGS:
                        ukey = make_unit_key(d, construct, lineage, drug)
                        x0 = unit_profiles[ukey]
                        st = np.stack([x0, x_probe])
                        ctx = ctx_on if (construct == "DARIC33" and drug == "rapa") else ctx_off
                        arrays[f"own|{ukey}"] = x0

                        # 24h rollout + coupled stability at t0 and t_end
                        arrays[f"{ukey}|24h|two_way"] = op.rollout(
                            st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                            relaxation_rate=RELAXATION_RATE_24H, edge_context=ctx,
                        )[0]
                        arrays[f"{ukey}|24h|cb_only"] = cb_cache_24[ukey]
                        for pi, pidx in enumerate(perm_indices):
                            st_p = np.stack([x0, x_probe[pidx]])
                            arrays[f"{ukey}|24h|perm_{pi}"] = op.rollout(
                                st_p, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p,
                                relaxation_rate=RELAXATION_RATE_24H, edge_context=ctx,
                            )[0]

                        stb24 = op.check_rollout_stability(
                            st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                            relaxation_rate=RELAXATION_RATE_24H, edge_context=ctx,
                        )
                        max_rho_off = max(max_rho_off, float(stb24["max_rho_off"]))
                        max_real_eig = max(max_real_eig, float(stb24["max_real_eig_total"]))
                        if not (stb24["contractive"] and stb24["max_rho_off"] < 1.0 and stb24["max_real_eig_total"] < 1.0):
                            all_contractive = False

                        # 168h exploratory rollout for DARIC33 ON (D932, D1173, D2172)
                        if construct == "DARIC33" and drug == "rapa" and d in DARIC_168H_DONORS:
                            arrays[f"{ukey}|168h|two_way"] = op.rollout(
                                st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                                relaxation_rate=RELAXATION_RATE_168H, edge_context=ctx,
                            )[0]
                            arrays[f"{ukey}|168h|cb_only"] = cb_cache_168[ukey]
                            for pi, pidx in enumerate(perm_indices):
                                st_p = np.stack([x0, x_probe[pidx]])
                                arrays[f"{ukey}|168h|perm_{pi}"] = op.rollout(
                                    st_p, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p,
                                    relaxation_rate=RELAXATION_RATE_168H, edge_context=ctx,
                                )[0]
                            stb168 = op.check_rollout_stability(
                                st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                                relaxation_rate=RELAXATION_RATE_168H, edge_context=ctx,
                            )
                            max_rho_off = max(max_rho_off, float(stb168["max_rho_off"]))
                            max_real_eig = max(max_real_eig, float(stb168["max_real_eig_total"]))
                            if not (stb168["contractive"] and stb168["max_rho_off"] < 1.0 and stb168["max_real_eig_total"] < 1.0):
                                all_contractive = False

        if not all_contractive or max_rho_off >= 1.0 or max_real_eig >= 1.0:
            raise RuntimeError(
                f"FAIL-CLOSED: coupled stability check failed for {arm_name}: "
                f"contractive={all_contractive}, max_rho_off={max_rho_off:.6f}, "
                f"max_real_eig_total={max_real_eig:.6f}"
            )

        out_npz = atomic_savez_compressed(BUNDLE_DIR / f"gse255002_{arm_name}.npz", **arrays)
        b_sha = sha256_file(out_npz)
        manifest["bundles"][arm_name] = {
            "npz": out_npz.name,
            "sha256": b_sha,
            "n_arrays": len(arrays),
            "max_rho_off": max_rho_off,
            "max_real_eig_total": max_real_eig,
            "contractive": all_contractive,
        }
        print(
            f"  FROZEN {out_npz.name} sha256={b_sha[:16]}.. "
            f"max_rho_off={max_rho_off:.5f} max_real_eig={max_real_eig:.3e}",
            flush=True,
        )

    m_path = MANIFEST_DIR / "gse255002_stage_a_manifest.json"
    atomic_write_text(m_path, json.dumps(manifest, indent=2) + "\n")
    m_sha = sha256_file(m_path)
    print(f"\nSaved Stage-A manifest to {m_path}", flush=True)
    print(f"MANIFEST_SHA256={m_sha}", flush=True)


if __name__ == "__main__":
    main()

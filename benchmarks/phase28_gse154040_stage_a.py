"""Phase 28 Prospective Holdout 2 (GSE154040): Hardened Stage-A Frozen Forecast Generator.

ZERO-LEAKAGE GUARANTEE:
  - Enforces study_guard.assert_prospective_eligible("GSE154040") and clean-git provenance via
    stage_io.build_stage_a_provenance(..., allow_dirty=args.allow_dirty).
  - Inspects ONLY the header row of GSE154040_GEO_RCdata_o_krijgsman.txt.gz to match ONLY the 8 0h
    baseline columns ({D10, SK-MEL-147} x {sgCTR, sgSTUB1} x {Rep1, Rep2} at 0h), strictly REJECTING
    any column containing 4h, 8h, Tcells, or IFNgamma.
  - Parses ONLY those 8 whitelisted columns via stage_io.parse_delimited_sum_duplicates, maps ENSG
    IDs to HGNC symbols if needed via hgnc_ensg2symbol.tsv, and transforms with log1p(CPM).
  - Pairs each (line, genotype) 0h baseline with the minimal canonical resting human T-cell probe
    (1.0 on CD3D/CD3E/CD3G/CD247; 0.0 on all cytokines so one_way == 0.0 and 100% of predicted 4h/8h
    tumor ISGs flow through reciprocal Melanoma[MHC-I] -> T[TCR] -> T[fast IFNG/TNF] -> Melanoma).
  - Verifies fail-closed gates and true coupled stability at t0 & t_end; saves compressed NPZs and
    SHA-256 manifest to benchmarks/phase28_frozen/gse154040_stage_a_manifest.json.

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
    TCR_SUBUNIT_GENES,
    TGT_FLOOR,
    attach_phase27_synapse,
    tgt_gate_geom,
)
from benchmarks.calibrate_phase28_twoway import attach_phase28_twoway
from benchmarks.phase27_gse255002_stage_a import DEFAULT_ENSG2SYM_TSV, map_ensg_matrix_to_hgnc
from benchmarks.stage_io import (
    atomic_savez_compressed,
    atomic_write_text,
    build_stage_a_provenance,
    fetch_with_retry,
    load_tx2gene,
    parse_delimited_sum_duplicates,
    sha256_file,
)
from benchmarks.study_guard import assert_prospective_eligible
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

GSE154040_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE154nnn/GSE154040/suppl/"
    "GSE154040_GEO_RCdata_o_krijgsman.txt.gz"
)
RAW_DIR = REPO / "benchmarks" / "data" / "phase28_holdouts" / "raw"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase28_frozen"
MANIFEST_DIR = REPO / "benchmarks" / "phase28_frozen"
DEFAULT_CAL_MANIFEST = MANIFEST_DIR / "phase28_calibration_manifest.json"
DEFAULT_P27_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase27_priors"
DEFAULT_P28_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase28_priors"

LINES: tuple[str, ...] = ("D10", "SK-MEL-147")
GENOTYPES: tuple[str, ...] = ("sgCTR", "sgSTUB1")
HORIZONS: tuple[int, ...] = (4, 8)
TAU_HOURS = 24.0
STEPS = 4
COGNATE_SWAP = 0.300
PERM_SEEDS: tuple[int, ...] = (1729, 1730, 1731, 1732, 1733)


def inspect_header_and_select_0h(txt_gz: Path) -> tuple[str, str | None, dict[tuple[str, str], list[str]]]:
    """Inspect ONLY the header row to match the 8 0h control columns (strictly rejecting 4h/8h/Tcells/IFNg)."""
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        first_line = fh.readline()
        if not first_line or not first_line.strip():
            raise ValueError(f"Empty header in {txt_gz}")
    sep = "\t" if first_line.count("\t") >= first_line.count(",") else ","
    header = [h.strip().strip('"') for h in next(csv.reader([first_line], delimiter=sep))]
    gene_col_name: str | None = header[0] if header[0] else ""
    print(f"GSE154040 header (sep={sep!r}, {len(header)} cols): {header[:12]} ...", flush=True)

    matched: dict[tuple[str, str], list[str]] = {(ln, gt): [] for ln in LINES for gt in GENOTYPES}
    for col in header[1:]:
        cl = col.lower()
        if any(tok in cl for tok in ("tcell", "ifng", "_4_", "_8_", "-4-", "-8-", "4h", "8h")):
            continue
        ln_hit = "D10" if "d10" in cl else ("SK-MEL-147" if ("sk-mel-147" in cl or "skmel147" in cl or "sk_mel_147" in cl) else None)
        gt_hit = "sgSTUB1" if "stub1" in cl else ("sgCTR" if "sgctr" in cl else None)
        if ln_hit and gt_hit and ("_0_" in cl or "-0-" in cl or "_0h" in cl or "0_ctr" in cl or cl.startswith(f"{ln_hit.lower()}_0")):
            matched[(ln_hit, gt_hit)].append(col)

    for k in sorted(matched):
        matched[k].sort()
        if len(matched[k]) != 2:
            raise ValueError(f"Expected 2 0h baseline cols for {k}, got {matched[k]} (all header cols: {header})")
    print(f"Matched 8 Stage-A 0h baseline columns (0 overlap with 4h/8h): {matched}", flush=True)
    return sep, gene_col_name, matched


def counts_to_log1p_cpm(mat: np.ndarray) -> np.ndarray:
    m = np.maximum(np.asarray(mat, dtype=np.float64), 0.0)
    libs = np.sum(m, axis=1, keepdims=True)
    libs = np.where(libs > 0.0, libs, 1.0)
    return np.log1p(1e6 * m / libs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--cal-manifest", type=Path, default=DEFAULT_CAL_MANIFEST)
    ap.add_argument("--p27-priors-dir", type=Path, default=DEFAULT_P27_PRIORS_DIR)
    ap.add_argument("--p28-priors-dir", type=Path, default=DEFAULT_P28_PRIORS_DIR)
    ap.add_argument("--ensg2sym-tsv", type=Path, default=DEFAULT_ENSG2SYM_TSV)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    assert_prospective_eligible("GSE154040")
    cal28 = json.loads(args.cal_manifest.read_text(encoding="utf-8"))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path, raw_sha = fetch_with_retry(GSE154040_URL, RAW_DIR / "GSE154040_GEO_RCdata_o_krijgsman.txt.gz")

    sep, gcol, col_groups = inspect_header_and_select_0h(raw_path)
    sel_cols: list[str] = []
    col_slices: dict[tuple[str, str], tuple[int, int]] = {}
    for ln in LINES:
        for gt in GENOTYPES:
            s0 = len(sel_cols)
            sel_cols.extend(col_groups[(ln, gt)])
            col_slices[(ln, gt)] = (s0, len(sel_cols))

    raw_genes, raw_mat = parse_delimited_sum_duplicates(
        raw_path, gene_col_name=gcol, selected_cols=sel_cols, delimiter=sep
    )
    ensg_mapped = False
    if raw_genes and sum(1 for g in raw_genes[:200] if g.upper().startswith("ENSG")) > 100:
        ensg2sym = load_tx2gene(args.ensg2sym_tsv)
        genes, raw_mat, mapped_frac = map_ensg_matrix_to_hgnc(raw_genes, raw_mat, ensg2sym)
        ensg_mapped = True
        print(f"Mapped ENSG -> {len(genes)} HGNC symbols (mapped_fraction={mapped_frac:.4f})", flush=True)
    else:
        keep = [i for i, g in enumerate(raw_genes) if not g.startswith("__")]
        genes = [raw_genes[i] for i in keep]
        raw_mat = raw_mat[:, keep]

    log_cpm = counts_to_log1p_cpm(raw_mat)
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    for req in (*MHC_I_TARGET_GENES["human"], *TCR_SUBUNIT_GENES, "IFNG", "IFNGR1"):
        if req not in g2i:
            raise ValueError(f"Required marker {req!r} missing from GSE154040 panel (first 10: {genes[:10]})")

    baselines: dict[tuple[str, str], np.ndarray] = {
        k: np.mean(log_cpm[s0:s1], axis=0) for k, (s0, s1) in col_slices.items()
    }
    x_tprobe = np.zeros(len(genes), dtype=np.float64)
    for m in TCR_SUBUNIT_GENES:
        x_tprobe[g2i[m]] = 1.0

    gate_diag: dict[str, Any] = {}
    t_ge, _ = tcr_gate_geom(x_tprobe, g2i, floor=TCR_FLOOR)
    if t_ge < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: resting T-cell probe g_eff={t_ge:.4f} < 0.50")
    for k, vec in baselines.items():
        ge_m, _ = tcr_gate_geom(vec, g2i, floor=TCR_FLOOR)
        if ge_m > 1e-12:
            raise RuntimeError(f"FAIL-CLOSED: melanoma {k} g_eff={ge_m:.6f} != 0.0")
        gt_m, gt_rat = tgt_gate_geom(vec, g2i, "human", floor=TGT_FLOOR)
        perm_gts = [
            tgt_gate_geom(vec[np.random.default_rng(s).permutation(len(genes))], g2i, "human", floor=TGT_FLOOR)[0]
            for s in PERM_SEEDS
        ]
        if gt_m <= float(np.mean(perm_gts)):
            raise RuntimeError(f"FAIL-CLOSED: g_tgt({k})={gt_m:.4f} <= E[perm]={np.mean(perm_gts):.4f}")
        gate_diag[f"{k[0]}|{k[1]}"] = {
            "g_eff_melanoma": ge_m,
            "g_tgt_melanoma": gt_m,
            "g_tgt_perm_mean": float(np.mean(perm_gts)),
            "mhc_i_ratios": gt_rat,
        }
    print(f"GSE154040 Gate Check PASS: t_probe g_eff={t_ge:.4f} | {json.dumps(gate_diag)}", flush=True)

    priors_base = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv)
    cfg_leg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors_base.alpha_cal,
        competition_power=priors_base.competition_power,
        synapse_activation_mode="none",
        autocrine_mode="legacy_post_sat",
    )
    cfg_p28 = replace(cfg_leg, autocrine_mode=str(cal28["autocrine_mode"]))

    op_cb = PairwiseCytoSigOperator(
        replace(priors_base, response_matrix=np.zeros_like(priors_base.response_matrix), basal_attenuation=0.017),
        cfg_p28,
    )
    op_base = PairwiseCytoSigOperator(replace(priors_base, basal_attenuation=0.017), cfg_p28)

    p27_npz = args.p27_priors_dir / "p27_tcr_intracellular_human.npz"
    p27_priors, _ = attach_phase27_synapse(priors_base, p27_npz, "human", c_syn=10.0, gamma_syn=3)
    op_p27 = PairwiseCytoSigOperator(
        replace(p27_priors, basal_attenuation=0.017),
        replace(cfg_leg, synapse_activation_mode="cognate_tcell_ligands"),
    )

    p28_fast_npz = args.p28_priors_dir / "p28_fast_lig_human.npz"
    p28_intra_npz = args.p28_priors_dir / "p28_intra_human.npz"
    p28_priors, _, _ = attach_phase28_twoway(
        priors_base,
        p28_fast_npz,
        p28_intra_npz,
        "human",
        c_fast=float(cal28["c_fast"]),
        c_intra=float(cal28["c_intra"]),
        fast_rate_mult=float(cal28["fast_rate_mult"]),
        checkpoint_scale=float(cal28["checkpoint_scale"]),
        adhesion_scale=float(cal28["adhesion_scale"]),
        gamma_syn=int(cal28["locked_gamma_syn"]),
    )
    op_p28 = PairwiseCytoSigOperator(
        replace(p28_priors, basal_attenuation=0.017),
        replace(cfg_p28, synapse_activation_mode="cognate_tcell_ligands"),
    )

    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one_tum = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    ones = np.ones((2, 2), dtype=np.float64)
    ctx_cog = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    ctx_swap = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), COGNATE_SWAP))
    perms = [np.random.default_rng(s).permutation(len(genes)) for s in PERM_SEEDS]

    arms = [
        ("p28_baseline", op_base),
        ("p27_tcr_intracellular", op_p27),
        ("p28_twoway", op_p28),
    ]

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    bundle_entries: dict[str, dict[str, Any]] = {}
    stability_report: dict[str, Any] = {}

    for arm_name, op in arms:
        arrays: dict[str, np.ndarray] = {"genes": np.asarray(genes, dtype=str)}
        arm_stab: dict[str, Any] = {}
        for ln in LINES:
            for gt in GENOTYPES:
                x_mel = baselines[(ln, gt)]
                uk = f"{ln}|{gt}"
                arrays[f"{uk}|own"] = x_mel
                st_pair = np.stack([x_mel, x_tprobe])
                for hr in HORIZONS:
                    rate = float(hr / TAU_HOURS)
                    p_two = op.rollout(st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog)[0]
                    p_one = op.rollout(st_pair, one_tum, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog)[0]
                    p_swap = op.rollout(st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_swap)[0]
                    p_cb = op_cb.rollout(st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog)[0]
                    arrays[f"{uk}|{hr}h|two_way"] = p_two
                    arrays[f"{uk}|{hr}h|one_way"] = p_one
                    arrays[f"{uk}|{hr}h|swap"] = p_swap
                    arrays[f"{uk}|{hr}h|cb_only"] = p_cb
                    for pi, perm in enumerate(perms):
                        st_p = np.stack([x_mel[perm], x_tprobe])
                        p_t_end = op.rollout(st_p, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p, relaxation_rate=rate, edge_context=ctx_cog)[1]
                        st_p2 = np.stack([x_mel, p_t_end[perm]])
                        p_perm = op.rollout(st_p2, one_tum, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p2, relaxation_rate=rate, edge_context=ctx_cog)[0]
                        arrays[f"{uk}|{hr}h|perm_{pi}"] = p_perm

                    if gt == "sgCTR":
                        stb = op.check_rollout_stability(
                            st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog
                        )
                        if not stb["contractive"]:
                            raise RuntimeError(f"FAIL-CLOSED: non-contractive {arm_name} {uk} {hr}h: {stb}")
                        arm_stab[f"{uk}|{hr}h"] = {
                            "max_rho_off": float(stb["max_rho_off"]),
                            "max_real_eig_total": float(stb["max_real_eig_total"]),
                            "contractive": bool(stb["contractive"]),
                        }
        out_npz = BUNDLE_DIR / f"gse154040_{arm_name}.npz"
        atomic_savez_compressed(out_npz, **arrays)
        bundle_entries[arm_name] = {
            "npz": out_npz.name,
            "sha256": sha256_file(out_npz),
        }
        stability_report[arm_name] = arm_stab
        print(f"Froze {out_npz.name} (sha256={bundle_entries[arm_name]['sha256'][:16]}.., max_rho={max(v['max_rho_off'] for v in arm_stab.values()):.5f})", flush=True)

    prov = build_stage_a_provenance(
        repo_root=REPO,
        script_path=Path(__file__),
        prior_paths={
            "p16_human": args.p16_human_npz,
            "lr_human": args.lr_human_tsv,
            "p27_intra": p27_npz,
            "p28_fast": p28_fast_npz,
            "p28_intra": p28_intra_npz,
            "cal_manifest": args.cal_manifest,
        },
        tx2gene_path=args.ensg2sym_tsv if ensg_mapped else None,
        allow_dirty=args.allow_dirty,
    )
    manifest = {
        "phase": "28",
        "accession": "GSE154040",
        "species": "human",
        "raw_file": raw_path.name,
        "raw_sha256": raw_sha,
        "sep": sep,
        "gene_col_name": gcol,
        "ensg_mapped": ensg_mapped,
        "stage_a_cols": sel_cols,
        "n_genes": len(genes),
        "lines": list(LINES),
        "genotypes": list(GENOTYPES),
        "horizons": list(HORIZONS),
        "perm_seeds": list(PERM_SEEDS),
        "gating": gate_diag,
        "t_probe_g_eff": t_ge,
        "stability": stability_report,
        "bundles": bundle_entries,
        "provenance": prov,
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    m_path = MANIFEST_DIR / "gse154040_stage_a_manifest.json"
    atomic_write_text(m_path, json.dumps(manifest, indent=2) + "\n")
    print(f"Saved Stage-A manifest to {m_path} (sha256={sha256_file(m_path)})", flush=True)


if __name__ == "__main__":
    main()

"""Phase 28 Prospective Holdout 1 (GSE215803): Hardened Stage-A Frozen Forecast Generator.

ZERO-LEAKAGE GUARANTEE:
  - Enforces study_guard.assert_prospective_eligible("GSE215803") and clean-git provenance via
    stage_io.build_stage_a_provenance(..., allow_dirty=args.allow_dirty).
  - Inspects ONLY the header row of GSE215803_htseq.counts.csv.gz to match ONLY the 6 0h control
    columns (epi-ctrl-01..03, mes-ctrl-01..03), strictly REJECTING any column containing 6h/24h/ot.
  - Parses ONLY those 6 whitelisted columns via stage_io.parse_delimited_sum_duplicates and transforms
    with log1p(CPM).
  - Uses ONLY locked Phase 27/28 parameters from benchmarks/phase28_frozen/phase28_calibration_manifest.json
    (p28_baseline, p27_tcr_intracellular, p28_twoway) paired with the minimal canonical resting mouse
    T-cell probe (1.0 on CD3D/CD3E/CD3G/CD247; 0.0 on all cytokines so one_way == 0.0 and 100% of
    predicted tumor ISGs flow through reciprocal Tumor[MHC-I] -> T[TCR] -> T[fast IFNG/TNF] -> Tumor).
  - Verifies fail-closed gates: g_eff(tumor) == 0.0, g_tgt(Epi) > E[g_tgt(perm)], and true coupled
    stability (check_rollout_stability at t0 & t_end: max_rho_off < 1.0 & max_real_eig_total < 1.0).
  - Saves compressed NPZ bundles to benchmarks/data/phase28_frozen/ and SHA-256 manifest to
    benchmarks/phase28_frozen/gse215803_stage_a_manifest.json.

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
from benchmarks.stage_io import (
    atomic_savez_compressed,
    atomic_write_text,
    build_stage_a_provenance,
    fetch_with_retry,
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

GSE215803_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE215nnn/GSE215803/suppl/"
    "GSE215803_htseq.counts.csv.gz"
)
RAW_DIR = REPO / "benchmarks" / "data" / "phase28_holdouts" / "raw"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase28_frozen"
MANIFEST_DIR = REPO / "benchmarks" / "phase28_frozen"
DEFAULT_CAL_MANIFEST = MANIFEST_DIR / "phase28_calibration_manifest.json"
DEFAULT_P27_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase27_priors"
DEFAULT_P28_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase28_priors"

STATES: tuple[str, ...] = ("epi", "mes")
HORIZONS: tuple[int, ...] = (6, 24)
TAU_HOURS = 24.0
STEPS = 4
COGNATE_SWAP = 0.300
PERM_SEEDS: tuple[int, ...] = (1729, 1730, 1731, 1732, 1733)


def inspect_header_and_select_0h(csv_gz: Path) -> tuple[str, str | None, dict[str, list[str]]]:
    """Inspect ONLY the header row to match 0h ctrl columns (strictly rejecting 6h/24h/ot columns)."""
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        first_line = fh.readline()
        if not first_line or not first_line.strip():
            raise ValueError(f"Empty header in {csv_gz}")
    sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
    header = [h.strip() for h in next(csv.reader([first_line], delimiter=sep))]
    gene_col_name: str | None = next(
        (h for h in header if h.lower() in ("symbol", "gene_symbol", "genesymbol", "gene", "gene_name")),
        header[0] if header[0] else "",
    )
    print(f"GSE215803 header (sep={sep!r}, {len(header)} cols): {header}", flush=True)

    matched: dict[str, list[str]] = {"epi": [], "mes": []}
    for col in header[1:]:
        cl = col.lower()
        if any(tok in cl for tok in ("6h", "24h", "ot1", "ot2", "ot3", "ot-1", "ot_1")):
            continue
        m = re.match(r"^(epi|mes)[._-]*ctrl[._-]*0?([123])$", cl)
        if m:
            matched[m.group(1)].append(col)

    for st in STATES:
        matched[st].sort()
        if len(matched[st]) != 3:
            raise ValueError(f"Expected 3 ctrl columns for {st}, got {matched[st]} from header {header}")
    print(f"Matched 6 Stage-A 0h ctrl columns (0 overlap with 6h/24h): {matched}", flush=True)
    return sep, gene_col_name, matched


def parse_gse215803_selected_cols(
    csv_gz: Path, selected_cols: list[str], sep: str, gcol: str
) -> tuple[list[str], np.ndarray, float]:
    """Read ONLY whitelisted columns from GSE215803 CSV, skipping unannotated empty/NA symbols."""
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=sep)
        header = [h.strip() for h in next(reader)]
        g_idx = header.index(gcol)
        enz_idx = header.index("ENZ_id") if "ENZ_id" in header else 0
        col_idxs = [header.index(c) for c in selected_cols]
        max_i = max(max(col_idxs), g_idx, enz_idx)
        acc: dict[str, np.ndarray] = {}
        tot_counts = 0.0
        mapped_counts = 0.0
        for row in reader:
            if len(row) <= max_i:
                continue
            enz = row[enz_idx].strip()
            sym = row[g_idx].strip().upper()
            if enz.startswith("__") or sym.startswith("__"):
                continue
            vals = np.array([float(row[ci]) for ci in col_idxs], dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite counts in {csv_gz}")
            s = float(np.sum(np.maximum(vals, 0.0)))
            tot_counts += s
            if not sym or sym in ("NA", "NAN", "-"):
                continue
            mapped_counts += s
            if sym in acc:
                acc[sym] = acc[sym] + vals
            else:
                acc[sym] = vals
    genes = sorted(acc.keys())
    mat = np.stack([acc[g] for g in genes], axis=1)  # [N_cols, G]
    frac = mapped_counts / max(tot_counts, 1.0)
    if frac < 0.90:
        raise ValueError(f"FAIL-CLOSED: mapped symbol count fraction {frac:.4f} < 0.90")
    return genes, mat, frac


def counts_to_log1p_cpm(mat: np.ndarray) -> np.ndarray:
    """Convert raw counts [N, G] to log1p(CPM) per sample."""
    m = np.maximum(np.asarray(mat, dtype=np.float64), 0.0)
    libs = np.sum(m, axis=1, keepdims=True)
    libs = np.where(libs > 0.0, libs, 1.0)
    return np.log1p(1e6 * m / libs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--lr-mouse-tsv", type=Path, required=True)
    ap.add_argument("--cal-manifest", type=Path, default=DEFAULT_CAL_MANIFEST)
    ap.add_argument("--p27-priors-dir", type=Path, default=DEFAULT_P27_PRIORS_DIR)
    ap.add_argument("--p28-priors-dir", type=Path, default=DEFAULT_P28_PRIORS_DIR)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    assert_prospective_eligible("GSE215803")
    cal28 = json.loads(args.cal_manifest.read_text(encoding="utf-8"))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path, raw_sha = fetch_with_retry(GSE215803_URL, RAW_DIR / "GSE215803_htseq.counts.csv.gz")

    sep, gcol, col_groups = inspect_header_and_select_0h(raw_path)
    sel_cols = col_groups["epi"] + col_groups["mes"]
    genes, raw_mat, mapped_frac = parse_gse215803_selected_cols(raw_path, sel_cols, sep, str(gcol))
    print(f"GSE215803 Stage-A mapped {len(genes)} MGI symbols (mapped count fraction={mapped_frac:.4f})", flush=True)
    log_cpm = counts_to_log1p_cpm(raw_mat)
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    # Check required MHC-I + TCR genes present on panel
    for req in (*MHC_I_TARGET_GENES["mouse"], *TCR_SUBUNIT_GENES, "IFNG", "IFNGR1"):
        if req not in g2i:
            raise ValueError(f"Required marker {req!r} missing from GSE215803 panel (first 10 genes: {genes[:10]})")

    baselines: dict[str, np.ndarray] = {
        "epi": np.mean(log_cpm[0:3], axis=0),
        "mes": np.mean(log_cpm[3:6], axis=0),
    }

    # Minimal canonical resting mouse T-cell probe (1.0 on CD3D/E/G/247, 0.0 on all cytokines)
    x_tprobe = np.zeros(len(genes), dtype=np.float64)
    for m in TCR_SUBUNIT_GENES:
        x_tprobe[g2i[m]] = 1.0

    # Fail-closed gate checks
    gate_diag: dict[str, Any] = {}
    t_ge, _ = tcr_gate_geom(x_tprobe, g2i, floor=TCR_FLOOR)
    if t_ge < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: resting T-cell probe g_eff={t_ge:.4f} < 0.50")
    for st in STATES:
        ge_tum, _ = tcr_gate_geom(baselines[st], g2i, floor=TCR_FLOOR)
        if ge_tum > 1e-12:
            raise RuntimeError(f"FAIL-CLOSED: tumor {st} g_eff={ge_tum:.6f} != 0.0")
        gt_tum, gt_rat = tgt_gate_geom(baselines[st], g2i, "mouse", floor=TGT_FLOOR)
        perm_gts = []
        for seed in PERM_SEEDS:
            perm = np.random.default_rng(seed).permutation(len(genes))
            pgt, _ = tgt_gate_geom(baselines[st][perm], g2i, "mouse", floor=TGT_FLOOR)
            perm_gts.append(pgt)
        if gt_tum <= float(np.mean(perm_gts)):
            raise RuntimeError(f"FAIL-CLOSED: g_tgt({st})={gt_tum:.4f} <= E[perm]={np.mean(perm_gts):.4f}")
        gate_diag[st] = {
            "g_eff_tumor": ge_tum,
            "g_tgt_tumor": gt_tum,
            "g_tgt_perm_mean": float(np.mean(perm_gts)),
            "mhc_i_ratios": gt_rat,
        }
    print(f"GSE215803 Gate Check PASS: t_probe g_eff={t_ge:.4f} | {json.dumps(gate_diag)}", flush=True)

    priors_base = CytoSigPriors.from_npz(genes, args.p16_mouse_npz, args.lr_mouse_tsv)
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

    p27_npz = args.p27_priors_dir / "p27_tcr_intracellular_mouse.npz"
    p27_priors, _ = attach_phase27_synapse(priors_base, p27_npz, "mouse", c_syn=10.0, gamma_syn=3)
    op_p27 = PairwiseCytoSigOperator(
        replace(p27_priors, basal_attenuation=0.017),
        replace(cfg_leg, synapse_activation_mode="cognate_tcell_ligands"),
    )

    p28_fast_npz = args.p28_priors_dir / "p28_fast_lig_mouse.npz"
    p28_intra_npz = args.p28_priors_dir / "p28_intra_mouse.npz"
    p28_priors, _, _ = attach_phase28_twoway(
        priors_base,
        p28_fast_npz,
        p28_intra_npz,
        "mouse",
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
        for st_name in STATES:
            x_tum = baselines[st_name]
            arrays[f"{st_name}|own"] = x_tum
            st_pair = np.stack([x_tum, x_tprobe])
            for hr in HORIZONS:
                rate = float(hr / TAU_HOURS)
                p_two = op.rollout(st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog)[0]
                p_one = op.rollout(st_pair, one_tum, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog)[0]
                p_swap = op.rollout(st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_swap)[0]
                p_cb = op_cb.rollout(st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog)[0]
                arrays[f"{st_name}|{hr}h|two_way"] = p_two
                arrays[f"{st_name}|{hr}h|one_way"] = p_one
                arrays[f"{st_name}|{hr}h|swap"] = p_swap
                arrays[f"{st_name}|{hr}h|cb_only"] = p_cb
                for pi, perm in enumerate(perms):
                    # Permute tumor seen by T cell AND T-probe seen by tumor under identical EdgeContext
                    st_p = np.stack([x_tum[perm], x_tprobe])
                    p_t_end = op.rollout(st_p, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p, relaxation_rate=rate, edge_context=ctx_cog)[1]
                    # Feed permuted T state to real tumor
                    st_p2 = np.stack([x_tum, p_t_end[perm]])
                    p_perm = op.rollout(st_p2, one_tum, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p2, relaxation_rate=rate, edge_context=ctx_cog)[0]
                    arrays[f"{st_name}|{hr}h|perm_{pi}"] = p_perm

                stb = op.check_rollout_stability(
                    st_pair, two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair, relaxation_rate=rate, edge_context=ctx_cog
                )
                if not stb["contractive"]:
                    raise RuntimeError(f"FAIL-CLOSED: non-contractive {arm_name} {st_name} {hr}h: {stb}")
                arm_stab[f"{st_name}|{hr}h"] = {
                    "max_rho_off": float(stb["max_rho_off"]),
                    "max_real_eig_total": float(stb["max_real_eig_total"]),
                    "contractive": bool(stb["contractive"]),
                }
        out_npz = BUNDLE_DIR / f"gse215803_{arm_name}.npz"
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
            "p16_mouse": args.p16_mouse_npz,
            "lr_mouse": args.lr_mouse_tsv,
            "p27_intra": p27_npz,
            "p28_fast": p28_fast_npz,
            "p28_intra": p28_intra_npz,
            "cal_manifest": args.cal_manifest,
        },
        allow_dirty=args.allow_dirty,
    )
    manifest = {
        "phase": "28",
        "accession": "GSE215803",
        "species": "mouse",
        "raw_file": raw_path.name,
        "raw_sha256": raw_sha,
        "sep": sep,
        "gene_col_name": gcol,
        "stage_a_cols": sel_cols,
        "n_genes": len(genes),
        "horizons": list(HORIZONS),
        "states": list(STATES),
        "perm_seeds": list(PERM_SEEDS),
        "gating": gate_diag,
        "t_probe_g_eff": t_ge,
        "stability": stability_report,
        "bundles": bundle_entries,
        "provenance": prov,
    }
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    m_path = MANIFEST_DIR / "gse215803_stage_a_manifest.json"
    atomic_write_text(m_path, json.dumps(manifest, indent=2) + "\n")
    print(f"Saved Stage-A manifest to {m_path} (sha256={sha256_file(m_path)})", flush=True)


if __name__ == "__main__":
    main()

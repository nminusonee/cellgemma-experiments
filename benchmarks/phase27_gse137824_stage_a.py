"""Phase 27 Prospective Holdout 2 (GSE137824): Hardened Stage-A Frozen Forecast Generator.

ZERO-LEAKAGE GUARANTEE:
  - Enforces study_guard.assert_prospective_eligible("GSE137824") and clean-git provenance via
    stage_io.build_stage_a_provenance(..., allow_dirty=args.allow_dirty).
  - Inspects ONLY the header row of GSE137824_RNAseq_Mel624_NYESOTcell_RPKMvalues.txt.gz (auto-detecting
    '\\t' vs ',') to match ONLY the 6 0hr baseline columns (Exp{1,2,3}_{Mel624,Tcell}_0hr), strictly
    REJECTING any column containing 6hr / 6_hr.
  - Parses ONLY those 6 whitelisted columns via stage_io.parse_delimited_sum_duplicates (summing
    duplicate HGNC rows) and transforms with log1p(RPKM).
  - Uses ONLY locked Phase 27 parameters from benchmarks/phase27_frozen/phase27_calibration_manifest.json
    (p27_baseline, p27_ext_eff c=4.0 gamma=3, p27_tcr_intracellular c=10.0 gamma=3).
  - Verifies fail-closed gates: min g_eff(Tcell) >= 0.50, max g_eff(Mel624) == 0.0, and
    g_tgt(Mel624) > E[g_tgt(perm)] across all 3 biological replicates.
  - Runs paired Mel624 <-> Tcell rollouts (Exp1, Exp2, Exp3) at 6hr (rate=0.25, steps=4) for
    two_way, one_way, cb_only, and 5-seed perm_0..4 (1729..1733) under identical EdgeContext for BOTH
    Mel624 and Tcell, verifying true coupled stability (op.check_rollout_stability at t0 and t_end:
    max_rho_off < 1.0 and max_real_eig_total < 1.0) for all 3 experiments & arms.
  - Saves compressed bundles via atomic_savez_compressed to benchmarks/data/phase27_frozen/ and writes
    benchmarks/phase27_frozen/gse137824_stage_a_manifest.json via atomic_write_text.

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
    tgt_gate_geom,
)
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

GSE137824_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE137nnn/GSE137824/suppl/"
    "GSE137824_RNAseq_Mel624_NYESOTcell_RPKMvalues.txt.gz"
)
RAW_DIR = REPO / "benchmarks" / "data" / "phase27_holdouts" / "raw"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase27_frozen"
MANIFEST_DIR = REPO / "benchmarks" / "phase27_frozen"
DEFAULT_CAL_MANIFEST = MANIFEST_DIR / "phase27_calibration_manifest.json"
DEFAULT_P27_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase27_priors"

EXPERIMENTS: tuple[str, ...] = ("Exp1", "Exp2", "Exp3")
POPULATIONS: tuple[str, ...] = ("Mel624", "Tcell")

STEPS = 4
TAU_HOURS = 24.0
RELAXATION_RATE_6H = 6.0 / TAU_HOURS  # 0.25
PERM_SEEDS: tuple[int, ...] = (1729, 1730, 1731, 1732, 1733)

GENE_HEADER_CANDIDATES = frozenset(
    {
        "",
        "gene",
        "gene_symbol",
        "gene symbol",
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


def _locate_gene_col_from_header(header: list[str]) -> str | None:
    """Identify the gene column name from the header row alone, or None if R-style rownames."""
    for h in header:
        hl = h.strip().lower()
        if re.search(r"exp[123]", hl):
            continue
        if hl in GENE_HEADER_CANDIDATES:
            return h.strip()
    if header and not re.search(r"exp[123]", header[0].lower()):
        return header[0].strip()
    return None


def inspect_header_and_select_0hr(txt_gz: Path) -> tuple[str, str | None, list[tuple[tuple[str, str], str]]]:
    """Inspect ONLY the header row to auto-detect delimiter and match the 6 0hr baseline columns."""
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        first_line = fh.readline()
        if not first_line or not first_line.strip():
            raise ValueError(f"Empty header in {txt_gz}")
    sep = "\t" if "\t" in first_line else ","
    raw_header = next(csv.reader([first_line], delimiter=sep))
    header = [h.strip() for h in raw_header]
    print(f"GSE137824 header (sep={sep!r}, {len(header)} cols): {header}", flush=True)

    gene_col_name = _locate_gene_col_from_header(header)
    print(f"GSE137824 detected gene_col_name={gene_col_name!r}", flush=True)

    by_key: dict[tuple[str, str], list[str]] = {}
    rejected_cols: list[str] = []
    for col in header:
        if gene_col_name is not None and col == gene_col_name:
            continue
        cl = col.lower()
        if re.search(r"(?:5|6)[._-]?hr", cl):
            rejected_cols.append(col)
            continue
        m = re.match(r"^(Exp[123])[._-]+(Mel624|Tcell)[._-]+0[._-]?hr(?:$|[^0-9])", col, flags=re.IGNORECASE)
        if m:
            exp_canon = f"Exp{m.group(1)[3:]}"
            pop_canon = "Mel624" if m.group(2).lower() == "mel624" else "Tcell"
            by_key.setdefault((exp_canon, pop_canon), []).append(col)

    expected = [(e, p) for e in EXPERIMENTS for p in POPULATIONS]
    missing: list[tuple[str, str]] = []
    ambiguous: list[tuple[tuple[str, str], list[str]]] = []
    ordered: list[tuple[tuple[str, str], str]] = []
    for k in expected:
        matches = by_key.get(k, [])
        if len(matches) == 0:
            missing.append(k)
        elif len(matches) > 1:
            ambiguous.append((k, matches))
        else:
            ordered.append((k, matches[0]))

    if missing or ambiguous:
        raise ValueError(f"GSE137824 Stage-A header match failed: missing={missing}, ambiguous={ambiguous}")

    selected_cols = [col for _, col in ordered]
    if len(selected_cols) != 6 or len(set(selected_cols)) != 6:
        raise ValueError(f"Expected 6 unique Stage-A 0hr columns, got {len(selected_cols)}")
    overlap = set(selected_cols) & set(rejected_cols)
    if overlap:
        raise RuntimeError(f"FAIL-CLOSED: Stage-A columns overlap rejected 6hr columns: {sorted(overlap)}")

    print(f"Matched 6 Stage-A 0hr columns (0 overlap with {len(rejected_cols)} 6hr cols):", flush=True)
    for (exp_name, pop), cname in ordered:
        print(f"  {exp_name}_{pop:6s} <- {cname}", flush=True)
    return sep, gene_col_name, ordered


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--cal-manifest", type=Path, default=DEFAULT_CAL_MANIFEST)
    ap.add_argument("--p27-priors-dir", type=Path, default=DEFAULT_P27_PRIORS_DIR)
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree (testing only).")
    args = ap.parse_args()

    # 1. Fail-closed burn-table guard & Stage-A provenance
    assert_prospective_eligible("GSE137824")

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

    # 2. Fetch raw RPKM file & parse ONLY the 6 0hr baseline columns
    raw_dest = RAW_DIR / "GSE137824_RNAseq_Mel624_NYESOTcell_RPKMvalues.txt.gz"
    txt_gz, raw_sha = fetch_with_retry(GSE137824_URL, raw_dest)
    print(f"Fetched {txt_gz.name} sha256={raw_sha} bytes={txt_gz.stat().st_size}", flush=True)

    sep, gene_col_name, ordered = inspect_header_and_select_0hr(txt_gz)
    selected_cols = [col for _, col in ordered]
    genes, raw_mat = parse_delimited_sum_duplicates(
        txt_gz,
        gene_col_name=gene_col_name,
        selected_cols=selected_cols,
        delimiter=sep,
        compressed=True,
    )
    log_mat = np.log1p(np.maximum(raw_mat, 0.0))
    profiles: dict[tuple[str, str], np.ndarray] = {
        key: log_mat[pos] for pos, (key, _) in enumerate(ordered)
    }
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    print(f"Loaded {len(profiles)} baseline profiles x {len(genes)} unique summed genes.", flush=True)

    # Verify required human MHC-I markers exist
    for m in MHC_I_TARGET_GENES["human"]:
        if m not in g2i:
            raise ValueError(f"Required human MHC-I target marker {m!r} missing from GSE137824 panel")

    # 3. Fail-closed competence gate checks across Exp1..3
    perm_indices = [np.random.default_rng(s).permutation(len(genes)) for s in PERM_SEEDS]
    gate_info: dict[str, Any] = {"per_experiment": {}}
    min_tcell_g_eff = 1.0
    max_mel_g_eff = 0.0
    all_mel_tgt_gt_perm = True

    for exp_name in EXPERIMENTS:
        x_tc = profiles[(exp_name, "Tcell")]
        x_mel = profiles[(exp_name, "Mel624")]
        ge_tc, tc_ratios = tcr_gate_geom(x_tc, g2i, floor=tcr_floor)
        ge_mel, mel_ratios = tcr_gate_geom(x_mel, g2i, floor=tcr_floor)
        gt_mel, mhc_ratios = tgt_gate_geom(x_mel, g2i, "human", floor=tgt_floor)
        perm_tgts = [tgt_gate_geom(x_mel[pidx], g2i, "human", floor=tgt_floor)[0] for pidx in perm_indices]
        mean_perm_tgt = float(np.mean(perm_tgts))

        min_tcell_g_eff = min(min_tcell_g_eff, ge_tc)
        max_mel_g_eff = max(max_mel_g_eff, ge_mel)
        if not (gt_mel > mean_perm_tgt):
            all_mel_tgt_gt_perm = False

        gate_info["per_experiment"][exp_name] = {
            "tcell_g_eff": ge_tc,
            "tcell_subunit_rms_ratios": tc_ratios,
            "mel624_g_eff": ge_mel,
            "mel624_subunit_rms_ratios": mel_ratios,
            "mel624_g_tgt": gt_mel,
            "mel624_mhc_i_rms_ratios": mhc_ratios,
            "mel624_perm_g_tgt_mean": mean_perm_tgt,
            "mel624_perm_g_tgt_seeds": perm_tgts,
        }
        print(
            f"  Gate [{exp_name}]: Tcell g_eff={ge_tc:.6f}, Mel624 g_eff={ge_mel:.6f}, "
            f"Mel624 g_tgt={gt_mel:.6f} vs E[perm]={mean_perm_tgt:.6f}",
            flush=True,
        )

    gate_info["min_tcell_g_eff"] = min_tcell_g_eff
    gate_info["max_mel624_g_eff"] = max_mel_g_eff
    gate_info["all_mel624_g_tgt_gt_perm"] = all_mel_tgt_gt_perm

    if min_tcell_g_eff < 0.50:
        raise RuntimeError(f"FAIL-CLOSED: min g_eff(Tcell)={min_tcell_g_eff:.6f} < 0.50")
    if max_mel_g_eff != 0.0:
        raise RuntimeError(f"FAIL-CLOSED: max g_eff(Mel624)={max_mel_g_eff:.6f} != 0.0")
    if not all_mel_tgt_gt_perm:
        raise RuntimeError("FAIL-CLOSED: Mel624 g_tgt <= E[g_tgt(perm)] on at least one replicate")

    # 4. Build operators for cb_only and the 3 Phase 27 arms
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
    adj2_one_0 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    ones2 = np.ones((2, 2), dtype=np.float64)
    ctx_cog = EdgeContext(contact=ones2, soluble=ones2, cognate=ones2)

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "phase": "27",
        "study": "GSE137824",
        "prereg_doc": "benchmarks/PHASE27_PREREG.md",
        "raw_url": GSE137824_URL,
        "raw_sha256": raw_sha,
        "provenance": provenance,
        "delimiter": sep,
        "gene_col_name": gene_col_name,
        "stage_a_input_columns": {f"{e}_{p}": col for (e, p), col in ordered},
        "n_genes": len(genes),
        "steps": STEPS,
        "relaxation_rate": RELAXATION_RATE_6H,
        "perm_seeds": list(PERM_SEEDS),
        "calibration_params": {
            "p27_ext_eff": {"c_syn": c_ext, "gamma_syn": g_ext},
            "p27_tcr_intracellular": {"c_syn": c_intra, "gamma_syn": g_intra},
            "tgt_floor": tgt_floor,
            "tcr_floor": tcr_floor,
            "synapse_use_gene_confidence": use_gene_conf,
        },
        "gates": gate_info,
        "bundles": {},
    }

    # Precompute cb_only rollouts once across all experiments & both populations
    cb_cache: dict[tuple[str, str], np.ndarray] = {}
    for exp_name in EXPERIMENTS:
        x_mel = profiles[(exp_name, "Mel624")]
        x_tc = profiles[(exp_name, "Tcell")]
        st_mel = np.stack([x_mel, x_tc])
        st_tc = np.stack([x_tc, x_mel])
        cb_cache[(exp_name, "Mel624")] = op_cb.rollout(
            st_mel, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_mel,
            relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx_cog,
        )[0]
        cb_cache[(exp_name, "Tcell")] = op_cb.rollout(
            st_tc, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_tc,
            relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx_cog,
        )[0]

    for arm_name, op in arms_ops.items():
        arrays: dict[str, np.ndarray] = {"genes": np.asarray(genes, dtype=str)}
        max_rho_off = 0.0
        max_real_eig = -1e9
        all_contractive = True
        exp_stability: dict[str, Any] = {}

        for exp_name in EXPERIMENTS:
            x_mel = profiles[(exp_name, "Mel624")]
            x_tc = profiles[(exp_name, "Tcell")]
            arrays[f"own|{exp_name}|Mel624"] = x_mel
            arrays[f"own|{exp_name}|Tcell"] = x_tc

            for rec_name, rec_vec, snd_vec in (
                ("Mel624", x_mel, x_tc),
                ("Tcell", x_tc, x_mel),
            ):
                st = np.stack([rec_vec, snd_vec])
                arrays[f"{exp_name}|{rec_name}|two_way"] = op.rollout(
                    st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                    relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx_cog,
                )[0]
                arrays[f"{exp_name}|{rec_name}|one_way"] = op.rollout(
                    st, adj2_one_0, n_steps=STEPS, dt=1.0, homeostatic_targets=st,
                    relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx_cog,
                )[0]
                arrays[f"{exp_name}|{rec_name}|cb_only"] = cb_cache[(exp_name, rec_name)]
                for pi, pidx in enumerate(perm_indices):
                    st_p = np.stack([rec_vec, snd_vec[pidx]])
                    arrays[f"{exp_name}|{rec_name}|perm_{pi}"] = op.rollout(
                        st_p, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p,
                        relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx_cog,
                    )[0]

            # Verify true coupled stability at t0 and t_end
            st_pair = np.stack([x_mel, x_tc])
            stb = op.check_rollout_stability(
                st_pair, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_pair,
                relaxation_rate=RELAXATION_RATE_6H, edge_context=ctx_cog,
            )
            e_rho = float(stb["max_rho_off"])
            e_re = float(stb["max_real_eig_total"])
            e_ok = bool(stb["contractive"] and e_rho < 1.0 and e_re < 1.0)
            exp_stability[exp_name] = {
                "max_rho_off": e_rho,
                "max_real_eig_total": e_re,
                "contractive": e_ok,
            }
            max_rho_off = max(max_rho_off, e_rho)
            max_real_eig = max(max_real_eig, e_re)
            if not e_ok:
                all_contractive = False

        if not all_contractive or max_rho_off >= 1.0 or max_real_eig >= 1.0:
            raise RuntimeError(
                f"FAIL-CLOSED: coupled stability check failed for {arm_name}: "
                f"contractive={all_contractive}, max_rho_off={max_rho_off:.6f}, "
                f"max_real_eig_total={max_real_eig:.6f}"
            )

        out_npz = atomic_savez_compressed(BUNDLE_DIR / f"gse137824_{arm_name}.npz", **arrays)
        b_sha = sha256_file(out_npz)
        manifest["bundles"][arm_name] = {
            "npz": out_npz.name,
            "sha256": b_sha,
            "n_arrays": len(arrays),
            "max_rho_off": max_rho_off,
            "max_real_eig_total": max_real_eig,
            "contractive": all_contractive,
            "per_experiment_stability": exp_stability,
        }
        print(
            f"  FROZEN {out_npz.name} sha256={b_sha[:16]}.. "
            f"max_rho_off={max_rho_off:.5f} max_real_eig={max_real_eig:.3e}",
            flush=True,
        )

    m_path = MANIFEST_DIR / "gse137824_stage_a_manifest.json"
    atomic_write_text(m_path, json.dumps(manifest, indent=2) + "\n")
    m_sha = sha256_file(m_path)
    print(f"\nSaved Stage-A manifest to {m_path}", flush=True)
    print(f"MANIFEST_SHA256={m_sha}", flush=True)


if __name__ == "__main__":
    main()

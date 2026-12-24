"""Phase 24 Stage A: Stream ONLY `Timepoint == "0d"` monoculture columns from
`GSE185214_scRNAseq_counts.txt.gz` and freeze prospective forecasts for all 3 pre-registered arms:
  - baseline (ligand_induction_mode="none")
  - fix1b_nn_purified_top5 (ligand_induction_mode="nichenet_v2_ligands")
  - fix2_23a_22b_sign_agree (ligand_induction_mode="cytokine_dict_ligands")

See benchmarks/PHASE24_PREREG_GSE185214.md.
Zero outcome columns (1d/2d/3d/14d) are ever read or summed in Stage A.
Exclusive "xb" writes to benchmarks/phase24_frozen/ + clean git commit check. Zero-GPU.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.diagnostics import transform_log1p
from benchmarks.fetch_phase21 import OUT, REG, fetch, sha256
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

PATIENTS = ("8167", "8539", "8673", "8977", "9057")
CONSTRUCTS = ("2173", "806", "CD19")
COGNATE_NONCOGNATE = 0.300
TAU_HOURS = 96.0
HOURS_3D = 72.0
STEPS = 4
MIN_CELLS = 50
FROZEN_DIR = ROOT / "phase24_frozen"

PINNED_SHA256 = {
    "p16_human": "9b1ed42b9ddc2a1597a43e228996318a69b11ecca40dd6f612bed76a5af99d30",
    "lr_human": "2cb27253570178f7d90e61dd5eb424cf755d21f93e61f1f0513cc98307732eaa",
    "fix1b_human": "4aa1d9703259493e28279f2e8defd0fb84ae29c6892661262e00582ca60dcf26",
    "fix2_human": "87d4e7c9f9611b7ef70e1fc5a6e7a80b23c55b69de6a4b4ab1722e1ae3428383",
    "metadata": "583c9d2adac243ffc43669754a2a1e4a14c798eb5b71068a1ea9a3a2260c71f3",
}


def require_clean_git() -> str:
    paths = [
        "simulator",
        "benchmarks/diagnostics.py",
        "benchmarks/fetch_phase21.py",
        "benchmarks/PHASE24_PREREG_GSE185214.md",
        "benchmarks/phase24_gse185214_stage_a.py",
    ]
    st = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths],
        capture_output=True, text=True, cwd=REPO, check=True,
    )
    if st.stdout.strip():
        raise SystemExit("Refusing to freeze Stage A with uncommitted code/prereg:\n" + st.stdout.strip())
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, cwd=REPO, check=True,
    )
    return rev.stdout.strip()


def load_stage_a_baseline_pseudobulk(meta_path: Path, counts_path: Path) -> tuple[list[str], dict[str, np.ndarray], dict[str, int]]:
    """Stream-parse ONLY Timepoint=='0d' monoculture cells from GSE185214_scRNAseq_counts.txt.gz."""
    # Map barcode -> unit_name ONLY for 0d baselines
    bc_to_unit: dict[str, str] = {}
    with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row["Timepoint"] != "0d":
                continue  # NEVER include any non-0d barcode in Stage A
            tu, ca, ct = row["Tumor"], row["CART"], row["CellType"]
            if ct == "Neoplastic" and ca == "Untreated" and tu in PATIENTS:
                bc_to_unit[row["CellBarcode"]] = f"Neoplastic|{tu}|0d"
            elif ct == "T cell" and tu == "Tcells" and ca in CONSTRUCTS:
                bc_to_unit[row["CellBarcode"]] = f"Tcell|{ca}|0d"

    unit_names = [f"Neoplastic|{p}|0d" for p in PATIENTS] + [f"Tcell|{c}|0d" for c in CONSTRUCTS]
    unit_to_id = {u: i for i, u in enumerate(unit_names)}
    n_units = len(unit_names)

    gene_sums: dict[str, np.ndarray] = {}
    gene_order: list[str] = []

    with gzip.open(counts_path, "rt", encoding="utf-8") as fh:
        hdr_line = fh.readline().rstrip("\r\n")
        delim = "\t" if "\t" in hdr_line else (" " if " " in hdr_line else ",")
        hdr_tokens = [tok.strip().strip('"') for tok in hdr_line.split(delim) if tok.strip() != ""]

        # Peek first data line to detect whether header has a leading gene-column name
        first_line = fh.readline().rstrip("\r\n")
        first_parts = first_line.split(delim)
        if len(first_parts) == len(hdr_tokens) + 1:
            barcodes = hdr_tokens
        elif len(first_parts) == len(hdr_tokens):
            barcodes = hdr_tokens[1:]
        else:
            raise ValueError(
                f"Header/row column count mismatch in {counts_path.name}: header={len(hdr_tokens)}, row={len(first_parts)}"
            )
        if len(set(barcodes)) != len(barcodes):
            raise ValueError(f"Duplicate barcodes detected in {counts_path.name}")

        # Build compact index arrays strictly for 0d baseline columns
        valid_col_idx: list[int] = []
        valid_unit_ids: list[int] = []
        cell_counts = {u: 0 for u in unit_names}
        for col_j, bc in enumerate(barcodes):
            u = bc_to_unit.get(bc)
            if u is not None:
                valid_col_idx.append(col_j)
                valid_unit_ids.append(unit_to_id[u])
                cell_counts[u] += 1

        for u, cnt in cell_counts.items():
            if cnt < MIN_CELLS:
                raise ValueError(f"Stage-A baseline unit {u} has only {cnt} < {MIN_CELLS} cells")

        n_bc = len(barcodes)
        print(f"  Streaming 0d columns ({len(valid_col_idx)} / {n_bc} total cells) across {n_units} baseline units ...", flush=True)

    # Use chunked C-engine pandas.read_csv with usecols so non-0d columns are skipped in C
    # without ever being parsed as numbers; sum each chunk via BLAS matmul.
    usecols = [0] + [j + 1 for j in valid_col_idx]
    # Indicator matrix M[k, u] = 1 iff k-th kept column belongs to unit u
    ind_mat = np.zeros((len(valid_col_idx), n_units), dtype=np.float64)
    ind_mat[np.arange(len(valid_col_idx)), valid_unit_ids] = 1.0

    n_rows = 0
    reader = pd.read_csv(
        counts_path,
        sep=delim,
        header=None,
        skiprows=1,
        usecols=usecols,
        chunksize=250,
        engine="c",
    )
    for chunk in reader:
        g_syms = chunk.iloc[:, 0].astype(str).str.strip().str.strip('"').str.upper().tolist()
        vals = chunk.iloc[:, 1:].to_numpy(dtype=np.float64, copy=False)
        sums_chunk = vals @ ind_mat  # [chunk_rows, n_units]
        for r_i, g_sym in enumerate(g_syms):
            if not g_sym:
                continue
            if g_sym not in gene_sums:
                gene_order.append(g_sym)
                gene_sums[g_sym] = sums_chunk[r_i].copy()
            else:
                gene_sums[g_sym] += sums_chunk[r_i]
        n_rows += len(g_syms)
        if n_rows % 5000 < len(g_syms):
            print(f"    parsed {n_rows} gene rows ...", flush=True)

    print(f"  Finished streaming {n_rows} rows -> {len(gene_order)} unique uppercased genes.", flush=True)
    raw_mat = np.stack([gene_sums[g] for g in gene_order], axis=1)  # [n_units, G]
    logp_mat = transform_log1p(raw_mat, "counts")
    pb_logp = {u: logp_mat[i] for i, u in enumerate(unit_names)}
    return gene_order, pb_logp, cell_counts


def _identifiability_stats(
    op: PairwiseCytoSigOperator,
    own: np.ndarray,
    other: np.ndarray,
    y2: np.ndarray,
    y1: np.ndarray,
    ctx: EdgeContext,
) -> dict[str, float | int | bool]:
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    agg_one = op.aggregate_messages(np.stack([own, other]), one, edge_context=ctx)[0]
    active = np.abs(agg_one) > 0.0
    diff = np.abs(y2 - y1)
    shift1 = np.abs(y1 - own)
    n_act = int(active.sum())
    if n_act > 0:
        med_diff_act = float(np.median(diff[active]))
        med_shift_act = float(np.median(shift1[active]))
        rel_med_act = med_diff_act / max(med_shift_act, 1e-12)
    else:
        med_diff_act = med_shift_act = rel_med_act = 0.0
    max_diff = float(diff.max())
    l1_diff_all = float(diff.sum())
    rho_loop = op.estimate_intercellular_loop_gain(np.stack([own, other]), two, edge_context=ctx)
    identifiable = bool(
        n_act >= 10
        and (rel_med_act >= 1e-3 or (max_diff >= 1e-2 and l1_diff_all >= 0.1))
    )
    return dict(
        n_active_responders=n_act,
        med_diff_active=med_diff_act,
        rel_med_active=rel_med_act,
        max_diff=max_diff,
        l1_diff_all=l1_diff_all,
        rho_loop=float(rho_loop),
        identifiable=identifiable,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--p24-priors-dir", type=Path, default=ROOT / "data/phase24_priors")
    args = ap.parse_args()

    commit = require_clean_git()
    meta_path = OUT / "GSE185214_metadata.txt.gz"
    fix1b_p = args.p24_priors_dir / "ligand_induction_fix1b_nn_purified_top5_human.npz"
    fix2_p = args.p24_priors_dir / "ligand_induction_fix2_23a_22b_sign_agree_human.npz"

    # Verify all pinned SHA-256 digests fail-closed
    for key, p in (
        ("p16_human", args.p16_human_npz),
        ("lr_human", args.lr_human_tsv),
        ("fix1b_human", fix1b_p),
        ("fix2_human", fix2_p),
        ("metadata", meta_path),
    ):
        if not p.exists():
            raise SystemExit(f"Missing pinned input {key}: {p}")
        got = sha256(p)
        if got != PINNED_SHA256[key]:
            raise SystemExit(f"SHA-256 mismatch for {key} ({p.name}): expected {PINNED_SHA256[key]}, got {got}")

    # Fetch GSE185214_scRNAseq_counts.txt.gz via allowlisted fetcher (trust-on-first-use SHA-256 recorded)
    print(f"Fetching/verifying GSE185214_scRNAseq_counts.txt.gz at commit {commit} ...", flush=True)
    counts_path = fetch("GSE185214", "GSE185214_scRNAseq_counts.txt.gz")
    counts_sha = sha256(counts_path)
    print(f"  GSE185214_scRNAseq_counts.txt.gz sha256={counts_sha}", flush=True)

    genes, pb_logp, cell_counts = load_stage_a_baseline_pseudobulk(meta_path, counts_path)
    FROZEN_DIR.mkdir(exist_ok=True)

    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    zero = np.zeros((2, 2), dtype=np.float64)

    arms = (
        ("baseline", "none", None, None),
        ("fix1b_nn_purified_top5", "nichenet_v2_ligands", fix1b_p, PINNED_SHA256["fix1b_human"]),
        ("fix2_23a_22b_sign_agree", "cytokine_dict_ligands", fix2_p, PINNED_SHA256["fix2_human"]),
    )

    for arm_name, lig_mode, lig_npz, lig_sha in arms:
        priors = CytoSigPriors.from_npz(
            genes, args.p16_human_npz, args.lr_human_tsv, ligand_induction_npz_path=lig_npz
        )
        cfg = replace(
            PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
            competition_power=priors.competition_power if priors.competition_power is not None else 1,
            ligand_induction_mode=lig_mode,
        )
        op = PairwiseCytoSigOperator(priors, cfg)

        out: dict[str, np.ndarray] = {}
        keys: list[str] = []
        diag: dict[str, dict] = {}

        for pat in PATIENTS:
            own_neo = pb_logp[f"Neoplastic|{pat}|0d"]
            for ca in CONSTRUCTS:
                is_cog = ca in ("2173", "806")
                other_t = pb_logp[f"Tcell|{ca}|0d"]
                swap_t = pb_logp["Tcell|CD19|0d"] if is_cog else pb_logp["Tcell|2173|0d"]
                ctx = EdgeContext(
                    contact=ones,
                    soluble=ones,
                    cognate=ones * (1.0 if is_cog else COGNATE_NONCOGNATE),
                )

                def _run_neo(s_vec: np.ndarray, adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    end = op.rollout(
                        np.stack([own_neo, s_vec]),
                        adj,
                        n_steps=STEPS,
                        dt=HOURS_3D / TAU_HOURS,
                        homeostatic_targets=np.stack([own_neo, s_vec]),
                        relaxation_rate=1.0,
                        edge_context=ctx,
                    )
                    return end[0], end[1]

                y2, y2_t = _run_neo(other_t, two)
                y1, _ = _run_neo(other_t, one)
                ys, _ = _run_neo(swap_t, two)
                yu, _ = _run_neo(other_t, zero)

                k = f"Neoplastic|{pat}|{ca}|3d"
                keys.append(k)
                out[k + "|own"] = own_neo
                out[k + "|two_way"] = y2
                out[k + "|one_way"] = y1
                out[k + "|partner_swap"] = ys
                out[k + "|uncoupled"] = yu
                # Also store T-cell side (secondary descriptive) from the exact same coupled rollout
                out[f"Tcell|{pat}|{ca}|3d|own"] = other_t
                out[f"Tcell|{pat}|{ca}|3d|two_way"] = y2_t
                out[f"Tcell|{pat}|{ca}|3d|one_way"] = op.rollout(
                    np.stack([other_t, own_neo]),
                    one,
                    n_steps=STEPS,
                    dt=HOURS_3D / TAU_HOURS,
                    homeostatic_targets=np.stack([other_t, own_neo]),
                    relaxation_rate=1.0,
                    edge_context=ctx,
                )[0]

                diag[k] = _identifiability_stats(op, own_neo, other_t, y2, y1, ctx)

        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError(f"Non-finite forecast in GSE185214 {arm_name}")

        meta = dict(
            study="GSE185214",
            phase="24",
            arm=arm_name,
            stage="A_0d_mono_only",
            code_commit=commit,
            tau_hours=TAU_HOURS,
            hours_3d=HOURS_3D,
            steps=STEPS,
            config=asdict(cfg),
            edge_context_params={"cognate_2173_806": 1.0, "cognate_CD19": COGNATE_NONCOGNATE},
            keys=keys,
            baseline_cells=cell_counts,
            genes=genes,
            counts_sha256=counts_sha,
            metadata_sha256=PINNED_SHA256["metadata"],
            priors_sha256=PINNED_SHA256["p16_human"],
            lr_sha256=PINNED_SHA256["lr_human"],
            ligand_induction_sha256=lig_sha,
            stage_a_identifiability_3d=diag,
        )
        path = FROZEN_DIR / f"GSE185214_{arm_name}.npz"
        with path.open("xb") as fh:
            np.savez_compressed(fh, metadata=json.dumps(meta, sort_keys=True), **out)
        h = sha256(path)
        (FROZEN_DIR / f"GSE185214_{arm_name}.sha256").write_text(h + "\n", encoding="utf-8", newline="\n")

        cog_keys = [k for k in keys if "|2173|" in k or "|806|" in k]
        id_cog = sum(1 for k in cog_keys if diag[k]["identifiable"])
        max_rho = max(diag[k]["rho_loop"] for k in keys)
        max_d = max(diag[k]["max_diff"] for k in cog_keys)
        print(
            f"[GSE185214 {arm_name:24s}] sha={h[:12]}.. | cog_ident={id_cog}/{len(cog_keys)} "
            f"| max|2-1|={max_d:.4f} | max_rho={max_rho:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

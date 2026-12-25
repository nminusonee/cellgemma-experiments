"""Phase 24 Stage B (Single-Shot Prospective Outcome Reveal on GSE185214):
Strictly verifies SHA-256 of every frozen Stage-A bundle in `benchmarks/phase24_frozen/`
before streaming `Timepoint == "3d"` outcome columns from `GSE185214_scRNAseq_counts.txt.gz`
and scoring all 3 pre-registered arms side-by-side:
  - baseline
  - fix1b_nn_purified_top5
  - fix2_23a_22b_sign_agree

See benchmarks/PHASE24_PREREG_GSE185214.md. Zero-GPU.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.diagnostics import transform_log1p
from benchmarks.fetch_phase21 import OUT, REG, sha256
from benchmarks.phase24_gse185214_stage_a import (
    CONSTRUCTS,
    FROZEN_DIR,
    MIN_CELLS,
    PATIENTS,
)
from simulator.pairwise_cytosig import CytoSigPriors

ARMS = ("baseline", "fix1b_nn_purified_top5", "fix2_23a_22b_sign_agree")
REPORT_PATH = ROOT / "data" / "phase24_audit" / "phase24_gse185214_stage_b_results.json"


def _verify_and_load_bundle(arm_name: str) -> tuple[dict, dict[str, np.ndarray]]:
    npz_p = FROZEN_DIR / f"GSE185214_{arm_name}.npz"
    sha_p = FROZEN_DIR / f"GSE185214_{arm_name}.sha256"
    expected = sha_p.read_text(encoding="utf-8").strip()
    got = sha256(npz_p)
    if got != expected:
        raise ValueError(f"Frozen bundle SHA-256 mismatch for {npz_p.name}: expected {expected}, got {got}")
    with np.load(npz_p, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        arrays = {k: z[k] for k in z.files if k != "metadata"}
    return meta, arrays


def load_stage_b_outcomes(
    meta_path: Path, counts_path: Path, expected_genes: list[str]
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Stream-parse ONLY Timepoint=='3d' Neoplastic and T cell units (>= MIN_CELLS)."""
    bc_to_unit: dict[str, str] = {}
    with gzip.open(meta_path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row["Timepoint"] != "3d":
                continue
            tu, ca, ct = row["Tumor"], row["CART"], row["CellType"]
            if tu in PATIENTS and ca in CONSTRUCTS:
                if ct == "Neoplastic":
                    bc_to_unit[row["CellBarcode"]] = f"Neoplastic|{tu}|{ca}|3d"
                elif ct == "T cell":
                    bc_to_unit[row["CellBarcode"]] = f"Tcell|{tu}|{ca}|3d"

    all_units = sorted(set(bc_to_unit.values()))
    unit_to_id = {u: i for i, u in enumerate(all_units)}
    n_units = len(all_units)

    gene_sums: dict[str, np.ndarray] = {}
    gene_order: list[str] = []

    with gzip.open(counts_path, "rb") as fh:
        hdr_line = fh.readline().rstrip(b"\r\n")
        delim_b = b"\t" if b"\t" in hdr_line else (b" " if b" " in hdr_line else b",")
        hdr_tokens = [tok.strip().strip(b'"').decode("utf-8") for tok in hdr_line.split(delim_b) if tok.strip()]
        first_line = fh.readline().rstrip(b"\r\n")
        first_parts = first_line.split(delim_b)
        barcodes = hdr_tokens if len(first_parts) == len(hdr_tokens) + 1 else hdr_tokens[1:]
        n_bc = len(barcodes)

        unit_cols: list[list[int]] = [[] for _ in range(n_units)]
        cell_counts = {u: 0 for u in all_units}
        for col_j, bc in enumerate(barcodes):
            u = bc_to_unit.get(bc)
            if u is not None:
                unit_cols[unit_to_id[u]].append(col_j + 1)
                cell_counts[u] += 1

        n_kept = sum(cell_counts.values())
        print(f"  Streaming 3d outcome columns ({n_kept} / {n_bc} total cells) ...", flush=True)
        zero_b = b"0"

        def _process_parts(parts: list[bytes]) -> None:
            if len(parts) != n_bc + 1:
                raise ValueError(f"Row has {len(parts)} cols, expected {n_bc + 1}")
            g_sym = parts[0].strip().strip(b'"').decode("utf-8").upper()
            if not g_sym:
                return
            row_sums = np.empty(n_units, dtype=np.float64)
            for uid, cols in enumerate(unit_cols):
                s = 0
                for j in cols:
                    v = parts[j]
                    if v != zero_b:
                        s += int(v)
                row_sums[uid] = float(s)
            if g_sym not in gene_sums:
                gene_order.append(g_sym)
                gene_sums[g_sym] = row_sums
            else:
                gene_sums[g_sym] += row_sums

        _process_parts(first_parts)
        n_rows = 1
        for raw_line in fh:
            if not raw_line.strip():
                continue
            _process_parts(raw_line.rstrip(b"\r\n").split(delim_b))
            n_rows += 1
            if n_rows % 2000 == 0:
                print(f"    parsed {n_rows} gene rows ...", flush=True)

    if gene_order != expected_genes:
        raise ValueError("Stage-B gene panel mismatch vs frozen Stage-A genes")

    kept_units = [u for u in all_units if cell_counts[u] >= MIN_CELLS]
    kept_ids = [unit_to_id[u] for u in kept_units]
    raw_mat = np.stack([gene_sums[g][kept_ids] for g in gene_order], axis=1)
    logp_mat = transform_log1p(raw_mat, "counts")
    obs_logp = {u: logp_mat[i] for i, u in enumerate(kept_units)}
    return obs_logp, cell_counts


def _prior_gene_mask(genes: list[str], p16_h: Path, lr_h: Path, expr_mat: np.ndarray) -> np.ndarray:
    pr = CytoSigPriors.from_npz(genes, p16_h, lr_h)
    in_resp = np.abs(pr.response_matrix).sum(axis=1) > 0.0
    in_lr = np.zeros(len(genes), dtype=bool)
    for edges in pr.cytokine_lr_edges:
        for li, ri in edges:
            in_lr[li] = True
            in_lr[ri] = True
    expr_frac = (expr_mat > 0.0).mean(axis=0)
    return (in_resp | in_lr) & (expr_frac >= 0.10)


def _metrics(pred_d: np.ndarray, obs_d: np.ndarray, mask: np.ndarray) -> dict[str, float | int | None]:
    p = pred_d[mask]
    o = obs_d[mask]
    n = int(p.size)
    if n == 0:
        return dict(n_genes=0, spearman=None, sign_agree_nz=None, mae=None)
    mae = float(np.mean(np.abs(p - o)))
    if np.all(p == p[0]) or np.all(o == o[0]):
        sp = None
    else:
        r = float(spearmanr(p, o).statistic)
        sp = r if np.isfinite(r) else None
    nz = o != 0.0
    sign_nz = float(np.mean(np.sign(p[nz]) == np.sign(o[nz]))) if np.any(nz) else None
    return dict(n_genes=n, spearman=sp, sign_agree_nz=sign_nz, mae=mae)


def _top500_metrics(pred_d: np.ndarray, obs_d: np.ndarray, g_mask: np.ndarray) -> dict[str, float | int | None]:
    p = pred_d[g_mask]
    o = obs_d[g_mask]
    k = min(500, o.size)
    idx = np.argsort(-np.abs(o))[:k]
    pt, ot = p[idx], o[idx]
    mae = float(np.mean(np.abs(pt - ot)))
    if np.all(pt == pt[0]) or np.all(ot == ot[0]):
        sp = None
    else:
        r = float(spearmanr(pt, ot).statistic)
        sp = r if np.isfinite(r) else None
    nz = ot != 0.0
    sign_nz = float(np.mean(np.sign(pt[nz]) == np.sign(ot[nz]))) if np.any(nz) else None
    return dict(n_genes=k, spearman=sp, sign_agree_nz=sign_nz, mae=mae)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    args = ap.parse_args()

    meta0, arr0 = _verify_and_load_bundle("baseline")
    genes = meta0["genes"]
    counts_path = OUT / "GSE185214_scRNAseq_counts.txt.gz"
    meta_path = OUT / "GSE185214_metadata.txt.gz"
    if sha256(counts_path) != meta0["counts_sha256"]:
        raise ValueError("Counts SHA-256 mismatch vs frozen Stage-A metadata")

    obs_logp, obs_cells = load_stage_b_outcomes(meta_path, counts_path, genes)
    neo_keys = [k for k in meta0["keys"] if k in obs_logp]
    print(f"Loaded {len(neo_keys)}/15 primary Neoplastic 3d units.", flush=True)

    all_vecs = [arr0[k + "|own"] for k in neo_keys] + [obs_logp[k] for k in neo_keys]
    g_mask = _prior_gene_mask(genes, args.p16_human_npz, args.lr_human_tsv, np.stack(all_vecs))
    print(f"Pre-registered |G| = {int(g_mask.sum())} / {len(genes)}", flush=True)

    report = {
        "study": "GSE185214",
        "phase": "24",
        "status": "prospective_single_shot_reveal",
        "n_genes_G": int(g_mask.sum()),
        "outcome_cells": obs_cells,
        "arms": {},
    }

    for arm_name in ARMS:
        meta, arr = _verify_and_load_bundle(arm_name)
        diag = meta["stage_a_identifiability_3d"]
        unit_scores = {}

        for k in neo_keys:
            own = arr[k + "|own"]
            obs_d = obs_logp[k] - own
            y2 = arr[k + "|two_way"]
            y1 = arr[k + "|one_way"]
            ys = arr[k + "|partner_swap"]
            yu = arr[k + "|uncoupled"]
            # Active responder mask: genes where coupled prediction differs from pure basal_attenuation
            # Approximation using exact Stage-A difference: genes where |y1 - yu| > 1e-9 or |y2 - yu| > 1e-9
            # Note: since yu == own and basal_attenuation shifts all expressed genes uniformly,
            # identify active cytokine responders as genes where |y2 - y1| > 1e-9 OR |y1 - (1-0.017*(1-e^-dt))*own| > 1e-5
            decay = float(np.exp(-meta["hours_3d"] / meta["tau_hours"]))
            beta_eff = 0.017 * (1.0 - decay)
            pure_cb = (1.0 - beta_eff) * own
            act_mask = g_mask & ((np.abs(y1 - pure_cb) > 1e-4) | (np.abs(y2 - pure_cb) > 1e-4))

            preds = {"two_way": y2 - own, "one_way": y1 - own, "partner_swap": ys - own, "uncoupled": yu - own}
            unit_scores[k] = {
                "n_active_resp": int(act_mask.sum()),
                "rho_loop": diag[k]["rho_loop"],
                "max_2_minus_1": diag[k]["max_diff"],
                "full_G": {m: _metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
                "active_resp": {m: _metrics(pd, obs_d, act_mask) for m, pd in preds.items()},
                "top500": {m: _top500_metrics(pd, obs_d, g_mask) for m, pd in preds.items()},
            }

        # Evaluate pre-registered primary gate on cognate Neoplastic units (n=10 across 5 patients)
        cog_keys = [k for k in neo_keys if "|2173|" in k or "|806|" in k]
        id_cog = sum(1 for k in cog_keys if diag[k]["identifiable"])
        max_rho = max(diag[k]["rho_loop"] for k in neo_keys)

        def _get_sp(k: str, view: str, m: str) -> float | None:
            return unit_scores[k][view][m]["spearman"]

        # Criterion 2: two_way > one_way on active_resp Spearman
        act_2v1_units = sum(
            1 for k in cog_keys
            if _get_sp(k, "active_resp", "two_way") is not None
            and _get_sp(k, "active_resp", "one_way") is not None
            and _get_sp(k, "active_resp", "two_way") > _get_sp(k, "active_resp", "one_way")
        )
        act_margins = [
            _get_sp(k, "active_resp", "two_way") - _get_sp(k, "active_resp", "one_way")
            for k in cog_keys
            if _get_sp(k, "active_resp", "two_way") is not None and _get_sp(k, "active_resp", "one_way") is not None
        ]
        med_act_margin = float(np.median(act_margins)) if act_margins else 0.0

        # Patient-averaged DiD (cognate vs CD19 non-cognate)
        did_wins = 0
        pat_2v1_wins = 0
        pat_swap_wins_act = 0
        pat_swap_wins_full = 0
        for pat in PATIENTS:
            c_advs = []
            for ca in ("2173", "806"):
                kk = f"Neoplastic|{pat}|{ca}|3d"
                s2, s1 = _get_sp(kk, "active_resp", "two_way"), _get_sp(kk, "active_resp", "one_way")
                if s2 is not None and s1 is not None:
                    c_advs.append(s2 - s1)
            nc_k = f"Neoplastic|{pat}|CD19|3d"
            n2, n1 = _get_sp(nc_k, "active_resp", "two_way"), _get_sp(nc_k, "active_resp", "one_way")
            if c_advs and n2 is not None and n1 is not None:
                if float(np.mean(c_advs)) > (n2 - n1):
                    did_wins += 1
            if c_advs and float(np.mean(c_advs)) > 0.0:
                pat_2v1_wins += 1

            # Patient-averaged partner_swap
            for view, acc in (("active_resp", "act"), ("full_G", "full")):
                sw_d = []
                for ca in ("2173", "806"):
                    kk = f"Neoplastic|{pat}|{ca}|3d"
                    s2, ss = _get_sp(kk, view, "two_way"), _get_sp(kk, view, "partner_swap")
                    if s2 is not None and ss is not None:
                        sw_d.append(s2 - ss)
                if sw_d and float(np.mean(sw_d)) > 0.0:
                    if acc == "act":
                        pat_swap_wins_act += 1
                    else:
                        pat_swap_wins_full += 1

        swap_act_units = sum(
            1 for k in cog_keys
            if _get_sp(k, "active_resp", "two_way") is not None
            and _get_sp(k, "active_resp", "partner_swap") is not None
            and _get_sp(k, "active_resp", "two_way") > _get_sp(k, "active_resp", "partner_swap")
        )
        swap_full_units = sum(
            1 for k in cog_keys
            if _get_sp(k, "full_G", "two_way") is not None
            and _get_sp(k, "full_G", "partner_swap") is not None
            and _get_sp(k, "full_G", "two_way") > _get_sp(k, "full_G", "partner_swap")
        )
        top500_vs_unc = sum(
            1 for k in cog_keys
            if unit_scores[k]["top500"]["two_way"]["mae"] < unit_scores[k]["top500"]["uncoupled"]["mae"]
        )
        full_2v1_units = sum(
            1 for k in cog_keys
            if _get_sp(k, "full_G", "two_way") is not None
            and _get_sp(k, "full_G", "one_way") is not None
            and _get_sp(k, "full_G", "two_way") > _get_sp(k, "full_G", "one_way")
        )
        top500_2v1_units = sum(
            1 for k in cog_keys
            if _get_sp(k, "top500", "two_way") is not None
            and _get_sp(k, "top500", "one_way") is not None
            and _get_sp(k, "top500", "two_way") > _get_sp(k, "top500", "one_way")
        )

        # Three-way verdict per PHASE24_PREREG_GSE185214.md
        if id_cog < 8 or len(neo_keys) < 12:
            verdict = "INCONCLUSIVE"
        else:
            c1 = max_rho < 1.0 and id_cog >= 8
            c2 = (act_2v1_units >= 8 or pat_2v1_wins >= 4) and med_act_margin > 0.0
            c3 = did_wins >= 4
            c4 = (
                (swap_act_units >= 7 or swap_full_units >= 7 or pat_swap_wins_act >= 4 or pat_swap_wins_full >= 4)
                and top500_vs_unc >= 8
            )
            verdict = "GO (prospective)" if (c1 and c2 and c3 and c4) else "NO-GO"

        gate_summary = {
            "verdict": verdict,
            "max_rho": float(max_rho),
            "identifiable_cognate": f"{id_cog}/{len(cog_keys)}",
            "active_resp_2gt1_units": f"{act_2v1_units}/{len(cog_keys)}",
            "active_resp_2gt1_patients": f"{pat_2v1_wins}/5",
            "median_active_resp_2_minus_1": med_act_margin,
            "did_cognate_gt_cd19_patients": f"{did_wins}/5",
            "swap_active_resp_units": f"{swap_act_units}/{len(cog_keys)}",
            "swap_full_G_units": f"{swap_full_units}/{len(cog_keys)}",
            "swap_patients_act_full": f"{pat_swap_wins_act}/5, {pat_swap_wins_full}/5",
            "top500_mae_lt_uncoupled": f"{top500_vs_unc}/{len(cog_keys)}",
            "full_G_2gt1_units": f"{full_2v1_units}/{len(cog_keys)}",
            "top500_2gt1_units": f"{top500_2v1_units}/{len(cog_keys)}",
            "mean_sp_cognate_full_G": float(np.mean([_get_sp(k, "full_G", "two_way") for k in cog_keys if _get_sp(k, "full_G", "two_way") is not None])),
            "mean_sp_cognate_active": float(np.mean([_get_sp(k, "active_resp", "two_way") for k in cog_keys if _get_sp(k, "active_resp", "two_way") is not None])),
            "mean_sp_cognate_top500": float(np.mean([_get_sp(k, "top500", "two_way") for k in cog_keys if _get_sp(k, "top500", "two_way") is not None])),
        }
        report["arms"][arm_name] = {"gate": gate_summary, "units": unit_scores}

        print(f"\n=== [{arm_name}] VERDICT = {verdict} ===", flush=True)
        print(
            f"  max_rho={max_rho:.4f} | cog_ident={id_cog}/{len(cog_keys)} | "
            f"act(2>1={act_2v1_units}/10, pat={pat_2v1_wins}/5, med={med_act_margin:+.5f}) | "
            f"DiD(cog>CD19)={did_wins}/5",
            flush=True,
        )
        print(
            f"  swap(act={swap_act_units}/10 [pat {pat_swap_wins_act}/5], full={swap_full_units}/10 [pat {pat_swap_wins_full}/5]) | "
            f"top500<unc={top500_vs_unc}/10 | full_G 2>1={full_2v1_units}/10 | top500 2>1={top500_2v1_units}/10",
            flush=True,
        )
        print(
            f"  mean cognate sp: full_G={gate_summary['mean_sp_cognate_full_G']:.4f} | "
            f"active={gate_summary['mean_sp_cognate_active']:.4f} | top500={gate_summary['mean_sp_cognate_top500']:.4f}",
            flush=True,
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 24 GSE185214 Stage-B prospective report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

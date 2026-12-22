"""Disjoint external co-culture partner-specificity validator (GSE228094: human adipocytes + M1/M2 macrophages).

Strictly zero-leakage: rejects any path referencing FORBIDDEN_STUDIES
(GSE264477, GSE168405, GSE359667, GSE264276).

Evaluates a human calibrated .npz bundle on real 2-day transwell co-culture arms:
  - ACoM1 (Adipocyte + M1 macrophage) vs real partner swap (M2 macrophage) & sender_permutation
  - ACoM2 (Adipocyte + M2 macrophage) vs real partner swap (M1 macrophage) & sender_permutation
  - M1CoA (M1 macrophage + Adipocyte) & M2CoA (M2 macrophage + Adipocyte)
  - Real partner-differential contrast (ACoM1 - ACoM2) MAE vs null and directional correlation
  - Local feedback Lipschitz constant L_fb on real co-culture expression states
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.diagnostics import transform_log1p
from benchmarks.frozen_replay import PermutedSender, soluble_only
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

FORBIDDEN_STUDIES = ("GSE264477", "GSE168405", "GSE359667", "GSE264276")

GSE228094_ARMS = {
    "Acontrol": ("A1", "A2", "A3"),
    "ACoM1": ("A4", "A5", "A6"),
    "ACoM2": ("A7", "A8", "A9"),
    "M1control": ("M16", "M17"),
    "M2control": ("M18", "M19", "M20"),
    "M1CoA": ("M21", "M22", "M23"),
    "M2CoA": ("M24", "M25", "M26"),
}


def _assert_zero_leakage(text: str) -> None:
    upper = text.upper()
    for bad in FORBIDDEN_STUDIES:
        if bad in upper:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: forbidden study '{bad}' in '{text}'")


def load_gse228094_log_cpm(
    counts_gz: Path,
    ens_to_sym: dict[str, str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load GSE228094 STAR raw counts, map Ensembl -> HGNC (summing duplicates), transform to log1p(CPM)."""
    _assert_zero_leakage(str(counts_gz))
    with gzip.open(counts_gz, "rt", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        sample_ids = [c.strip() for c in header[1:]]
        sym_counts: dict[str, np.ndarray] = {}
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != len(sample_ids) + 1:
                continue
            eid = parts[0].strip().split(".")[0]
            sym = ens_to_sym.get(eid)
            if not sym:
                continue
            vals = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
            if sym in sym_counts:
                sym_counts[sym] += vals
            else:
                sym_counts[sym] = vals
    genes = sorted(sym_counts.keys())
    if len(genes) < 5000:
        raise RuntimeError(f"Only {len(genes)} GSE228094 genes mapped to HGNC symbols")
    raw = np.stack([sym_counts[g] for g in genes], axis=1)  # (S, G)
    log_cpm = transform_log1p(raw, "counts")
    return genes, dict(zip(sample_ids, log_cpm))


def evaluate_gse228094(
    npz_path: Path,
    lr_path: Path,
    counts_gz: Path,
    ens_to_sym_json: Path,
    contact_path: Path | None = None,
    steps: int = 4,
) -> dict:
    _assert_zero_leakage(str(npz_path))
    _assert_zero_leakage(str(counts_gz))
    ens_to_sym = json.loads(ens_to_sym_json.read_text(encoding="utf-8"))
    genes, data = load_gse228094_log_cpm(counts_gz, ens_to_sym)

    priors = CytoSigPriors.from_npz(genes, npz_path, lr_path)
    active_priors = soluble_only(priors, contact_path) if contact_path is not None else priors
    cfg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        normalize_scale=True,
        step_scale=priors.alpha_cal if priors.alpha_cal is not None else 0.25,
        competition_power=priors.competition_power if priors.competition_power is not None else 1,
    )

    def _mean_arm(arm: str) -> np.ndarray:
        return np.mean([data[s] for s in GSE228094_ARMS[arm]], axis=0)

    a0 = _mean_arm("Acontrol")
    m1_0 = _mean_arm("M1control")
    m2_0 = _mean_arm("M2control")

    adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    def _sim(own: np.ndarray, partner: np.ndarray, op_cls=PairwiseCytoSigOperator) -> np.ndarray:
        return op_cls(active_priors, cfg).rollout(
            np.stack([own, partner]),
            adj,
            n_steps=steps,
            dt=1.0,
            homeostatic_targets=np.stack([own, partner]),
            relaxation_rate=1.0,
        )[0]

    # Predictions for the 4 real co-culture arms
    pred_a_m1 = _sim(a0, m1_0)
    pred_a_m2 = _sim(a0, m2_0)
    pred_m1_a = _sim(m1_0, a0)
    pred_m2_a = _sim(m2_0, a0)

    perm_a_m1 = _sim(a0, m1_0, PermutedSender)
    perm_a_m2 = _sim(a0, m2_0, PermutedSender)
    perm_m1_a = _sim(m1_0, a0, PermutedSender)
    perm_m2_a = _sim(m2_0, a0, PermutedSender)

    def _group_mae(pred: np.ndarray, arm: str) -> float:
        return float(np.mean([np.mean(np.abs(pred - data[s])) for s in GSE228094_ARMS[arm]]))

    arms_report = {
        "ACoM1": {
            "candidate": _group_mae(pred_a_m1, "ACoM1"),
            "independent": _group_mae(a0, "ACoM1"),
            "scale99": _group_mae(0.99 * a0, "ACoM1"),
            "partner_swap_M2": _group_mae(pred_a_m2, "ACoM1"),
            "sender_permutation": _group_mae(perm_a_m1, "ACoM1"),
        },
        "ACoM2": {
            "candidate": _group_mae(pred_a_m2, "ACoM2"),
            "independent": _group_mae(a0, "ACoM2"),
            "scale99": _group_mae(0.99 * a0, "ACoM2"),
            "partner_swap_M1": _group_mae(pred_a_m1, "ACoM2"),
            "sender_permutation": _group_mae(perm_a_m2, "ACoM2"),
        },
        "M1CoA": {
            "candidate": _group_mae(pred_m1_a, "M1CoA"),
            "independent": _group_mae(m1_0, "M1CoA"),
            "scale99": _group_mae(0.99 * m1_0, "M1CoA"),
            "sender_permutation": _group_mae(perm_m1_a, "M1CoA"),
        },
        "M2CoA": {
            "candidate": _group_mae(pred_m2_a, "M2CoA"),
            "independent": _group_mae(m2_0, "M2CoA"),
            "scale99": _group_mae(0.99 * m2_0, "M2CoA"),
            "sender_permutation": _group_mae(perm_m2_a, "M2CoA"),
        },
    }

    # Real partner-differential contrast: ACoM1 - ACoM2
    obs_diff = _mean_arm("ACoM1") - _mean_arm("ACoM2")
    pred_diff = pred_a_m1 - pred_a_m2
    diff_mae = float(np.mean(np.abs(pred_diff - obs_diff)))
    null_diff_mae = float(np.mean(np.abs(obs_diff)))
    diff_corr = (
        float(np.corrcoef(pred_diff, obs_diff)[0, 1])
        if np.std(pred_diff) > 1e-12 and np.std(obs_diff) > 1e-12
        else 0.0
    )

    # Local feedback Lipschitz check on real GSE228094 co-culture states
    op = PairwiseCytoSigOperator(active_priors, cfg)
    l_fb_m1 = op.estimate_feedback_lipschitz(np.stack([a0, m1_0]), adj)
    l_fb_m2 = op.estimate_feedback_lipschitz(np.stack([a0, m2_0]), adj)

    wins_vs_perm = sum(
        1 for arm_m in arms_report.values() if arm_m["candidate"] < arm_m["sender_permutation"]
    )
    wins_vs_swap = int(arms_report["ACoM1"]["candidate"] < arms_report["ACoM1"]["partner_swap_M2"]) + int(
        arms_report["ACoM2"]["candidate"] < arms_report["ACoM2"]["partner_swap_M1"]
    )

    return {
        "study": "GSE228094",
        "npz": str(npz_path),
        "n_genes": len(genes),
        "competition_power": cfg.competition_power,
        "alpha_cal": cfg.step_scale,
        "has_ligand_km": priors.ligand_km is not None,
        "has_pathway_competence": priors.pathway_competence_edges is not None,
        "wins_vs_sender_permutation": f"{wins_vs_perm}/4",
        "wins_vs_real_partner_swap": f"{wins_vs_swap}/2",
        "contrast_ACoM1_minus_ACoM2": {
            "mae": diff_mae,
            "null_mae": null_diff_mae,
            "delta": diff_mae - null_diff_mae,
            "pearson_r": diff_corr,
            "max_abs_pred": float(np.max(np.abs(pred_diff))),
        },
        "feedback_lipschitz": {
            "ACoM1": l_fb_m1,
            "ACoM2": l_fb_m2,
            "contractive": bool(l_fb_m1 < 1.0 and l_fb_m2 < 1.0),
        },
        "arms": arms_report,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--lr", type=Path, required=True)
    ap.add_argument("--counts-gz", type=Path, required=True)
    ap.add_argument("--ens-to-sym", type=Path, required=True)
    ap.add_argument("--contact", type=Path, default=None)
    args = ap.parse_args()
    res = evaluate_gse228094(
        args.npz,
        args.lr,
        args.counts_gz,
        args.ens_to_sym,
        contact_path=args.contact,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

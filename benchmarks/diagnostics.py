"""Secondary diagnostic metrics per benchmarks/PROTOCOL.md.

Computes per-sample and per-group diagnostics on predicted vs observed changes
relative to each sample's baseline (initial) expression in log1p space:
  - full_mae: full-panel MAE (primary benchmark metric)
  - topk_mae: MAE on the top-K most-changed genes by |truth - baseline|
  - sign_agree: exact three-way sign agreement {-1, 0, +1} on delta expression
  - topk_sign_agree: exact three-way sign agreement on the top-K changed genes
  - spearman_delta: tie-averaged Spearman correlation on delta expression
    (NaN when either vector is constant)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def transform_log1p(raw: np.ndarray, units: str) -> np.ndarray:
    """Transform raw (S, G) matrix to log1p(RPKM) or log1p(CPM)."""
    arr = np.asarray(raw, dtype=np.float64)
    if units == "RPKM":
        return np.log1p(arr)
    if units == "counts":
        totals = arr.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise ValueError("Non-positive library size in counts matrix")
        return np.log1p(arr * (1e6 / totals))
    raise ValueError(f"Unsupported units: {units}")


def load_matrix_tsv(path: Path, units: str | None = None) -> tuple[list[str], list[str], np.ndarray]:
    """Load Geneid x samples TSV. If units is provided, transform to log1p space."""
    genes: list[str] = []
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        sample_ids = header[1:]
        for row in reader:
            if not row:
                continue
            genes.append(row[0])
            rows.append([float(v) for v in row[1:]])
    mat = np.asarray(rows, dtype=np.float64).T
    if units is not None:
        mat = transform_log1p(mat, units)
    return genes, sample_ids, mat


def three_way_sign_agreement(pred_delta: np.ndarray, true_delta: np.ndarray, tol: float = 0.0) -> float:
    """Exact three-way sign agreement {-1, 0, +1} between predicted and true deltas."""
    p = np.asarray(pred_delta, dtype=np.float64)
    t = np.asarray(true_delta, dtype=np.float64)
    if tol > 0.0:
        p = np.where(np.abs(p) <= tol, 0.0, p)
        t = np.where(np.abs(t) <= tol, 0.0, t)
    return float(np.mean(np.sign(p) == np.sign(t)))


def spearman_delta(pred_delta: np.ndarray, true_delta: np.ndarray) -> float:
    """Tie-averaged Spearman rank correlation; returns NaN if either vector is constant."""
    p = np.asarray(pred_delta, dtype=np.float64)
    t = np.asarray(true_delta, dtype=np.float64)
    if p.size < 2 or np.all(p == p[0]) or np.all(t == t[0]):
        return math.nan
    res = spearmanr(p, t)
    return float(res.statistic)


def score_profile(
    pred: np.ndarray,
    truth: np.ndarray,
    baseline: np.ndarray,
    top_k: int = 500,
) -> dict[str, float]:
    """Compute primary and secondary diagnostics for a single outcome profile."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    pred_delta = pred - baseline
    true_delta = truth - baseline
    abs_err = np.abs(pred - truth)

    k = min(top_k, pred.size)
    if k > 0:
        top_idx = np.argpartition(np.abs(true_delta), -k)[-k:]
        topk_mae = float(np.mean(abs_err[top_idx]))
        topk_sign = three_way_sign_agreement(pred_delta[top_idx], true_delta[top_idx])
    else:
        topk_mae = math.nan
        topk_sign = math.nan

    return {
        "full_mae": float(np.mean(abs_err)),
        "topk_mae": topk_mae,
        "sign_agree": three_way_sign_agreement(pred_delta, true_delta),
        "topk_sign_agree": topk_sign,
        "spearman_delta": spearman_delta(pred_delta, true_delta),
    }


def _baseline_for_sample(
    sample: dict[str, str],
    init_samples: list[dict[str, str]],
    init_mat: np.ndarray,
    init_idx: dict[str, int],
) -> np.ndarray:
    """Match patient-specific start if available, else pooled population mean at t=0."""
    pop = sample["population"]
    patient = sample.get("patient", "")
    if patient:
        matched = [
            init_idx[s["sample_id"]]
            for s in init_samples
            if s["population"] == pop and s.get("patient", "") == patient
        ]
        if matched:
            return init_mat[matched].mean(axis=0)
    pooled = [init_idx[s["sample_id"]] for s in init_samples if s["population"] == pop]
    if not pooled:
        raise ValueError(f"No initial samples for population {pop}")
    return init_mat[pooled].mean(axis=0)


def _fmt(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--outcome", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="Predicted log1p Geneid x sample_id TSV")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--units", choices=("RPKM", "counts"), required=True)
    parser.add_argument("--top-k", type=int, default=500)
    args = parser.parse_args()

    with args.samples.open("r", encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))
    init_samples = [s for s in samples if s["role"] == "initial"]
    out_samples = [s for s in samples if s["role"] == "outcome"]

    init_genes, init_ids, init_mat = load_matrix_tsv(args.initial, units=args.units)
    out_genes, out_ids, out_mat = load_matrix_tsv(args.outcome, units=args.units)
    pred_genes, pred_ids, pred_mat = load_matrix_tsv(args.predictions, units=None)
    if init_genes != out_genes or init_genes != pred_genes:
        raise ValueError("Gene panel mismatch across initial, outcome, and predictions")

    init_idx = {sid: i for i, sid in enumerate(init_ids)}
    out_idx = {sid: i for i, sid in enumerate(out_ids)}
    pred_idx = {sid: i for i, sid in enumerate(pred_ids)}

    by_group: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    for s in out_samples:
        sid = s["sample_id"]
        base = _baseline_for_sample(s, init_samples, init_mat, init_idx)
        metrics = score_profile(pred_mat[pred_idx[sid]], out_mat[out_idx[sid]], base, top_k=args.top_k)
        by_group[(s["population"], s["arm"], s["time_hours"])].append(metrics)

    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["population", "arm", "hours", "n", "full_mae", "topk_mae", "sign_agree", "topk_sign_agree", "spearman_delta"])
    for (pop, arm, hours), rows in sorted(by_group.items()):
        def _mean(key: str) -> float:
            vals = [r[key] for r in rows if not math.isnan(r[key])]
            return float(np.mean(vals)) if vals else math.nan
        writer.writerow([
            pop, arm, hours, len(rows),
            _fmt(_mean("full_mae")),
            _fmt(_mean("topk_mae")),
            _fmt(_mean("sign_agree")),
            _fmt(_mean("topk_sign_agree")),
            _fmt(_mean("spearman_delta")),
        ])


if __name__ == "__main__":
    main()

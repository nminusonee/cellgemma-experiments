"""Phase 21 Stage A (GSE200084, human): frozen forecasts from baseline libraries ONLY
(PBMC alone 0h x2 donors, SC-islet alone 24h/48h). Co-culture libraries (GSM6008407-10) are never opened.
See benchmarks/PHASE21_PREREG.md (v2). Zero-GPU.
"""
from __future__ import annotations
import gzip, json, os, subprocess, sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.io import mmread

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from benchmarks.diagnostics import transform_log1p
from benchmarks.fetch_phase21 import BASELINE_GSM, OUT, sha256
from simulator.pairwise_cytosig import (CytoSigPriors, EdgeContext, PairwiseCytoSigConfig,
                                        PairwiseCytoSigOperator)

TAU_H = 96.0    # pre-registered: human tau = GSE168405 HOURS entry (no tuning)
STEPS = 4
MIN_CELLS = 50
P16 = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(ROOT / "data/phase16_artifacts")))) / "neural_response_phase16_human.npz"
LR = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(ROOT / "data/priors")))) / "omnipath_lr_human.tsv"
ISLET_M = ["INS", "GCG", "SST", "CHGA", "PDX1"]
IMMUNE_M = ["PTPRC", "CD3E", "LYZ", "MS4A1", "NKG7"]
# (gsm, kind, label)
LIBS = [("GSM6008405", "islet", "24h"), ("GSM6008406", "islet", "48h"),
        ("GSM6008411", "pbmc", "BWH4"), ("GSM6008412", "pbmc", "BWH7")]
FROZEN = ROOT / "phase21_frozen"


def find(gsm, suffix):
    hits = [p for p in OUT.glob(f"{gsm}_*{suffix}")]
    if len(hits) != 1:
        raise ValueError(f"expected 1 file for {gsm} {suffix}")
    return hits[0]


def library(gsm, kind):
    if gsm not in BASELINE_GSM:
        raise ValueError("non-baseline library refused")
    feats = [l.split("\t")[1] for l in gzip.open(find(gsm, "features.tsv.gz"), "rt").read().splitlines()]
    X = mmread(gzip.open(find(gsm, "matrix.mtx.gz"), "rb")).tocsr()   # genes x cells
    if X.shape[0] != len(feats):
        raise ValueError("feature/matrix mismatch")
    idx = {}
    for i, g in enumerate(feats):          # duplicate symbols: summed onto first occurrence
        idx.setdefault(g, []).append(i)
    genes = list(idx)
    def rows(names):
        return [i for n in names for i in idx.get(n, [])]
    isl = np.asarray(X[rows(ISLET_M), :].sum(axis=0)).ravel()
    imm = np.asarray(X[rows(IMMUNE_M), :].sum(axis=0)).ravel()
    keep = (isl > 0) & (imm == 0) if kind == "islet" else (imm > 0) & (isl == 0)
    S = np.asarray(X[:, np.where(keep)[0]].sum(axis=1)).ravel()
    vec = np.array([S[idx[g]].sum() for g in genes])
    return genes, vec, int(keep.sum()), int(X.shape[1])


def main():
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "benchmarks/phase21_forecast_human.py", "simulator",
                            "benchmarks/fetch_phase21.py"], capture_output=True, text=True, cwd=ROOT.parent).stdout.strip()
    if dirty:
        raise SystemExit("Refusing to freeze with uncommitted code:\n" + dirty)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT.parent).stdout.strip()
    pb, cells, genes = {}, {}, None
    for gsm, kind, lab in LIBS:
        g, v, n, tot = library(gsm, kind)
        if genes is None:
            genes = g
        elif g != genes:
            raise ValueError("Gene panels differ")
        pb[(kind, lab)], cells[f"{kind}|{lab}"] = v, (n, tot)
        if n < MIN_CELLS:
            raise ValueError(f"{gsm}: only {n} cells after marker filter")
    units = sorted(pb)
    logp = dict(zip(units, transform_log1p(np.stack([pb[u] for u in units]), "counts")))
    priors = CytoSigPriors.from_npz(genes, P16, LR)
    if not any(priors.cytokine_lr_edges) or not np.isfinite(priors.response_matrix).all():
        raise ValueError("Missing/invalid prior coverage")
    cfg = replace(PairwiseCytoSigConfig(edge_aggregation="expressed_mean"), dynamics_mode="equilibrium_etd",
                  normalize_scale=True, step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
                  competition_power=priors.competition_power if priors.competition_power is not None else 1.0)
    op = PairwiseCytoSigOperator(priors, cfg)
    ones = np.ones((2, 2))
    ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    two, one, zero = np.array([[0., 1.], [1., 0.]]), np.array([[0., 1.], [0., 0.]]), np.zeros((2, 2))
    def run(own, other, adj, hours):
        return op.rollout(np.stack([own, other]), adj, n_steps=STEPS, dt=hours / TAU_H,
                          homeostatic_targets=np.stack([own, other]), relaxation_rate=1.0, edge_context=ctx)[0]
    groups = [(d, t) for d in ("BWH4", "BWH7") for t in ("24h", "48h")]
    out, keys = {}, []
    for d, t in groups:
        h = float(t[:-1])
        od = "BWH7" if d == "BWH4" else "BWH4"
        ot = "48h" if t == "24h" else "24h"
        for recv in ("islet", "pbmc"):
            own = logp[("islet", t)] if recv == "islet" else logp[("pbmc", d)]
            other = logp[("pbmc", d)] if recv == "islet" else logp[("islet", t)]
            swap = logp[("pbmc", od)] if recv == "islet" else logp[("islet", ot)]
            k = f"{recv}|{d}|{t}"
            keys.append(k)
            out[k + "|own"] = own
            out[k + "|two_way"] = run(own, other, two, h)
            out[k + "|one_way"] = run(own, other, one, h)
            out[k + "|uncoupled"] = run(own, other, zero, h)
            out[k + "|partner_swap"] = run(own, swap, two, h)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite forecast")
    meta = dict(study="GSE200084", stage="A_baseline_only", code_commit=git, tau_hours=TAU_H, steps=STEPS, keys=keys,
                cells_kept_total=cells, genes=genes, priors_sha256=sha256(P16), lr_sha256=sha256(LR),
                lib_sha256={g: {p.name: sha256(p) for p in OUT.glob(f"{g}_*")} for g, _, _ in LIBS})
    FROZEN.mkdir(exist_ok=True)
    path = FROZEN / "GSE200084_forecasts.npz"
    np.savez_compressed(path, metadata=json.dumps(meta, sort_keys=True), **out)
    (FROZEN / "GSE200084_forecasts.sha256").write_text(sha256(path) + "\n")
    print("cells(kept,total)", cells)
    for k in keys:
        o, t, w = out[k + "|own"], out[k + "|two_way"], out[k + "|one_way"]
        print(k, "med|two-own|=%.2e max|two-own|=%.2e max|two-one|=%.2e" % (
            np.median(np.abs(t - o)), np.abs(t - o).max(), np.abs(t - w).max()))
    print("sha", sha256(path))


if __name__ == "__main__":
    main()

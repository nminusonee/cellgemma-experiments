"""Phase 21 Stage A (GSE135382): frozen forecasts from MONO-CULTURE plates only.

Reads only plates whose metadata says Mono-culture (enforced). Co-culture/transwell/doublet plates are
never opened here. See benchmarks/PHASE21_PREREG.md (v2). Zero-GPU.
"""
from __future__ import annotations
import gzip, hashlib, io, json, os, subprocess, sys, tarfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from benchmarks.diagnostics import transform_log1p
from benchmarks.fetch_phase21 import OUT, REG, sha256
from simulator.pairwise_cytosig import (CytoSigPriors, EdgeContext, PairwiseCytoSigConfig,
                                        PairwiseCytoSigOperator)

TAU_H = 12.0      # pre-registered: mouse tau = GSE264477 HOURS entry (no tuning)
STEPS = 4
MIN_CELLS = 50
SOLUBLE_TRANSWELL = 0.4125   # Phase 20.3 constant
P16 = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(ROOT / "data/phase16_artifacts")))) / "neural_response_phase16_mouse.npz"
LR = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(ROOT / "data/priors")))) / "omnipath_lr_mouse.tsv"
PARTNER = {"CD11c+": "DC", "TCRb+": "T"}
FROZEN = ROOT / "phase21_frozen"


def read_meta():
    L = [l.split("\t") for l in gzip.open(OUT / "GSE135382_metadata2.txt.gz", "rt").read().split("\n")[13:] if l.strip()]
    return [dict(well=r[0], plate=r[1], sort=r[4], cond=r[5], time=r[6], rep=r[7], n=r[11]) for r in L if r[3] == "in vitro"]


def mono_pseudobulk(tar_path):
    meta = read_meta()
    mono = [m for m in meta if m["cond"] == "Mono-culture" and m["sort"] in PARTNER]
    plates = {m["plate"] for m in mono}
    if any(m["cond"] != "Mono-culture" for m in meta if m["plate"] in plates):
        raise ValueError("Plate mixes conditions")
    unit_of = {m["well"]: (PARTNER[m["sort"]], m["time"], m["rep"]) for m in mono if m["n"] == "1"}
    sums, cells, genes = {}, defaultdict(int), None
    with tarfile.open(tar_path) as t:
        for name in t.getnames():
            if name.split("_")[1].split(".")[0] not in plates:
                continue                      # never open non-mono plates
            with gzip.open(t.extractfile(name), "rt") as g:
                wells = g.readline().rstrip("\n").split("\t")
                wells = [w for w in wells if w]
                rows = [l.rstrip("\n").split("\t") for l in g]
            gs = [r[0] for r in rows]
            if genes is None:
                genes = gs
            elif gs != genes:
                raise ValueError("Gene panel differs across plates")
            X = np.array([[float(x) for x in r[1:1 + len(wells)]] for r in rows])
            for j, w in enumerate(wells):
                u = unit_of.get(w)
                if u is None:
                    continue
                sums.setdefault(u, np.zeros(len(genes)))
                sums[u] += X[:, j]
                cells[u] += 1
    keep = {u: s for u, s in sums.items() if cells[u] >= MIN_CELLS}
    dropped = sorted(set(sums) - set(keep))
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate genes")
    return genes, keep, dict(cells), dropped


def forecasts(genes, pb):
    priors = CytoSigPriors.from_npz(genes, P16, LR)
    if not any(priors.cytokine_lr_edges) or not np.isfinite(priors.response_matrix).all():
        raise ValueError("Missing/invalid prior coverage")
    cfg = replace(PairwiseCytoSigConfig(edge_aggregation="expressed_mean"), dynamics_mode="equilibrium_etd",
                  normalize_scale=True, step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
                  competition_power=priors.competition_power if priors.competition_power is not None else 1.0)
    op = PairwiseCytoSigOperator(priors, cfg)
    units = sorted(pb)
    logp = dict(zip(units, transform_log1p(np.stack([pb[u] for u in units]), "counts")))
    groups = sorted({(t, r) for (_, t, r) in units if ("DC", t, r) in pb and ("T", t, r) in pb})
    ones = np.ones((2, 2))
    def ctx(transwell):
        return EdgeContext(contact=ones * (0.0 if transwell else 1.0),
                           soluble=ones * (SOLUBLE_TRANSWELL if transwell else 1.0), cognate=ones)
    out, keys = {}, []
    def run(own, other, adj, tw, hours):
        return op.rollout(np.stack([own, other]), adj, n_steps=STEPS, dt=hours / TAU_H,
                          homeostatic_targets=np.stack([own, other]), relaxation_rate=1.0,
                          edge_context=ctx(tw))[0]
    two, one, zero = np.array([[0., 1.], [1., 0.]]), np.array([[0., 1.], [0., 0.]]), np.zeros((2, 2))
    for (t, r) in groups:
        hours = float(t[:-1])
        for recv, send in (("DC", "T"), ("T", "DC")):
            own, other = logp[(recv, t, r)], logp[(send, t, r)]
            alts = [(tt, rr) for (tt, rr) in groups if (tt, rr) != (t, r)]
            if not alts:
                raise ValueError("No swap partner")
            st, sr = next((a for a in alts if a > (t, r)), alts[0])
            for tw in (False, True):
                if tw and (t, r) != ("20h", "2"):
                    continue        # transwell exists only at 20h rep 2 (metadata-pinned)
                k = f"{recv}|{t}|{r}|{'transwell' if tw else 'coculture'}"
                keys.append(k)
                out[k + "|own"] = own
                out[k + "|two_way"] = run(own, other, two, tw, hours)
                out[k + "|one_way"] = run(own, other, one, tw, hours)
                out[k + "|uncoupled"] = run(own, other, zero, tw, hours)
                out[k + "|partner_swap"] = run(own, logp[(send, st, sr)], two, tw, hours)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite forecast")
    return keys, out, groups


def main():
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "benchmarks/phase21_forecast.py",
                            "simulator", "benchmarks/fetch_phase21.py"], capture_output=True, text=True, cwd=ROOT.parent).stdout.strip()
    if dirty:
        raise SystemExit("Refusing to freeze with uncommitted code:\n" + dirty)
    tar = OUT / "GSE135382_RAW.tar"
    reg = json.loads(REG.read_text())
    if sha256(tar) != reg["GSE135382_RAW.tar"]["sha256"]:
        raise SystemExit("RAW tar hash mismatch")
    genes, pb, cells, dropped = mono_pseudobulk(tar)
    keys, out, groups = forecasts(genes, pb)
    FROZEN.mkdir(exist_ok=True)
    meta = dict(study="GSE135382", stage="A_mono_only", code_commit=git, tau_hours=TAU_H, steps=STEPS, keys=keys,
                groups=groups, units_cells={"|".join(k): v for k, v in cells.items()}, dropped=["|".join(d) for d in dropped],
                genes=genes, tar_sha256=reg["GSE135382_RAW.tar"]["sha256"], priors_sha256=sha256(P16), lr_sha256=sha256(LR))
    path = FROZEN / "GSE135382_forecasts.npz"
    np.savez_compressed(path, metadata=json.dumps(meta, sort_keys=True), **out)
    (FROZEN / "GSE135382_forecasts.sha256").write_text(sha256(path) + "\n")
    print("groups", groups, "units", len(pb), "dropped", dropped, "arrays", len(out), "sha", sha256(path))


if __name__ == "__main__":
    main()

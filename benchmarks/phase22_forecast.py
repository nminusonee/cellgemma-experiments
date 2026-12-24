"""Phase 22 Stage A: freeze baseline + 3 pre-registered prior-driven ligand-induction arms
(22a unthresh_cytosig_ligands, 22b omnipath_grn_ligands, 22c cytosig_plus_omnipath_ligands)
on BOTH GSE135382 (mouse, mono plates only) and GSE200084 (human, baseline libs only).

See benchmarks/PHASE22_PREREG.md. Zero outcomes loaded. Zero-GPU.
Hardened per deep-check:
- Fail-closed git check (`check=True`, covers simulator, diagnostics, fetch_phase21, phase22_forecast, prereg).
- Verifies expected SHA-256 of ALL prior & metadata files against PHASE22_PREREG.md pins.
- Exclusive `"xb"` writes to `benchmarks/phase22_frozen/` (never clobbers Phase 21 or sibling arms).
- Numeric cross-timepoint `partner_swap` for GSE135382; case-insensitive `.upper()` gene merge for GSE200084.
- Evaluates corrected active-responder (`|agg_one| > 0`) identifiability pre-check and exact ligand-subspace
  `estimate_intercellular_loop_gain(..., edge_context=...)` for every arm.
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tarfile
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.io import mmread

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.diagnostics import transform_log1p
from benchmarks.fetch_phase21 import BASELINE_GSM, OUT, REG, sha256
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

MIN_CELLS = 50
STEPS = 4
SOLUBLE_TRANSWELL = 0.4125
FROZEN_DIR = ROOT / "phase22_frozen"

BASE_BRAIN = Path(r"C:\Users\G. Valatka\.gemini\antigravity-cli\brain")
P16_M = BASE_BRAIN / r"d3f7d042-98b4-44f4-95fe-6c433923ec51\scratch\phase16_artifacts\neural_response_phase16_mouse.npz"
P16_H = BASE_BRAIN / r"d3f7d042-98b4-44f4-95fe-6c433923ec51\scratch\phase16_artifacts\neural_response_phase16_human.npz"
PRIORS_DIR = BASE_BRAIN / r"c95a9a8d-be65-436d-98fc-45123318f621\scratch\priors"
LR_M, SIG_M, GRN_M = PRIORS_DIR / "omnipath_lr_mouse.tsv", PRIORS_DIR / "omnipath_sig_mouse.tsv", PRIORS_DIR / "omnipath_grn_mouse.tsv"
LR_H, SIG_H, GRN_H = PRIORS_DIR / "omnipath_lr_human.tsv", PRIORS_DIR / "omnipath_sig_human.tsv", PRIORS_DIR / "omnipath_grn_human.tsv"

# Pinned SHA-256 digests from benchmarks/PHASE22_PREREG.md (fail closed on any drift)
PINNED_SHA256 = {
    P16_M: "63e3c946476474313d066610069a07f562f71f532e15c5c2435fac81ec2003cd",
    P16_H: "9b1ed42b9ddc2a1597a43e228996318a69b11ecca40dd6f612bed76a5af99d30",
    LR_M: "3467267f233c06e557a47d9e7051b261b8fe74bd2e8de07c3f5fdb5c75e6fd5c",
    LR_H: "2cb27253570178f7d90e61dd5eb424cf755d21f93e61f1f0513cc98307732eaa",
    SIG_M: "f1411cf5252378015a2c11da43d15ee1d4176cf4eee3a06a2805e9d777c601c4",
    SIG_H: "d99889b2737a83c0604ad8af965230109209fed4fbb2b69f6aa25ad85b450125",
    GRN_M: "a712a0da02c1c54b7fb3e8f874d8aef4ea889b255142d7b00c4cb539e18ce6af",
    GRN_H: "c5e626d059ad5c759104029967531b2e2b4937d98f9ef0a003a968ce4a9d1b06",
    OUT / "GSE135382_metadata2.txt.gz": "61929742eef82ded54efde3e229d37de9a4979935c32307f42aca4b533c0fdc1",
}

ARMS = (
    ("baseline", "none", False),
    ("22a_unthresh_cytosig", "unthresh_cytosig_ligands", False),
    ("22b_omnipath_grn", "omnipath_grn_ligands", True),
    ("22c_cytosig_plus_omnipath", "cytosig_plus_omnipath_ligands", True),
)

PARTNER = {"CD11c+": "DC", "TCRb+": "T"}
ISLET_M = ["INS", "GCG", "SST", "CHGA", "PDX1"]
IMMUNE_M = ["PTPRC", "CD3E", "LYZ", "MS4A1", "NKG7"]
HUMAN_LIBS = [
    ("GSM6008405", "islet", "24h"),
    ("GSM6008406", "islet", "48h"),
    ("GSM6008411", "pbmc", "BWH4"),
    ("GSM6008412", "pbmc", "BWH7"),
]


def verify_pinned_inputs() -> None:
    for p, expected in PINNED_SHA256.items():
        if not p.exists():
            raise SystemExit(f"Missing pinned file: {p}")
        got = sha256(p)
        if got != expected:
            raise SystemExit(f"SHA-256 mismatch for {p.name}: expected {expected}, got {got}")


def require_clean_git() -> str:
    paths = [
        "simulator",
        "benchmarks/diagnostics.py",
        "benchmarks/fetch_phase21.py",
        "benchmarks/phase22_forecast.py",
        "benchmarks/PHASE22_PREREG.md",
    ]
    st = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths],
        capture_output=True, text=True, cwd=REPO, check=True,
    )
    if st.stdout.strip():
        raise SystemExit("Refusing to freeze with uncommitted code/prereg:\n" + st.stdout.strip())
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, cwd=REPO, check=True,
    )
    commit = rev.stdout.strip()
    if len(commit) < 7:
        raise SystemExit(f"Unexpected git commit: {commit!r}")
    return commit


def read_mouse_meta() -> list[dict[str, str]]:
    with gzip.open(OUT / "GSE135382_metadata2.txt.gz", "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("well\tamplifaction_batch\t"))
    rows = [l.split("\t") for l in lines[hdr_idx + 1 :] if l.strip()]
    return [
        dict(well=r[0], plate=r[1], sort=r[4], cond=r[5], time=r[6], rep=r[7], n=r[11])
        for r in rows if len(r) > 11 and r[3] == "in vitro"
    ]


def load_mouse_mono() -> tuple[list[str], dict, dict[str, int], list[str], str]:
    tar_path = OUT / "GSE135382_RAW.tar"
    reg = json.loads(REG.read_text(encoding="utf-8"))
    tar_sha = sha256(tar_path)
    if tar_sha != reg["GSE135382_RAW.tar"]["sha256"]:
        raise SystemExit("GSE135382_RAW.tar hash mismatch")
    meta = read_mouse_meta()
    mono = [m for m in meta if m["cond"] == "Mono-culture" and m["sort"] in PARTNER]
    plates = {m["plate"] for m in mono}
    if any(m["cond"] != "Mono-culture" for m in meta if m["plate"] in plates):
        raise ValueError("Plate mixes conditions")
    unit_of = {m["well"]: (PARTNER[m["sort"]], m["time"], m["rep"]) for m in mono if m["n"] == "1"}
    sums, cells, genes = {}, defaultdict(int), None
    with tarfile.open(tar_path) as t:
        for name in t.getnames():
            parts = name.split("_")
            if len(parts) < 2 or parts[1].split(".")[0] not in plates:
                continue  # never open non-mono plates
            fobj = t.extractfile(name)
            if fobj is None:
                continue
            with gzip.open(fobj, "rt", encoding="utf-8") as g:
                wells = [w for w in g.readline().rstrip("\n").split("\t") if w]
                rows = [l.rstrip("\n").split("\t") for l in g]
            gs = [r[0] for r in rows]
            if genes is None:
                genes = gs
            elif gs != genes:
                raise ValueError("Gene panel differs across plates")
            X = np.array([[float(x) for x in r[1 : 1 + len(wells)]] for r in rows], dtype=np.float64)
            for j, w in enumerate(wells):
                u = unit_of.get(w)
                if u is None:
                    continue
                sums.setdefault(u, np.zeros(len(genes), dtype=np.float64))
                sums[u] += X[:, j]
                cells[u] += 1
    assert genes is not None
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate genes in GSE135382")
    keep = {u: s for u, s in sums.items() if cells[u] >= MIN_CELLS}
    dropped = sorted("|".join(u) for u in (set(sums) - set(keep)))
    return genes, keep, {"|".join(k): v for k, v in cells.items()}, dropped, tar_sha


def _find_human_file(gsm: str, suffix: str) -> Path:
    hits = [p for p in OUT.glob(f"{gsm}_*{suffix}") if not p.name.endswith(".part")]
    if len(hits) != 1:
        raise ValueError(f"Expected 1 file for {gsm} {suffix}, found {hits}")
    return hits[0]


def load_human_baseline() -> tuple[list[str], dict, dict[str, tuple[int, int]], dict]:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    pb, cells, genes, lib_sha = {}, {}, None, {}
    for gsm, kind, lab in HUMAN_LIBS:
        if gsm not in BASELINE_GSM:
            raise ValueError(f"Non-baseline GSM refused: {gsm}")
        feat_p = _find_human_file(gsm, "features.tsv.gz")
        mtx_p = _find_human_file(gsm, "matrix.mtx.gz")
        bar_p = _find_human_file(gsm, "barcodes.tsv.gz")
        lib_sha[gsm] = {}
        for p in (feat_p, mtx_p, bar_p):
            h = sha256(p)
            if p.name in reg and reg[p.name]["sha256"] != h:
                raise ValueError(f"Registration hash mismatch for {p.name}")
            lib_sha[gsm][p.name] = h
        with gzip.open(feat_p, "rt", encoding="utf-8") as fh:
            feats = [l.split("\t")[1].strip().upper() for l in fh.read().splitlines()]
        with gzip.open(mtx_p, "rb") as fh:
            X = mmread(fh).tocsr()
        if X.shape[0] != len(feats):
            raise ValueError("Feature/matrix row mismatch")
        idx: dict[str, list[int]] = {}
        for i, g in enumerate(feats):
            idx.setdefault(g, []).append(i)
        gs = list(idx)
        def _rows(names):
            return [i for n in names for i in idx.get(n, [])]
        isl = np.asarray(X[_rows(ISLET_M), :].sum(axis=0)).ravel()
        imm = np.asarray(X[_rows(IMMUNE_M), :].sum(axis=0)).ravel()
        keep = (isl > 0) & (imm == 0) if kind == "islet" else (imm > 0) & (isl == 0)
        n_kept = int(keep.sum())
        if n_kept < MIN_CELLS:
            raise ValueError(f"{gsm}: only {n_kept} cells after marker filter")
        S = np.asarray(X[:, np.where(keep)[0]].sum(axis=1)).ravel()
        vec = np.array([S[idx[g]].sum() for g in gs], dtype=np.float64)
        if genes is None:
            genes = gs
        elif gs != genes:
            raise ValueError("Human gene panels differ across baseline libs")
        pb[(kind, lab)] = vec
        cells[f"{kind}|{lab}"] = (n_kept, int(X.shape[1]))
    assert genes is not None
    return genes, pb, cells, lib_sha


def _identifiability_stats(
    op: PairwiseCytoSigOperator,
    own: np.ndarray,
    other: np.ndarray,
    y2: np.ndarray,
    y1: np.ndarray,
    ctx: EdgeContext,
) -> dict[str, float | int | bool]:
    # True cytokine-responder mask A = {g: |agg_one[g]| > 0} (excludes basal_attenuation on non-responders)
    one = np.array([[0.0, 1.0], [0.0, 0.0]])
    two = np.array([[0.0, 1.0], [1.0, 0.0]])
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
    l1_diff_act = float(diff[active].sum()) if n_act > 0 else 0.0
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
        l1_diff_active=l1_diff_act,
        l1_diff_all=l1_diff_all,
        rho_loop=rho_loop,
        identifiable=identifiable,
    )


def freeze_mouse(commit: str, genes: list[str], pb: dict, cells: dict, dropped: list[str], tar_sha: str) -> None:
    units = sorted(pb)
    logp = dict(zip(units, transform_log1p(np.stack([pb[u] for u in units]), "counts")))
    # Numeric sort by (hours, rep) — fixes Phase 21 lexicographic bug!
    groups = sorted(
        {(t, r) for (_, t, r) in units if ("DC", t, r) in pb and ("T", t, r) in pb},
        key=lambda tr: (float(tr[0][:-1]), int(tr[1])),
    )
    ones = np.ones((2, 2), dtype=np.float64)
    two, one, zero = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 2))
    tau_h = 12.0

    for arm_name, lig_mode, need_omni in ARMS:
        priors = CytoSigPriors.from_npz(
            genes, P16_M, LR_M,
            omnipath_sig_path=SIG_M if need_omni else None,
            omnipath_grn_path=GRN_M if need_omni else None,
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
        out, keys, diag = {}, [], {}
        for t, r in groups:
            hours = float(t[:-1])
            # Cross-timepoint swap partner (consistent across both 20h replicates!)
            diff_time_alts = [(tt, rr) for (tt, rr) in groups if tt != t]
            if not diff_time_alts:
                raise ValueError("No cross-timepoint swap partner")
            st, sr = next((a for a in diff_time_alts if float(a[0][:-1]) > hours), diff_time_alts[0])
            for recv, send in (("DC", "T"), ("T", "DC")):
                own, other = logp[(recv, t, r)], logp[(send, t, r)]
                swap_other = logp[(send, st, sr)]
                for tw in (False, True):
                    if tw and (t, r) != ("20h", "2"):
                        continue
                    ctx = EdgeContext(
                        contact=ones * (0.0 if tw else 1.0),
                        soluble=ones * (SOLUBLE_TRANSWELL if tw else 1.0),
                        cognate=ones,
                    )
                    def _run(s_vec, adj):
                        return op.rollout(
                            np.stack([own, s_vec]), adj, n_steps=STEPS, dt=hours / tau_h,
                            homeostatic_targets=np.stack([own, s_vec]), relaxation_rate=1.0,
                            edge_context=ctx,
                        )[0]
                    k = f"{recv}|{t}|{r}|{'transwell' if tw else 'coculture'}"
                    keys.append(k)
                    y2 = _run(other, two)
                    y1 = _run(other, one)
                    out[k + "|own"] = own
                    out[k + "|two_way"] = y2
                    out[k + "|one_way"] = y1
                    out[k + "|uncoupled"] = _run(other, zero)
                    out[k + "|partner_swap"] = _run(swap_other, two)
                    if not tw and t == "20h":
                        diag[k] = _identifiability_stats(op, own, other, y2, y1, ctx)
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError(f"Nonfinite forecast in mouse {arm_name}")
        meta = dict(
            study="GSE135382", phase="22", arm=arm_name, stage="A_mono_only",
            code_commit=commit, tau_hours=tau_h, steps=STEPS, config=asdict(cfg),
            edge_context_params={"soluble_transwell": SOLUBLE_TRANSWELL, "cognate_coculture": 1.0},
            keys=keys, groups=groups, units_cells=cells, dropped=dropped, genes=genes,
            tar_sha256=tar_sha,
            metadata_sha256=PINNED_SHA256[OUT / "GSE135382_metadata2.txt.gz"],
            priors_sha256=PINNED_SHA256[P16_M], lr_sha256=PINNED_SHA256[LR_M],
            sig_sha256=PINNED_SHA256[SIG_M] if need_omni else None,
            grn_sha256=PINNED_SHA256[GRN_M] if need_omni else None,
            stage_a_identifiability_20h=diag,
        )
        path = FROZEN_DIR / f"GSE135382_{arm_name}.npz"
        with path.open("xb") as fh:
            np.savez_compressed(fh, metadata=json.dumps(meta, sort_keys=True), **out)
        h = sha256(path)
        (FROZEN_DIR / f"GSE135382_{arm_name}.sha256").write_text(h + "\n", encoding="utf-8", newline="\n")
        id_ok = sum(1 for v in diag.values() if v["identifiable"])
        max_rho = max(v["rho_loop"] for v in diag.values())
        max_d = max(v["max_diff"] for v in diag.values())
        print(f"[MOUSE {arm_name:26s}] sha={h[:12]}.. | 20h ident={id_ok}/{len(diag)} | max|2-1|={max_d:.4f} | max_rho={max_rho:.4f}", flush=True)


def freeze_human(commit: str, genes: list[str], pb: dict, cells: dict, lib_sha: dict) -> None:
    units = sorted(pb)
    logp = dict(zip(units, transform_log1p(np.stack([pb[u] for u in units]), "counts")))
    groups = [(d, t) for d in ("BWH4", "BWH7") for t in ("24h", "48h")]
    ones = np.ones((2, 2), dtype=np.float64)
    ctx = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    two, one, zero = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 0.0]]), np.zeros((2, 2))
    tau_h = 96.0

    for arm_name, lig_mode, need_omni in ARMS:
        priors = CytoSigPriors.from_npz(
            genes, P16_H, LR_H,
            omnipath_sig_path=SIG_H if need_omni else None,
            omnipath_grn_path=GRN_H if need_omni else None,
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
        out, keys, diag = {}, [], {}
        for d, t in groups:
            h_hr = float(t[:-1])
            od = "BWH7" if d == "BWH4" else "BWH4"
            ot = "48h" if t == "24h" else "24h"
            for recv in ("islet", "pbmc"):
                own = logp[("islet", t)] if recv == "islet" else logp[("pbmc", d)]
                other = logp[("pbmc", d)] if recv == "islet" else logp[("islet", t)]
                swap_other = logp[("pbmc", od)] if recv == "islet" else logp[("islet", ot)]
                def _run(s_vec, adj):
                    return op.rollout(
                        np.stack([own, s_vec]), adj, n_steps=STEPS, dt=h_hr / tau_h,
                        homeostatic_targets=np.stack([own, s_vec]), relaxation_rate=1.0,
                        edge_context=ctx,
                    )[0]
                k = f"{recv}|{d}|{t}"
                keys.append(k)
                y2 = _run(other, two)
                y1 = _run(other, one)
                out[k + "|own"] = own
                out[k + "|two_way"] = y2
                out[k + "|one_way"] = y1
                out[k + "|uncoupled"] = _run(other, zero)
                out[k + "|partner_swap"] = _run(swap_other, two)
                diag[k] = _identifiability_stats(op, own, other, y2, y1, ctx)
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError(f"Nonfinite forecast in human {arm_name}")
        meta = dict(
            study="GSE200084", phase="22", arm=arm_name, stage="A_baseline_only",
            code_commit=commit, tau_hours=tau_h, steps=STEPS, config=asdict(cfg),
            edge_context_params={"contact": 1.0, "soluble": 1.0, "cognate": 1.0},
            keys=keys, cells_kept_total=cells, genes=genes, lib_sha256=lib_sha,
            priors_sha256=PINNED_SHA256[P16_H], lr_sha256=PINNED_SHA256[LR_H],
            sig_sha256=PINNED_SHA256[SIG_H] if need_omni else None,
            grn_sha256=PINNED_SHA256[GRN_H] if need_omni else None,
            stage_a_identifiability=diag,
        )
        path = FROZEN_DIR / f"GSE200084_{arm_name}.npz"
        with path.open("xb") as fh:
            np.savez_compressed(fh, metadata=json.dumps(meta, sort_keys=True), **out)
        h = sha256(path)
        (FROZEN_DIR / f"GSE200084_{arm_name}.sha256").write_text(h + "\n", encoding="utf-8", newline="\n")
        id_ok = sum(1 for v in diag.values() if v["identifiable"])
        max_rho = max(v["rho_loop"] for v in diag.values())
        max_d = max(v["max_diff"] for v in diag.values())
        print(f"[HUMAN {arm_name:26s}] sha={h[:12]}.. | ident={id_ok}/{len(diag)} | max|2-1|={max_d:.4f} | max_rho={max_rho:.4f}", flush=True)


def main() -> None:
    verify_pinned_inputs()
    commit = require_clean_git()
    FROZEN_DIR.mkdir(exist_ok=True)
    print(f"Freezing Phase 22 Stage-A forecasts at commit {commit} ...", flush=True)
    print("  Loading mouse mono plates from GSE135382_RAW.tar ...", flush=True)
    m_genes, m_pb, m_cells, m_drop, m_tar_sha = load_mouse_mono()
    print(f"  Loaded mouse mono: {len(m_genes)} genes, {len(m_pb)} units, dropped={m_drop}", flush=True)
    freeze_mouse(commit, m_genes, m_pb, m_cells, m_drop, m_tar_sha)
    print("  Loading human baseline libraries from GSE200084 ...", flush=True)
    h_genes, h_pb, h_cells, h_lib_sha = load_human_baseline()
    print(f"  Loaded human baseline: {len(h_genes)} genes, {len(h_pb)} units", flush=True)
    freeze_human(commit, h_genes, h_pb, h_cells, h_lib_sha)


if __name__ == "__main__":
    main()

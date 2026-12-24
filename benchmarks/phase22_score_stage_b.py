"""Phase 22.4 (Stage B — Single-Shot Outcome Reveal):
Score all 4 frozen Stage-A arms (`baseline`, `22a_unthresh_cytosig`, `22b_omnipath_grn`, `22c_cytosig_plus_omnipath`)
side-by-side against locked outcomes on:
  - Dataset A: GSE135382 (mouse BMDC + CD4 T, 20h primary n=2 + 20h rep2 transwell n=1; 3h/48h descriptive)
  - Dataset B: GSE200084 (human SC-islet + PBMC, BWH4/BWH7 x 24h/48h exploratory; PBMC labeled time-confounded)

Strictly verifies SHA-256 of every frozen NPZ bundle before scoring. Never pools across species.
See benchmarks/PHASE22_PREREG.md. Zero-GPU.
"""
from __future__ import annotations

import gzip
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.diagnostics import transform_log1p
from benchmarks.fetch_phase21 import OUT, OUTCOME_GSM, REG, sha256
from benchmarks.phase22_forecast import (
    ARMS,
    FROZEN_DIR,
    IMMUNE_M,
    ISLET_M,
    LR_H,
    LR_M,
    MIN_CELLS,
    P16_H,
    P16_M,
    PARTNER,
    read_mouse_meta,
)
from simulator.pairwise_cytosig import CytoSigPriors

OUTCOME_HUMAN_LIBS = [
    ("GSM6008407", "BWH4", "24h"),
    ("GSM6008408", "BWH4", "48h"),
    ("GSM6008409", "BWH7", "24h"),
    ("GSM6008410", "BWH7", "48h"),
]
REPORT_PATH = ROOT / "data" / "phase22_audit" / "phase22_stage_b_results.json"


def _verify_and_load_bundle(study: str, arm_name: str) -> tuple[dict, dict[str, np.ndarray]]:
    npz_p = FROZEN_DIR / f"{study}_{arm_name}.npz"
    sha_p = FROZEN_DIR / f"{study}_{arm_name}.sha256"
    expected = sha_p.read_text(encoding="utf-8").strip()
    got = sha256(npz_p)
    if got != expected:
        raise ValueError(f"Frozen bundle SHA-256 mismatch for {npz_p.name}: expected {expected}, got {got}")
    with np.load(npz_p, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        arrays = {k: z[k] for k in z.files if k != "metadata"}
    return meta, arrays


def _metrics(pred_delta: np.ndarray, obs_delta: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
    p = pred_delta[mask]
    o = obs_delta[mask]
    mae = float(np.mean(np.abs(p - o)))
    # Tie-averaged Spearman (None if either vector is constant)
    if np.all(p == p[0]) or np.all(o == o[0]):
        sp = None
    else:
        r = float(spearmanr(p, o).statistic)
        sp = r if np.isfinite(r) else None
    # Exact 3-way sign agreement (on non-zero observed or overall)
    sign_all = float(np.mean(np.sign(p) == np.sign(o)))
    nz = o != 0.0
    sign_nz = float(np.mean(np.sign(p[nz]) == np.sign(o[nz]))) if np.any(nz) else None
    # Also report on top-500 largest observed changes within G (descriptive)
    if o.size >= 500:
        top_idx = np.argsort(-np.abs(o))[:500]
        top500_mae = float(np.mean(np.abs(p[top_idx] - o[top_idx])))
        pt, ot = p[top_idx], o[top_idx]
        if np.all(pt == pt[0]) or np.all(ot == ot[0]):
            top500_sp = None
        else:
            rt = float(spearmanr(pt, ot).statistic)
            top500_sp = rt if np.isfinite(rt) else None
    else:
        top500_mae, top500_sp = mae, sp
    return dict(spearman=sp, sign_agree=sign_all, sign_agree_nz=sign_nz, mae=mae, top500_mae=top500_mae, top500_spearman=top500_sp)


def load_mouse_outcomes(expected_genes: list[str]) -> tuple[dict, dict[str, int]]:
    tar_path = OUT / "GSE135382_RAW.tar"
    reg = json.loads(REG.read_text(encoding="utf-8"))
    if sha256(tar_path) != reg["GSE135382_RAW.tar"]["sha256"]:
        raise ValueError("GSE135382_RAW.tar hash mismatch")
    meta = read_mouse_meta()
    # Co-culture and Transwell sorted singlets (Number_of_cells == 1, sort in CD11c+ / TCRb+)
    cond_map = {"Co-culture": "coculture", "Transwell": "transwell"}
    out_meta = [m for m in meta if m["cond"] in cond_map and m["sort"] in PARTNER and m["n"] == "1"]
    plates = {m["plate"] for m in out_meta}
    unit_of = {m["well"]: (PARTNER[m["sort"]], m["time"], m["rep"], cond_map[m["cond"]]) for m in out_meta}
    sums, cells = {}, defaultdict(int)
    with tarfile.open(tar_path) as t:
        for name in t.getnames():
            parts = name.split("_")
            if len(parts) < 2 or parts[1].split(".")[0] not in plates:
                continue
            fobj = t.extractfile(name)
            if fobj is None:
                continue
            with gzip.open(fobj, "rt", encoding="utf-8") as g:
                wells = [w for w in g.readline().rstrip("\n").split("\t") if w]
                rows = [l.rstrip("\n").split("\t") for l in g]
            gs = [r[0] for r in rows]
            if gs != expected_genes:
                raise ValueError("Outcome gene panel mismatch in GSE135382")
            X = np.array([[float(x) for x in r[1 : 1 + len(wells)]] for r in rows], dtype=np.float64)
            for j, w in enumerate(wells):
                u = unit_of.get(w)
                if u is None:
                    continue
                sums.setdefault(u, np.zeros(len(expected_genes), dtype=np.float64))
                sums[u] += X[:, j]
                cells[u] += 1
    keep = {u: s for u, s in sums.items() if cells[u] >= MIN_CELLS}
    units = sorted(keep)
    logp = dict(zip(units, transform_log1p(np.stack([keep[u] for u in units]), "counts")))
    return logp, {"|".join(u): cells[u] for u in units}


def _find_human_file(gsm: str, suffix: str) -> Path:
    hits = [p for p in OUT.glob(f"{gsm}_*{suffix}") if not p.name.endswith(".part")]
    if len(hits) != 1:
        raise ValueError(f"Expected 1 file for {gsm} {suffix}, found {hits}")
    return hits[0]


def load_human_outcomes(expected_genes: list[str]) -> tuple[dict, dict[str, tuple[int, int]]]:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    pb, cells = {}, {}
    for gsm, donor, tp in OUTCOME_HUMAN_LIBS:
        if gsm not in OUTCOME_GSM:
            raise ValueError(f"Unexpected outcome GSM: {gsm}")
        feat_p = _find_human_file(gsm, "features.tsv.gz")
        mtx_p = _find_human_file(gsm, "matrix.mtx.gz")
        for p in (feat_p, mtx_p):
            h = sha256(p)
            if p.name in reg and reg[p.name]["sha256"] != h:
                raise ValueError(f"Registration hash mismatch for {p.name}")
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
        if gs != expected_genes:
            raise ValueError("Outcome gene panel mismatch in GSE200084")
        def _rows(names):
            return [i for n in names for i in idx.get(n, [])]
        isl = np.asarray(X[_rows(ISLET_M), :].sum(axis=0)).ravel()
        imm = np.asarray(X[_rows(IMMUNE_M), :].sum(axis=0)).ravel()
        for kind, mask in (("islet", (isl > 0) & (imm == 0)), ("pbmc", (imm > 0) & (isl == 0))):
            n_kept = int(mask.sum())
            cells[f"{kind}|{donor}|{tp}"] = (n_kept, int(X.shape[1]))
            if n_kept < MIN_CELLS:
                continue
            S = np.asarray(X[:, np.where(mask)[0]].sum(axis=1)).ravel()
            pb[(kind, donor, tp)] = np.array([S[idx[g]].sum() for g in gs], dtype=np.float64)
    units = sorted(pb)
    logp = dict(zip(units, transform_log1p(np.stack([pb[u] for u in units]), "counts")))
    return logp, cells


def _prior_gene_mask(genes: list[str], prior_npz: Path, lr_path: Path, expr_matrix: np.ndarray) -> np.ndarray:
    """Pre-registered G = genes in CytoSig response matrix and/or LR edges expressed (>0 in >=10% of units)."""
    pr = CytoSigPriors.from_npz(genes, prior_npz, lr_path)
    in_resp = np.abs(pr.response_matrix).sum(axis=1) > 0.0
    in_lr = np.zeros(len(genes), dtype=bool)
    for edges in pr.cytokine_lr_edges:
        for li, ri in edges:
            in_lr[li] = True
            in_lr[ri] = True
    expr_frac = (expr_matrix > 0.0).mean(axis=0)
    return (in_resp | in_lr) & (expr_frac >= 0.10)


def score_mouse() -> dict:
    print("\n" + "=" * 80 + "\nSTAGE B: GSE135382 (MOUSE BMDC + CD4 T — PRIMARY 20h)\n" + "=" * 80, flush=True)
    meta0, arr0 = _verify_and_load_bundle("GSE135382", "baseline")
    genes = meta0["genes"]
    obs_logp, obs_cells = load_mouse_outcomes(genes)
    print(f"Loaded GSE135382 outcome units ({len(obs_logp)}): {obs_cells}", flush=True)

    # Build G from priors + expression presence across mono & outcome units (never from delta)
    all_vecs = [arr0[k + "|own"] for k in meta0["keys"]] + list(obs_logp.values())
    G_mask = _prior_gene_mask(genes, P16_M, LR_M, np.stack(all_vecs))
    print(f"Pre-registered gene set |G| = {int(G_mask.sum())} / {len(genes)}", flush=True)

    results = {"n_genes_G": int(G_mask.sum()), "outcome_cells": obs_cells, "arms": {}}
    for arm_name, _, _ in ARMS:
        meta, arr = _verify_and_load_bundle("GSE135382", arm_name)
        unit_scores = {}
        for k in meta["keys"]:
            recv, tp, rep, cond = k.split("|")
            if (recv, tp, rep, cond) not in obs_logp:
                continue
            own = arr[k + "|own"]
            obs_E = obs_logp[(recv, tp, rep, cond)] - own
            unit_scores[k] = {
                sub: _metrics(arr[k + "|" + sub] - own, obs_E, G_mask)
                for sub in ("two_way", "one_way", "partner_swap", "uncoupled")
            }

        # Apply pre-registered 20h primary gate
        id_map = meta["stage_a_identifiability_20h"]
        id_pass = all(v["identifiable"] for v in id_map.values())
        partner_verdicts = {}
        for recv in ("DC", "T"):
            k1 = f"{recv}|20h|1|coculture"
            k2 = f"{recv}|20h|2|coculture"
            kt = f"{recv}|20h|2|transwell"
            s1, s2, st = unit_scores[k1], unit_scores[k2], unit_scores[kt]
            w_2v1 = sum(
                1 for s in (s1, s2)
                if s["two_way"]["spearman"] is not None and s["one_way"]["spearman"] is not None
                and s["two_way"]["spearman"] > s["one_way"]["spearman"]
            )
            w_2vs = sum(
                1 for s in (s1, s2)
                if s["two_way"]["spearman"] is not None and s["partner_swap"]["spearman"] is not None
                and s["two_way"]["spearman"] > s["partner_swap"]["spearman"]
            )
            adv_co = (s2["two_way"]["spearman"] - s2["one_way"]["spearman"]) if (s2["two_way"]["spearman"] is not None and s2["one_way"]["spearman"] is not None) else None
            adv_tw = (st["two_way"]["spearman"] - st["one_way"]["spearman"]) if (st["two_way"]["spearman"] is not None and st["one_way"]["spearman"] is not None) else None
            tw_win = bool(adv_co is not None and adv_tw is not None and adv_co > adv_tw)
            partner_verdicts[recv] = dict(
                two_vs_one_20h=f"{w_2v1}/2",
                two_vs_swap_20h=f"{w_2vs}/2",
                adv_coculture_rep2=adv_co,
                adv_transwell_rep2=adv_tw,
                coculture_gt_transwell=tw_win,
                spearman_20h_two=[s1["two_way"]["spearman"], s2["two_way"]["spearman"]],
                spearman_20h_one=[s1["one_way"]["spearman"], s2["one_way"]["spearman"]],
                spearman_20h_swap=[s1["partner_swap"]["spearman"], s2["partner_swap"]["spearman"]],
                sign_20h_two=[s1["two_way"]["sign_agree_nz"], s2["two_way"]["sign_agree_nz"]],
                pass_partner=bool(w_2v1 == 2 and w_2vs == 2 and tw_win),
            )
        if not id_pass:
            verdict = "INCONCLUSIVE-NONIDENTIFIABLE"
        elif all(pv["pass_partner"] for pv in partner_verdicts.values()):
            verdict = "GO (exploratory, n=2)"
        else:
            verdict = "NO-GO"

        results["arms"][arm_name] = dict(verdict=verdict, identifiable_20h=id_pass, partners_20h=partner_verdicts, units=unit_scores)
        print(f"\n  [{arm_name}] VERDICT = {verdict}", flush=True)
        for recv in ("DC", "T"):
            pv = partner_verdicts[recv]
            sp2 = [round(x, 4) if x is not None else None for x in pv["spearman_20h_two"]]
            sp1 = [round(x, 4) if x is not None else None for x in pv["spearman_20h_one"]]
            sps = [round(x, 4) if x is not None else None for x in pv["spearman_20h_swap"]]
            print(
                f"    {recv}: 2>1={pv['two_vs_one_20h']} (two={sp2}, one={sp1}) | "
                f"2>swap={pv['two_vs_swap_20h']} (swap={sps}) | "
                f"adv_co={pv['adv_coculture_rep2']:+.5f} vs adv_tw={pv['adv_transwell_rep2']:+.5f} (co>tw={pv['coculture_gt_transwell']})",
                flush=True,
            )
    return results


def score_human() -> dict:
    print("\n" + "=" * 80 + "\nSTAGE B: GSE200084 (HUMAN SC-ISLET + PBMC — EXPLORATORY)\n" + "=" * 80, flush=True)
    meta0, arr0 = _verify_and_load_bundle("GSE200084", "baseline")
    genes = meta0["genes"]
    obs_logp, obs_cells = load_human_outcomes(genes)
    print(f"Loaded GSE200084 outcome units ({len(obs_logp)}): {obs_cells}", flush=True)

    all_vecs = [arr0[k + "|own"] for k in meta0["keys"]] + list(obs_logp.values())
    G_mask = _prior_gene_mask(genes, P16_H, LR_H, np.stack(all_vecs))
    print(f"Pre-registered gene set |G| = {int(G_mask.sum())} / {len(genes)}", flush=True)

    results = {"n_genes_G": int(G_mask.sum()), "outcome_cells": obs_cells, "arms": {}}
    for arm_name, _, _ in ARMS:
        meta, arr = _verify_and_load_bundle("GSE200084", arm_name)
        unit_scores = {}
        for k in meta["keys"]:
            recv, donor, tp = k.split("|")
            if (recv, donor, tp) not in obs_logp:
                continue
            own = arr[k + "|own"]
            obs_E = obs_logp[(recv, donor, tp)] - own
            unit_scores[k] = {
                sub: _metrics(arr[k + "|" + sub] - own, obs_E, G_mask)
                for sub in ("two_way", "one_way", "partner_swap", "uncoupled")
            }
        id_map = meta["stage_a_identifiability"]
        id_pass = all(v["identifiable"] for v in id_map.values())

        # Aggregate per-partner across donors (averaging 24h/48h repeated measures per donor -> n=2 donors!)
        partner_summary = {}
        for recv in ("islet", "pbmc"):
            donor_2v1, donor_2vs = [], []
            sp2_all, sp1_all, sps_all = [], [], []
            for d in ("BWH4", "BWH7"):
                ks = [f"{recv}|{d}|24h", f"{recv}|{d}|48h"]
                s2 = [unit_scores[k]["two_way"]["spearman"] for k in ks if k in unit_scores and unit_scores[k]["two_way"]["spearman"] is not None]
                s1 = [unit_scores[k]["one_way"]["spearman"] for k in ks if k in unit_scores and unit_scores[k]["one_way"]["spearman"] is not None]
                ss = [unit_scores[k]["partner_swap"]["spearman"] for k in ks if k in unit_scores and unit_scores[k]["partner_swap"]["spearman"] is not None]
                if s2 and s1:
                    m2, m1 = float(np.mean(s2)), float(np.mean(s1))
                    donor_2v1.append(m2 > m1)
                    sp2_all.append(m2)
                    sp1_all.append(m1)
                if s2 and ss:
                    ms = float(np.mean(ss))
                    donor_2vs.append(float(np.mean(s2)) > ms)
                    sps_all.append(ms)
            partner_summary[recv] = dict(
                time_confounded=(recv == "pbmc"),
                donors_two_gt_one=f"{sum(donor_2v1)}/{len(donor_2v1)}",
                donors_two_gt_swap=f"{sum(donor_2vs)}/{len(donor_2vs)}",
                donor_mean_spearman_two=[round(x, 4) for x in sp2_all],
                donor_mean_spearman_one=[round(x, 4) for x in sp1_all],
                donor_mean_spearman_swap=[round(x, 4) for x in sps_all],
            )
        if not id_pass:
            verdict = "INCONCLUSIVE-NONIDENTIFIABLE"
        elif all(ps["donors_two_gt_one"] == "2/2" and ps["donors_two_gt_swap"] == "2/2" for ps in partner_summary.values()):
            verdict = "SUPPORTIVE (exploratory, n=2 donors; pbmc time-confounded)"
        elif any(ps["donors_two_gt_one"] == "0/2" for ps in partner_summary.values()):
            verdict = "NOT SUPPORTIVE"
        else:
            verdict = "INCONCLUSIVE"

        results["arms"][arm_name] = dict(verdict=verdict, identifiable=id_pass, partners=partner_summary, units=unit_scores)
        print(f"\n  [{arm_name}] VERDICT = {verdict}", flush=True)
        for recv in ("islet", "pbmc"):
            ps = partner_summary[recv]
            note = " [TIME-CONFOUNDED]" if ps["time_confounded"] else ""
            print(
                f"    {recv}{note}: 2>1={ps['donors_two_gt_one']} (two={ps['donor_mean_spearman_two']}, one={ps['donor_mean_spearman_one']}) | "
                f"2>swap={ps['donors_two_gt_swap']} (swap={ps['donor_mean_spearman_swap']})",
                flush=True,
            )
    return results


def main() -> None:
    report = {"GSE135382": score_mouse(), "GSE200084": score_human()}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 22 Stage-B single-shot report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

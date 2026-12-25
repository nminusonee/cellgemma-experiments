"""Phase 26 Prospective Holdout 2 (GSE272885): Single-Shot Stage-B Reveal Scorer.

Verifies exact SHA-256 digests of frozen Stage-A bundles against
benchmarks/phase26_frozen/gse272885_stage_a_manifest.json BEFORE reading any 6h/24h/72h
outcome columns, then scores all pre-registered Q1/Q2 + safety guardrail gates from
PHASE26_PREREG.md Section 4.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.lab_utility import (
    check_safety_guardrails,
    compute_signal_delta,
    load_progeny,
    score_q1,
    score_q2,
)
from benchmarks.phase26_gse272885_stage_a import GENOTYPES, HORIZONS

RAW_TXT = REPO / "benchmarks" / "data" / "phase26_holdouts" / "raw" / "GSE272885_02a_dkotrna_txcounts.txt.gz"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase26_frozen"
MANIFEST_PATH = REPO / "benchmarks" / "phase26_frozen" / "gse272885_stage_a_manifest.json"
OUT_JSON = REPO / "benchmarks" / "data" / "phase26_audit" / "gse272885_stage_b_reveal.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_and_load_bundles() -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if sha256(RAW_TXT) != manifest["raw_sha256"]:
        raise RuntimeError("RAW GSE272885 txcounts SHA-256 mismatch vs Stage-A manifest!")
    bundles: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, binfo in manifest["bundles"].items():
        npz_path = BUNDLE_DIR / binfo["npz"]
        actual = sha256(npz_path)
        if actual != binfo["sha256"]:
            raise RuntimeError(f"Frozen Stage-A bundle {arm_name} SHA-256 mismatch: {actual} != {binfo['sha256']}")
        with np.load(npz_path, allow_pickle=False) as z:
            bundles[arm_name] = {k: np.asarray(z[k]) for k in z.files}
    print(f"Verified Stage-A SHA-256 digests for {list(bundles.keys())} (OK).", flush=True)
    return manifest, bundles


def load_outcomes_aligned(
    txt_gz: Path, genes: list[str], tx2gene: dict[str, str]
) -> dict[tuple[str, int], list[tuple[str, np.ndarray]]]:
    """Load all 6h/24h/72h replicates aggregated to HGNC symbols and transformed with log1p(CPM)."""
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace") as fh:
        first_line = fh.readline().rstrip("\r\n")
        sep = "\t" if "\t" in first_line else ","
        header = [h.strip().strip('"') for h in first_line.split(sep)]
        second_line = fh.readline().rstrip("\r\n")
        second_parts = [p.strip().strip('"') for p in second_line.split(sep)]
        if len(second_parts) == len(header) + 1:
            header = ["row_id"] + header

        gene_col = 0
        pref_to_geno = {v: k for k, v in GENOTYPES.items()}
        sel_cols: list[tuple[str, int, int, str]] = []
        for idx, h in enumerate(header):
            m = re.match(r"^([GNSD])[_.-](6|24|72)[_.-]([123])$", h.strip().strip('"'), flags=re.IGNORECASE)
            if m:
                sel_cols.append((pref_to_geno[m.group(1).upper()], int(m.group(2)), idx, h))

        col_indices = [idx for _, _, idx, _ in sel_cols]
        max_col = max(max(col_indices), gene_col)
        mat = np.zeros((len(sel_cols), len(genes)), dtype=np.float64)

        def _proc(parts: list[str]) -> None:
            if len(parts) <= max_col:
                return
            raw_id = parts[gene_col].strip().strip('"')
            g = tx2gene.get(raw_id.upper()) or tx2gene.get(raw_id.split(".")[0].upper())
            if not g or g not in g2i:
                return
            gi = g2i[g]
            for pos, ci in enumerate(col_indices):
                val = float(parts[ci]) if parts[ci] not in ("", "NA", "NaN") else 0.0
                if val > 0.0:
                    mat[pos, gi] += val

        _proc(second_parts)
        for line in fh:
            if not line.strip():
                continue
            _proc([p.strip().strip('"') for p in line.rstrip("\r\n").split(sep)])

    # Normalize to CPM over the full HGNC gene panel (matching Stage-A exactly)
    lib_sizes = np.sum(mat, axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes > 0.0, lib_sizes, 1.0)
    log_cpm = np.log1p(1e6 * mat / lib_sizes)

    out: dict[tuple[str, int], list[tuple[str, np.ndarray]]] = {}
    for pos, (gname, hr, _, cname) in enumerate(sel_cols):
        out.setdefault((gname, hr), []).append((cname, log_cpm[pos]))
    return out


def _avg_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    keys = list(items[0].keys())
    return {k: float(np.mean([it[k] for it in items])) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--progeny-tsv", type=Path, required=True)
    ap.add_argument("--tx2gene-tsv", type=Path, default=REPO / "benchmarks/data/phase26_priors/gencode_v44_tx2gene.tsv")
    args = ap.parse_args()

    manifest, bundles = verify_and_load_bundles()
    genes = [str(g) for g in bundles["p26_baseline"]["genes"]]
    g2i = {g.upper(): i for i, g in enumerate(genes)}
    progeny = load_progeny(args.progeny_tsv)
    n_perm = len(manifest["perm_seeds"])

    tx2gene: dict[str, str] = {}
    with args.tx2gene_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                tx2gene[parts[0].strip().upper()] = parts[1].strip().upper()

    outcomes = load_outcomes_aligned(RAW_TXT, genes, tx2gene)

    reveal: dict[str, Any] = {
        "phase": "26",
        "study": "GSE272885",
        "arms": {},
    }

    for arm_name, arr in bundles.items():
        max_rho = float(manifest["bundles"][arm_name]["max_rho"])
        arm_rep: dict[str, Any] = {"max_rho": max_rho, "groups": {}, "verdict_gates": {}}
        for gname in GENOTYPES:
            own = arr[f"own|{gname}"]
            for hr in HORIZONS:
                reps = outcomes.get((gname, hr), [])
                if not reps:
                    continue
                p_two = arr[f"{gname}|{hr}h|two_way"]
                p_cb = arr[f"{gname}|{hr}h|cb_only"]
                per_model: dict[str, list[dict[str, float]]] = {"cb_only": [], "perm_mean": [], "two_way": []}
                guards = []

                for _, obs in reps:
                    obs_d = obs - own
                    for m_name, pv in (("cb_only", p_cb), ("two_way", p_two)):
                        sd = compute_signal_delta(pv, p_cb)
                        u = score_q1(sd, obs_d)
                        u.update(score_q2(sd, obs_d, g2i, progeny))
                        per_model[m_name].append(u)
                    p_runs = []
                    for pi in range(n_perm):
                        sd = compute_signal_delta(arr[f"{gname}|{hr}h|perm_{pi}"], p_cb)
                        u = score_q1(sd, obs_d)
                        u.update(score_q2(sd, obs_d, g2i, progeny))
                        p_runs.append(u)
                    per_model["perm_mean"].append(_avg_dicts(p_runs))
                    guards.append(check_safety_guardrails(p_two, p_cb, obs, own, max_rho=max_rho))

                arm_rep["groups"][f"{gname}|{hr}h"] = {
                    "n_reps": len(reps),
                    "models": {m: _avg_dicts(v) for m, v in per_model.items()},
                    "guardrails_two_way": {
                        "top500_mae_pred": float(np.mean([g["top500_mae_pred"] for g in guards])),
                        "top500_mae_cb": float(np.mean([g["top500_mae_cb"] for g in guards])),
                        "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in guards])),
                        "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in guards])),
                        "top500_ok": bool(np.mean([g["top500_delta_vs_cb"] for g in guards]) <= 1e-12),
                        "non_blowup_ok": bool(np.mean([g["full_mae_ratio"] for g in guards]) <= 1.02 + 1e-12),
                    },
                }
        reveal["arms"][arm_name] = arm_rep

    # Evaluate pre-registered Phase 26 gates on GTC_Control 24h primary
    base_24 = reveal["arms"]["p26_baseline"]["groups"]["GTC_Control|24h"]["models"]["two_way"]
    g_eff_gtc = float(manifest["gates"]["GTC_Control"]["g_eff_geom"])
    for arm_name in ("p26_canon", "p26_ext_eff"):
        r = reveal["arms"][arm_name]
        m24 = r["groups"]["GTC_Control|24h"]["models"]
        gr24 = r["groups"]["GTC_Control|24h"]["guardrails_two_way"]
        r["verdict_gates"] = {
            "G1_GTC24_Q1_triage": bool(
                m24["two_way"]["prec_up_20"] > m24["cb_only"]["prec_up_20"]
                and m24["two_way"]["prec_up_20"] > m24["perm_mean"]["prec_up_20"]
                and m24["two_way"]["prec_up_20"] > base_24["prec_up_20"]
                and m24["two_way"]["auprc_up"] > m24["perm_mean"]["auprc_up"]
                and m24["two_way"]["dir_top20"] >= 0.65
            ),
            "G2_GTC24_Q2_effector": bool(
                m24["two_way"]["effector_sign_match"] == 1.0
                and m24["two_way"]["effector_gene_dir"] >= 0.70
                and m24["two_way"]["combined_sp"] > m24["cb_only"]["combined_sp"]
                and m24["two_way"]["combined_sp"] > m24["perm_mean"]["combined_sp"]
            ),
            "G3_safety_guardrails": bool(
                g_eff_gtc >= 0.50
                and r["max_rho"] < 1.0
                and gr24["top500_ok"]
                and gr24["non_blowup_ok"]
            ),
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(reveal, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved GSE272885 Stage-B reveal to {OUT_JSON}\n", flush=True)

    for arm_name in ("p26_baseline", "p26_canon", "p26_ext_eff"):
        r = reveal["arms"][arm_name]
        print(f"================ {arm_name} (max_rho={r['max_rho']:.5f}) ================", flush=True)
        for gk, gd in r["groups"].items():
            m2 = gd["models"]["two_way"]
            mp = gd["models"]["perm_mean"]
            gr = gd["guardrails_two_way"]
            print(
                f"  {gk:22s} | 2w P@20={m2['prec_up_20']:.3f} ({m2['enr_up_20']:5.1f}x) Dir={m2['dir_top20']:.2f} "
                f"AUPRC={m2['auprc_up']:.3f} COMB={m2['combined_sp']:+.3f} EFF_sig={m2['effector_sign_match']:.0f} "
                f"EFF_dir={m2['effector_gene_dir']:.2f} | perm P@20={mp['prec_up_20']:.3f} "
                f"| t500_d={gr['top500_delta_vs_cb']:+.4f} ratio={gr['full_mae_ratio']:.4f}",
                flush=True,
            )
        if r["verdict_gates"]:
            passed = sum(1 for v in r["verdict_gates"].values() if v)
            print(f"  PRE-REG GATES ({passed}/{len(r['verdict_gates'])}): {r['verdict_gates']}", flush=True)


if __name__ == "__main__":
    main()

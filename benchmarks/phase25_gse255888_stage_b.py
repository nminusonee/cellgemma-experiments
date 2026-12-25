"""Phase 25.5 Stage B (Single-Shot Reveal & Scoring) on Untouched GSE255888
(DIISCO Human MEC1 B-CLL Tumor + CAR-T Co-Culture, CARB T1 -> T2..T5).

Verifies committed SHA-256 digests of all 4 Stage-A frozen bundles before
reading post-baseline outcome rows (CARB T2..T5). Scores primary MEC1 units
under exact A_union mask + secondary CAR-T effector directionality.
See benchmarks/PHASE25_PREREG_GSE255888.md. Zero-GPU.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
CSV_PATH = ROOT / "data" / "phase25_gse255888" / "GSE255888_counts_car_t.csv.gz"
FROZEN_DIR = ROOT / "phase25_frozen"
OUT_JSON = ROOT / "data" / "phase25_audit" / "phase25_gse255888_results.json"

ARMS = (
    "p25_baseline",
    "p25a_synapse_only",
    "p25b_synapse_plus_fix2",
    "p25c_synapse_plus_fix1b",
)
TARGET_TPS = ("T2", "T3", "T4", "T5")
T_MARKERS = ("CD3D", "CD3E", "CD3G", "CD247")
B_MARKERS = ("CD19", "MS4A1", "CD79A")
EFFECTOR_GENES = ("IFNG", "TNF", "CSF2", "IL2", "GZMB", "CCL3", "CCL4")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    r = float(spearmanr(a, b).statistic)
    return r if np.isfinite(r) else None


def load_outcome_pseudobulks(
    csv_path: Path, experiment: str = "CARB", tps: tuple[str, ...] = TARGET_TPS, scale_factor: float = 1e6
) -> tuple[list[str], dict[tuple[str, str], np.ndarray], dict[tuple[str, str], int]]:
    tp_set = set(tps)
    with gzip.open(csv_path, "rt", encoding="utf-8", errors="replace") as f:
        header = [h.strip().strip('"') for h in f.readline().rstrip("\r\n").split(",")]
        genes = [g.upper() for g in header[1:-4]]
        n_genes = len(genes)
        t_idx = [genes.index(g) for g in T_MARKERS]
        b_idx = [genes.index(g) for g in B_MARKERS]

        sums = {(side, tp): np.zeros(n_genes, dtype=np.float64) for side in ("MEC1", "CART") for tp in tps}
        counts = {(side, tp): 0 for side in ("MEC1", "CART", "DOUBLET", "NONE") for tp in tps}

        for line in f:
            tail = line.rstrip("\r\n").rsplit(",", 4)
            tm, ex = tail[3].strip().strip('"'), tail[4].strip().strip('"')
            if ex != experiment or tm not in tp_set:
                continue
            body = tail[0]
            first_c = body.find(",")
            vec = np.fromstring(body[first_c + 1 :], sep=",", dtype=np.float64)
            t_sum = float(vec[t_idx].sum())
            b_sum = float(vec[b_idx].sum())
            if t_sum > 0.0 and b_sum == 0.0:
                sums[("CART", tm)] += vec
                counts[("CART", tm)] += 1
            elif b_sum > 0.0 and t_sum == 0.0:
                sums[("MEC1", tm)] += vec
                counts[("MEC1", tm)] += 1
            elif t_sum > 0.0 and b_sum > 0.0:
                counts[("DOUBLET", tm)] += 1
            else:
                counts[("NONE", tm)] += 1

    pb = {}
    for side in ("MEC1", "CART"):
        for tp in tps:
            tot = float(sums[(side, tp)].sum())
            pb[(side, tp)] = np.log1p(sums[(side, tp)] / max(tot, 1.0) * scale_factor)
    return genes, pb, counts


def main() -> None:
    # 1. Verify all frozen SHA-256 digests BEFORE opening outcome rows
    bundles: dict[str, tuple[dict, dict[str, np.ndarray]]] = {}
    print("Stage B: Verifying frozen Stage-A SHA-256 digests ...", flush=True)
    for arm in ARMS:
        npz_p = FROZEN_DIR / f"GSE255888_{arm}.npz"
        sha_p = FROZEN_DIR / f"GSE255888_{arm}.sha256"
        expected = sha_p.read_text(encoding="utf-8").strip()
        actual = sha256_file(npz_p)
        assert actual == expected, f"SHA-256 mismatch for {arm}: {actual} != {expected}"
        with np.load(npz_p, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            data = {k: z[k] for k in z.files if k != "metadata"}
        bundles[arm] = (meta, data)
        print(f"  Verified {arm:24s}: {actual[:12]}.. OK", flush=True)

    # 2. Load post-baseline outcome pseudobulks using exact scale_factor recorded in frozen Stage-A metadata
    scale_factor = float(bundles[ARMS[0]][0].get("scale_factor", 1e4))
    print(f"\nLoading CARB outcome rows ({', '.join(TARGET_TPS)}, scale={scale_factor:.0e}) ...", flush=True)
    genes, pb, counts = load_outcome_pseudobulks(CSV_PATH, experiment="CARB", tps=TARGET_TPS, scale_factor=scale_factor)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    for tp in TARGET_TPS:
        print(
            f"  CARB {tp}: MEC1={counts[('MEC1', tp)]}, CART={counts[('CART', tp)]}, "
            f"DOUBLET={counts[('DOUBLET', tp)]}, NONE={counts[('NONE', tp)]}",
            flush=True,
        )

    elig_mec1 = [tp for tp in TARGET_TPS if counts[("MEC1", tp)] >= 50]
    elig_cart = [tp for tp in TARGET_TPS if counts[("CART", tp)] >= 50]

    # 3. Score all 4 arms
    report: dict = {
        "study": "GSE255888",
        "experiment": "CARB",
        "baseline_tp": "T1",
        "outcome_cell_counts": {f"{s}|{tp}": c for (s, tp), c in counts.items()},
        "eligible_mec1_tps": elig_mec1,
        "eligible_cart_tps": elig_cart,
        "arms": {},
    }

    print("\n=== PRIMARY MEC1 PROSPECTIVE RESULTS (EXACT A_union MASK) ===", flush=True)
    for arm in ARMS:
        meta, data = bundles[arm]
        unit_rows = []
        wins_2_gt_1 = 0
        wins_2_lt_u = 0
        wins_2_lt_cb = 0
        margins = []
        sp2_list = []
        sp1_list = []
        max_diffs = []
        for tp in elig_mec1:
            k = f"CARB|MEC1|{tp}"
            own = data[k + "|own"]
            y2 = data[k + "|two_way"]
            y1 = data[k + "|one_way"]
            yu = data[k + "|uncoupled"]
            mask = data[k + "|act_mask"].astype(bool)
            obs = pb[("MEC1", tp)]

            d_obs = obs - own
            d2 = y2 - own
            d1 = y1 - own
            du = yu - own

            sp2 = _spearman(d2[mask], d_obs[mask])
            sp1 = _spearman(d1[mask], d_obs[mask])
            margin = (sp2 - sp1) if (sp2 is not None and sp1 is not None) else 0.0
            if sp2 is not None and sp1 is not None and sp2 > sp1:
                wins_2_gt_1 += 1
            if sp2 is not None:
                sp2_list.append(sp2)
            if sp1 is not None:
                sp1_list.append(sp1)
            margins.append(margin)
            max_diff = float(np.max(np.abs(y2 - y1)))
            max_diffs.append(max_diff)

            top500 = np.argsort(np.abs(d_obs))[-500:]
            mae2 = float(np.mean(np.abs(d2[top500] - d_obs[top500])))
            maeu = float(np.mean(np.abs(du[top500] - d_obs[top500])))
            if mae2 < maeu:
                wins_2_lt_u += 1
            ycb = data.get(k + "|cb_only")
            maecb = float(np.mean(np.abs((ycb - own)[top500] - d_obs[top500]))) if ycb is not None else None
            if maecb is not None and mae2 < maecb:
                wins_2_lt_cb += 1

            unit_rows.append(
                {
                    "tp": tp,
                    "n_cells": counts[("MEC1", tp)],
                    "n_act": int(mask.sum()),
                    "sp_two_way": sp2,
                    "sp_one_way": sp1,
                    "margin_2_minus_1": margin,
                    "max_abs_2_minus_1": max_diff,
                    "top500_mae_two_way": mae2,
                    "top500_mae_uncoupled": maeu,
                    "top500_mae_cb_only": maecb,
                }
            )

        # Secondary CAR-T effector directionality
        cart_eff = []
        ifng_pos_pred = 0
        ifng_pos_obs = 0
        for tp in elig_cart:
            k = f"CARB|CART|{tp}"
            own = data[k + "|own"]
            y2 = data[k + "|two_way"]
            obs = pb[("CART", tp)]
            row = {"tp": tp, "n_cells": counts[("CART", tp)], "genes": {}}
            for g in EFFECTOR_GENES:
                gi = gene_to_idx[g]
                d_o = float(obs[gi] - own[gi])
                d_p = float(y2[gi] - own[gi])
                row["genes"][g] = {"obs_delta": d_o, "pred_two_way_delta": d_p}
            if row["genes"]["IFNG"]["pred_two_way_delta"] > 0.0:
                ifng_pos_pred += 1
            if row["genes"]["IFNG"]["obs_delta"] > 0.0:
                ifng_pos_obs += 1
            cart_eff.append(row)

        n_u = len(elig_mec1)
        n_ident = int(meta["n_ident_mec1"])
        ident_ok = (n_u >= 4) and (n_ident >= int(np.ceil(0.80 * n_u)))
        anti_leak_ok = (meta["g_eff_mec1"] < 1e-3) and (arm == "p25_baseline" or meta["g_eff_cart"] >= 0.50)
        contractive = float(meta["max_rho"]) < 1.0
        med_margin = float(np.median(margins)) if margins else 0.0
        crit2_ok = (n_u > 0) and (wins_2_gt_1 / n_u >= 0.70) and (med_margin > 0.0)
        crit3_ok = (n_u > 0) and (wins_2_lt_u / n_u >= 0.80)

        if not ident_ok:
            verdict = "INCONCLUSIVE"
        elif anti_leak_ok and contractive and crit2_ok and crit3_ok:
            verdict = "GO (prospective)"
        else:
            verdict = "NO-GO"

        med_sp2 = float(np.median(sp2_list)) if sp2_list else None
        med_sp1 = float(np.median(sp1_list)) if sp1_list else None

        report["arms"][arm] = {
            "verdict": verdict,
            "stage_a_meta": meta,
            "summary": {
                "n_primary_units": n_u,
                "n_ident": n_ident,
                "wins_2_gt_1": wins_2_gt_1,
                "med_sp_two_way": med_sp2,
                "med_sp_one_way": med_sp1,
                "med_margin_2_minus_1": med_margin,
                "max_abs_2_minus_1": float(max(max_diffs)) if max_diffs else 0.0,
                "wins_2_lt_uncoupled_top500": wins_2_lt_u,
                "wins_2_lt_cb_only_top500": wins_2_lt_cb,
                "cart_ifng_pos_pred": ifng_pos_pred,
                "cart_ifng_pos_obs": ifng_pos_obs,
                "n_cart_units": len(elig_cart),
            },
            "mec1_units": unit_rows,
            "cart_effectors": cart_eff,
        }
        print(
            f"  {arm:24s} | {verdict:16s} | ident={n_ident}/{n_u} | rho={meta['max_rho']:.4f} | "
            f"2>1={wins_2_gt_1}/{n_u} (med_d={med_margin:+.5f}, sp2={med_sp2 if med_sp2 is not None else float('nan'):.4f}) | "
            f"t500<u={wins_2_lt_u}/{n_u} | max|2-1|={max(max_diffs):.5f} | CART_IFNG_pred+={ifng_pos_pred}/{len(elig_cart)}",
            flush=True,
        )

    print("\n=== SECONDARY CAR-T OBSERVED vs PREDICTED EFFECTOR DELTAS (T1 -> T2..T5) ===", flush=True)
    for g in ("IFNG", "TNF", "CSF2", "IL2", "GZMB"):
        obs_ds = [round(r["genes"][g]["obs_delta"], 3) for r in report["arms"]["p25_baseline"]["cart_effectors"]]
        arm_parts = []
        for arm in ("p25a_synapse_only", "p25b_synapse_plus_fix2", "p25c_synapse_plus_fix1b"):
            ds = [round(r["genes"][g]["pred_two_way_delta"], 3) for r in report["arms"][arm]["cart_effectors"]]
            arm_parts.append(f"{arm.split('_')[0]}={ds}")
        print(f"  {g:5s} | obs={obs_ds} | " + " | ".join(arm_parts), flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full Stage-B report to {OUT_JSON.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()

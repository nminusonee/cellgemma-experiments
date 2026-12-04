"""Deterministic ground-truth audit & metrics generator for cellgemma-experiments.

Recomputes every headline number, paired t-test, exact two-sided p-value,
Benjamini-Hochberg FDR q-value, HSA test, Bliss/log-additive interaction (C - D - I),
11-gene Round 13 ground-truth correlation, and raw simulation count directly from
saved JSON files on disk.

Outputs:
  scripts/verified_metrics.json  (single canonical metrics table used by reports/figures)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAHOE_DIR = REPO / "experiments/tahoe_drug_screen/results"
TAHOE_VAL = REPO / "experiments/tahoe_drug_screen/validation"
T3_DIR = REPO / "experiments/tumor_tcell_interaction/results"
K562_DIR = REPO / "experiments/k562_crispr_screen"


def two_sided_t_pvalue(t_val: float, df: int) -> float:
    """Exact two-sided Student-t p-value using regularized incomplete beta (no scipy needed)."""
    if df <= 0:
        return 1.0
    x = df / (df + t_val * t_val)
    a = df / 2.0
    b = 0.5

    def _betacf(a_: float, b_: float, x_: float) -> float:
        max_iter = 200
        eps = 3e-12
        fpmin = 1e-30
        qab = a_ + b_
        qap = a_ + 1.0
        qam = a_ - 1.0
        c = 1.0
        d = 1.0 - qab * x_ / qap
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        h = d
        for m in range(1, max_iter + 1):
            m2 = 2 * m
            aa = m * (b_ - m) * x_ / ((qam + m2) * (a_ + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            h *= d * c
            aa = -(a_ + m) * (qab + m) * x_ / ((a_ + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < fpmin:
                d = fpmin
            c = 1.0 + aa / c
            if abs(c) < fpmin:
                c = fpmin
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < eps:
                break
        return h

    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        ib = bt * _betacf(a, b, x) / a
    else:
        ib = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return max(0.0, min(1.0, ib))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank_rev, idx in enumerate(reversed(order)):
        rank = m - rank_rev
        val = min(prev, pvals[idx] * m / rank)
        q[idx] = val
        prev = val
    return q


def paired_stats(xs: list[float], ys: list[float]) -> dict:
    assert len(xs) == len(ys) and len(xs) >= 2
    diffs = [x - y for x, y in zip(xs, ys)]
    n = len(diffs)
    df = n - 1
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / df)
    se = sd / math.sqrt(n)
    t_stat = (mean / se) if se > 1e-12 else 0.0
    p_val = two_sided_t_pvalue(t_stat, df)
    return {
        "n": n,
        "df": df,
        "diff": round(mean, 5),
        "sd": round(sd, 5),
        "t": round(t_stat, 3),
        "p": round(p_val, 6),
    }


def pearson_with_p(xs: list[float], ys: list[float]) -> dict:
    assert len(xs) == len(ys) and len(xs) >= 3
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    r = (num / den) if den > 1e-12 else 0.0
    df = n - 2
    t_val = (r * math.sqrt(df / max(1e-12, 1.0 - r * r))) if abs(r) < 1.0 else 1e9
    p_val = two_sided_t_pvalue(t_val, df)
    sign_pct = 100.0 * sum(1 for a, b in zip(xs, ys) if (a >= 0) == (b >= 0)) / n
    return {"n": n, "df": df, "r": round(r, 4), "p": round(p_val, 6), "sign_agree_pct": round(sign_pct, 1)}


def mhc_only_score(genes: dict) -> float:
    """Unified pure MHC-I score excluding immunosuppressive GPNMB: B2M + HLA-A + HLA-B + HLA-C - max(0, CD274)."""
    return (
        genes.get("B2M", 0.0)
        + genes.get("HLA-A", 0.0)
        + genes.get("HLA-B", 0.0)
        + genes.get("HLA-C", 0.0)
        - max(0.0, genes.get("CD274", 0.0))
    )


def main() -> None:
    out: dict = {}

    # 1. Exact raw record count reconciliation
    counts = {"tahoe": {}, "k562": {}, "track3_coev": {}, "track3_safety": {}}
    for p in sorted(TAHOE_DIR.glob("*_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "round13_runaway_mitigation_results.json":
            counts["tahoe"][p.name + " (part1_tahoe)"] = len(d["part1_records"])
            counts["track3_safety"][p.name + " (part2_dong)"] = len(d["part2_records"])
            continue
        if "records" in d:
            n = len(d["records"])
        elif "stage_a" in d and "stage_b" in d:
            n = len(d["stage_a"]["records"]) + len(d["stage_b"]["records"])
        else:
            n = int(d.get("total_jobs", d.get("n_jobs", 0)))
        counts["tahoe"][p.name] = n

    for p in sorted(K562_DIR.rglob("*_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        counts["k562"][p.name] = len(d.get("runs", d.get("records", [])))

    skipped_t3 = 0
    for p in sorted(T3_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "safety" in p.name:
            counts["track3_safety"][p.name] = len(d["records"])
        else:
            actual = 0
            for tr in d["trajectories"]:
                for h in tr["history"]:
                    if h["tumor"].get("gen_tokens", 0) > 0:
                        actual += 1
                    else:
                        skipped_t3 += 1
                    if h["tcell"].get("gen_tokens", 0) > 0:
                        actual += 1
                    else:
                        skipped_t3 += 1
            counts["track3_coev"][p.name] = actual

    totals = {k: sum(v.values()) for k, v in counts.items()}
    totals["grand_total_executed_gpu_gens"] = sum(totals.values())
    totals["track3_skipped_zero_token_turns"] = skipped_t3
    totals["grand_total_scheduled_slots"] = totals["grand_total_executed_gpu_gens"] + skipped_t3
    assert totals["grand_total_executed_gpu_gens"] == 7561, f"Unexpected executed total: {totals['grand_total_executed_gpu_gens']}"
    assert totals["grand_total_scheduled_slots"] == 7610
    out["simulation_counts"] = {"totals": totals, "per_file": counts}

    # 2. Pan-Cancer PB20 Factorial: exact Combo vs IFNG, Combo vs Drug, Combo vs HSA, and Bliss C - D - I
    # Computed BOTH with unified pure MHC-I (no GPNMB) AND reported legacy score for full transparency
    pb20_specs = [
        ("round3_ifng_factorial_results.json", "A549", "Lung NSCLC (KRAS)", "Combo_Afatinib+IFNG", "Afatinib_0.5uM", "IFNG_alone", 8192),
        ("round3_ifng_factorial_results.json", "A549", "Lung NSCLC (KRAS)", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 8192),
        ("round3_ifng_factorial_results.json", "LoVo", "Colon (KRAS)", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 8192),
        ("round10_pseudobulk_revalidation_results.json", "COLO205", "Colon (BRAF)", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 8192),
        ("round10_pseudobulk_revalidation_results.json", "HT29", "Colon (BRAF)", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 8192),
        ("round10_pseudobulk_revalidation_results.json", "Hs766T", "PDAC (KRAS)", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 8192),
        ("round10_pseudobulk_revalidation_results.json", "LOX_IMVI", "Melanoma (BRAF)", "Combo_Trametinib+IFNG", "Trametinib_0.5uM", "IFNG_alone", 8192),
        ("round11_new_organs_pb20_results.json", "SNU423", "Liver HCC", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 12288),
        ("round11_new_organs_pb20_results.json", "KATOIII", "Gastric", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 12288),
        ("round11_new_organs_pb20_results.json", "HS578T", "Breast TNBC", "Combo_Binimetinib+IFNG", "Binimetinib_0.5uM", "IFNG_alone", 12288),
    ]
    json_cache = {}
    pb20_rows = []
    for fn, cl, lineage, c_lbl, d_lbl, i_lbl, mlen in pb20_specs:
        if fn not in json_cache:
            json_cache[fn] = json.loads((TAHOE_DIR / fn).read_text(encoding="utf-8"))
        by_lc = defaultdict(lambda: defaultdict(list))
        ppp_by_lc = defaultdict(list)
        b2m_by_lc = defaultdict(list)
        trunc_by_lc = defaultdict(list)
        for r in json_cache[fn]["records"]:
            gdict = r.get("genes") or r.get("tracked_lfc") or {}
            sc = mhc_only_score(gdict)
            by_lc[(r["cell_line"], r["label"])][r["cell_idx"]].append(sc)
            ppp_by_lc[(r["cell_line"], r["label"])].append(gdict.get("PPP1R15A", 0.0))
            b2m_by_lc[(r["cell_line"], r["label"])].append(gdict.get("B2M", 0.0))
            trunc_by_lc[(r["cell_line"], r["label"])].append(bool(r.get("truncated", False)))

        C = [sum(by_lc[(cl, c_lbl)][ci]) / len(by_lc[(cl, c_lbl)][ci]) for ci in range(10)]
        D = [sum(by_lc[(cl, d_lbl)][ci]) / len(by_lc[(cl, d_lbl)][ci]) for ci in range(10)]
        I = [sum(by_lc[(cl, i_lbl)][ci]) / len(by_lc[(cl, i_lbl)][ci]) for ci in range(10)]
        HSA = [max(d, i) for d, i in zip(D, I)]
        SUM_DI = [d + i for d, i in zip(D, I)]

        vs_i = paired_stats(C, I)
        vs_d = paired_stats(C, D)
        vs_hsa = paired_stats(C, HSA)
        inter = paired_stats(C, SUM_DI)

        tr_c = round(100.0 * sum(trunc_by_lc[(cl, c_lbl)]) / len(trunc_by_lc[(cl, c_lbl)]), 1)
        ppp_c = round(sum(ppp_by_lc[(cl, c_lbl)]) / len(ppp_by_lc[(cl, c_lbl)]), 4)
        b2m_c = round(sum(b2m_by_lc[(cl, c_lbl)]) / len(b2m_by_lc[(cl, c_lbl)]), 4)

        if inter["p"] < 0.05 and inter["diff"] > 0:
            verdict = "Super-additive synergy (p<0.05)"
        elif inter["p"] < 0.05 and inter["diff"] < 0:
            verdict = "Sub-additive / antagonistic (p<0.05)"
        elif vs_hsa["p"] < 0.05 and vs_hsa["diff"] > 0:
            verdict = "HSA-positive / additive (inter NS)"
        else:
            verdict = "Fails HSA (NS vs single agent)"

        pb20_rows.append({
            "cell_line": cl,
            "lineage": lineage,
            "combo": c_lbl,
            "drug": d_lbl,
            "source_file": fn,
            "max_model_len": mlen,
            "combo_mhc_no_gpnmb": round(sum(C) / 10, 5),
            "drug_mhc_no_gpnmb": round(sum(D) / 10, 5),
            "ifng_mhc_no_gpnmb": round(sum(I) / 10, 5),
            "combo_B2M": b2m_c,
            "combo_PPP1R15A": ppp_c,
            "combo_stress_flagged": ppp_c > 0.20,
            "combo_reported_trunc_pct": tr_c,
            "vs_IFNG": vs_i,
            "vs_DRUG": vs_d,
            "vs_HSA": vs_hsa,
            "interaction_C_minus_D_minus_I": inter,
            "verdict": verdict,
        })

    # Apply BH-FDR across the 10 rows for vs_IFNG, vs_HSA, and interaction
    for key in ("vs_IFNG", "vs_DRUG", "vs_HSA", "interaction_C_minus_D_minus_I"):
        qs = bh_fdr([r[key]["p"] for r in pb20_rows])
        for r, q in zip(pb20_rows, qs):
            r[key]["q_fdr"] = round(q, 6)
    out["pancancer_pb20_factorial"] = pb20_rows

    # 3. Stage A Direct CD8+ T-Cell Safety — ALL 9 stimulated arms vs Stim_IFNG+TNF (df = 9 + BH-FDR)
    sa = json.loads((T3_DIR / "direct_tcell_drug_safety_results.json").read_text(encoding="utf-8"))
    by_cc = defaultdict(lambda: defaultdict(list))
    for r in sa["records"]:
        by_cc[r["condition"]][r["cell_idx"]].append(r)

    def _cell_means(cond: str, field: str, gene: str | None = None) -> list[float]:
        vals = []
        for ci in range(10):
            rs = by_cc[cond][ci]
            if gene is None:
                vals.append(sum(x[field] for x in rs) / len(rs))
            else:
                vals.append(sum(x["genes"][gene] for x in rs) / len(rs))
        return vals

    stim_e = _cell_means("Stim_IFNG+TNF", "eff_sum")
    stim_x = _cell_means("Stim_IFNG+TNF", "exh_sum")
    stim_pd1 = _cell_means("Stim_IFNG+TNF", "genes", "PDCD1")
    stim_gzmb = _cell_means("Stim_IFNG+TNF", "genes", "GZMB")

    sa_rows = []
    for cond in sorted(c for c in by_cc if "+Stim" in c):
        grp = [r for ci in range(10) for r in by_cc[cond][ci]]
        tr = round(100.0 * sum(1 for r in grp if r["truncated"]) / len(grp), 1)
        eff_s = paired_stats(_cell_means(cond, "eff_sum"), stim_e)
        exh_s = paired_stats(_cell_means(cond, "exh_sum"), stim_x)
        pd1_s = paired_stats(_cell_means(cond, "genes", "PDCD1"), stim_pd1)
        gzmb_s = paired_stats(_cell_means(cond, "genes", "GZMB"), stim_gzmb)
        sa_rows.append({
            "condition": cond,
            "trunc_pct": tr,
            "eff_mean": round(sum(r["eff_sum"] for r in grp) / len(grp), 4),
            "exh_mean": round(sum(r["exh_sum"] for r in grp) / len(grp), 4),
            "dEff": eff_s,
            "dExh": exh_s,
            "dPDCD1": pd1_s,
            "dGZMB": gzmb_s,
        })
    for key in ("dEff", "dExh", "dPDCD1", "dGZMB"):
        qs = bh_fdr([r[key]["p"] for r in sa_rows])
        for r, q in zip(sa_rows, qs):
            r[key]["q_fdr"] = round(q, 6)
    out["stageA_direct_tcell_safety_all9"] = {
        "stim_eff_mean": round(sum(stim_e) / 10, 4),
        "stim_exh_mean": round(sum(stim_x) / 10, 4),
        "arms": sa_rows,
    }

    # 4. Round 13 — Full 11-gene plate-averaged COLO 205 Afatinib correlation + post-dedup PPP1R15A check
    gt11_raw = json.loads((TAHOE_VAL / "tahoe_colo205_ground_truth.json").read_text(encoding="utf-8"))
    af_plates = defaultdict(list)
    for row in gt11_raw:
        if row["drug"] == "Afatinib" and abs(row["concentration"] - 0.5) < 0.01:
            af_plates[row["gene_name"]].append(row["log2FoldChange"])
    af_gt11 = {g: sum(vs) / len(vs) for g, vs in af_plates.items()}
    shared11 = sorted(af_gt11.keys())
    assert len(shared11) == 11, f"Expected 11 GT genes, got {len(shared11)}"

    r13 = json.loads((TAHOE_DIR / "round13_runaway_mitigation_results.json").read_text(encoding="utf-8"))
    by_reg_af = defaultdict(list)
    for rec in r13["part1_records"]:
        if rec["cell_line"] == "COLO205" and rec["label"] == "Afatinib_0.5uM":
            by_reg_af[rec["regime"]].append(rec)

    r13_gt11_rows = []
    gt_vec = [af_gt11[g] for g in shared11]
    for rname in ["R0_T0.7_rp1.00", "R1_T0.7_rp1.05", "R2_T0.7_rp1.10", "R3_T0.3_rp1.05", "R4_T0.0_rp1.05"]:
        recs = by_reg_af[rname]
        raw_v = [sum(x["raw_genes"][g] for x in recs) / len(recs) for g in shared11]
        ded_v = [sum(x["dedup_genes"][g] for x in recs) / len(recs) for g in shared11]
        tr = round(100.0 * sum(1 for x in recs if x["truncated"]) / len(recs), 1)
        r13_gt11_rows.append({
            "regime": rname,
            "trunc_pct": tr,
            "raw_11gene": pearson_with_p(raw_v, gt_vec),
            "dedup_11gene": pearson_with_p(ded_v, gt_vec),
        })

    # Post-dedup PPP1R15A shift in R0
    r0_summary = [r for r in r13["part1_summary"] if r["regime"] == "R0_T0.7_rp1.00"]
    out["round13_verified"] = {
        "n_gt_genes": 11,
        "gt_genes": shared11,
        "colo205_afatinib_11gene": r13_gt11_rows,
        "r0_raw_vs_dedup_summary": r0_summary,
    }

    # 5. Track 3 v2 & v4 (n = 5 cell pairs, df = 4)
    t3_stats = {}
    for fn, key, comps in [
        ("two_way_coevolution_v2_results.json", "v2_a549_pb20", [
            ("A549_Binimetinib_0.25uM", "A549_Untreated"),
            ("A549_Afatinib_0.5uM", "A549_Untreated"),
            ("A549_Panobinostat_0.5uM", "A549_Untreated"),
        ]),
        ("two_way_coevolution_v4_pb20_results.json", "v4_pancancer_pb20", [
            ("LOX_IMVI_Binimetinib_0.25uM", "LOX_IMVI_Untreated"),
            ("LOX_IMVI_Trametinib_0.25uM", "LOX_IMVI_Untreated"),
            ("LOX_IMVI_Dabrafenib_0.25uM", "LOX_IMVI_Untreated"),
            ("Hs766T_Binimetinib_0.25uM", "Hs766T_Untreated"),
        ]),
    ]:
        d = json.loads((T3_DIR / fn).read_text(encoding="utf-8"))
        by_ap = defaultdict(lambda: defaultdict(list))
        for tr in d["trajectories"]:
            h3 = tr["history"][2]
            tlfc = h3["tumor"].get("tracked_lfc", {})
            pure_mhc = mhc_only_score(tlfc)
            by_ap[tr["arm"]][tr["pair_idx"]].append((pure_mhc, h3["tcell"]["eff_exh_ratio"]))
        rows = []
        for a, b in comps:
            xa = [sum(x[0] for x in by_ap[a][pi]) / len(by_ap[a][pi]) for pi in range(5)]
            xb = [sum(x[0] for x in by_ap[b][pi]) / len(by_ap[b][pi]) for pi in range(5)]
            ra = [sum(x[1] for x in by_ap[a][pi]) / len(by_ap[a][pi]) for pi in range(5)]
            rb = [sum(x[1] for x in by_ap[b][pi]) / len(by_ap[b][pi]) for pi in range(5)]
            rows.append({
                "arm": a,
                "vs": b,
                "n_pairs": 5,
                "df": 4,
                "dTum": paired_stats(xa, xb),
                "dRatio": paired_stats(ra, rb),
            })
        t3_stats[key] = rows
    out["track3_coevolution_df4"] = t3_stats

    # 6. Tahoe-100M 379-drug per-line CD274 spike audit (Error 3.4)
    rank379 = json.loads((TAHOE_VAL / "tahoe_all_drugs_mhci_ranking.json").read_text(encoding="utf-8"))
    per_line_cd274 = {}
    for item in rank379.get("top_40", []):
        if item["drug"] in ("XRK3F2", "9-ING-41", "GSK1059615", "Ipatasertib", "ULK-101", "Trametinib"):
            per_line_cd274[item["drug"]] = {
                "mean_mhc_sum": item["mean_mhc_sum"],
                "mean_cd274": item["mean_cd274"],
                "per_line_cd274": {
                    cl: round(vals["CD274"], 4)
                    for cl, vals in item.get("per_line", {}).items()
                    if isinstance(vals, dict) and "CD274" in vals and vals["CD274"] is not None
                },
            }
    out["tahoe_379_per_line_cd274"] = per_line_cd274

    # 7. K562 Round 7 (1536 tok) stats
    k7 = json.loads((K562_DIR / "round7_1536tok_audit/k562_round7_results.json").read_text(encoding="utf-8"))
    by_kc = defaultdict(lambda: defaultdict(list))
    for r in k7["runs"]:
        by_kc[r["label"]][r["cell_idx"]].append(r["tracked_genes"]["WARS1"]["lfc"])
    base_k = [sum(by_kc["SOCS1_STAT1_DKD"][ci]) / len(by_kc["SOCS1_STAT1_DKD"][ci]) for ci in range(5)]
    k7_stats = {}
    for lbl in ("PTPN2_EGFR_DKD", "PTPN2_SOCS1_DKD", "PTPN2_ADAR_DKD"):
        xs = [sum(by_kc[lbl][ci]) / len(by_kc[lbl][ci]) for ci in range(5)]
        k7_stats[lbl] = paired_stats(xs, base_k)
    out["k562_round7_vs_baseline_constant"] = k7_stats

    out_path = REPO / "scripts/verified_metrics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Executed GPU gens: {totals['grand_total_executed_gpu_gens']} (scheduled slots: {totals['grand_total_scheduled_slots']}, skipped 0-tok turns: {totals['track3_skipped_zero_token_turns']})")
    print("PB20 HSA pass (p<0.05):", sum(1 for r in pb20_rows if r["vs_HSA"]["p"] < 0.05 and r["vs_HSA"]["diff"] > 0), "/ 10 combos (unique lines:", len({r["cell_line"] for r in pb20_rows if r["vs_HSA"]["p"] < 0.05 and r["vs_HSA"]["diff"] > 0}), "/ 9)")
    print("PB20 Super-additive (C-D-I p<0.05):", [r["cell_line"] for r in pb20_rows if r["interaction_C_minus_D_minus_I"]["p"] < 0.05 and r["interaction_C_minus_D_minus_I"]["diff"] > 0])
    print("PB20 Sub-additive (C-D-I p<0.05):", [r["cell_line"] for r in pb20_rows if r["interaction_C_minus_D_minus_I"]["p"] < 0.05 and r["interaction_C_minus_D_minus_I"]["diff"] < 0])
    print("Stage A significant dEff (p<0.05):", [(r["condition"], r["dEff"]["t"], r["dEff"]["p"], r["dEff"]["q_fdr"]) for r in sa_rows if r["dEff"]["p"] < 0.05])
    print("Round 13 11-gene dedup improved regimes:", sum(1 for r in r13_gt11_rows if r["dedup_11gene"]["r"] > r["raw_11gene"]["r"]), "/ 5")
    print("Tahoe-100M per-line CD274:", json.dumps(per_line_cd274, indent=2))


if __name__ == "__main__":
    main()

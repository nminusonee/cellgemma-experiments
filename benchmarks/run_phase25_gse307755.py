"""Phase 25.4 Prospective Stage-A -> Stage-B Evaluation on Untouched GSE307755
(Human Hepatocyte + iPSC-Macrophage, d0 -> d3 primary + d7 direct vs conditioned media).

Uses Python stdlib zipfile/xml.etree.ElementTree (zero openpyxl dependency).
See benchmarks/PHASE25_PREREG_GSE307755.md. Zero-GPU.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.run_phase25_gate import attach_synapse
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

DATA_DIR = ROOT / "data" / "phase25_gse307755"
XLSX_PATH = DATA_DIR / "GSE307755_rna_seq_data_log2rpkm_wide_data.xlsx"
P24_PRIORS_DIR = ROOT / "data" / "phase24_priors"
P25_PRIORS_DIR = ROOT / "data" / "phase25_priors"
FROZEN_DIR = ROOT / "phase25_frozen"
OUT_JSON = ROOT / "data" / "phase25_audit" / "phase25_gse307755_results.json"

TAU_HOURS = 96.0
HOURS_3D = 72.0
HOURS_7D = 168.0
STEPS = 4
SOLUBLE_TRANSWELL = 0.4125

# Exact 6 biological replicates mapped from GEO series_matrix !Sample_title (R9375..R9427)
REPLICATES = [
    {"rep": 1, "hep_d0": "R9375", "hep_co_d3": "R9376", "hep_co_d7": "R9377", "hep_mono_d7": "R9378", "imac_d0": "R9379", "imac_co_d3": "R9380", "imac_co_d7": None,    "imac_ncm_d7": "R9381", "imac_cm_d7": "R9382"},
    {"rep": 2, "hep_d0": "R9383", "hep_co_d3": "R9384", "hep_co_d7": "R9385", "hep_mono_d7": "R9386", "imac_d0": "R9387", "imac_co_d3": "R9388", "imac_co_d7": "R9389", "imac_ncm_d7": "R9390", "imac_cm_d7": "R9391"},
    {"rep": 3, "hep_d0": "R9392", "hep_co_d3": "R9393", "hep_co_d7": "R9394", "hep_mono_d7": "R9395", "imac_d0": "R9396", "imac_co_d3": "R9397", "imac_co_d7": "R9398", "imac_ncm_d7": "R9399", "imac_cm_d7": "R9400"},
    {"rep": 4, "hep_d0": "R9401", "hep_co_d3": "R9402", "hep_co_d7": "R9403", "hep_mono_d7": "R9404", "imac_d0": "R9405", "imac_co_d3": "R9406", "imac_co_d7": "R9407", "imac_ncm_d7": "R9408", "imac_cm_d7": "R9409"},
    {"rep": 5, "hep_d0": "R9410", "hep_co_d3": "R9411", "hep_co_d7": "R9412", "hep_mono_d7": "R9413", "imac_d0": "R9414", "imac_co_d3": "R9415", "imac_co_d7": "R9416", "imac_ncm_d7": "R9417", "imac_cm_d7": "R9418"},
    {"rep": 6, "hep_d0": "R9419", "hep_co_d3": "R9420", "hep_co_d7": "R9421", "hep_mono_d7": "R9422", "imac_d0": "R9423", "imac_co_d3": "R9424", "imac_co_d7": "R9425", "imac_ncm_d7": "R9426", "imac_cm_d7": "R9427"},
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_xlsx_matrix(p: Path, keep_cols: set[str] | None = None) -> tuple[list[str], dict[str, np.ndarray]]:
    """Stream-parse GSE307755 wide xlsx sheet 1 via stdlib zipfile/ET, merging duplicate gene symbols."""
    with zipfile.ZipFile(p) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("m:si", ns):
                ss.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        ns_r = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"
        ns_c = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"
        ns_v = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v"

        header: list[str] = []
        col_indices: list[int] = []
        col_names: list[str] = []
        gene_sums: dict[str, list[np.ndarray]] = {}
        gene_order: list[str] = []

        with z.open("xl/worksheets/sheet1.xml") as f:
            for _, el in ET.iterparse(f, events=("end",)):
                if el.tag != ns_r:
                    continue
                cells = el.findall(ns_c)
                if not header:
                    for c in cells:
                        t = c.attrib.get("t")
                        v = c.find(ns_v)
                        val = "" if v is None else (ss[int(v.text)] if t == "s" else v.text)
                        header.append(val.strip())
                    for idx, h in enumerate(header):
                        if h.startswith("R9") and (keep_cols is None or h in keep_cols):
                            col_indices.append(idx)
                            col_names.append(h)
                    el.clear()
                    continue
                # Extract gene_name (col 2) and kept numeric columns
                g_sym = ""
                if len(cells) > 2:
                    c2 = cells[2]
                    v2 = c2.find(ns_v)
                    if v2 is not None:
                        g_sym = (ss[int(v2.text)] if c2.attrib.get("t") == "s" else v2.text).strip().upper()
                if not g_sym or g_sym in ("NA", ""):
                    el.clear()
                    continue
                vals = np.empty(len(col_indices), dtype=np.float64)
                for k, ci in enumerate(col_indices):
                    if ci < len(cells):
                        vv = cells[ci].find(ns_v)
                        if vv is not None and vv.text not in ("", "NA"):
                            # GSE307755 wide matrix stores log2(RPKM + eps) with ~78% negative values;
                            # convert accurately to natural log1p(RPKM) = ln(1 + 2^x).
                            vals[k] = float(np.log1p(2.0 ** float(vv.text)))
                        else:
                            vals[k] = 0.0
                    else:
                        vals[k] = 0.0
                if g_sym not in gene_sums:
                    gene_order.append(g_sym)
                    gene_sums[g_sym] = [vals]
                else:
                    gene_sums[g_sym].append(vals)
                el.clear()

    mat = np.stack([np.mean(gene_sums[g], axis=0) for g in gene_order], axis=1)  # [n_cols, G]
    return gene_order, {name: mat[i] for i, name in enumerate(col_names)}


def _metrics(p: np.ndarray, o: np.ndarray, mask: np.ndarray) -> dict:
    pv, ov = p[mask], o[mask]
    mae = float(np.mean(np.abs(pv - ov)))
    sp = None
    if pv.size > 2 and not np.all(pv == pv[0]) and not np.all(ov == ov[0]):
        r = float(spearmanr(pv, ov).statistic)
        sp = r if np.isfinite(r) else None
    return {"n": int(pv.size), "spearman": sp, "mae": mae}


def _synapse_g_eff(op: PairwiseCytoSigOperator, vec: np.ndarray) -> float:
    s_v = max(float(np.sqrt(np.mean(np.maximum(vec, 0.0) ** 2))), 1e-6) if op.config.normalize_scale else 1.0
    tcr_idx = op.priors.synapse_tcr_gene_idx
    if tcr_idx is None or tcr_idx.size < 2:
        return 0.0
    tv = np.maximum(np.maximum(vec[tcr_idx], 0.0) / s_v - 0.25, 0.0)
    e_t = 0.0 if np.any(tv <= 0.0) else float(np.exp(np.mean(np.log(tv))))
    return (e_t * e_t) / (0.25 + e_t * e_t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--c-syn", type=float, default=None, help="Override c_syn (default: manifest best_mean_dmae)")
    ap.add_argument("--gamma-syn", type=int, default=None, help="Override gamma_syn (default: manifest best_mean_dmae)")
    ap.add_argument("--diagnostic-only", action="store_true", help="Do not overwrite historical phase25_frozen/*.npz/.sha256")
    args = ap.parse_args()

    manifest = json.loads((P25_PRIORS_DIR / "phase25_priors_manifest.json").read_text(encoding="utf-8"))
    best_cal = manifest["gse223987_calibration"]["best_mean_dmae"]
    c_syn = float(args.c_syn) if args.c_syn is not None else float(best_cal["c_syn"])
    gamma_syn = int(args.gamma_syn) if args.gamma_syn is not None else int(best_cal["gamma_syn"])

    # Stage A: read ONLY d0 baseline columns
    d0_cols = {r["hep_d0"] for r in REPLICATES} | {r["imac_d0"] for r in REPLICATES}
    print(f"Stage A: Loading ONLY {len(d0_cols)} d0 baseline columns from {XLSX_PATH.name} ...", flush=True)
    genes, d0_expr = load_xlsx_matrix(XLSX_PATH, keep_cols=d0_cols)
    print(f"  Loaded {len(genes)} unique genes.", flush=True)

    syn_h = P25_PRIORS_DIR / "synapse_effector_human.npz"
    fix1b_h = P24_PRIORS_DIR / "ligand_induction_fix1b_nn_purified_top5_human.npz"
    fix2_h = P24_PRIORS_DIR / "ligand_induction_fix2_23a_22b_sign_agree_human.npz"
    arms = (
        ("p25_baseline", "none", None, "none"),
        ("p25a_synapse_only", "none", None, "cognate_tcell_ligands"),
        ("p25b_synapse_plus_fix2", "cytokine_dict_ligands", fix2_h, "cognate_tcell_ligands"),
        ("p25c_synapse_plus_fix1b", "nichenet_v2_ligands", fix1b_h, "cognate_tcell_ligands"),
    )

    ones = np.ones((2, 2), dtype=np.float64)
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    zero = np.zeros((2, 2), dtype=np.float64)
    ctx_dir = EdgeContext(contact=ones, soluble=ones, cognate=ones)
    ctx_sol = EdgeContext(contact=np.zeros((2, 2)), soluble=ones * SOLUBLE_TRANSWELL, cognate=ones)

    FROZEN_DIR.mkdir(exist_ok=True)
    frozen_data: dict[str, tuple[dict, dict[str, np.ndarray]]] = {}
    for arm_name, lig_mode, lig_npz, syn_mode in arms:
        priors = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv, ligand_induction_npz_path=lig_npz)
        if syn_mode == "cognate_tcell_ligands":
            priors = attach_synapse(priors, syn_h, c_syn, gamma_syn)
        cfg = replace(
            PairwiseCytoSigConfig(edge_aggregation="expressed_mean"),
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            step_scale=priors.alpha_cal if priors.alpha_cal is not None else 1.0,
            competition_power=priors.competition_power if priors.competition_power is not None else 1,
            ligand_induction_mode=lig_mode,
            synapse_activation_mode=syn_mode,
        )
        op = PairwiseCytoSigOperator(priors, cfg)

        out: dict[str, np.ndarray] = {}
        max_rho = 0.0
        max_g_eff_non_t = 0.0
        n_ident = 0
        for r in REPLICATES:
            rep = r["rep"]
            x_h = d0_expr[r["hep_d0"]]
            x_m = d0_expr[r["imac_d0"]]
            states0 = np.stack([x_h, x_m])
            if syn_mode == "cognate_tcell_ligands":
                max_g_eff_non_t = max(max_g_eff_non_t, _synapse_g_eff(op, x_h), _synapse_g_eff(op, x_m))
            rho = float(op.estimate_intercellular_loop_gain(states0, two, edge_context=ctx_dir))
            max_rho = max(max_rho, rho)

            def _roll_traj(st: np.ndarray, adj: np.ndarray, dt_h: float, ctx: EdgeContext) -> np.ndarray:
                return op.rollout(st, adj, n_steps=STEPS, dt=dt_h / TAU_HOURS, homeostatic_targets=st, relaxation_rate=1.0, return_trajectory=True, edge_context=ctx)

            tr2_3 = _roll_traj(states0, two, HOURS_3D, ctx_dir)
            tr1_3_h = _roll_traj(states0, one, HOURS_3D, ctx_dir)
            tr1_3_m = _roll_traj(np.stack([x_m, x_h]), one, HOURS_3D, ctx_dir)
            e2_3 = tr2_3[-1]
            e1_3_h = tr1_3_h[-1, 0]
            e1_3_m = tr1_3_m[-1, 0]
            eu_3 = _roll_traj(states0, zero, HOURS_3D, ctx_dir)[-1]
            decay_3 = 1.0 - float(np.exp(-HOURS_3D / TAU_HOURS))
            beta = float(priors.basal_attenuation or 0.0)
            cb_3 = states0 * (1.0 - beta * 0.999 * decay_3)

            # True rollout-union active-responder mask across all rollout steps
            agg2_union = np.zeros_like(states0, dtype=bool)
            agg1_h_u = np.zeros(states0.shape[1], dtype=bool)
            agg1_m_u = np.zeros(states0.shape[1], dtype=bool)
            for s_k in range(STEPS):
                agg2_union |= np.abs(op.aggregate_messages(tr2_3[s_k], two, edge_context=ctx_dir)) > 0.0
                agg1_h_u |= np.abs(op.aggregate_messages(tr1_3_h[s_k], one, edge_context=ctx_dir)[0]) > 0.0
                agg1_m_u |= np.abs(op.aggregate_messages(tr1_3_m[s_k], one, edge_context=ctx_dir)[0]) > 0.0

            for side, i, a1u, y1, y2, yu, ycb in (
                ("hep", 0, agg1_h_u, e1_3_h, e2_3[0], eu_3[0], cb_3[0]),
                ("imac", 1, agg1_m_u, e1_3_m, e2_3[1], eu_3[1], cb_3[1]),
            ):
                k = f"{side}|rep{rep}|d3"
                mask = agg2_union[i] | a1u
                out[k + "|own"] = states0[i]
                out[k + "|two_way"] = y2
                out[k + "|one_way"] = y1
                out[k + "|uncoupled"] = yu
                out[k + "|cb_only"] = ycb
                out[k + "|act_mask"] = mask
                diff = np.abs(y2 - y1)
                act_diff = diff[mask]
                rel_med = float(np.median(act_diff) / max(float(np.median(np.abs(y1[mask] - states0[i][mask]))), 1e-12)) if act_diff.size else 0.0
                if int(mask.sum()) >= 10 and (rel_med >= 1e-3 or float(diff.max()) >= 1e-2):
                    n_ident += 1

            # d7 direct vs soluble-only on imac
            e2_7_dir = _roll_traj(states0, two, HOURS_7D, ctx_dir)[-1, 1]
            e2_7_sol = _roll_traj(states0, two, HOURS_7D, ctx_sol)[-1, 1]
            out[f"imac|rep{rep}|d7|own"] = x_m
            out[f"imac|rep{rep}|d7|direct"] = e2_7_dir
            out[f"imac|rep{rep}|d7|soluble"] = e2_7_sol

        meta = {
            "study": "GSE307755",
            "arm": arm_name,
            "max_rho": max_rho,
            "max_g_eff_non_t": max_g_eff_non_t,
            "n_ident_d3": n_ident,
            "c_syn": c_syn,
            "gamma_syn": gamma_syn,
        }
        if not args.diagnostic_only:
            npz_p = FROZEN_DIR / f"GSE307755_{arm_name}.npz"
            with npz_p.open("xb") as fh:
                np.savez_compressed(fh, metadata=json.dumps(meta), **out)
            h = sha256(npz_p)
            (FROZEN_DIR / f"GSE307755_{arm_name}.sha256").write_text(h + "\n", encoding="utf-8", newline="\n")
        else:
            h = "diagnostic"
        frozen_data[arm_name] = (meta, out)
        print(f"  [Stage A {arm_name:24s}] sha={h[:12]}.. | g_eff_nonT={max_g_eff_non_t:.6f} | ident={n_ident}/12 | max_rho={max_rho:.4f}", flush=True)

    # Stage B: load outcome columns & score single-shot
    print("\nStage B: Loading d3 & d7 outcome columns (single-shot reveal) ...", flush=True)
    out_cols = {
        c for r in REPLICATES
        for c in (r["hep_co_d3"], r["imac_co_d3"], r["imac_co_d7"])
        if c is not None
    }
    genes_b, obs = load_xlsx_matrix(XLSX_PATH, keep_cols=out_cols)
    if genes_b != genes:
        raise ValueError("Gene order mismatch between Stage A and Stage B!")

    # Build |G| prior-reachable gene mask
    pr = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv)
    in_resp = np.abs(pr.response_matrix).sum(axis=1) > 0.0
    in_lr = np.zeros(len(genes), dtype=bool)
    for edges in pr.cytokine_lr_edges:
        for li, ri in edges:
            in_lr[li] = True
            in_lr[ri] = True
    expr_stack = np.stack(list(d0_expr.values()) + list(obs.values()))
    g_mask = (in_resp | in_lr) & ((expr_stack > 0.0).mean(axis=0) >= 0.10)
    print(f"  |G| = {int(g_mask.sum())} / {len(genes)}", flush=True)

    report = {
        "study": "GSE307755",
        "status": "RETRACTED_PROSPECTIVE_POST_FIX_DIAGNOSTIC",
        "transform": "log1p(2**log2_rpkm)",
        "n_genes_G": int(g_mask.sum()),
        "arms": {},
    }
    for arm_name, _, _, _ in arms:
        meta, arr = frozen_data[arm_name]
        w_2v1, margins, w_unc, w_cb, w_cm = 0, [], 0, 0, 0
        n_cm_tot = 0
        sp_acts = []
        for r in REPLICATES:
            rep = r["rep"]
            for side, col_key in (("hep", "hep_co_d3"), ("imac", "imac_co_d3")):
                k = f"{side}|rep{rep}|d3"
                own = arr[k + "|own"]
                obs_d = obs[r[col_key]] - own
                am = g_mask & arr[k + "|act_mask"]
                m2 = _metrics(arr[k + "|two_way"] - own, obs_d, am)
                m1 = _metrics(arr[k + "|one_way"] - own, obs_d, am)
                if m2["spearman"] is not None and m1["spearman"] is not None:
                    d = m2["spearman"] - m1["spearman"]
                    margins.append(d)
                    if d > 0.0:
                        w_2v1 += 1
                    sp_acts.append(m2["spearman"])
                # top500 MAE vs uncoupled AND vs matched cb_only (basal_attenuation control)
                og = obs_d[g_mask]
                idx = np.argsort(-np.abs(og))[:500]
                mae2 = float(np.mean(np.abs((arr[k + "|two_way"] - own)[g_mask][idx] - og[idx])))
                maeu = float(np.mean(np.abs((arr[k + "|uncoupled"] - own)[g_mask][idx] - og[idx])))
                maecb = float(np.mean(np.abs((arr[k + "|cb_only"] - own)[g_mask][idx] - og[idx])))
                if mae2 < maeu:
                    w_unc += 1
                if mae2 < maecb:
                    w_cb += 1
            if r["imac_co_d7"] is not None:
                n_cm_tot += 1
                kd = f"imac|rep{rep}|d7"
                yt = obs[r["imac_co_d7"]]
                mae_dir = float(np.mean(np.abs(arr[kd + "|direct"][g_mask] - yt[g_mask])))
                mae_sol = float(np.mean(np.abs(arr[kd + "|soluble"][g_mask] - yt[g_mask])))
                if mae_dir < mae_sol:
                    w_cm += 1

        med_m = float(np.median(margins)) if margins else 0.0
        n_id = meta["n_ident_d3"]
        if n_id < 10:
            verdict = "INCONCLUSIVE"
        else:
            c1 = meta["max_rho"] < 1.0 and n_id >= 10 and meta["max_g_eff_non_t"] < 1e-3
            c2 = w_2v1 >= 8 and med_m > 0.0
            c3 = w_unc >= 10
            c4 = w_cm >= 4
            verdict = "NO-GO" if not (c1 and c2 and c3 and c4) else "GO (diagnostic_post_retraction)"

        res = {
            "verdict": verdict,
            "max_rho": meta["max_rho"],
            "max_g_eff_non_t": meta["max_g_eff_non_t"],
            "ident_d3": f"{n_id}/12",
            "act_2gt1_d3": f"{w_2v1}/12",
            "med_act_2_minus_1": med_m,
            "top500_lt_unc_d3": f"{w_unc}/12",
            "top500_lt_cb_only_d3": f"{w_cb}/12",
            "dir_lt_sol_imac_d7": f"{w_cm}/{n_cm_tot}",
            "mean_sp_act_d3": float(np.mean(sp_acts)) if sp_acts else None,
        }
        report["arms"][arm_name] = res
        print(
            f"[{arm_name:24s}] {verdict:<16s} | ident={res['ident_d3']} | rho={res['max_rho']:.4f} | "
            f"g_eff_nonT={res['max_g_eff_non_t']:.5f} | 2>1={res['act_2gt1_d3']} (med={med_m:+.5f}) | "
            f"t500<unc={res['top500_lt_unc_d3']} (<cb={res['top500_lt_cb_only_d3']}) | "
            f"dir<sol(d7)={res['dir_lt_sol_imac_d7']} | sp_act={res['mean_sp_act_d3']:.4f}",
            flush=True,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved GSE307755 prospective report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

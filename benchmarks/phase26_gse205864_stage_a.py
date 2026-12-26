"""Phase 26 Prospective Holdout 1 (GSE205864): Stage-A Frozen Forecast Generator.

ZERO-LEAKAGE GUARANTEE:
  - Reads ONLY the 10 monoculture ('alone') baseline columns (B16_rep1..2, CD8_rep1..4, DRG_rep1..4)
    from GSE205864_Analyzed._2a.csv.gz.
  - NEVER reads or touches any co-culture outcome column (B16_CD8, DRG_CD8, DRG_B16, DRG_B16_CD8).
  - Uses ONLY locked Phase 26 parameters calibrated on external GSE284664:
      * p26_baseline: synapse_activation_mode="none"
      * p26_canon:    synapse_effector_mouse.npz, c_syn=4.0, gamma_syn=3
      * p26_ext_eff:  synapse_effector_ext_mouse.npz, c_syn=6.0, gamma_syn=3
  - Saves compressed float64 forecast bundles outside git (benchmarks/data/phase26_frozen/) and
    writes exact SHA-256 manifests to benchmarks/phase26_frozen/ for commit BEFORE Stage-B reveal.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.calibrate_phase26_gse284664 import attach_synapse_custom, tcr_gate_geom
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

GSE205864_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE205nnn/GSE205864/suppl/GSE205864_Analyzed._2a.csv.gz"
)
RAW_DIR = REPO / "benchmarks" / "data" / "phase26_holdouts" / "raw"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase26_frozen"
MANIFEST_DIR = REPO / "benchmarks" / "phase26_frozen"

P25_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase25_priors"
P26_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase26_priors"

HOURS_48H = 48.0
TAU_HOURS = 24.0
RELAXATION_RATE_48H = HOURS_48H / TAU_HOURS  # 2.0
STEPS = 4
COGNATE_NONCOGNATE = 0.300
PERM_SEEDS: tuple[int, ...] = (1729, 1730, 1731, 1732, 1733)

# Locked monoculture ('alone') baseline sample patterns (strictly excludes any co-culture column)
ALONE_PATTERNS: dict[str, tuple[str, ...]] = {
    "B16": ("B16_rep1", "B16_rep2"),
    "CD8": ("CD8_rep1", "CD8_rep2", "CD8_rep3", "CD8_rep4"),
    "DRG": ("DRG_rep1", "DRG_rep2", "DRG_rep3", "DRG_rep4"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_gse205864() -> tuple[Path, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "GSE205864_Analyzed._2a.csv.gz"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        print(f"Fetching {GSE205864_URL} ...", flush=True)
        req = urllib.request.Request(GSE205864_URL, headers={"User-Agent": "CellduoReplay/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r, part.open("wb") as fh:
            while b := r.read(1 << 20):
                fh.write(b)
        os.replace(part, dest)
    return dest, sha256(dest)


def _match_alone_columns(header: list[str]) -> tuple[int, dict[str, list[tuple[int, str]]]]:
    """Inspect ONLY the header row to find gene symbol column and the 10 monoculture columns.

    Strictly rejects any column corresponding to a co-culture outcome.
    """
    gene_col: int | None = None
    for idx, h in enumerate(header):
        hl = h.strip().strip('"').lower()
        if hl in ("gene", "gene_name", "genesymbol", "gene_symbol", "symbol", "mgi_symbol", "external_gene_name"):
            gene_col = idx
            break
    if gene_col is None:
        gene_col = 0

    matched: dict[str, list[tuple[int, str]]] = {"B16": [], "CD8": [], "DRG": []}
    for idx, h in enumerate(header):
        if idx == gene_col:
            continue
        hs = h.strip().strip('"')
        norm = re.sub(r"[^A-Za-z0-9]+", "_", hs).strip("_").upper()
        # Reject any co-culture column unconditionally
        if any(tok in norm for tok in ("B16_CD8", "DRG_CD8", "DRG_B16", "CD8_B16", "CD8_DRG", "B16_DRG")):
            continue
        for pop, expected in ALONE_PATTERNS.items():
            for exp in expected:
                exp_u = exp.upper()
                if norm == exp_u or norm.startswith(exp_u + "_") or norm.endswith("_" + exp_u):
                    matched[pop].append((idx, hs))
                    break

    return gene_col, matched


def load_monoculture_only(csv_gz: Path) -> tuple[list[str], dict[str, np.ndarray], dict[str, list[str]]]:
    """Read ONLY the 10 monoculture ('alone') baseline columns from GSE205864_Analyzed._2a.csv.gz.

    No co-culture outcome numeric value is ever parsed or loaded into memory.
    """
    with gzip.open(csv_gz, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        gene_col, matched = _match_alone_columns(header)
        print(f"GSE205864 header ({len(header)} cols), gene_col={gene_col} ({header[gene_col]!r})", flush=True)
        for pop, cols in matched.items():
            print(f"  Stage-A INPUT {pop} ({len(cols)} cols): {[c[1] for c in cols]}", flush=True)
        if len(matched["B16"]) < 2 or len(matched["CD8"]) < 3 or len(matched["DRG"]) < 3:
            raise ValueError(
                f"Could not match expected alone baseline columns in header! "
                f"Header columns: {header}"
            )

        selected_cols: list[tuple[str, int, str]] = []
        for pop in ("B16", "CD8", "DRG"):
            for idx, name in matched[pop]:
                selected_cols.append((pop, idx, name))
        col_indices = [idx for _, idx, _ in selected_cols]
        max_col = max(max(col_indices), gene_col)

        gene_acc: dict[str, list[np.ndarray]] = {}
        for row in reader:
            if len(row) <= max_col:
                continue
            g = row[gene_col].strip().strip('"')
            if not g or g.upper() in ("NA", "-", "NAN", ""):
                continue
            gu = g.upper()
            vals = np.array(
                [float(row[i]) if row[i] not in ("", "NA", "NaN") else 0.0 for i in col_indices],
                dtype=np.float64,
            )
            gene_acc.setdefault(gu, []).append(vals)

    genes = sorted(gene_acc.keys())
    mat = np.zeros((len(selected_cols), len(genes)), dtype=np.float64)
    for gi, g in enumerate(genes):
        vecs = gene_acc[g]
        mean_v = vecs[0] if len(vecs) == 1 else np.mean(np.stack(vecs, axis=0), axis=0)
        mat[:, gi] = np.log1p(np.maximum(mean_v, 0.0))

    pop_means: dict[str, np.ndarray] = {}
    pop_col_names: dict[str, list[str]] = {}
    pos = 0
    for pop in ("B16", "CD8", "DRG"):
        k = len(matched[pop])
        pop_means[pop] = np.mean(mat[pos : pos + k], axis=0)
        pop_col_names[pop] = [name for _, name in matched[pop]]
        pos += k
    return genes, pop_means, pop_col_names


def _tgt_gate_geom(vec: np.ndarray, g2i: dict[str, int]) -> float:
    s = max(float(np.sqrt(np.mean(np.maximum(vec, 0.0) ** 2))), 1e-6)
    vals = np.array([max(vec[g2i[m]], 0.0) / s for m in ("B2M", "ICAM1") if m in g2i], dtype=np.float64)
    e = 0.0 if (vals.size < 2 or np.any(vals <= 0.0)) else float(np.exp(np.mean(np.log(vals))))
    return float((e * e) / (0.25 + e * e))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--lr-mouse-tsv", type=Path, required=True)
    ap.add_argument("--cal-manifest", type=Path, default=P26_PRIORS_DIR / "phase26_calibration_manifest.json")
    args = ap.parse_args()

    cal = json.loads(args.cal_manifest.read_text(encoding="utf-8"))
    if not cal.get("calibration_valid", False):
        raise RuntimeError("Phase 26 calibration manifest is not valid!")
    c_canon = float(cal["p26_canon"]["selected"]["c_syn"])
    g_canon = int(cal["p26_canon"]["selected"]["gamma_syn"])
    c_ext = float(cal["p26_ext_eff"]["selected"]["c_syn"])
    g_ext = int(cal["p26_ext_eff"]["selected"]["gamma_syn"])
    print(f"Loaded locked GSE284664 calibration: p26_canon=(c={c_canon}, gamma={g_canon}), p26_ext_eff=(c={c_ext}, gamma={g_ext})", flush=True)

    csv_gz, raw_sha = fetch_gse205864()
    genes, pop_means, pop_col_names = load_monoculture_only(csv_gz)
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    # Check TCR/CD3 and B2M/ICAM1 competence gates on the 3 monoculture inputs
    gate_info = {}
    for pop in ("B16", "CD8", "DRG"):
        ge, ratios = tcr_gate_geom(pop_means[pop], g2i, floor=0.25)
        gt = _tgt_gate_geom(pop_means[pop], g2i)
        gate_info[pop] = {"g_eff_geom": ge, "g_tgt_geom": gt, "tcr_ratios": ratios}
        print(f"  Gate [{pop}]: g_eff={ge:.6f}, g_tgt={gt:.6f} | " + ", ".join(f"{k}={v:.2f}x" for k, v in ratios.items()), flush=True)

    if gate_info["CD8"]["g_eff_geom"] < 0.50:
        raise RuntimeError(f"Fail-closed: CD8 g_eff_geom={gate_info['CD8']['g_eff_geom']:.6f} < 0.50")
    if gate_info["B16"]["g_eff_geom"] > 0.0 or gate_info["DRG"]["g_eff_geom"] > 0.0:
        raise RuntimeError(f"Fail-closed: non-T-cell g_eff > 0! B16={gate_info['B16']['g_eff_geom']}, DRG={gate_info['DRG']['g_eff_geom']}")

    priors_base = CytoSigPriors.from_npz(genes, args.p16_mouse_npz, args.lr_mouse_tsv)
    p_canon, _ = attach_synapse_custom(priors_base, P25_PRIORS_DIR / "synapse_effector_mouse.npz", c_syn=c_canon, gamma_syn=g_canon)
    p_ext, _ = attach_synapse_custom(priors_base, P26_PRIORS_DIR / "synapse_effector_ext_mouse.npz", c_syn=c_ext, gamma_syn=g_ext)

    cfg_base = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=priors_base.alpha_cal,
        competition_power=priors_base.competition_power,
        synapse_activation_mode="none",
    )

    op_cb = PairwiseCytoSigOperator(
        replace(priors_base, response_matrix=np.zeros_like(priors_base.response_matrix), basal_attenuation=0.017),
        cfg_base,
    )
    arms_ops = {
        "p26_baseline": PairwiseCytoSigOperator(replace(priors_base, basal_attenuation=0.017), cfg_base),
        "p26_canon": PairwiseCytoSigOperator(
            replace(p_canon, basal_attenuation=0.017), replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands")
        ),
        "p26_ext_eff": PairwiseCytoSigOperator(
            replace(p_ext, basal_attenuation=0.017), replace(cfg_base, synapse_activation_mode="cognate_tcell_ligands")
        ),
    }

    adj2_two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    adj2_one_0 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)  # node 0 receives only
    adj3_full = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    ones2 = np.ones((2, 2), dtype=np.float64)
    ones3 = np.ones((3, 3), dtype=np.float64)
    cog3 = np.array(
        [
            [1.0, 1.0, 1.0],                # B16 <-> CD8 (1.0), B16 <-> DRG (1.0)
            [1.0, 1.0, COGNATE_NONCOGNATE], # CD8 <-> B16 (1.0), CD8 <-> DRG (0.300)
            [1.0, COGNATE_NONCOGNATE, 1.0], # DRG <-> B16 (1.0), DRG <-> CD8 (0.300)
        ],
        dtype=np.float64,
    )
    ctx_cog = EdgeContext(contact=ones2, soluble=ones2, cognate=ones2)
    ctx_noncog = EdgeContext(contact=ones2, soluble=ones2, cognate=np.full((2, 2), COGNATE_NONCOGNATE))
    ctx_3way = EdgeContext(contact=ones3, soluble=ones3, cognate=cog3)

    x_b16 = pop_means["B16"]
    x_cd8 = pop_means["CD8"]
    x_drg = pop_means["DRG"]

    perm_indices = [np.random.default_rng(s).permutation(len(genes)) for s in PERM_SEEDS]

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "phase": "26",
        "study": "GSE205864",
        "prereg_doc": "benchmarks/PHASE26_PREREG.md",
        "raw_url": GSE205864_URL,
        "raw_sha256": raw_sha,
        "stage_a_input_columns": pop_col_names,
        "n_genes": len(genes),
        "relaxation_rate": RELAXATION_RATE_48H,
        "steps": STEPS,
        "perm_seeds": list(PERM_SEEDS),
        "calibration_params": {
            "p26_canon": {"c_syn": c_canon, "gamma_syn": g_canon},
            "p26_ext_eff": {"c_syn": c_ext, "gamma_syn": g_ext},
        },
        "gates": gate_info,
        "bundles": {},
    }

    drg_b16_baseline_pred: np.ndarray | None = None

    for arm_name, op in arms_ops.items():
        arrays: dict[str, np.ndarray] = {
            "genes": np.asarray(genes),
            "own|B16": x_b16,
            "own|CD8": x_cd8,
            "own|DRG": x_drg,
        }

        def _run2(rec: np.ndarray, snd: np.ndarray, adj: np.ndarray, ctx: EdgeContext, operator=op) -> np.ndarray:
            st = np.stack([rec, snd])
            return operator.rollout(
                st, adj, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx
            )[0]

        # 1. 2-way B16 + CD8 (cognate)
        arrays["B16_CD8--B16|two_way"] = _run2(x_b16, x_cd8, adj2_two, ctx_cog)
        arrays["B16_CD8--B16|one_way"] = _run2(x_b16, x_cd8, adj2_one_0, ctx_cog)
        arrays["B16_CD8--B16|cb_only"] = _run2(x_b16, x_cd8, adj2_two, ctx_cog, operator=op_cb)
        arrays["B16_CD8--B16|partner_swap"] = _run2(x_b16, x_drg, adj2_two, ctx_cog)
        for pi, pidx in enumerate(perm_indices):
            arrays[f"B16_CD8--B16|perm_{pi}"] = _run2(x_b16, x_cd8[pidx], adj2_two, ctx_cog)

        arrays["B16_CD8--CD8|two_way"] = _run2(x_cd8, x_b16, adj2_two, ctx_cog)
        arrays["B16_CD8--CD8|one_way"] = _run2(x_cd8, x_b16, adj2_one_0, ctx_cog)
        arrays["B16_CD8--CD8|cb_only"] = _run2(x_cd8, x_b16, adj2_two, ctx_cog, operator=op_cb)
        arrays["B16_CD8--CD8|partner_swap"] = _run2(x_cd8, x_drg, adj2_two, ctx_noncog)
        for pi, pidx in enumerate(perm_indices):
            arrays[f"B16_CD8--CD8|perm_{pi}"] = _run2(x_cd8, x_b16[pidx], adj2_two, ctx_cog)

        # 2. 2-way DRG + CD8 (non-cognate)
        arrays["DRG_CD8--CD8|two_way"] = _run2(x_cd8, x_drg, adj2_two, ctx_noncog)
        arrays["DRG_CD8--CD8|one_way"] = _run2(x_cd8, x_drg, adj2_one_0, ctx_noncog)
        arrays["DRG_CD8--CD8|cb_only"] = _run2(x_cd8, x_drg, adj2_two, ctx_noncog, operator=op_cb)

        arrays["DRG_CD8--DRG|two_way"] = _run2(x_drg, x_cd8, adj2_two, ctx_noncog)
        arrays["DRG_CD8--DRG|one_way"] = _run2(x_drg, x_cd8, adj2_one_0, ctx_noncog)
        arrays["DRG_CD8--DRG|cb_only"] = _run2(x_drg, x_cd8, adj2_two, ctx_noncog, operator=op_cb)

        # 3. 2-way DRG + B16 (non-immune zero-leak control)
        arrays["DRG_B16--B16|two_way"] = _run2(x_b16, x_drg, adj2_two, ctx_cog)
        arrays["DRG_B16--B16|one_way"] = _run2(x_b16, x_drg, adj2_one_0, ctx_cog)
        arrays["DRG_B16--B16|cb_only"] = _run2(x_b16, x_drg, adj2_two, ctx_cog, operator=op_cb)

        if arm_name == "p26_baseline":
            drg_b16_baseline_pred = arrays["DRG_B16--B16|two_way"]
        else:
            assert drg_b16_baseline_pred is not None
            leak = float(np.max(np.abs(arrays["DRG_B16--B16|two_way"] - drg_b16_baseline_pred)))
            if leak >= 1e-12:
                raise RuntimeError(f"FAIL-CLOSED: non-T-cell leak on DRG_B16--B16 for {arm_name}: {leak:.3e}")

        # 4. 3-way Tri-culture (N=3: [B16, CD8, DRG])
        st3 = np.stack([x_b16, x_cd8, x_drg])
        end3_two = op.rollout(
            st3, adj3_full, n_steps=STEPS, dt=1.0, homeostatic_targets=st3, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx_3way
        )
        end3_cb = op_cb.rollout(
            st3, adj3_full, n_steps=STEPS, dt=1.0, homeostatic_targets=st3, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx_3way
        )
        for idx3, nm3 in enumerate(("B16", "CD8", "DRG")):
            arrays[f"DRG_B16_CD8--{nm3}|two_way"] = end3_two[idx3]
            arrays[f"DRG_B16_CD8--{nm3}|cb_only"] = end3_cb[idx3]
            # One-way into node idx3 (other two nodes stay fixed, sending to idx3)
            adj3_one = np.zeros((3, 3), dtype=np.float64)
            for j in range(3):
                if j != idx3:
                    adj3_one[idx3, j] = 1.0
            end3_one = op.rollout(
                st3, adj3_one, n_steps=STEPS, dt=1.0, homeostatic_targets=st3, relaxation_rate=RELAXATION_RATE_48H, edge_context=ctx_3way
            )
            arrays[f"DRG_B16_CD8--{nm3}|one_way"] = end3_one[idx3]

        # Intercellular loop gain rho across all graphs
        rhos = {
            "B16_CD8": float(op.estimate_intercellular_loop_gain(np.stack([x_b16, x_cd8]), adj2_two, edge_context=ctx_cog)),
            "DRG_CD8": float(op.estimate_intercellular_loop_gain(np.stack([x_drg, x_cd8]), adj2_two, edge_context=ctx_noncog)),
            "DRG_B16": float(op.estimate_intercellular_loop_gain(np.stack([x_drg, x_b16]), adj2_two, edge_context=ctx_cog)),
            "DRG_B16_CD8_3way": float(op.estimate_intercellular_loop_gain(st3, adj3_full, edge_context=ctx_3way)),
        }
        max_rho = max(rhos.values())
        if max_rho >= 1.0:
            raise RuntimeError(f"FAIL-CLOSED: non-contractive loop gain {max_rho:.4f} >= 1.0 for {arm_name}")

        out_npz = BUNDLE_DIR / f"gse205864_{arm_name}.npz"
        np.savez_compressed(out_npz, **arrays)
        b_sha = sha256(out_npz)
        manifest["bundles"][arm_name] = {
            "npz": out_npz.name,
            "sha256": b_sha,
            "n_arrays": len(arrays),
            "rhos": rhos,
            "max_rho": max_rho,
            "drg_b16_max_abs_diff_vs_baseline": (
                0.0 if arm_name == "p26_baseline" else float(np.max(np.abs(arrays["DRG_B16--B16|two_way"] - drg_b16_baseline_pred)))
            ),
        }
        print(f"  FROZEN {out_npz.name} sha256={b_sha[:16]}.. max_rho={max_rho:.5f} (3way={rhos['DRG_B16_CD8_3way']:.5f})", flush=True)

    m_path = MANIFEST_DIR / "gse205864_stage_a_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Stage-A manifest to {m_path} (ready to commit BEFORE Stage-B reveal).", flush=True)


if __name__ == "__main__":
    main()

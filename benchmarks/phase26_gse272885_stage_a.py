"""Phase 26 Prospective Holdout 2 (GSE272885): Stage-A Frozen Forecast Generator.

ZERO-LEAKAGE GUARANTEE:
  - Reads ONLY the 12 0h ('No cancer co-culture') baseline columns (G_0_1..3, N_0_1..3, S_0_1..3, D_0_1..3)
    from GSE272885_02a_dkotrna_txcounts.txt.gz.
  - NEVER reads or touches any 6h, 24h, or 72h outcome column.
  - Uses ONLY locked Phase 26 parameters calibrated on external GSE284664:
      * p26_baseline: synapse_activation_mode="none"
      * p26_canon:    synapse_effector_human.npz, c_syn=4.0, gamma_syn=3
      * p26_ext_eff:  synapse_effector_ext_human.npz, c_syn=6.0, gamma_syn=3
  - Pairs each CAR-T genotype 0h baseline with the fixed minimal canonical target probe (B2M=1, ICAM1=1)
    and rolls out to 6h (rate=0.25), 24h (rate=1.0, primary), and 72h (rate=3.0).
  - Saves compressed float64 forecast bundles outside git and writes SHA-256 manifests to
    benchmarks/phase26_frozen/ for commit BEFORE Stage-B reveal.
"""
from __future__ import annotations

import argparse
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

GSE272885_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE272nnn/GSE272885/suppl/GSE272885_02a_dkotrna_txcounts.txt.gz"
)
RAW_DIR = REPO / "benchmarks" / "data" / "phase26_holdouts" / "raw"
BUNDLE_DIR = REPO / "benchmarks" / "data" / "phase26_frozen"
MANIFEST_DIR = REPO / "benchmarks" / "phase26_frozen"

P25_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase25_priors"
P26_PRIORS_DIR = REPO / "benchmarks" / "data" / "phase26_priors"

GENOTYPES: dict[str, str] = {
    "GTC_Control": "G",
    "NR4A1_SKO": "N",
    "SOCS3_SKO": "S",
    "NR4A1_SOCS3_DKO": "D",
}
HORIZONS: tuple[int, ...] = (6, 24, 72)
TAU_HOURS = 24.0
STEPS = 4
PERM_SEEDS: tuple[int, ...] = (1729, 1730, 1731, 1732, 1733)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_gse272885() -> tuple[Path, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / "GSE272885_02a_dkotrna_txcounts.txt.gz"
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        print(f"Fetching {GSE272885_URL} ...", flush=True)
        req = urllib.request.Request(GSE272885_URL, headers={"User-Agent": "CellReplayLab/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r, part.open("wb") as fh:
            while b := r.read(1 << 20):
                fh.write(b)
        os.replace(part, dest)
    return dest, sha256(dest)


def _match_0h_columns(header: list[str]) -> tuple[int, dict[str, list[tuple[int, str]]]]:
    """Inspect ONLY the header row to match 0h baseline columns (G_0_1..3, N_0_1..3, S_0_1..3, D_0_1..3)."""
    gene_col: int | None = None
    for idx, h in enumerate(header):
        hl = h.strip().strip('"').lower()
        if hl in ("gene", "gene_name", "genesymbol", "gene_symbol", "symbol", "hgnc_symbol", "external_gene_name"):
            gene_col = idx
            break
    if gene_col is None:
        gene_col = 0

    matched: dict[str, list[tuple[int, str]]] = {g: [] for g in GENOTYPES}
    for idx, h in enumerate(header):
        hs = h.strip().strip('"')
        # Strict match for <PREFIX>_0_<REP> (never matches 6, 24, 72)
        m = re.match(r"^([GNSD])[_.-]0[_.-]([123])$", hs, flags=re.IGNORECASE)
        if m:
            pref = m.group(1).upper()
            for gname, gpref in GENOTYPES.items():
                if pref == gpref:
                    matched[gname].append((idx, hs))
                    break
    return gene_col, matched


def _extract_symbol_from_id(raw_id: str) -> str:
    """Extract HGNC symbol from common Gencode/kallisto row identifiers."""
    s = raw_id.strip().strip('"')
    # Gencode pipe-delimited transcript header: ENST|ENSG|...|...|TXNAME|SYMBOL|LEN|TYPE|
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 6 and parts[5]:
            return parts[5].strip().upper()
    if "_ENSG" in s:
        return s.rsplit("_ENSG", 1)[0].strip().upper()
    return s.upper()


def load_0h_only(txt_gz: Path, tx2gene_map: dict[str, str] | None = None) -> tuple[list[str], dict[str, np.ndarray], dict[str, list[str]]]:
    """Read ONLY the 12 0h baseline columns from GSE272885_02a_dkotrna_txcounts.txt.gz.

    Sums transcript counts per HGNC gene symbol, normalizes each sample to CPM, and transforms
    with log1p(CPM). Never reads any 6h/24h/72h numeric value.
    """
    with gzip.open(txt_gz, "rt", encoding="utf-8", errors="replace") as fh:
        first_line = fh.readline().rstrip("\r\n")
        sep = "\t" if "\t" in first_line else ","
        header = [h.strip().strip('"') for h in first_line.split(sep)]
        # Peek first data line ONLY to check row-ID format (and column count if R rownames lack header col)
        second_line = fh.readline().rstrip("\r\n")
        second_parts = [p.strip().strip('"') for p in second_line.split(sep)]

        # Handle R write.table format where header has N cols and data rows have N+1 cols (rowname at col 0)
        if len(second_parts) == len(header) + 1:
            header = ["row_id"] + header

        gene_col, matched = _match_0h_columns(header)
        print(f"GSE272885 header ({len(header)} cols), gene_col={gene_col} ({header[gene_col]!r}), first_id={second_parts[gene_col]!r}", flush=True)
        for gname, cols in matched.items():
            print(f"  Stage-A INPUT {gname} 0h ({len(cols)} cols): {[c[1] for c in cols]}", flush=True)
        if len(matched["GTC_Control"]) < 3:
            raise ValueError(f"Could not match 0h GTC_Control columns in header: {header}")

        selected_cols: list[tuple[str, int, str]] = []
        for gname in GENOTYPES:
            for idx, cname in matched[gname]:
                selected_cols.append((gname, idx, cname))
        col_indices = [idx for _, idx, _ in selected_cols]
        max_col = max(max(col_indices), gene_col)

        gene_counts: dict[str, np.ndarray] = {}
        n_sel = len(col_indices)

        def _process_parts(parts: list[str]) -> None:
            if len(parts) <= max_col:
                return
            raw_id = parts[gene_col].strip().strip('"')
            if not raw_id:
                return
            if tx2gene_map is not None:
                key = raw_id.split(".")[0].upper()
                g = tx2gene_map.get(raw_id.upper()) or tx2gene_map.get(key)
                if not g:
                    return
            else:
                g = _extract_symbol_from_id(raw_id)
            if not g or g in ("NA", "-", "NAN"):
                return
            vals = np.array(
                [float(parts[i]) if parts[i] not in ("", "NA", "NaN") else 0.0 for i in col_indices],
                dtype=np.float64,
            )
            if g in gene_counts:
                gene_counts[g] += vals
            else:
                gene_counts[g] = vals

        _process_parts(second_parts)
        for line in fh:
            if not line.strip():
                continue
            _process_parts([p.strip().strip('"') for p in line.rstrip("\r\n").split(sep)])

    genes = sorted(gene_counts.keys())
    mat = np.zeros((n_sel, len(genes)), dtype=np.float64)
    for gi, g in enumerate(genes):
        mat[:, gi] = np.maximum(gene_counts[g], 0.0)

    # CPM + log1p(CPM) per sample
    lib_sizes = np.sum(mat, axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes > 0.0, lib_sizes, 1.0)
    log_cpm = np.log1p(1e6 * mat / lib_sizes)

    geno_means: dict[str, np.ndarray] = {}
    geno_cols: dict[str, list[str]] = {}
    pos = 0
    for gname in GENOTYPES:
        k = len(matched[gname])
        geno_means[gname] = np.mean(log_cpm[pos : pos + k], axis=0)
        geno_cols[gname] = [cname for _, cname in matched[gname]]
        pos += k
    return genes, geno_means, geno_cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--lr-human-tsv", type=Path, required=True)
    ap.add_argument("--cal-manifest", type=Path, default=P26_PRIORS_DIR / "phase26_calibration_manifest.json")
    ap.add_argument("--tx2gene-tsv", type=Path, default=None, help="Optional ENST->HGNC map if file uses bare ENST IDs.")
    args = ap.parse_args()

    cal = json.loads(args.cal_manifest.read_text(encoding="utf-8"))
    if not cal.get("calibration_valid", False):
        raise RuntimeError("Phase 26 calibration manifest is not valid!")
    c_canon = float(cal["p26_canon"]["selected"]["c_syn"])
    g_canon = int(cal["p26_canon"]["selected"]["gamma_syn"])
    c_ext = float(cal["p26_ext_eff"]["selected"]["c_syn"])
    g_ext = int(cal["p26_ext_eff"]["selected"]["gamma_syn"])

    tx2gene = None
    if args.tx2gene_tsv is not None and args.tx2gene_tsv.exists():
        tx2gene = {}
        with args.tx2gene_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2:
                    tx2gene[parts[0].strip().upper()] = parts[1].strip().upper()

    txt_gz, raw_sha = fetch_gse272885()
    genes, geno_means, geno_cols = load_0h_only(txt_gz, tx2gene_map=tx2gene)
    g2i = {g.upper(): i for i, g in enumerate(genes)}

    # Fail-closed TCR/CD3 gate check across all genotypes
    gate_info = {}
    for gname, vec in geno_means.items():
        ge, ratios = tcr_gate_geom(vec, g2i, floor=0.25)
        gate_info[gname] = {"g_eff_geom": ge, "tcr_ratios": ratios}
        print(f"  Gate [{gname} 0h]: g_eff={ge:.6f} | " + ", ".join(f"{k}={v:.2f}x" for k, v in ratios.items()), flush=True)
    if gate_info["GTC_Control"]["g_eff_geom"] < 0.50:
        raise RuntimeError(
            f"FAIL-CLOSED: GTC_Control 0h g_eff_geom={gate_info['GTC_Control']['g_eff_geom']:.6f} < 0.50 "
            f"(first 5 parsed gene keys: {genes[:5]})"
        )

    # Minimal canonical target probe (B2M=1, ICAM1=1)
    x_probe = np.zeros(len(genes), dtype=np.float64)
    for m in ("B2M", "ICAM1"):
        if m not in g2i:
            raise ValueError(f"Required target adhesion marker {m} missing from GSE272885 gene panel")
        x_probe[g2i[m]] = 1.0

    priors_base = CytoSigPriors.from_npz(genes, args.p16_human_npz, args.lr_human_tsv)
    p_canon, _ = attach_synapse_custom(priors_base, P25_PRIORS_DIR / "synapse_effector_human.npz", c_syn=c_canon, gamma_syn=g_canon)
    p_ext, _ = attach_synapse_custom(priors_base, P26_PRIORS_DIR / "synapse_effector_ext_human.npz", c_syn=c_ext, gamma_syn=g_ext)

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
    ones2 = np.ones((2, 2), dtype=np.float64)
    ctx_cog = EdgeContext(contact=ones2, soluble=ones2, cognate=ones2)
    perm_indices = [np.random.default_rng(s).permutation(len(genes)) for s in PERM_SEEDS]

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "phase": "26",
        "study": "GSE272885",
        "prereg_doc": "benchmarks/PHASE26_PREREG.md",
        "raw_url": GSE272885_URL,
        "raw_sha256": raw_sha,
        "stage_a_input_columns": geno_cols,
        "n_genes": len(genes),
        "horizons_hours": list(HORIZONS),
        "steps": STEPS,
        "perm_seeds": list(PERM_SEEDS),
        "calibration_params": {
            "p26_canon": {"c_syn": c_canon, "gamma_syn": g_canon},
            "p26_ext_eff": {"c_syn": c_ext, "gamma_syn": g_ext},
        },
        "gates": gate_info,
        "bundles": {},
    }

    for arm_name, op in arms_ops.items():
        arrays: dict[str, np.ndarray] = {"genes": np.asarray(genes)}
        rhos = {}
        for gname, x0 in geno_means.items():
            arrays[f"own|{gname}"] = x0
            st = np.stack([x0, x_probe])
            rhos[gname] = float(op.estimate_intercellular_loop_gain(st, adj2_two, edge_context=ctx_cog))
            for h in HORIZONS:
                rate = float(h) / TAU_HOURS
                arrays[f"{gname}|{h}h|two_way"] = op.rollout(
                    st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx_cog
                )[0]
                arrays[f"{gname}|{h}h|cb_only"] = op_cb.rollout(
                    st, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st, relaxation_rate=rate, edge_context=ctx_cog
                )[0]
                for pi, pidx in enumerate(perm_indices):
                    st_p = np.stack([x0, x_probe[pidx]])
                    arrays[f"{gname}|{h}h|perm_{pi}"] = op.rollout(
                        st_p, adj2_two, n_steps=STEPS, dt=1.0, homeostatic_targets=st_p, relaxation_rate=rate, edge_context=ctx_cog
                    )[0]

        max_rho = max(rhos.values())
        if max_rho >= 1.0:
            raise RuntimeError(f"FAIL-CLOSED: non-contractive loop gain {max_rho:.4f} >= 1.0 for {arm_name}")

        out_npz = BUNDLE_DIR / f"gse272885_{arm_name}.npz"
        np.savez_compressed(out_npz, **arrays)
        b_sha = sha256(out_npz)
        manifest["bundles"][arm_name] = {
            "npz": out_npz.name,
            "sha256": b_sha,
            "n_arrays": len(arrays),
            "rhos": rhos,
            "max_rho": max_rho,
        }
        print(f"  FROZEN {out_npz.name} sha256={b_sha[:16]}.. max_rho={max_rho:.5f}", flush=True)

    m_path = MANIFEST_DIR / "gse272885_stage_a_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Stage-A manifest to {m_path} (ready to commit BEFORE Stage-B reveal).", flush=True)


if __name__ == "__main__":
    main()

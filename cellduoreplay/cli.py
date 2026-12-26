"""CellduoReplay v1 CLI: idempotent prior fetching and paired co-culture triage.

Commands:
  - ``cellduoreplay fetch-priors``: idempotently download OmniPath L-R and PROGENy priors
    (with retry/backoff, SHA-256 verification, and atomic file replacement) and optionally
    assemble a single-file ``cellduoreplay_v1_{human,mouse}.npz`` bundle.
  - ``cellduoreplay triage``: load a single-file v1 prior bundle and paired effector/target
    baseline expression profiles, run coupled ``two_way``, ``one_way``, and ``cb_only``
    rollouts, and report Q1 ranked induced/repressed genes, Q2 14-pathway PROGENy +
    12-gene TCR effector attributions, optional Q3 Delta-Delta-x contrasts, and
    gating / true coupled stability diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cellduoreplay.bundle import (
    ADHESION_TARGET_GENES,
    CHECKPOINT_LIG_GENES,
    CHECKPOINT_REC_GENES,
    DEFAULT_AUTOCRINE_MODE,
    DEFAULT_TCR_FLOOR,
    DEFAULT_TGT_FLOOR,
    MHC_I_TARGET_GENES,
    OMNIPATH_URLS,
    TCR_SUBUNIT_GENES,
    build_v1_bundle,
    fetch_idempotent,
    load_progeny_from_bundle,
    load_v1_operator,
    sha256_file,
)
from simulator.pairwise_cytosig import EdgeContext

ZERO_SNAP_EPS: float = 1e-6
TAU_HOURS: float = 24.0
ACUTE_SCOPE_MAX_HOURS: float = 72.0

TCELL_EFFECTOR_GENES: tuple[str, ...] = (
    "IFNG",
    "GZMB",
    "PRF1",
    "TNF",
    "CSF2",
    "IL2",
    "CCL3",
    "CCL4",
    "FASLG",
    "TNFSF10",
    "CD69",
    "IL2RA",
)
TCELL_EFFECTOR_ALIASES: Mapping[str, tuple[str, ...]] = {
    "FASLG": ("FASLG", "FASL"),
}


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _open_text_maybe_gz(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace", newline="")
    return path.open("r", encoding="utf-8-sig", errors="replace", newline="")


def _detect_delimiter(path: Path) -> str:
    name = path.name.lower()
    if name.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        with _open_text_maybe_gz(path) as fh:
            first = fh.readline()
        return "\t" if first.count("\t") >= first.count(",") else ","
    with _open_text_maybe_gz(path) as fh:
        first = fh.readline()
    return "\t" if first.count("\t") > first.count(",") else ","


def load_expression_profile(
    path: Path,
    *,
    column: str | None = None,
    gene_col: str | None = None,
    transform: str = "none",
) -> dict[str, float]:
    """Load a single expression profile from a CSV/TSV (optionally .gz) file, summing duplicate gene symbols."""
    p = Path(path)
    delim = _detect_delimiter(p)
    acc: dict[str, float] = {}
    with _open_text_maybe_gz(p) as fh:
        reader = csv.reader(fh, delimiter=delim)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"Profile {p} must have at least 2 columns (gene + expression)")
        header = [h.strip() for h in header]

        if gene_col is not None:
            if gene_col not in header:
                raise ValueError(f"Gene column {gene_col!r} not found in {p}: {header}")
            g_idx = header.index(gene_col)
        else:
            g_idx = 0

        if column is not None:
            if column not in header:
                raise ValueError(f"Expression column {column!r} not found in {p}: {header}")
            v_idx = header.index(column)
        else:
            candidates = [i for i in range(len(header)) if i != g_idx]
            if len(candidates) != 1:
                raise ValueError(
                    f"Profile {p} has multiple value columns {header}; pass an explicit column name"
                )
            v_idx = candidates[0]

        for row_num, row in enumerate(reader, start=2):
            if len(row) <= max(g_idx, v_idx):
                continue
            gene = row[g_idx].strip().upper()
            if not gene:
                continue
            try:
                val = float(row[v_idx].strip())
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric expression value in {p} row {row_num} ({gene}): {row[v_idx]!r}"
                ) from exc
            if not np.isfinite(val):
                raise ValueError(f"Non-finite expression value in {p} row {row_num} ({gene})")
            acc[gene] = acc.get(gene, 0.0) + val

    if not acc:
        raise ValueError(f"No gene expression rows parsed from {p}")

    tr = transform.strip().lower()
    if tr == "none":
        return acc
    genes = sorted(acc.keys())
    vals = np.array([acc[g] for g in genes], dtype=np.float64)
    if np.any(vals < 0.0):
        raise ValueError(f"Transform {tr!r} requires non-negative values in {p}")
    if tr == "log1p":
        vals = np.log1p(vals)
    elif tr in ("log1p_cpm", "log1p_tpm"):
        total = float(np.sum(vals))
        scale = 1e6 / total if total > 0.0 else 0.0
        vals = np.log1p(vals * scale)
    else:
        raise ValueError(f"Unsupported transform {transform!r}; choose none, log1p, or log1p_cpm")
    return {g: float(v) for g, v in zip(genes, vals.tolist())}


def _geom_gate(
    x: np.ndarray,
    g2i: Mapping[str, int],
    marker_genes: Sequence[str],
    *,
    floor: float = 0.25,
    scale: float = 0.5,
    min_present: int = 1,
) -> float:
    idx = [g2i[g] for g in marker_genes if g in g2i]
    if len(idx) < int(min_present):
        return 0.0
    pos = np.maximum(x, 0.0)
    s_rms = max(float(np.sqrt(np.mean(pos * pos))) if pos.size else 0.0, 1e-6)
    vals = np.maximum(pos[idx] / s_rms - float(floor), 0.0)
    if float(np.min(vals)) <= 0.0:
        return 0.0
    gm = float(np.exp(np.mean(np.log(vals))))
    gm2 = gm * gm
    km2 = float(scale) * float(scale)
    return float(gm2 / (km2 + gm2))


def _rank_genes(
    genes: Sequence[str],
    delta: np.ndarray,
    *,
    top_k: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    d = np.where(np.abs(delta) <= ZERO_SNAP_EPS, 0.0, delta)
    names = np.asarray(genes, dtype=str)
    pos_mask = d > 0.0
    neg_mask = d < 0.0

    up_list: list[dict[str, Any]] = []
    if np.any(pos_mask):
        pos_idx = np.flatnonzero(pos_mask)
        order = np.lexsort((names[pos_idx], -d[pos_idx]))
        for rank, oi in enumerate(pos_idx[order[:top_k]], start=1):
            up_list.append({"rank": rank, "gene": str(genes[oi]), "delta": float(d[oi])})

    down_list: list[dict[str, Any]] = []
    if np.any(neg_mask):
        neg_idx = np.flatnonzero(neg_mask)
        order = np.lexsort((names[neg_idx], d[neg_idx]))
        for rank, oi in enumerate(neg_idx[order[:top_k]], start=1):
            down_list.append({"rank": rank, "gene": str(genes[oi]), "delta": float(d[oi])})

    return {
        "n_nonzero_up": int(np.sum(pos_mask)),
        "n_nonzero_down": int(np.sum(neg_mask)),
        "top_up": up_list,
        "top_down": down_list,
    }


def _score_pathways(
    genes: Sequence[str],
    delta: np.ndarray,
    progeny: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    g2i = {g: i for i, g in enumerate(genes)}
    d = np.where(np.abs(delta) <= ZERO_SNAP_EPS, 0.0, delta)

    progeny_scores: list[dict[str, Any]] = []
    for pname in sorted(progeny):
        wmap = progeny[pname]
        num = 0.0
        denom = 0.0
        n_overlap = 0
        for g, w in wmap.items():
            gi = g2i.get(g)
            if gi is not None:
                num += float(w) * float(d[gi])
                denom += abs(float(w))
                n_overlap += 1
        score = float(num / denom) if denom > 0.0 else 0.0
        if abs(score) <= ZERO_SNAP_EPS:
            score = 0.0
        progeny_scores.append(
            {"pathway": pname, "score": score, "n_overlap": n_overlap}
        )
    progeny_scores.sort(key=lambda r: (-abs(r["score"]), r["pathway"]))

    # Deduplicated 12-gene canonical TCR effector program
    eff_genes: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    for canonical in TCELL_EFFECTOR_GENES:
        for sym in TCELL_EFFECTOR_ALIASES.get(canonical, (canonical,)):
            gi = g2i.get(sym)
            if gi is not None and gi not in used_idx:
                used_idx.add(gi)
                eff_genes.append({"gene": canonical, "panel_symbol": sym, "delta": float(d[gi])})
                break
    eff_mean = float(np.mean([r["delta"] for r in eff_genes])) if eff_genes else 0.0
    if abs(eff_mean) <= ZERO_SNAP_EPS:
        eff_mean = 0.0
    return {
        "progeny": progeny_scores,
        "tcr_effector": {
            "mean_delta": eff_mean,
            "n_matched": len(eff_genes),
            "genes": eff_genes,
        },
    }


def _run_pair(
    op_model: Any,
    op_cb: Any,
    x_eff: np.ndarray,
    x_tgt: np.ndarray,
    *,
    rate: float,
    steps: int,
    cognate: float,
    checkpoint_blockade: float = 0.0,
    target_replenished: bool = True,
) -> dict[str, Any]:
    states = np.stack([x_eff, x_tgt], axis=0)
    adj_two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    adj_one_for_eff = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    adj_one_for_tgt = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    ones2 = np.ones((2, 2), dtype=np.float64)
    ec_two = EdgeContext(
        contact=ones2,
        soluble=ones2,
        cognate=np.array([[0.0, cognate], [cognate, 0.0]], dtype=np.float64),
        checkpoint_blockade=np.array(
            [[0.0, checkpoint_blockade], [checkpoint_blockade, 0.0]], dtype=np.float64
        ),
    )
    ec_one_eff = EdgeContext(
        contact=ones2,
        soluble=ones2,
        cognate=np.array([[0.0, cognate], [0.0, 0.0]], dtype=np.float64),
        checkpoint_blockade=np.array([[0.0, checkpoint_blockade], [0.0, 0.0]], dtype=np.float64),
    )
    ec_one_tgt = EdgeContext(
        contact=ones2,
        soluble=ones2,
        cognate=np.array([[0.0, 0.0], [cognate, 0.0]], dtype=np.float64),
        checkpoint_blockade=np.array([[0.0, 0.0], [checkpoint_blockade, 0.0]], dtype=np.float64),
    )

    pred_two = op_model.rollout(
        states,
        adj_two,
        n_steps=steps,
        dt=1.0,
        homeostatic_targets=states,
        relaxation_rate=rate,
        edge_context=ec_two,
        target_replenished=target_replenished,
    )
    pred_one_eff = op_model.rollout(
        states,
        adj_one_for_eff,
        n_steps=steps,
        dt=1.0,
        homeostatic_targets=states,
        relaxation_rate=rate,
        edge_context=ec_one_eff,
        target_replenished=target_replenished,
    )[0]
    pred_one_tgt = op_model.rollout(
        states,
        adj_one_for_tgt,
        n_steps=steps,
        dt=1.0,
        homeostatic_targets=states,
        relaxation_rate=rate,
        edge_context=ec_one_tgt,
        target_replenished=target_replenished,
    )[1]
    pred_cb = op_cb.rollout(
        states,
        adj_two,
        n_steps=steps,
        dt=1.0,
        homeostatic_targets=states,
        relaxation_rate=rate,
        edge_context=ec_two,
    )

    stab = op_model.check_rollout_stability(
        states,
        adj_two,
        n_steps=steps,
        dt=1.0,
        homeostatic_targets=states,
        relaxation_rate=rate,
        edge_context=ec_two,
    )
    return {
        "pred_two_eff": pred_two[0],
        "pred_two_tgt": pred_two[1],
        "pred_one_eff": pred_one_eff,
        "pred_one_tgt": pred_one_tgt,
        "pred_cb_eff": pred_cb[0],
        "pred_cb_tgt": pred_cb[1],
        "sig_d_eff": pred_two[0] - pred_cb[0],
        "sig_d_tgt": pred_two[1] - pred_cb[1],
        "feedback_d_eff": pred_two[0] - pred_one_eff,
        "feedback_d_tgt": pred_two[1] - pred_one_tgt,
        "stability": {
            "t0_rho_off": float(stab["t0"]["rho_off"]),
            "t0_max_real_eig_total": float(stab["t0"]["max_real_eig_total"]),
            "t_end_rho_off": float(stab["t_end"]["rho_off"]),
            "t_end_max_real_eig_total": float(stab["t_end"]["max_real_eig_total"]),
            "max_rho_off": float(stab["max_rho_off"]),
            "max_real_eig_total": float(stab["max_real_eig_total"]),
            "contractive": bool(stab["contractive"]),
        },
    }


def run_triage(
    *,
    bundle_path: Path,
    effector_profile: Mapping[str, float],
    target_profile: Mapping[str, float],
    hours: float = 24.0,
    steps: int = 4,
    cognate: float = 1.0,
    checkpoint_blockade: float = 0.0,
    target_replenished: bool = True,
    top_k: int = 20,
    enable_synapse: bool = True,
    allow_partial_tcr: bool = False,
    alt_target_profile: Mapping[str, float] | None = None,
    alt_cognate: float | None = None,
    alt_checkpoint_blockade: float | None = None,
) -> dict[str, Any]:
    """Run paired two-way / one-way / cb_only triage using a single-file v1 bundle."""
    if not np.isfinite(hours) or hours <= 0.0:
        raise ValueError(f"hours must be finite and > 0, got {hours}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not (0.0 <= cognate <= 1.0):
        raise ValueError(f"cognate must be in [0, 1], got {cognate}")
    if not (0.0 <= checkpoint_blockade <= 1.0):
        raise ValueError(
            f"checkpoint_blockade must be in [0, 1], got {checkpoint_blockade}"
        )

    with np.load(bundle_path, allow_pickle=False) as z:
        species = str(z["species"].item()) if "species" in z else "human"
        bundle_version = str(z["bundle_version"].item()) if "bundle_version" in z else "unknown"

    gene_sets = [set(effector_profile.keys()), set(target_profile.keys())]
    if alt_target_profile is not None:
        gene_sets.append(set(alt_target_profile.keys()))
    common_genes = sorted(set.intersection(*gene_sets))
    if not common_genes:
        raise ValueError("Zero overlapping genes between effector and target profiles")

    g2i = {g: i for i, g in enumerate(common_genes)}
    x_eff = np.array([effector_profile[g] for g in common_genes], dtype=np.float64)
    x_tgt = np.array([target_profile[g] for g in common_genes], dtype=np.float64)

    op_model, op_cb, priors = load_v1_operator(
        common_genes,
        bundle_path,
        enable_synapse=enable_synapse,
        allow_partial_tcr_subunits=allow_partial_tcr,
        target_replenished=target_replenished,
    )
    progeny = load_progeny_from_bundle(bundle_path)
    rate = float(hours / TAU_HOURS)

    warnings_list: list[str] = []
    if hours > ACUTE_SCOPE_MAX_HOURS:
        mode_note = (
            "target_replenished=True (sustained-antigen assumption; pass --no-target-replenished "
            "to model single-challenge target clearance contraction)"
            if target_replenished
            else "target_replenished=False (single-challenge viability contraction enabled)"
        )
        warnings_list.append(
            f"Requested horizon hours={hours:.1f}h exceeds the validated active co-culture "
            f"scope (6h-72h). Treat >72h forecasts as exploratory chronic/post-clearance "
            f"extrapolation ({mode_note})."
        )

    primary = _run_pair(
        op_model,
        op_cb,
        x_eff,
        x_tgt,
        rate=rate,
        steps=steps,
        cognate=cognate,
        checkpoint_blockade=checkpoint_blockade,
        target_replenished=target_replenished,
    )

    mhc_genes = MHC_I_TARGET_GENES.get(species, MHC_I_TARGET_GENES["human"])
    tgt_floor = float(priors.synapse_tgt_floor)
    gating = {
        "effector_g_eff": _geom_gate(x_eff, g2i, TCR_SUBUNIT_GENES, floor=DEFAULT_TCR_FLOOR),
        "target_g_eff": _geom_gate(x_tgt, g2i, TCR_SUBUNIT_GENES, floor=DEFAULT_TCR_FLOOR),
        "effector_g_tgt": _geom_gate(x_eff, g2i, mhc_genes, floor=tgt_floor),
        "target_g_tgt": _geom_gate(x_tgt, g2i, mhc_genes, floor=tgt_floor),
    }

    q4_top_k = min(int(top_k), 10)
    result: dict[str, Any] = {
        "bundle": {
            "name": Path(bundle_path).name,
            "version": bundle_version,
            "species": species,
            "sha256": sha256_file(Path(bundle_path)),
        },
        "config": {
            "n_common_genes": len(common_genes),
            "hours": float(hours),
            "rate": rate,
            "steps": int(steps),
            "cognate": float(cognate),
            "checkpoint_blockade": float(checkpoint_blockade),
            "target_replenished": bool(target_replenished),
            "autocrine_mode": str(op_model.config.autocrine_mode),
            "enable_synapse": bool(enable_synapse),
            "top_k": int(top_k),
        },
        "warnings": warnings_list,
        "safety": {
            "gating": gating,
            "stability": primary["stability"],
        },
        "effector": {
            "q1_genes": _rank_genes(common_genes, primary["sig_d_eff"], top_k=top_k),
            "q2_pathways": _score_pathways(common_genes, primary["sig_d_eff"], progeny),
            "q4_feedback_max_abs": float(np.max(np.abs(primary["feedback_d_eff"]))),
            "q4_feedback_genes": _rank_genes(common_genes, primary["feedback_d_eff"], top_k=q4_top_k),
        },
        "target": {
            "q1_genes": _rank_genes(common_genes, primary["sig_d_tgt"], top_k=top_k),
            "q2_pathways": _score_pathways(common_genes, primary["sig_d_tgt"], progeny),
            "q4_feedback_max_abs": float(np.max(np.abs(primary["feedback_d_tgt"]))),
            "q4_feedback_genes": _rank_genes(common_genes, primary["feedback_d_tgt"], top_k=q4_top_k),
        },
    }

    if (
        alt_target_profile is not None
        or alt_cognate is not None
        or alt_checkpoint_blockade is not None
    ):
        x_alt = (
            np.array([alt_target_profile[g] for g in common_genes], dtype=np.float64)
            if alt_target_profile is not None
            else x_tgt
        )
        c_alt = float(alt_cognate) if alt_cognate is not None else float(cognate)
        if not (0.0 <= c_alt <= 1.0):
            raise ValueError(f"alt_cognate must be in [0, 1], got {c_alt}")
        cb_alt = (
            float(alt_checkpoint_blockade)
            if alt_checkpoint_blockade is not None
            else float(checkpoint_blockade)
        )
        if not (0.0 <= cb_alt <= 1.0):
            raise ValueError(f"alt_checkpoint_blockade must be in [0, 1], got {cb_alt}")
        alt = _run_pair(
            op_model,
            op_cb,
            x_eff,
            x_alt,
            rate=rate,
            steps=steps,
            cognate=c_alt,
            checkpoint_blockade=cb_alt,
            target_replenished=target_replenished,
        )
        ddx_eff = primary["sig_d_eff"] - alt["sig_d_eff"]
        ddx_tgt = primary["sig_d_tgt"] - alt["sig_d_tgt"]
        result["q3_contrast"] = {
            "alt_cognate": c_alt,
            "alt_checkpoint_blockade": cb_alt,
            "alt_target_provided": alt_target_profile is not None,
            "alt_stability": alt["stability"],
            "effector_ddx_genes": _rank_genes(common_genes, ddx_eff, top_k=top_k),
            "effector_ddx_pathways": _score_pathways(common_genes, ddx_eff, progeny),
            "target_ddx_genes": _rank_genes(common_genes, ddx_tgt, top_k=top_k),
            "target_ddx_pathways": _score_pathways(common_genes, ddx_tgt, progeny),
        }

    return result


def _format_triage_summary(report: Mapping[str, Any]) -> str:
    b = report["bundle"]
    cfg = report["config"]
    saf = report["safety"]
    g = saf["gating"]
    st = saf["stability"]
    lines = [
        f"CellduoReplay Triage ({b['version']} / {b['species']} | {cfg['n_common_genes']} genes | "
        f"{cfg['hours']:.1f}h, steps={cfg['steps']}, cognate={cfg['cognate']:.2f}, "
        f"chk_blk={cfg['checkpoint_blockade']:.2f}, replenished={cfg['target_replenished']})",
        f"  Gating    : effector g_eff={g['effector_g_eff']:.3f}, target g_tgt={g['target_g_tgt']:.3f} "
        f"(target g_eff={g['target_g_eff']:.3f})",
        f"  Stability : contractive={st['contractive']} | max_rho_off={st['max_rho_off']:.5f} "
        f"| max_real_eig={st['max_real_eig_total']:+.3e}",
    ]
    for w in report.get("warnings", ()):
        lines.append(f"  WARNING   : {w}")
    for side in ("effector", "target"):
        sec = report[side]
        up = ", ".join(f"{r['gene']}({r['delta']:+.3f})" for r in sec["q1_genes"]["top_up"][:8])
        top_pw = ", ".join(
            f"{r['pathway']}({r['score']:+.3f})"
            for r in sec["q2_pathways"]["progeny"][:5]
            if abs(r["score"]) > 0.0
        )
        q4_comb = sorted(
            sec["q4_feedback_genes"]["top_up"] + sec["q4_feedback_genes"]["top_down"],
            key=lambda r: (-abs(r["delta"]), r["gene"]),
        )[:5]
        q4_top = ", ".join(f"{r['gene']}({r['delta']:+.3f})" for r in q4_comb)
        eff_mod = sec["q2_pathways"]["tcr_effector"]["mean_delta"]
        lines.append(
            f"  [{side.upper()}] Q1 top-up: {up or '(none)'}"
        )
        lines.append(
            f"  [{side.upper()}] Q2 PROGENy: {top_pw or '(zero)'} | TCR_Effector={eff_mod:+.4f} "
            f"| Q4 feedback_max={sec['q4_feedback_max_abs']:.4f} ({q4_top or 'none'})"
        )
    if "q3_contrast" in report:
        q3 = report["q3_contrast"]
        up_e = ", ".join(
            f"{r['gene']}({r['delta']:+.3f})" for r in q3["effector_ddx_genes"]["top_up"][:6]
        )
        lines.append(f"  [Q3 DDX] Effector primary-alt top-up: {up_e or '(none)'}")
    return "\n".join(lines)


def _cmd_fetch_priors(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    species_list = ("human", "mouse") if args.species == "both" else (args.species,)
    files_to_fetch = [f"omnipath_lr_{sp}.tsv" for sp in species_list] + ["omnipath_progeny.tsv"]

    fetched: dict[str, dict[str, str]] = {}
    for fname in files_to_fetch:
        dest, digest = fetch_idempotent(
            OMNIPATH_URLS[fname],
            out_dir / fname,
            max_retries=args.max_retries,
            timeout=args.timeout,
        )
        fetched[fname] = {"file": dest.name, "sha256": digest}

    summary: dict[str, Any] = {"fetched": fetched}
    if args.bundle_out is not None:
        if args.species == "both":
            raise ValueError("--bundle-out requires --species human or --species mouse")
        if args.p16_npz is None or args.synapse_npz is None:
            raise ValueError("--bundle-out requires both --p16-npz and --synapse-npz")
        sp = args.species
        info = build_v1_bundle(
            species=sp,
            p16_npz=Path(args.p16_npz),
            omnipath_lr_tsv=out_dir / f"omnipath_lr_{sp}.tsv",
            synapse_npz=Path(args.synapse_npz),
            progeny_tsv=out_dir / "omnipath_progeny.tsv",
            out_path=Path(args.bundle_out),
            c_syn=args.c_syn,
            gamma_syn=args.gamma_syn,
            tgt_floor=args.tgt_floor,
            synapse_fast_npz=Path(args.synapse_fast_npz) if args.synapse_fast_npz is not None else None,
            c_fast=args.c_fast,
            fast_rate_mult=args.fast_rate_mult,
            checkpoint_scale=args.checkpoint_scale,
            adhesion_scale=args.adhesion_scale,
            autocrine_mode=args.autocrine_mode,
        )
        summary["bundle"] = info

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_triage(args: argparse.Namespace) -> int:
    eff_prof = load_expression_profile(
        Path(args.effector_csv),
        column=args.effector_col,
        gene_col=args.gene_col,
        transform=args.transform,
    )
    tgt_prof = load_expression_profile(
        Path(args.target_csv),
        column=args.target_col,
        gene_col=args.gene_col,
        transform=args.transform,
    )
    alt_prof = None
    if args.alt_target_csv is not None:
        alt_prof = load_expression_profile(
            Path(args.alt_target_csv),
            column=args.alt_target_col,
            gene_col=args.gene_col,
            transform=args.transform,
        )

    report = run_triage(
        bundle_path=Path(args.bundle),
        effector_profile=eff_prof,
        target_profile=tgt_prof,
        hours=args.hours,
        steps=args.steps,
        cognate=args.cognate,
        checkpoint_blockade=args.checkpoint_blockade,
        target_replenished=args.target_replenished,
        top_k=args.top_k,
        enable_synapse=not args.no_synapse,
        allow_partial_tcr=args.allow_partial_tcr,
        alt_target_profile=alt_prof,
        alt_cognate=args.alt_cognate,
        alt_checkpoint_blockade=args.alt_checkpoint_blockade,
    )
    if args.out_json is not None:
        _atomic_write_json(Path(args.out_json), report)
    print(_format_triage_summary(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cellduoreplay",
        description="CellduoReplay v1: Contractive immune-target co-culture simulator & triage CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser(
        "fetch-priors",
        help="Idempotently fetch OmniPath L-R and PROGENy priors (and optionally build a v1 bundle).",
    )
    p_fetch.add_argument("--out-dir", type=Path, required=True)
    p_fetch.add_argument("--species", choices=("human", "mouse", "both"), default="both")
    p_fetch.add_argument("--max-retries", type=int, default=3)
    p_fetch.add_argument("--timeout", type=int, default=90)
    p_fetch.add_argument("--bundle-out", type=Path, default=None)
    p_fetch.add_argument("--p16-npz", type=Path, default=None)
    p_fetch.add_argument("--synapse-npz", type=Path, default=None)
    p_fetch.add_argument("--synapse-fast-npz", type=Path, default=None)
    p_fetch.add_argument("--c-syn", type=float, default=8.0)
    p_fetch.add_argument("--c-fast", type=float, default=3.0)
    p_fetch.add_argument("--fast-rate-mult", type=float, default=6.0)
    p_fetch.add_argument("--gamma-syn", type=int, default=3)
    p_fetch.add_argument("--tgt-floor", type=float, default=DEFAULT_TGT_FLOOR)
    p_fetch.add_argument("--checkpoint-scale", type=float, default=0.0)
    p_fetch.add_argument("--adhesion-scale", type=float, default=0.25)
    p_fetch.add_argument(
        "--autocrine-mode",
        choices=("delta_occ", "excess_first", "legacy_post_sat"),
        default=DEFAULT_AUTOCRINE_MODE,
    )
    p_fetch.set_defaults(func=_cmd_fetch_priors)

    p_tri = sub.add_parser(
        "triage",
        help="Run paired two-way / one-way / cb_only co-culture triage from a single-file v1 bundle.",
    )
    p_tri.add_argument("--bundle", type=Path, required=True, help="Path to cellduoreplay_v1_{human,mouse}.npz")
    p_tri.add_argument("--effector-csv", type=Path, required=True)
    p_tri.add_argument("--target-csv", type=Path, required=True)
    p_tri.add_argument("--effector-col", type=str, default=None)
    p_tri.add_argument("--target-col", type=str, default=None)
    p_tri.add_argument("--gene-col", type=str, default=None)
    p_tri.add_argument("--transform", choices=("none", "log1p", "log1p_cpm", "log1p_tpm"), default="none")
    p_tri.add_argument("--hours", type=float, default=24.0)
    p_tri.add_argument("--steps", type=int, default=4)
    p_tri.add_argument("--cognate", type=float, default=1.0)
    p_tri.add_argument("--checkpoint-blockade", type=float, default=0.0)
    p_tri.add_argument(
        "--target-replenished",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Assume sustained target antigen availability (use --no-target-replenished for >72h clearance contraction).",
    )
    p_tri.add_argument("--top-k", type=int, default=20)
    p_tri.add_argument("--no-synapse", action="store_true")
    p_tri.add_argument("--allow-partial-tcr", action="store_true")
    p_tri.add_argument("--alt-target-csv", type=Path, default=None)
    p_tri.add_argument("--alt-target-col", type=str, default=None)
    p_tri.add_argument("--alt-cognate", type=float, default=None)
    p_tri.add_argument("--alt-checkpoint-blockade", type=float, default=None)
    p_tri.add_argument("--out-json", type=Path, default=None)
    p_tri.set_defaults(func=_cmd_triage)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

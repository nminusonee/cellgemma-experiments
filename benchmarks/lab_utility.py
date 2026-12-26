"""Lab-Utility Decision Metrics (Q1-Q4) and Safety Guardrails for Cell-Interaction Simulators.

Implements the four immunology-lab decision questions (scoped to immune-target co-cultures,
with non-immune structural studies retained as zero-leak negative controls):
  - Q1: Target-gene triage on pure signaling delta ``sig_d = x_pred - x_cb_only``
        (Precision@20/50, Enrichment@20/50, Dir@20, tie-safe positive AUPRC).
  - Q2: Actionable pathway attribution using independent external priors
        (14-pathway PROGENy + canonical 12-gene TCR/CAR effector-cytotoxicity module).
  - Q3a: Equal-context ranking across donors/patients/partners/constructs (zero EdgeContext hint).
  - Q3b: Difference-in-differences (Delta-Delta-x) contrast triage where basal attenuation
         and regression-to-mean cancel identically.
  - Q4: Two-way feedback lift (paired ``two_way - one_way`` across Q1/Q2/Q3b).
  - Safety Guardrails: ``top500_mae <= cb_only``, ``full_mae <= 1.02 * cb_only``,
        ``max_rho < 1.0``, and ``non_tcell_max_abs_diff < 1e-12``.

Zero hardcoded local paths; zero target-study leakage.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Fixed canonical 12-gene immunology effector / cytotoxicity program (orthogonal to 14-pathway PROGENy).
# Case-insensitive uppercase symbols cover human (HGNC) and mouse (MGI) orthologs via alias resolution
# (FASL resolves as the MGI alias for human FASLG without double-counting).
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


def _resolve_effector_indices(g2i: Mapping[str, int]) -> dict[str, int]:
    """Resolve each of the 12 canonical TCR effector genes to at most one panel index."""
    resolved: dict[str, int] = {}
    used_idx: set[int] = set()
    for canonical in TCELL_EFFECTOR_GENES:
        candidates = TCELL_EFFECTOR_ALIASES.get(canonical, (canonical,))
        for sym in candidates:
            gi = g2i.get(sym.upper())
            if gi is not None and gi not in used_idx:
                resolved[canonical] = gi
                used_idx.add(gi)
                break
    return resolved


def _require_finite(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite values in '{name}'")
    return a


def load_progeny(path: Path, top_n: int = 100) -> dict[str, dict[str, float]]:
    """Load 14-pathway PROGENy gene weights from an OmniPath TSV (long or wide format).

    For OmniPath long format (columns: ``genesymbol``, ``label``, ``value``, ``record_id``),
    pivots on ``record_id`` and selects the ``top_n`` most significant genes per pathway
    sorted by ``(p_value, -abs(weight))``.
    """
    with path.open("r", encoding="utf-8") as fh:
        hdr = [h.strip() for h in fh.readline().rstrip("\r\n").split("\t")]
        raw_pw: dict[str, list[tuple[str, float, float]]] = {}

        if {"genesymbol", "label", "value", "record_id"}.issubset(hdr):
            g_i = hdr.index("genesymbol")
            l_i = hdr.index("label")
            v_i = hdr.index("value")
            r_i = hdr.index("record_id")
            max_i = max(g_i, l_i, v_i, r_i)
            recs: dict[str, dict[str, str]] = {}
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_i:
                    continue
                rid = parts[r_i]
                rec = recs.setdefault(rid, {"gene": parts[g_i].strip().upper()})
                rec[parts[l_i].strip()] = parts[v_i].strip()
            for rec in recs.values():
                if "pathway" in rec and "weight" in rec:
                    try:
                        w = float(rec["weight"])
                        pv = float(rec.get("p_value", "1.0"))
                    except ValueError:
                        continue
                    if not (np.isfinite(w) and np.isfinite(pv)):
                        raise ValueError(
                            f"Non-finite PROGENy weight/p_value in {path} for gene {rec['gene']!r}"
                        )
                    raw_pw.setdefault(rec["pathway"], []).append((rec["gene"], w, pv))
        elif {"genesymbol", "pathway", "weight"}.issubset(hdr):
            g_i = hdr.index("genesymbol")
            p_i = hdr.index("pathway")
            w_i = hdr.index("weight")
            pv_i = hdr.index("p_value") if "p_value" in hdr else -1
            max_i = max(g_i, p_i, w_i, pv_i)
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_i:
                    continue
                try:
                    w = float(parts[w_i])
                    pv = float(parts[pv_i]) if pv_i >= 0 else 1.0
                except ValueError:
                    continue
                if not (np.isfinite(w) and np.isfinite(pv)):
                    raise ValueError(
                        f"Non-finite PROGENy weight/p_value in {path} for gene {parts[g_i]!r}"
                    )
                raw_pw.setdefault(parts[p_i].strip(), []).append(
                    (parts[g_i].strip().upper(), w, pv)
                )
        else:
            raise ValueError(f"Unrecognized PROGENy TSV header in {path}: {hdr}")

    pw: dict[str, dict[str, float]] = {}
    for pname, items in raw_pw.items():
        items.sort(key=lambda t: (t[2], -abs(t[1]), t[0]))
        seen: dict[str, float] = {}
        for g, w, _ in items:
            if g not in seen:
                seen[g] = w
            if len(seen) >= top_n:
                break
        if seen:
            pw[pname] = seen
    return pw


def compute_signal_delta(pred: np.ndarray, cb_only: np.ndarray) -> np.ndarray:
    """Pure signaling delta stripping homeostatic/basal shrinkage (cb_only -> exact zeros)."""
    p = _require_finite(pred, "pred")
    c = _require_finite(cb_only, "cb_only")
    if p.shape != c.shape:
        raise ValueError(f"pred shape {p.shape} != cb_only shape {c.shape}")
    return p - c


def _tie_averaged_topk_rate(scores: np.ndarray, indicator: np.ndarray, k: int) -> float:
    """Exact tie-averaged fixed-denominator rate among the top-k highest scores.

    When ties straddle the k-th boundary, takes the exact expected fraction (k - n_above) / n_tied
    from the boundary tie group, making top-k precision/direction invariant to arbitrary index order.
    Always divides by fixed denominator k (preventing gaming via predicting only 1-2 genes).
    """
    m = int(scores.size)
    if m == 0 or k <= 0:
        return 0.0
    if m <= k:
        return float(np.sum(indicator) / float(k))
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = indicator[order].astype(np.float64)
    cutoff = s_sorted[k - 1]
    above = s_sorted > cutoff
    tied = s_sorted == cutoff
    n_above = int(np.sum(above))
    n_tied = int(np.sum(tied))
    tp_above = float(np.sum(y_sorted[above]))
    tp_tied = float(np.sum(y_sorted[tied]))
    rem = k - n_above
    return float((tp_above + tp_tied * (rem / float(n_tied))) / float(k))


def _tie_safe_positive_auprc(sig_d: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> float:
    """Tie-aware average precision over strictly positive predicted deltas (sig_d > eps).

    Unpredicted positives (sig_d <= eps) contribute 0 recall, so an all-zero vector (cb_only)
    scores strictly 0.0 while ties inside sig_d > eps are averaged exactly.
    """
    n_pos = int(np.sum(true_mask))
    if n_pos == 0:
        return 0.0
    pred_idx = np.where(sig_d > eps)[0]
    if pred_idx.size == 0:
        return 0.0

    scores = sig_d[pred_idx]
    labels = true_mask[pred_idx].astype(np.float64)
    # Sort descending by score; group exact ties
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    ap = 0.0
    tp_before = 0.0
    n_before = 0
    i = 0
    m = s_sorted.size
    while i < m:
        j = i + 1
        while j < m and s_sorted[j] == s_sorted[i]:
            j += 1
        group_n = j - i
        group_tp = float(np.sum(y_sorted[i:j]))
        tp_before += group_tp
        n_before += group_n
        if group_tp > 0.0:
            # Standard stepwise average precision (matches sklearn average_precision_score):
            # evaluates precision at the end of each tied score group so constant/tied blocks
            # receive exact base_rate without discrete 1/k inflation.
            ap += group_tp * (tp_before / n_before)
        i = j
    return float(ap / n_pos)


def score_q1(
    sig_d: np.ndarray,
    obs_d: np.ndarray,
    *,
    obs_threshold: float = 0.25,
    obs_top_k: int = 200,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Q1: Target-gene induction triage on pure signaling delta ``sig_d = x_pred - x_cb_only``."""
    sig = _require_finite(sig_d, "sig_d").reshape(-1)
    obs = _require_finite(obs_d, "obs_d").reshape(-1)
    n = sig.size
    if n == 0 or obs.size != n:
        raise ValueError("sig_d and obs_d must be non-empty arrays of equal length")

    pos_obs = np.where(obs >= obs_threshold)[0]
    if pos_obs.size > obs_top_k:
        # Deterministic lexsort (highest obs first, tie-broken by smallest index)
        ord_obs = np.lexsort((pos_obs, -obs[pos_obs]))
        top_pos_obs = pos_obs[ord_obs[:obs_top_k]]
    else:
        top_pos_obs = pos_obs
    true_mask = np.zeros(n, dtype=bool)
    true_mask[top_pos_obs] = True
    n_true = int(top_pos_obs.size)
    base_rate = n_true / max(n, 1)

    pos_pred = np.where(sig > eps)[0]
    if pos_pred.size == 0 or n_true == 0:
        return {
            "prec_up_20": 0.0,
            "prec_up_50": 0.0,
            "enr_up_20": 0.0,
            "enr_up_50": 0.0,
            "dir_top20": 0.0,
            "auprc_up": 0.0,
            "base_rate": float(base_rate),
            "n_pred_up": int(pos_pred.size),
            "n_true_up": n_true,
        }

    pred_scores = sig[pos_pred]
    p20 = _tie_averaged_topk_rate(pred_scores, true_mask[pos_pred], 20)
    p50 = _tie_averaged_topk_rate(pred_scores, true_mask[pos_pred], 50)
    enr20 = float(p20 / base_rate) if base_rate > 0.0 else 0.0
    enr50 = float(p50 / base_rate) if base_rate > 0.0 else 0.0
    dir20 = _tie_averaged_topk_rate(pred_scores, obs[pos_pred] > 0.0, 20)
    auprc = _tie_safe_positive_auprc(sig, true_mask, eps=eps)

    return {
        "prec_up_20": p20,
        "prec_up_50": p50,
        "enr_up_20": enr20,
        "enr_up_50": enr50,
        "dir_top20": dir20,
        "auprc_up": auprc,
        "base_rate": float(base_rate),
        "n_pred_up": int(pos_pred.size),
        "n_true_up": n_true,
    }


def _weighted_pathway_score(
    delta: np.ndarray, g2i: Mapping[str, int], gene_weights: Mapping[str, float], min_genes: int = 3
) -> float | None:
    idxs, ws = [], []
    for g, w in gene_weights.items():
        gi = g2i.get(g.upper())
        if gi is not None:
            idxs.append(gi)
            ws.append(float(w))
    if len(idxs) < min_genes:
        return None
    wv = np.asarray(ws, dtype=np.float64)
    norm = float(np.linalg.norm(wv))
    if norm <= 1e-12:
        return None
    return float(np.dot(wv, delta[idxs]) / norm)


def pathway_activity_scores(
    delta: np.ndarray,
    g2i: Mapping[str, int],
    progeny: Mapping[str, Mapping[str, float]],
    *,
    include_effector: bool = False,
    min_progeny_genes: int = 10,
) -> dict[str, float]:
    """Compute normalized weighted pathway scores on a gene-delta vector."""
    d = _require_finite(delta, "delta")
    out: dict[str, float] = {}
    for pname, gw in progeny.items():
        val = _weighted_pathway_score(d, g2i, gw, min_genes=min_progeny_genes)
        if val is not None:
            out[pname] = val
    if include_effector:
        eff_resolved = _resolve_effector_indices(g2i)
        if len(eff_resolved) >= 3:
            idxs = list(eff_resolved.values())
            wv = np.ones(len(idxs), dtype=np.float64)
            out["TCR_Effector"] = float(np.dot(wv, d[idxs]) / np.linalg.norm(wv))
    return out


def _rank_pathway_dict(
    ps: Mapping[str, float], os_: Mapping[str, float], eps: float = 1e-6
) -> tuple[float, float]:
    keys = sorted(set(ps) & set(os_))
    if len(keys) < 3:
        return 0.0, 0.0
    pv_raw = np.array([ps[k] for k in keys], dtype=np.float64)
    ov = np.array([os_[k] for k in keys], dtype=np.float64)
    if not np.all(np.isfinite(pv_raw)) or not np.all(np.isfinite(ov)):
        raise ValueError("Non-finite pathway score in _rank_pathway_dict")
    # Zero-snap sub-threshold phantom drift (|pv[k]| <= eps) so silent pathways tie cleanly at 0.0
    pv = np.where(np.abs(pv_raw) <= eps, 0.0, pv_raw)
    if np.max(np.abs(pv)) <= eps or np.all(pv == pv[0]) or np.all(ov == ov[0]):
        sp = 0.0
    else:
        r = float(spearmanr(pv, ov).statistic)
        sp = r if np.isfinite(r) else 0.0

    # Top-3 signed hit rate: only non-zero predicted pathways (|score| > eps) can claim a hit
    active_pred = [k for k in keys if abs(ps[k]) > eps]
    if not active_pred:
        return sp, 0.0
    top3_pred = set(sorted(active_pred, key=lambda k: (-abs(ps[k]), k))[:3])
    top3_obs = set(sorted(keys, key=lambda k: (-abs(os_[k]), k))[:3])
    hit3 = sum(
        1 for k in (top3_pred & top3_obs) if np.sign(ps[k]) == np.sign(os_[k]) and os_[k] != 0.0
    ) / 3.0
    return float(sp), float(hit3)


def score_q2(
    sig_d: np.ndarray,
    obs_d: np.ndarray,
    g2i: Mapping[str, int],
    progeny: Mapping[str, Mapping[str, float]],
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Q2: Orthogonal pathway attribution (14-pathway PROGENy + canonical 12-gene TCR/CAR effector module)."""
    sig = _require_finite(sig_d, "sig_d")
    obs = _require_finite(obs_d, "obs_d")

    ps_14 = pathway_activity_scores(sig, g2i, progeny, include_effector=False)
    os_14 = pathway_activity_scores(obs, g2i, progeny, include_effector=False)
    prog_sp, prog_top3 = _rank_pathway_dict(ps_14, os_14, eps=eps)

    ps_15 = pathway_activity_scores(sig, g2i, progeny, include_effector=True)
    os_15 = pathway_activity_scores(obs, g2i, progeny, include_effector=True)
    comb_sp, comb_top3 = _rank_pathway_dict(ps_15, os_15, eps=eps)

    eff_idx = list(_resolve_effector_indices(g2i).values())
    eff_pred = float(ps_15.get("TCR_Effector", 0.0))
    eff_obs = float(os_15.get("TCR_Effector", 0.0))
    if abs(eff_pred) <= eps or abs(eff_obs) <= 1e-9:
        eff_sign = 0.0
    else:
        eff_sign = 1.0 if np.sign(eff_pred) == np.sign(eff_obs) else 0.0

    if eff_idx:
        pred_eff_pos = [i for i in eff_idx if sig[i] > eps]
        eff_gene_dir = float(np.mean([obs[i] > 0.0 for i in pred_eff_pos])) if pred_eff_pos else 0.0
        n_eff_pred_pos = len(pred_eff_pos)
    else:
        eff_gene_dir = 0.0
        n_eff_pred_pos = 0

    return {
        "progeny_sp": prog_sp,
        "progeny_top3_hit": prog_top3,
        "combined_sp": comb_sp,
        "combined_top3_hit": comb_top3,
        "effector_pred": eff_pred,
        "effector_obs": eff_obs,
        "effector_sign_match": eff_sign,
        "effector_gene_dir": eff_gene_dir,
        "n_effector_pred_up": float(n_eff_pred_pos),
    }


def score_q3a_ranking(
    pred_scores: Sequence[float],
    obs_scores: Sequence[float],
    *,
    eps: float = 1e-9,
) -> dict[str, float]:
    """Q3a: Equal-context ranking across donors/patients/partners/constructs (zero EdgeContext hint)."""
    p = _require_finite(np.asarray(pred_scores, dtype=np.float64), "pred_scores").reshape(-1)
    o = _require_finite(np.asarray(obs_scores, dtype=np.float64), "obs_scores").reshape(-1)
    if p.size != o.size:
        raise ValueError("pred_scores and obs_scores must have equal length")
    n = int(p.size)
    if n < 2:
        return {"spearman": 0.0, "kendall_tau": 0.0, "pairwise_acc": 0.0, "n_items": float(n), "n_pairs": 0.0}

    # Strict pairwise concordance (constant pred gives 0.0, never 0.5)
    wins = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            do = o[i] - o[j]
            if abs(do) <= eps:
                continue
            total += 1
            dp = p[i] - p[j]
            if abs(dp) > eps and np.sign(dp) == np.sign(do):
                wins += 1
    pw_acc = float(wins / total) if total > 0 else 0.0

    if np.all(np.abs(p - p[0]) <= eps) or np.all(np.abs(o - o[0]) <= eps):
        sp = 0.0
        kt = 0.0
    else:
        r_sp = float(spearmanr(p, o).statistic)
        r_kt = float(kendalltau(p, o).statistic)
        sp = r_sp if np.isfinite(r_sp) else 0.0
        kt = r_kt if np.isfinite(r_kt) else 0.0

    return {
        "spearman": sp,
        "kendall_tau": kt,
        "pairwise_acc": pw_acc,
        "n_items": float(n),
        "n_pairs": float(total),
    }


def score_q3b_ddx(
    pred_hi: np.ndarray,
    pred_lo: np.ndarray,
    obs_hi: np.ndarray,
    obs_lo: np.ndarray,
    g2i: Mapping[str, int],
    progeny: Mapping[str, Mapping[str, float]],
    *,
    cb_hi: np.ndarray | None = None,
    cb_lo: np.ndarray | None = None,
    obs_threshold: float = 0.25,
    obs_top_k: int = 200,
) -> dict[str, float]:
    """Q3b: Difference-in-differences (Delta-Delta-x) contrast triage.

    When ``cb_hi`` and ``cb_lo`` are provided, computes ``(pred_hi - cb_hi) - (pred_lo - cb_lo)``
    so ``cb_only`` scores strictly 0.0 even across distinct partner graphs (e.g. 3-way vs 2-way).
    """
    ph = _require_finite(pred_hi, "pred_hi")
    pl = _require_finite(pred_lo, "pred_lo")
    oh = _require_finite(obs_hi, "obs_hi")
    ol = _require_finite(obs_lo, "obs_lo")
    if (cb_hi is None) != (cb_lo is None):
        raise ValueError("Supply both cb_hi and cb_lo together, or neither")
    if cb_hi is not None and cb_lo is not None:
        pred_ddx = (ph - _require_finite(cb_hi, "cb_hi")) - (pl - _require_finite(cb_lo, "cb_lo"))
    else:
        pred_ddx = ph - pl
    obs_ddx = oh - ol
    q1 = score_q1(pred_ddx, obs_ddx, obs_threshold=obs_threshold, obs_top_k=obs_top_k)
    q2 = score_q2(pred_ddx, obs_ddx, g2i, progeny)
    out = {f"ddx_{k}": v for k, v in q1.items()}
    out.update({f"ddx_{k}": v for k, v in q2.items()})
    return out


def score_q4_feedback_lift(
    two_way_units: Sequence[Mapping[str, float]],
    one_way_units: Sequence[Mapping[str, float]],
    keys: Sequence[str] = ("prec_up_20", "prec_up_50", "auprc_up", "progeny_sp", "combined_sp"),
) -> dict[str, float]:
    """Q4: Paired two-way minus one-way feedback lift across biological units."""
    if len(two_way_units) != len(one_way_units) or not two_way_units:
        raise ValueError("two_way_units and one_way_units must be non-empty and equal length")
    out: dict[str, float] = {"n_units": float(len(two_way_units))}
    for k in keys:
        diffs = []
        for t, o in zip(two_way_units, one_way_units):
            if k in t and k in o:
                tv, ov = float(t[k]), float(o[k])
                if not (np.isfinite(tv) and np.isfinite(ov)):
                    raise ValueError(f"Non-finite value for Q4 metric '{k}'")
                diffs.append(tv - ov)
        if diffs:
            out[f"lift_{k}"] = float(np.mean(diffs))
            out[f"wins_{k}"] = float(sum(1 for d in diffs if d > 1e-12))
            out[f"ties_{k}"] = float(sum(1 for d in diffs if abs(d) <= 1e-12))
    return out


def check_safety_guardrails(
    pred: np.ndarray,
    cb_only: np.ndarray,
    obs: np.ndarray,
    own: np.ndarray,
    *,
    max_rho: float | None = None,
    non_tcell_max_abs_diff: float | None = None,
    top_k: int = 500,
    blowup_tol: float = 1.02,
) -> dict[str, Any]:
    """Mandatory anti-blowup, contractivity, and zero-off-lineage-leak safety guardrails."""
    p = _require_finite(pred, "pred").reshape(-1)
    c = _require_finite(cb_only, "cb_only").reshape(-1)
    y = _require_finite(obs, "obs").reshape(-1)
    x0 = _require_finite(own, "own").reshape(-1)
    if not (p.size == c.size == y.size == x0.size and p.size > 0):
        raise ValueError("pred, cb_only, obs, own must be non-empty arrays of equal length")
    if max_rho is not None and not np.isfinite(max_rho):
        raise ValueError(f"Non-finite max_rho={max_rho}")
    if non_tcell_max_abs_diff is not None and not np.isfinite(non_tcell_max_abs_diff):
        raise ValueError(f"Non-finite non_tcell_max_abs_diff={non_tcell_max_abs_diff}")

    obs_d = np.abs(y - x0)
    k = min(top_k, obs_d.size)
    # Deterministic lexsort (largest |y - x0| first, tie-broken by smallest gene index)
    all_idx = np.arange(obs_d.size)
    top_idx = np.lexsort((all_idx, -obs_d))[:k]

    full_mae_pred = float(np.mean(np.abs(p - y)))
    full_mae_cb = float(np.mean(np.abs(c - y)))
    t500_mae_pred = float(np.mean(np.abs(p[top_idx] - y[top_idx])))
    t500_mae_cb = float(np.mean(np.abs(c[top_idx] - y[top_idx])))

    t500_ok = bool(t500_mae_pred <= t500_mae_cb + 1e-12)
    non_blowup_ok = bool(full_mae_pred <= blowup_tol * full_mae_cb + 1e-12)
    rho_ok = True if max_rho is None else bool(max_rho < 1.0)
    leak_ok = True if non_tcell_max_abs_diff is None else bool(non_tcell_max_abs_diff < 1e-12)

    return {
        "full_mae_pred": full_mae_pred,
        "full_mae_cb": full_mae_cb,
        "full_mae_ratio": float(full_mae_pred / max(full_mae_cb, 1e-12)),
        "top500_mae_pred": t500_mae_pred,
        "top500_mae_cb": t500_mae_cb,
        "top500_delta_vs_cb": float(t500_mae_pred - t500_mae_cb),
        "top500_ok": t500_ok,
        "non_blowup_ok": non_blowup_ok,
        "max_rho": max_rho,
        "rho_ok": rho_ok,
        "non_tcell_max_abs_diff": non_tcell_max_abs_diff,
        "leak_ok": leak_ok,
        "all_guardrails_pass": bool(t500_ok and non_blowup_ok and rho_ok and leak_ok),
    }


def run_dev_audit(
    *,
    p16_human_npz: Path,
    p16_mouse_npz: Path,
    priors_dir: Path,
    data_dir: Path,
    gse264276_dir: Path,
    synapse_dir: Path,
    gse185214_cache: Path,
    c_syn: float = 6.0,
    gamma_syn: int = 3,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run the complete Q1-Q4 + safety guardrail audit across the 5 opened development studies."""
    from benchmarks.frozen_replay import HOURS, design, matrix
    from benchmarks.phase24_gse185214_stage_a import (
        COGNATE_NONCOGNATE,
        CONSTRUCTS,
        HOURS_3D,
        PATIENTS,
        STEPS,
        TAU_HOURS,
    )
    from benchmarks.phase24_gse185214_stage_b import _verify_and_load_bundle
    from benchmarks.run_cytosig_replay import STUDY_CONFIG
    from benchmarks.run_phase25_gate import attach_synapse
    from simulator.pairwise_cytosig import (
        CytoSigPriors,
        EdgeContext,
        PairwiseCytoSigConfig,
        PairwiseCytoSigOperator,
    )

    progeny = load_progeny(priors_dir / "omnipath_progeny.tsv")
    two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    rng = np.random.default_rng(1729)

    def _build_ops(genes: list[str], sp: str, *, domain: str = "immune_target"):
        p16 = p16_human_npz if sp == "human" else p16_mouse_npz
        lr = priors_dir / f"omnipath_lr_{sp}.tsv"
        ext_syn = synapse_dir / f"synapse_effector_ext_{sp}.npz"
        syn = ext_syn if ext_syn.exists() else (synapse_dir / f"synapse_effector_{sp}.npz")
        priors_base = CytoSigPriors.from_npz(genes, p16, lr)
        priors_syn = attach_synapse(priors_base, syn, c_syn=c_syn, gamma_syn=gamma_syn)
        cfg = PairwiseCytoSigConfig(
            edge_aggregation="expressed_mean",
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
            normalize_scale=True,
            step_scale=priors_base.alpha_cal,
            competition_power=priors_base.competition_power,
        )
        op_cb = PairwiseCytoSigOperator(
            replace(priors_base, response_matrix=np.zeros_like(priors_base.response_matrix), basal_attenuation=0.017),
            replace(cfg, synapse_activation_mode="none"),
        )
        op_base = PairwiseCytoSigOperator(
            replace(priors_base, basal_attenuation=0.017),
            replace(cfg, synapse_activation_mode="none"),
        )
        # Non-immune tissues with zero-count-filtered gene panels (0/4 TCR subunits present) have zero
        # T-cell synapse by construction; immune_target or partial-TCR panels always fail closed.
        n_tcr = 0 if priors_syn.synapse_tcr_gene_idx is None else int(priors_syn.synapse_tcr_gene_idx.size)
        if domain != "immune_target" and n_tcr == 0:
            op_p25a = PairwiseCytoSigOperator(
                replace(priors_syn, basal_attenuation=0.017),
                replace(cfg, synapse_activation_mode="none"),
            )
        else:
            op_p25a = PairwiseCytoSigOperator(
                replace(priors_syn, basal_attenuation=0.017),
                replace(cfg, synapse_activation_mode="cognate_tcell_ligands"),
            )
        return op_cb, op_base, op_p25a

    report: dict[str, Any] = {
        "c_syn": c_syn,
        "gamma_syn": gamma_syn,
        "n_progeny_pathways": len(progeny),
        "studies": {},
    }

    four_studies = [
        ("GSE264477", "mouse", data_dir / "GSE264477/initial.tsv", REPO / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", "immune_target"),
        ("GSE168405", "human", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", "non_immune_negative_control"),
        ("GSE359667", "mouse", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", "non_immune_negative_control"),
        ("GSE264276", "mouse", gse264276_dir / "initial.tsv", gse264276_dir / "samples.tsv", gse264276_dir / "outcome.tsv", "non_immune_negative_control"),
    ]

    for study, sp, init_p, sheet_p, out_p, domain in four_studies:
        rows = design(study, sheet_p)
        pops = STUDY_CONFIG[study]["populations"]
        in_rows = [r for r in rows if r["role"] == "initial"]
        out_rows = [r for r in rows if r["role"] == "outcome" and int(r["time_hours"]) == HOURS[study]]
        genes, din = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in in_rows])
        _, dout = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in rows if r["role"] == "outcome"])
        g2i = {g.upper(): i for i, g in enumerate(genes)}
        op_cb, op_base, op_p25a = _build_ops(genes, sp, domain=domain)
        perm_idx = rng.permutation(len(genes))

        profiles = {}
        for r in out_rows:
            for pop in pops:
                key = (r["arm"], r["patient"], pop)
                if key in profiles:
                    continue
                src = [i for i in in_rows if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
                pool = [din[i["sample_id"]] for i in src]
                start = [din[i["sample_id"]] for i in src if i["patient"] == r["patient"]]
                profiles[key] = (np.mean(start, axis=0), np.median(pool, axis=0))

        groups: dict[tuple[str, str], list[dict]] = {}
        for r in out_rows:
            groups.setdefault((r["population"], r["arm"]), []).append(r)

        study_res: dict[str, Any] = {"domain": domain, "species": sp, "groups": {}, "q3b_ddx": {}, "q4_lift": {}}
        arm_cache: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}
        rollout_cache: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}

        for (pop, arm), g_rows in sorted(groups.items()):
            partner = pops[1 - pops.index(pop)]
            m_names = ("cb_only", "perm_p25a", "one_p25a", "two_base", "two_p25a")
            per_model_units: dict[str, list[dict[str, float]]] = {m: [] for m in m_names}
            guardrails_p25a: list[dict[str, Any]] = []
            max_diff_vs_base = 0.0
            arm_cache[(pop, arm)] = {m: [] for m in m_names}
            arm_cache[(pop, arm)]["obs"] = []

            for r in g_rows:
                own, ctr = profiles[(arm, r["patient"], pop)]
                o_own, o_ctr = profiles[(arm, r["patient"], partner)]
                cache_key = (arm, r["patient"], pop)
                if cache_key not in rollout_cache:
                    c_v = 0.0 if arm == "transwell" else 1.0
                    s_v = 0.4125 if arm == "transwell" else 1.0
                    g_v = 0.300 if (study == "GSE264477" and arm == "WT") else 1.0
                    ctx = EdgeContext(contact=np.full((2, 2), c_v), soluble=np.full((2, 2), s_v), cognate=np.full((2, 2), g_v))
                    st = np.stack([own, o_own])
                    tg = np.stack([ctr, o_ctr])
                    st_p = np.stack([own, o_own[perm_idx]])
                    tg_p = np.stack([ctr, o_ctr[perm_idx]])
                    rollout_cache[cache_key] = {
                        "cb_only": op_cb.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0],
                        "perm_p25a": op_p25a.rollout(st_p, two, n_steps=4, dt=1.0, homeostatic_targets=tg_p, relaxation_rate=1.0, edge_context=ctx)[0],
                        "one_p25a": op_p25a.rollout(st, one, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0],
                        "two_base": op_base.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0],
                        "two_p25a": op_p25a.rollout(st, two, n_steps=4, dt=1.0, homeostatic_targets=tg, relaxation_rate=1.0, edge_context=ctx)[0],
                    }
                preds = rollout_cache[cache_key]
                p_cb = preds["cb_only"]
                p_perm = preds["perm_p25a"]
                p_one = preds["one_p25a"]
                p_base = preds["two_base"]
                p_p25a = preds["two_p25a"]
                obs = dout[r["sample_id"]]
                obs_d = obs - own
                max_diff_vs_base = max(max_diff_vs_base, float(np.max(np.abs(p_p25a - p_base))))

                arm_cache[(pop, arm)]["obs"].append(obs - own)
                for m_name, pv in (("cb_only", p_cb), ("perm_p25a", p_perm), ("one_p25a", p_one), ("two_base", p_base), ("two_p25a", p_p25a)):
                    arm_cache[(pop, arm)][m_name].append(pv - own)
                    sig_d = compute_signal_delta(pv, p_cb)
                    u = score_q1(sig_d, obs_d)
                    u.update(score_q2(sig_d, obs_d, g2i, progeny))
                    per_model_units[m_name].append(u)

                guardrails_p25a.append(
                    check_safety_guardrails(
                        p_p25a,
                        p_cb,
                        obs,
                        own,
                        non_tcell_max_abs_diff=max_diff_vs_base if domain != "immune_target" else None,
                    )
                )

            grp_key = f"{pop}/{arm}"
            study_res["groups"][grp_key] = {
                "n_samples": len(g_rows),
                "models": {
                    m: {k: float(np.mean([u[k] for u in per_model_units[m]])) for k in per_model_units[m][0]}
                    for m in m_names
                },
                "q4_two_vs_one": score_q4_feedback_lift(per_model_units["two_p25a"], per_model_units["one_p25a"]),
                "guardrails_two_p25a": {
                    "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in guardrails_p25a])),
                    "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in guardrails_p25a])),
                    "max_abs_diff_vs_base": max_diff_vs_base,
                    "all_pass": bool(all(g["all_guardrails_pass"] for g in guardrails_p25a)),
                },
            }

        # Q3b Delta-Delta-x contrasts where applicable (pass cb_hi/cb_lo so cb_only == 0.0 across distinct graphs)
        if study == "GSE264477":
            for pop in pops:
                obs_hi = np.mean(arm_cache[(pop, "OVA")]["obs"], axis=0)
                obs_lo = np.mean(arm_cache[(pop, "WT")]["obs"], axis=0)
                cb_hi = np.mean(arm_cache[(pop, "OVA")]["cb_only"], axis=0)
                cb_lo = np.mean(arm_cache[(pop, "WT")]["cb_only"], axis=0)
                study_res["q3b_ddx"][f"{pop}:OVA-WT"] = {
                    m: score_q3b_ddx(
                        np.mean(arm_cache[(pop, "OVA")][m], axis=0),
                        np.mean(arm_cache[(pop, "WT")][m], axis=0),
                        obs_hi,
                        obs_lo,
                        g2i,
                        progeny,
                        cb_hi=cb_hi,
                        cb_lo=cb_lo,
                    )
                    for m in ("cb_only", "one_p25a", "two_base", "two_p25a")
                }
        elif study == "GSE359667":
            for pop in pops:
                obs_hi = np.mean(arm_cache[(pop, "direct")]["obs"], axis=0)
                obs_lo = np.mean(arm_cache[(pop, "transwell")]["obs"], axis=0)
                cb_hi = np.mean(arm_cache[(pop, "direct")]["cb_only"], axis=0)
                cb_lo = np.mean(arm_cache[(pop, "transwell")]["cb_only"], axis=0)
                study_res["q3b_ddx"][f"{pop}:direct-transwell"] = {
                    m: score_q3b_ddx(
                        np.mean(arm_cache[(pop, "direct")][m], axis=0),
                        np.mean(arm_cache[(pop, "transwell")][m], axis=0),
                        obs_hi,
                        obs_lo,
                        g2i,
                        progeny,
                        cb_hi=cb_hi,
                        cb_lo=cb_lo,
                    )
                    for m in ("cb_only", "one_p25a", "two_base", "two_p25a")
                }

        report["studies"][study] = study_res

    # Study 5: GSE185214 (5 human GBM patients x 3 CAR-T constructs)
    meta0, arr0 = _verify_and_load_bundle("baseline")
    genes185 = meta0["genes"]
    g2i185 = {g.upper(): i for i, g in enumerate(genes185)}
    with np.load(gse185214_cache, allow_pickle=False) as z:
        u_names = [str(u) for u in z["unit_names"]]
        u_mat = np.asarray(z["obs_logp"], dtype=np.float64)
        obs_logp = {u: u_mat[i] for i, u in enumerate(u_names)}

    op_cb, op_base, op_p25a = _build_ops(genes185, "human")
    perm185 = rng.permutation(len(genes185))
    ones = np.ones((2, 2), dtype=np.float64)
    rate = float(HOURS_3D / TAU_HOURS)

    m185 = ("cb_only", "perm_p25a", "swap_p25a", "one_p25a", "two_base", "two_p25a")
    cog_units: dict[str, list[dict[str, float]]] = {m: [] for m in m185}
    ddx_units: dict[str, list[dict[str, float]]] = {m: [] for m in ("cb_only", "one_p25a", "two_base", "two_p25a")}
    guard185: list[dict[str, Any]] = []
    # Q3a equal-context patient responder ranking within cognate arms (2173, 806)
    q3a_pred: dict[str, dict[str, list[float]]] = {ca: {m: [] for m in m185} for ca in ("2173", "806")}
    q3a_obs: dict[str, list[float]] = {"2173": [], "806": []}

    for pat in PATIENTS:
        neo0 = arr0[f"Neoplastic|{pat}|2173|3d|own"]
        t_cd19 = arr0[f"Tcell|{pat}|CD19|3d|own"]
        preds_by_ca: dict[str, dict[str, np.ndarray]] = {}
        obs_by_ca: dict[str, np.ndarray] = {}

        for ca in CONSTRUCTS:
            k = f"Neoplastic|{pat}|{ca}|3d"
            t0 = arr0[f"Tcell|{pat}|{ca}|3d|own"]
            obs = obs_logp[k]
            obs_d = obs - neo0
            obs_by_ca[ca] = obs_d
            cog_v = COGNATE_NONCOGNATE if ca == "CD19" else 1.0
            ctx = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), cog_v))
            ctx_swap = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), COGNATE_NONCOGNATE))

            p_cb = op_cb.rollout(np.stack([neo0, t0]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([neo0, t0]), relaxation_rate=rate, edge_context=ctx)[0]
            p_perm = op_p25a.rollout(np.stack([neo0, t0[perm185]]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([neo0, t0[perm185]]), relaxation_rate=rate, edge_context=ctx)[0]
            p_swap = op_p25a.rollout(np.stack([neo0, t_cd19]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([neo0, t_cd19]), relaxation_rate=rate, edge_context=ctx_swap)[0]
            p_one = op_p25a.rollout(np.stack([neo0, t0]), one, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([neo0, t0]), relaxation_rate=rate, edge_context=ctx)[0]
            p_base = op_base.rollout(np.stack([neo0, t0]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([neo0, t0]), relaxation_rate=rate, edge_context=ctx)[0]
            p_p25a = op_p25a.rollout(np.stack([neo0, t0]), two, n_steps=STEPS, dt=1.0, homeostatic_targets=np.stack([neo0, t0]), relaxation_rate=rate, edge_context=ctx)[0]

            preds_by_ca[ca] = {
                "cb_only": p_cb - neo0,
                "perm_p25a": p_perm - neo0,
                "swap_p25a": p_swap - neo0,
                "one_p25a": p_one - neo0,
                "two_base": p_base - neo0,
                "two_p25a": p_p25a - neo0,
            }

            if ca != "CD19":
                q3a_obs[ca].append(float(np.linalg.norm(np.maximum(obs_d, 0.0))))
                for m, pv in (("cb_only", p_cb), ("perm_p25a", p_perm), ("swap_p25a", p_swap), ("one_p25a", p_one), ("two_base", p_base), ("two_p25a", p_p25a)):
                    sig_d = compute_signal_delta(pv, p_cb)
                    u = score_q1(sig_d, obs_d)
                    u.update(score_q2(sig_d, obs_d, g2i185, progeny))
                    cog_units[m].append(u)
                    q3a_pred[ca][m].append(float(np.linalg.norm(np.maximum(sig_d, 0.0))))
                guard185.append(check_safety_guardrails(p_p25a, p_cb, obs, neo0))

        for ca in ("2173", "806"):
            for m in ("cb_only", "one_p25a", "two_base", "two_p25a"):
                ddx_units[m].append(
                    score_q3b_ddx(
                        preds_by_ca[ca][m],
                        preds_by_ca["CD19"][m],
                        obs_by_ca[ca],
                        obs_by_ca["CD19"],
                        g2i185,
                        progeny,
                        cb_hi=preds_by_ca[ca]["cb_only"],
                        cb_lo=preds_by_ca["CD19"]["cb_only"],
                    )
                )

    report["studies"]["GSE185214"] = {
        "domain": "immune_target",
        "species": "human",
        "groups": {
            "Neoplastic/cognate_2173_806": {
                "n_samples": len(cog_units["two_p25a"]),
                "models": {
                    m: {k: float(np.mean([u[k] for u in cog_units[m]])) for k in cog_units[m][0]}
                    for m in m185
                },
                "q4_two_vs_one": score_q4_feedback_lift(cog_units["two_p25a"], cog_units["one_p25a"]),
                "guardrails_two_p25a": {
                    "top500_delta_vs_cb": float(np.mean([g["top500_delta_vs_cb"] for g in guard185])),
                    "full_mae_ratio": float(np.mean([g["full_mae_ratio"] for g in guard185])),
                    "all_pass": bool(all(g["all_guardrails_pass"] for g in guard185)),
                },
            }
        },
        "q3a_equal_context_patient_ranking": {
            ca: {m: score_q3a_ranking(q3a_pred[ca][m], q3a_obs[ca]) for m in m185}
            for ca in ("2173", "806")
        },
        "q3b_ddx": {
            "Neoplastic:Cognate-CD19": {
                m: {k: float(np.mean([u[k] for u in ddx_units[m]])) for k in ddx_units[m][0]}
                for m in ("cb_only", "one_p25a", "two_base", "two_p25a")
            }
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p16-human-npz", type=Path, required=True)
    ap.add_argument("--p16-mouse-npz", type=Path, required=True)
    ap.add_argument("--priors-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--gse264276-dir", type=Path, required=True)
    ap.add_argument("--synapse-dir", type=Path, default=REPO / "benchmarks/data/phase26_priors")
    ap.add_argument("--gse185214-cache", type=Path, default=REPO / "benchmarks/data/phase24_audit/gse185214_3d_cache.npz")
    ap.add_argument("--c-syn", type=float, default=6.0)
    ap.add_argument("--gamma-syn", type=int, default=3)
    ap.add_argument("--out-json", type=Path, default=REPO / "benchmarks/data/phase26_audit/dev_lab_utility.json")
    args = ap.parse_args()

    rep = run_dev_audit(
        p16_human_npz=args.p16_human_npz,
        p16_mouse_npz=args.p16_mouse_npz,
        priors_dir=args.priors_dir,
        data_dir=args.data_dir,
        gse264276_dir=args.gse264276_dir,
        synapse_dir=args.synapse_dir,
        gse185214_cache=args.gse185214_cache,
        c_syn=args.c_syn,
        gamma_syn=args.gamma_syn,
        out_json=args.out_json,
    )
    print(f"Saved dev lab-utility audit to {args.out_json}")
    for s_name, s_data in rep["studies"].items():
        print(f"\n[{s_name}] ({s_data['domain']})")
        for g_name, g_data in s_data["groups"].items():
            m2 = g_data["models"]["two_p25a"]
            m1 = g_data["models"]["one_p25a"]
            mp = g_data["models"]["perm_p25a"]
            mc = g_data["models"]["cb_only"]
            gr = g_data["guardrails_two_p25a"]
            print(
                f"  {g_name:28s} | two_p25a P@20={m2['prec_up_20']:.3f} ({m2['enr_up_20']:5.1f}x) AUPRC={m2['auprc_up']:.3f} "
                f"PROG={m2['progeny_sp']:+.3f} COMB={m2['combined_sp']:+.3f} EFF_sig={m2['effector_sign_match']:.2f} "
                f"| one P@20={m1['prec_up_20']:.3f} | perm P@20={mp['prec_up_20']:.3f} | cb P@20={mc['prec_up_20']:.3f} "
                f"| guard={gr['all_pass']}"
            )
        for d_name, d_map in s_data.get("q3b_ddx", {}).items():
            m2 = d_map["two_p25a"]
            m1 = d_map["one_p25a"]
            mc = d_map["cb_only"]
            print(
                f"  Q3b {d_name:24s} | two_p25a P@20={m2['ddx_prec_up_20']:.3f} ({m2['ddx_enr_up_20']:5.1f}x) "
                f"PROG={m2['ddx_progeny_sp']:+.3f} COMB={m2['ddx_combined_sp']:+.3f} EFF_sig={m2['ddx_effector_sign_match']:.2f} "
                f"| one P@20={m1['ddx_prec_up_20']:.3f} | cb P@20={mc['ddx_prec_up_20']:.3f}"
            )


if __name__ == "__main__":
    main()

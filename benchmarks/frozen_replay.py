"""Freeze full precision forecasts without reading outcomes. See PROTOCOL.md."""
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from benchmarks.diagnostics import load_matrix_tsv, score_profile, transform_log1p
from benchmarks.import_hsc_ico import SAMPLE_SPEC as HSC_ICO_SAMPLE_SPEC
from benchmarks.import_pdac_macrophage import SAMPLE_SPEC
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from simulator.pairwise_cytosig import CytoSigPriors, EdgeContext, PairwiseCytoSigConfig, PairwiseCytoSigOperator
from simulator.spatial_backbone import (
    HybridSpatialCytoSigOperator,
    SpatialBackboneConfig,
    SpatialBackboneOperator,
    SpatialBackbonePriors,
    load_spatial_pair_cache,
)

HOURS = {"GSE264477": 12, "GSE168405": 96, "GSE359667": 24, "GSE264276": 168}
CONFIG = PairwiseCytoSigConfig(edge_aggregation="expressed_mean")
STEPS = 4
SEED = 1729
FIELDS = ("sample_id", "population", "arm", "role", "time_hours", "patient")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def design(study, sheet):
    with sheet.open(newline="") as f:
        rows = [{k: r.get(k, "") for k in FIELDS} for r in csv.DictReader(f, delimiter="\t")]
    ids = [r["sample_id"] for r in rows]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate sample ID")
    if study == "GSE359667":
        expected = {(*map(str, row), "") for row in SAMPLE_SPEC}
        if {tuple(r.values()) for r in rows} != expected:
            raise ValueError("Unexpected PDAC design")
    elif study == "GSE264276":
        expected = {(*map(str, row), "") for row in HSC_ICO_SAMPLE_SPEC}
        if {tuple(r.values()) for r in rows} != expected:
            raise ValueError("Unexpected HSC/ICO design")
    elif study == "GSE264477":
        if digest(sheet) != digest(ROOT / "GSE264477.samples.tsv"):
            raise ValueError("Unexpected mouse design")
    else:
        expected = {(f"P{code}D{day}:{pop}", pop, "standard", role, hours, patient)
                    for code, patient in [("09", "20-009"), ("16", "20-016"), ("18", "20-018")]
                    for day, role, hours in [(0, "initial", "0"), (4, "outcome", "96")]
                    for pop in STUDY_CONFIG[study]["populations"]}
        if {tuple(r.values()) for r in rows} != expected:
            raise ValueError("Unexpected assembloid design")
    return rows


def matrix(path, units, ids):
    genes, names, raw = load_matrix_tsv(path)
    if (not genes or not all(genes) or len(set(genes)) != len(genes)
            or sorted(names) != sorted(ids) or raw.shape != (len(ids), len(genes))
            or not np.isfinite(raw).all() or (raw < 0).any()):
        raise ValueError("Invalid panel, sample IDs or expression")
    data = transform_log1p(raw, units)
    if not np.isfinite(data).all():
        raise ValueError("Invalid transformed values")
    return genes, dict(zip(names, data))


def soluble_only(priors, contact):
    """Mask only externally annotated contact-dependent ligand/receptor pairs."""
    with contact.open(newline="") as f:
        pairs = {(r["ligand"].upper(), r["receptor"].upper())
                 for r in csv.DictReader(f, delimiter="\t") if r["source"].strip()}
    genes = [g.upper() for g in priors.genes]
    edges = tuple(tuple((i, j) for i, j in group if (genes[i], genes[j]) not in pairs)
                  for group in priors.cytokine_lr_edges)
    if edges == priors.cytokine_lr_edges:
        raise ValueError("No sourced contact pairs matched the loaded priors")
    return replace(priors, cytokine_lr_edges=edges)


class PermutedSender(PairwiseCytoSigOperator):
    """Negative control for shared partners where a donor swap is impossible."""
    def __init__(self, priors, config):
        super().__init__(priors, config)
        self.order = np.random.default_rng(SEED).permutation(len(priors.genes))

    def _pairwise_message_and_activity(self, receiver, sender, **kwargs):
        return super()._pairwise_message_and_activity(receiver, sender[self.order], **kwargs)


class PermutedSpatialSender(SpatialBackboneOperator):
    """Negative control for SpatialBackboneOperator using SEED-permuted sender profiles."""
    def __init__(self, priors, config):
        super().__init__(priors, config)
        self.order = np.random.default_rng(SEED).permutation(len(priors.genes))

    def pairwise_message(self, receiver, sender, **kwargs):
        return super().pairwise_message(receiver, sender[self.order], **kwargs)

    def _eval_temporal_head(self, receiver, sender):
        return super()._eval_temporal_head(receiver, sender[self.order])


def predictions(
    study,
    rows,
    data,
    priors=None,
    soluble=None,
    config=CONFIG,
    steps=STEPS,
    spatial_priors=None,
    spatial_config=None,
    use_edge_context=False,
):
    pops = STUDY_CONFIG[study]["populations"]
    inputs = [r for r in rows if r["role"] == "initial"]
    outputs = [r for r in rows if r["role"] == "outcome"]
    profiles = {}
    sender_ids = {}
    for r in outputs:
        for pop in pops:
            key = (r["arm"], r["patient"], pop)
            if key in profiles:
                continue
            source = [i for i in inputs if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
            pool = [data[i["sample_id"]] for i in source]
            sender_ids[key] = tuple(i["sample_id"] for i in source if i["patient"] == r["patient"])
            start = [data[sid] for sid in sender_ids[key]]
            profiles[key] = (np.mean(start, axis=0), np.median(pool, axis=0), np.mean(pool, axis=0))

    has_candidate = (priors is not None) or (spatial_priors is not None)
    for r in outputs:
        arm, donor, pop = r["arm"], r["patient"], r["population"]
        partner = pops[1 - pops.index(pop)]
        t = int(r["time_hours"]) / HOURS[study]
        own, center, pooled = profiles[arm, donor, pop]
        other = profiles[arm, donor, partner]
        base = center + np.exp(-t) * (own - center)
        result = dict(start=own, pooled=pooled, independent=base, scale99=.99 * base,
                      direct=(own + other[0]) / 2)
        if donor:
            result["patient"] = own
        if has_candidate:
            active = priors if use_edge_context else (soluble if arm == "transwell" and soluble is not None else priors)

            edge_ctx = None
            if use_edge_context:
                # Externally calibrated continuous EdgeContext weights (Phase 20.3):
                # - soluble_transwell = 0.4125 (cross-study consensus of GSE314128=0.375 & GSE186650=0.450)
                # - cognate_noncognate = 0.300 (empirical responder ratio on GSE223987 noPeptide vs 100ng)
                c_val = 0.0 if arm == "transwell" else 1.0
                s_val = 0.4125 if arm == "transwell" else 1.0
                g_val = 0.300 if (study == "GSE264477" and arm == "WT") else 1.0
                edge_ctx = EdgeContext(
                    contact=np.full((2, 2), c_val, dtype=np.float64),
                    soluble=np.full((2, 2), s_val, dtype=np.float64),
                    cognate=np.full((2, 2), g_val, dtype=np.float64),
                )

            def simulate(other_profile, permuted=False, is_swap=False):
                if spatial_priors is not None and active is not None:
                    sp_op = (PermutedSpatialSender if permuted else SpatialBackboneOperator)(
                        spatial_priors, spatial_config
                    )
                    cs_op = (PermutedSender if permuted else PairwiseCytoSigOperator)(active, config)
                    op = HybridSpatialCytoSigOperator(
                        sp_op, cs_op, hybrid_weight=spatial_priors.hybrid_weight
                    )
                elif spatial_priors is not None:
                    op = (PermutedSpatialSender if permuted else SpatialBackboneOperator)(
                        spatial_priors, spatial_config
                    )
                else:
                    op = (PermutedSender if permuted else PairwiseCytoSigOperator)(active, config)
                adj = np.array([[0., 1.], [0., 0.]]) if (spatial_priors is not None and is_swap) else np.array([[0., 1.], [1., 0.]])
                roll_kw = dict(
                    n_steps=steps, dt=t, homeostatic_targets=np.stack([center, other_profile[1]]),
                    relaxation_rate=1.,
                )
                if edge_ctx is not None and isinstance(op, PairwiseCytoSigOperator):
                    roll_kw["edge_context"] = edge_ctx
                return op.rollout(np.stack([own, other_profile[0]]), adj, **roll_kw)[0]

            result["candidate"] = simulate(other, permuted=False)
            alternatives = sorted(k for k in profiles if k[2] == partner and
                                  sender_ids[k] != sender_ids[arm, donor, partner])
            if alternatives:
                # Cyclic shift over donors or arms. Keep the receiver fixed.
                new = next((k for k in alternatives if k > (arm, donor, partner)), alternatives[0])
                result["partner_swap"] = simulate(profiles[new], permuted=False, is_swap=True)
            result["sender_permutation"] = simulate(other, permuted=True)
        yield result


def freeze(
    study,
    initial,
    sheet,
    bundle,
    centroid=None,
    lr=None,
    contact=None,
    *,
    calibrated_npz=None,
    dynamics_mode=None,
    normalize_scale=False,
    step_scale=None,
    steps=STEPS,
    spatial_bundle=None,
    spatial_cache=None,
    use_edge_context=False,
    omnipath_sig=None,
    omnipath_grn=None,
    ligand_induction_npz=None,
    ligand_induction_mode="none",
):
    if centroid and calibrated_npz:
        raise ValueError("Supply either centroid or calibrated_npz, not both")
    if bool(spatial_bundle) != bool(spatial_cache):
        raise ValueError("Supply spatial_bundle and spatial_cache together")
    if use_edge_context and spatial_bundle is not None:
        raise ValueError("use_edge_context=True is not supported with spatial_bundle/spatial_cache (fail-closed)")
    if bool(omnipath_sig) != bool(omnipath_grn):
        raise ValueError("Supply both omnipath_sig and omnipath_grn together, or neither")
    if ligand_induction_npz is not None and omnipath_sig is not None:
        raise ValueError("Supply either (omnipath_sig, omnipath_grn) or ligand_induction_npz, not both")
    has_prior = bool(centroid or calibrated_npz)
    if has_prior != bool(lr) or (contact and (not lr or study != "GSE359667")):
        raise ValueError("Supply centroid/calibrated_npz and LR together. Contact annotations require PDAC priors")
    rows = design(study, sheet)
    genes, data = matrix(initial, STUDY_CONFIG[study]["units"],
                         [r["sample_id"] for r in rows if r["role"] == "initial"])
    if calibrated_npz:
        priors = CytoSigPriors.from_npz(
            genes, calibrated_npz, lr,
            omnipath_sig_path=omnipath_sig, omnipath_grn_path=omnipath_grn,
            ligand_induction_npz_path=ligand_induction_npz,
        )
    elif centroid:
        priors = CytoSigPriors.from_files(genes, centroid, lr)
    else:
        priors = None
    if priors is not None and (not any(priors.cytokine_lr_edges) or
                               not np.any(priors.response_matrix) or
                               not np.isfinite(priors.response_matrix).all()):
        raise ValueError("Missing or invalid prior coverage")

    spatial_priors = None
    spatial_config = None
    if spatial_bundle and spatial_cache:
        pair_cache, emb_cache = load_spatial_pair_cache(spatial_cache, genes)
        spatial_priors = SpatialBackbonePriors.from_npz(
            genes, spatial_bundle, pair_cache=pair_cache, emb_cache=emb_cache
        )
        spatial_config = SpatialBackboneConfig(
            step_scale=spatial_priors.spatial_alpha_cal,
            z_threshold=spatial_priors.spatial_z_threshold,
            dynamics_mode=dynamics_mode or "equilibrium_etd",
        )

    resolved_scale = (
        step_scale
        if step_scale is not None
        else (priors.alpha_cal if priors is not None and priors.alpha_cal is not None else CONFIG.step_scale)
    )
    resolved_comp_power = (
        priors.competition_power
        if priors is not None and priors.competition_power is not None
        else CONFIG.competition_power
    )
    cfg = replace(
        CONFIG,
        dynamics_mode=dynamics_mode or CONFIG.dynamics_mode,
        normalize_scale=normalize_scale,
        step_scale=resolved_scale,
        competition_power=resolved_comp_power,
        ligand_induction_mode=ligand_induction_mode,
    )
    soluble = soluble_only(priors, contact) if contact else None
    forecasts = list(
        predictions(
            study,
            rows,
            data,
            priors,
            soluble,
            config=cfg,
            steps=steps,
            spatial_priors=spatial_priors,
            spatial_config=spatial_config,
            use_edge_context=use_edge_context,
        )
    )
    arrays = {key: np.stack([item[key] for item in forecasts])
              for key in forecasts[0] if key != "partner_swap"}
    # Some groups have a shared sender. Save a mask so swaps are never counted there.
    if any("partner_swap" in item for item in forecasts):
        arrays["partner_swap"] = np.stack([item.get("partner_swap", item["candidate"]) for item in forecasts])
        arrays["swap_available"] = np.array(["partner_swap" in item for item in forecasts])
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite forecast")
    sources = dict(initial=initial, design=sheet, centroid=centroid, calibrated_npz=calibrated_npz,
                   lr=lr, contact=contact, omnipath_sig=omnipath_sig, omnipath_grn=omnipath_grn,
                   ligand_induction_npz=ligand_induction_npz,
                   spatial_bundle=spatial_bundle, spatial_cache=spatial_cache,
                   harness=Path(__file__),
                   operator=ROOT.parent / "simulator/pairwise_cytosig.py",
                   spatial_operator=(ROOT.parent / "simulator/spatial_backbone.py") if spatial_bundle else None,
                   metrics=ROOT / "diagnostics.py", runner=ROOT / "run_cytosig_replay.py")
    meta = dict(study=study, genes=genes, rows=rows, config=asdict(cfg), steps=steps, seed=SEED,
                numpy=np.__version__, use_edge_context=bool(use_edge_context),
                source_sha256={k: digest(p) for k, p in sources.items() if p})
    if use_edge_context:
        meta["edge_context_params"] = {"soluble_transwell": 0.4125, "cognate_noncognate": 0.300}
    if spatial_config is not None:
        meta["spatial_config"] = asdict(spatial_config)
    with bundle.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta, sort_keys=True), **arrays)
    return digest(bundle)


def score(bundle, expected, outcome):
    with bundle.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Frozen bundle digest mismatch")
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            models = {k: archive[k] for k in archive.files if k != "metadata"}
    study = meta["study"]
    rows = [r for r in meta["rows"] if r["role"] == "outcome"]
    ids = [r["sample_id"] for r in rows]
    genes, truth = matrix(outcome, STUDY_CONFIG[study]["units"], ids)
    if genes != meta.pop("genes"):
        raise ValueError("Outcome panel mismatch")
    starts = models.pop("start")
    mask = models.pop("swap_available", None)
    required = {"pooled", "direct", "independent", "scale99"}
    if STUDY_CONFIG[study]["patient_specific"]:
        required.add("patient")
    if ("centroid" in meta["source_sha256"] or "calibrated_npz" in meta["source_sha256"]
            or "spatial_bundle" in meta["source_sha256"]):
        required.update(["candidate", "sender_permutation"])
        if study not in ("GSE359667", "GSE264276"):
            required.add("partner_swap")
    if "partner_swap" in required:
        available = [study == "GSE168405" or r["population"] == "CD8" for r in rows]
        if not np.array_equal(mask, available):
            raise ValueError("Invalid swap mask")
    if (set(models) != required or starts.shape != (len(rows), len(genes))
            or any(a.shape != starts.shape or not np.isfinite(a).all()
                   for a in [starts, *models.values()])):
        raise ValueError("Incomplete or invalid frozen predictions")
    samples, groups = [], {}
    for i, r in enumerate(rows):
        key = (r["population"], r["arm"], int(r["time_hours"]))
        groups.setdefault(key, []).append(i)
        metrics = {}
        for name, a in models.items():
            if name == "partner_swap" and not mask[i]:
                continue
            m = score_profile(a[i], truth[ids[i]], starts[i])
            metrics[name] = {k: v if np.isfinite(v) else None for k, v in m.items()}
        samples.append(dict(**r, metrics=metrics))

    # Cross-check all legacy uncoupled scores against the archived references.
    archive = ROOT / f"{study}.controls.tsv"
    archive_match = None
    if archive.exists():
        with archive.open(newline="") as f:
            reference = {(r["sample"], r["model"]): float(r["mae"])
                         for r in csv.DictReader(f, delimiter="\t")}
        archive_match = all(abs(s["metrics"][name]["full_mae"] - reference[s["sample_id"], name]) <= 5.01e-9
                            for s in samples for name in ("independent", "pooled", "direct", "patient")
                            if name in s["metrics"])
        manifest = json.loads((ROOT / f"{study}.persistence.json").read_text())
        archive_match &= digest(outcome) == manifest["outcome_sha256"]

    summary = []
    for (pop, arm, hours), idx in sorted(groups.items()):
        maes = {name: [samples[i]["metrics"][name]["full_mae"] for i in idx]
                for name in models if all(name in samples[i]["metrics"] for i in idx)}
        means = {k: float(np.mean(v)) for k, v in maes.items()}
        best = min((k for k in means if k != "candidate"), key=means.get)
        old = min(v for k, v in means.items()
                  if k not in ("candidate", "scale99", "partner_swap", "sender_permutation"))
        record = dict(population=pop, arm=arm, hours=hours, primary=hours == HOURS[study],
                      n=len(idx), mean_mae=means, scale99_delta_legacy=means["scale99"] - old,
                      best_control=best)
        if "candidate" in means:
            delta = np.subtract(maes["candidate"], maes[best])
            record.update(delta=means["candidate"] - means[best],
                          paired_range=[float(delta.min()), float(delta.max())],
                          improved_samples=int((delta < 0).sum()),
                          leave_one_out_delta=[float(np.mean(np.delete(delta, j))) for j in range(len(idx))])
        summary.append(record)

    contrasts = {}
    if study == "GSE359667" and "candidate" in models:
        for pop in STUDY_CONFIG[study]["populations"]:
            def contrast(x):
                return (x[groups[pop, "direct", 24]].mean(axis=0)
                        - x[groups[pop, "transwell", 24]].mean(axis=0))
            pred = contrast(models["candidate"])
            actual = contrast(np.stack([truth[s] for s in ids]))
            contrasts[pop] = dict(mae=float(np.abs(pred - actual).mean()),
                                  null_mae=float(np.abs(actual).mean()),
                                  max_abs_prediction=float(np.max(np.abs(pred))))
    primary = [r for r in summary if r["primary"]]
    wins = sum(r.get("delta", 0) < 0 for r in primary)
    passed = (archive_match is not False and wins == len(primary)
              and all(c["mae"] < c["null_mae"] for c in contrasts.values()))

    # Split pre-registered gates: Calibration Floor vs Interaction Specificity (no merged count).
    cal_floor = {"vs_independent": 0, "vs_scale99": 0, "primary_groups": len(primary)}
    spec_gate = {
        "vs_sender_permutation_full": 0,
        "vs_sender_permutation_top500": 0,
        "vs_independent_top500": 0,
        "vs_partner_swap_full": 0,
        "vs_partner_swap_top500": 0,
        "partner_swap_groups": 0,
        "primary_groups": len(primary),
    }
    if "candidate" in models:
        for r in primary:
            mm = r["mean_mae"]
            if mm["candidate"] < mm["independent"]:
                cal_floor["vs_independent"] += 1
            if mm["candidate"] < mm["scale99"]:
                cal_floor["vs_scale99"] += 1
            if "sender_permutation" in mm and mm["candidate"] < mm["sender_permutation"]:
                spec_gate["vs_sender_permutation_full"] += 1
            if "partner_swap" in mm:
                spec_gate["partner_swap_groups"] += 1
                if mm["candidate"] < mm["partner_swap"]:
                    spec_gate["vs_partner_swap_full"] += 1
            g_idx = groups[(r["population"], r["arm"], r["hours"])]
            t500_c = float(np.mean([samples[i]["metrics"]["candidate"]["topk_mae"] for i in g_idx]))
            t500_i = float(np.mean([samples[i]["metrics"]["independent"]["topk_mae"] for i in g_idx]))
            if t500_c < t500_i:
                spec_gate["vs_independent_top500"] += 1
            if "sender_permutation" in mm:
                t500_p = float(np.mean([samples[i]["metrics"]["sender_permutation"]["topk_mae"] for i in g_idx]))
                if t500_c < t500_p:
                    spec_gate["vs_sender_permutation_top500"] += 1
            if "partner_swap" in mm:
                t500_s = float(np.mean([samples[i]["metrics"]["partner_swap"]["topk_mae"] for i in g_idx]))
                if t500_c < t500_s:
                    spec_gate["vs_partner_swap_top500"] += 1

    return dict(metadata=meta, bundle_sha256=expected, outcome_sha256=digest(outcome),
                groups=summary, samples=samples, direct_minus_transwell=contrasts,
                archive_match=archive_match, primary_groups=len(primary), wins=wins,
                development_follow_up=passed,
                calibration_floor=cal_floor, specificity_gate=spec_gate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=HOURS, required=True)
    for name in ("initial", "sheet", "bundle", "centroid", "calibrated-npz", "lr", "contact",
                 "spatial-bundle", "spatial-cache"):
        p.add_argument("--" + name, type=Path, required=name in ("initial", "sheet", "bundle"))
    p.add_argument("--dynamics-mode", choices=("additive", "equilibrium_etd"), default=None)
    p.add_argument("--normalize-scale", action="store_true")
    p.add_argument("--step-scale", type=float, default=None)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--use-edge-context", action="store_true")
    args = p.parse_args()
    print(freeze(
        args.study,
        args.initial,
        args.sheet,
        args.bundle,
        centroid=args.centroid,
        lr=args.lr,
        contact=args.contact,
        calibrated_npz=args.calibrated_npz,
        dynamics_mode=args.dynamics_mode,
        normalize_scale=args.normalize_scale,
        step_scale=args.step_scale,
        steps=args.steps,
        spatial_bundle=args.spatial_bundle,
        spatial_cache=args.spatial_cache,
        use_edge_context=args.use_edge_context,
    ))


if __name__ == "__main__":
    main()

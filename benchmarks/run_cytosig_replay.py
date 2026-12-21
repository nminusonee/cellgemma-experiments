"""Zero-shot evaluation of PairwiseCytoSigOperator on GSE264477 and GSE168405."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.diagnostics import load_matrix_tsv
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

STUDY_CONFIG = {
    "GSE264477": {
        "species": "mouse",
        "units": "RPKM",
        "populations": ("CD8", "melanoma"),
        "patient_specific": False,
    },
    "GSE168405": {
        "species": "human",
        "units": "counts",
        "populations": ("epithelial", "stromal"),
        "patient_specific": True,
    },
    "GSE359667": {
        "species": "mouse",
        "units": "counts",
        "populations": ("macrophage", "pdac"),
        "patient_specific": False,
    },
    "GSE264276": {
        "species": "mouse",
        "units": "counts",
        "populations": ("HSC", "ICO"),
        "patient_specific": False,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDY_CONFIG, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--cytosig-tsv", type=Path, default=None)
    parser.add_argument("--calibrated-npz", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-out", type=Path, default=None)
    parser.add_argument("--model", default="pairwise_cytosig")
    parser.add_argument("--dynamics", choices=("exchange", "first_receives", "second_receives"), default="exchange")
    parser.add_argument("--dynamics-mode", choices=("additive", "equilibrium_etd"), default="additive")
    parser.add_argument("--integrator", choices=("etd1", "etd2"), default="etd2")
    parser.add_argument("--step-scale", type=float, default=0.25)
    parser.add_argument("--response-threshold", type=float, default=0.25)
    parser.add_argument("--threshold-mode", choices=("soft", "hard"), default="soft")
    parser.add_argument("--edge-aggregation", choices=("mean", "expressed_mean", "max"), default="mean")
    parser.add_argument("--normalize-scale", action="store_true")
    parser.add_argument("--n-steps", type=int, default=1)
    parser.add_argument("--expressed-only", action="store_true")
    args = parser.parse_args()

    if args.calibrated_npz is not None and args.cytosig_tsv is not None:
        raise ValueError("Specify at most one of --calibrated-npz and --cytosig-tsv, not both")
    if args.n_steps < 1:
        raise ValueError(f"--n-steps must be >= 1, got {args.n_steps}")

    cfg = STUDY_CONFIG[args.study]
    sheet = (
        Path(__file__).with_name(f"{args.study}.samples.tsv")
        if args.study == "GSE264477"
        else args.data_dir / "samples.tsv"
    )
    with sheet.open("r", encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle, delimiter="\t"))

    init_genes, init_ids, init_mat = load_matrix_tsv(args.data_dir / "initial.tsv", units=cfg["units"])
    out_genes, out_ids, out_mat = load_matrix_tsv(args.data_dir / "outcome.tsv", units=cfg["units"])
    if init_genes != out_genes:
        raise ValueError("Gene panel mismatch")

    sp = cfg["species"]
    if args.calibrated_npz is not None:
        priors = CytoSigPriors.from_npz(
            init_genes,
            args.calibrated_npz,
            args.prior_dir / f"omnipath_lr_{sp}.tsv",
        )
    else:
        cytosig_path = args.cytosig_tsv if args.cytosig_tsv is not None else args.prior_dir / "cytosig_centroid.tsv"
        priors = CytoSigPriors.from_files(
            init_genes,
            cytosig_path,
            args.prior_dir / f"omnipath_lr_{sp}.tsv",
        )
    active_cyto_count = sum(1 for e in priors.cytokine_lr_edges if e)
    matched_genes = int(np.any(priors.response_matrix != 0.0, axis=1).sum())
    print(
        f"[{args.study}/{sp}] CytoSig matched {matched_genes}/{len(init_genes)} genes, "
        f"{active_cyto_count}/{len(priors.cytokines)} cytokines with L-R edges",
        file=sys.stderr,
    )

    op = PairwiseCytoSigOperator(
        priors,
        PairwiseCytoSigConfig(
            step_scale=args.step_scale,
            response_threshold=args.response_threshold,
            threshold_mode=args.threshold_mode,
            expressed_only=args.expressed_only,
            edge_aggregation=args.edge_aggregation,
            normalize_scale=args.normalize_scale,
            dynamics_mode=args.dynamics_mode,
            integrator=args.integrator,
        ),
    )

    init_idx = {sid: i for i, sid in enumerate(init_ids)}
    out_idx = {sid: i for i, sid in enumerate(out_ids)}
    init_samples = [s for s in samples if s["role"] == "initial"]
    outcome_samples = [s for s in samples if s["role"] == "outcome"]
    pop0, pop1 = cfg["populations"]

    pop_medians: dict[tuple[str, str], np.ndarray] = {}
    for arm in sorted({s["arm"] for s in outcome_samples}):
        for pop in (pop0, pop1):
            matched = [
                init_idx[s["sample_id"]]
                for s in init_samples
                if s["population"] == pop and s["arm"] == arm
            ]
            if not matched:
                matched = [init_idx[s["sample_id"]] for s in init_samples if s["population"] == pop]
            if not matched:
                raise ValueError(f"No initial samples found for population={pop!r}, arm={arm!r}")
            pop_medians[arm, pop] = np.median(init_mat[matched], axis=0)

    keys = sorted({
        (s["arm"], s.get("patient", "") if cfg["patient_specific"] else "")
        for s in outcome_samples
    })
    start_vecs: dict[tuple[str, str, str], np.ndarray] = {}
    drives: dict[str, np.ndarray] = {}
    for arm, pat in keys:
        for pop in (pop0, pop1):
            matched = [
                init_idx[s["sample_id"]]
                for s in init_samples
                if s["population"] == pop
                and (not pat or s.get("patient", "") == pat)
                and s["arm"] == arm
            ]
            if not matched:
                matched = [
                    init_idx[s["sample_id"]]
                    for s in init_samples
                    if s["population"] == pop and (not pat or s.get("patient", "") == pat)
                ]
            if not matched:
                raise ValueError(
                    f"No initial samples found for population={pop!r}, arm={arm!r}, patient={pat!r}"
                )
            start_vecs[arm, pat, pop] = init_mat[matched].mean(axis=0)
        for rec, snd in ((pop0, pop1), (pop1, pop0)):
            pair_key = f"{arm}|{pat}|{rec}<-{arm}|{pat}|{snd}"
            act = op.cytokine_activity(start_vecs[arm, pat, rec], start_vecs[arm, pat, snd])
            top_c = sorted(
                [(priors.cytokines[i], act[i]) for i in range(len(act)) if act[i] > 0],
                key=lambda kv: -kv[1],
            )[:5]
            print(
                f"  {pair_key} top cytokines: " + ", ".join(f"{k}={v:.2f}" for k, v in top_c),
                file=sys.stderr,
            )
            drives[pair_key] = op.pairwise_message(start_vecs[arm, pat, rec], start_vecs[arm, pat, snd])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred_vectors: list[np.ndarray] = []
    if not outcome_samples:
        raise ValueError(f"No outcome samples found for study {args.study}")
    max_hours = max(int(s["time_hours"]) for s in outcome_samples)
    if max_hours <= 0:
        raise ValueError(f"max_hours must be > 0, got {max_hours}")

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["population", "arm", "hours", "model", "sample", "genes", "mae"])
        for s in outcome_samples:
            sid = s["sample_id"]
            pop = s["population"]
            arm = s["arm"]
            hours = int(s["time_hours"])
            pat = s.get("patient", "") if cfg["patient_specific"] else ""
            partner = pop1 if pop == pop0 else pop0
            pair_key = f"{arm}|{pat}|{pop}<-{arm}|{pat}|{partner}"

            time_frac = hours / max_hours
            if args.n_steps > 1 or args.dynamics_mode == "equilibrium_etd":
                adj = np.array(
                    [
                        [0.0, 1.0 if args.dynamics in ("exchange", "first_receives") else 0.0],
                        [1.0 if args.dynamics in ("exchange", "second_receives") else 0.0, 0.0],
                    ],
                    dtype=np.float64,
                )
                states0 = np.stack([start_vecs[arm, pat, pop0], start_vecs[arm, pat, pop1]], axis=0)
                targets = np.stack([pop_medians[arm, pop0], pop_medians[arm, pop1]], axis=0)
                final_states = op.rollout(
                    states0,
                    adj,
                    n_steps=args.n_steps,
                    dt=time_frac,
                    homeostatic_targets=targets,
                    relaxation_rate=1.0,
                )
                pred = final_states[0 if pop == pop0 else 1]
            else:
                x0 = start_vecs[arm, pat, pop]
                med = pop_medians[arm, pop]
                base = med + np.exp(-time_frac) * (x0 - med)
                receives = (
                    args.dynamics == "exchange"
                    or (args.dynamics == "first_receives" and pop == pop0)
                    or (args.dynamics == "second_receives" and pop == pop1)
                )
                delta = args.step_scale * time_frac * drives[pair_key] if receives else 0.0
                pred = np.clip(base + delta, 0.0, op.config.max_expression)
            pred_vectors.append(pred)

            truth = out_mat[out_idx[sid]]
            mae = float(np.mean(np.abs(pred - truth)))
            writer.writerow([pop, arm, hours, args.model, sid, len(init_genes), f"{mae:.8f}"])

    if args.predictions_out is not None:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["Geneid", *(s["sample_id"] for s in outcome_samples)])
            for g_idx, gene in enumerate(init_genes):
                writer.writerow([gene, *(f"{p[g_idx]:.6f}" for p in pred_vectors)])


if __name__ == "__main__":
    main()

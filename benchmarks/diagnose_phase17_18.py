"""Fast, zero-GPU diagnostic decomposing Phase 17/18 wins into global shrinkage vs gene-specific direction."""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.diagnostics import score_profile
from benchmarks.frozen_replay import HOURS, SEED, design, matrix, soluble_only
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from simulator.pairwise_cytosig import CytoSigPriors, PairwiseCytoSigConfig, PairwiseCytoSigOperator
from simulator.spatial_backbone import (
    HybridSpatialCytoSigOperator,
    SpatialBackboneConfig,
    SpatialBackboneOperator,
    SpatialBackbonePriors,
    load_spatial_pair_cache,
)


def main() -> None:
    data_dir = Path((os.environ.get("CELLDUOREPLAY_DATA_DIR") or os.environ.get("CELL_REPLAY_DATA_DIR", str(REPO_ROOT / "benchmarks/data/benchmarks"))))
    g264_dir = Path((os.environ.get("CELLDUOREPLAY_GSE264276_DIR") or os.environ.get("CELL_REPLAY_GSE264276_DIR", str(data_dir / "GSE264276"))))
    priors_dir = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(REPO_ROOT / "benchmarks/data/priors"))))
    p16_dir = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(REPO_ROOT / "benchmarks/data/phase16_artifacts"))))
    sf_cache_dir = REPO_ROOT / "benchmarks/data/phase18_sf_cache"

    specs = [
        ("GSE264477", data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", p16_dir / "neural_response_phase16_human.npz", priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", g264_dir / "initial.tsv", g264_dir / "samples.tsv", g264_dir / "outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    header = (
        f"{'Group':<28} | {'s99-ind':>9} | {'shr_only':>9} | {'sf_dir':>9} | "
        f"{'p17_full':>9} | {'cs_dir':>9} | {'cs_full':>9} | {'hyb_p18':>9} | "
        f"{'sf_d(top500)':>12} | {'cs_d(top500)':>12}"
    )
    print(header)
    print("-" * len(header))

    totals = {k: 0 for k in ("shr_only", "sf_dir", "p17_full", "cs_dir", "cs_full", "hyb_p18")}
    sf_dir_helps = 0
    cs_dir_helps = 0
    n_groups = 0

    for study, init_p, sheet_p, out_p, cal_npz, lr_p, contact_p in specs:
        rows = design(study, sheet_p)
        pops = STUDY_CONFIG[study]["populations"]
        inputs = [r for r in rows if r["role"] == "initial"]
        outputs = [r for r in rows if r["role"] == "outcome" and int(r["time_hours"]) == HOURS[study]]
        genes, data_in = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in inputs])
        _, data_out = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in rows if r["role"] == "outcome"])

        p_cache, e_cache = load_spatial_pair_cache(sf_cache_dir / f"{study}.sf_cache.npz", genes)
        cs_priors = CytoSigPriors.from_npz(genes, cal_npz, lr_p)
        cs_soluble = soluble_only(cs_priors, contact_p) if contact_p else None
        cs_priors_nobeta = replace(cs_priors, basal_attenuation=0.0)
        cs_soluble_nobeta = replace(cs_soluble, basal_attenuation=0.0) if cs_soluble else None

        cs_cfg = PairwiseCytoSigConfig(
            edge_aggregation="expressed_mean",
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            step_scale=cs_priors.alpha_cal,
            competition_power=cs_priors.competition_power,
        )

        sp_shr = SpatialBackbonePriors(genes=tuple(genes), spatial_alpha_cal=0.0, spatial_z_threshold=1.5, basal_attenuation=0.017, pair_cache=p_cache, emb_cache=e_cache)
        sp_dir = SpatialBackbonePriors(genes=tuple(genes), spatial_alpha_cal=0.002, spatial_z_threshold=1.5, basal_attenuation=0.0, pair_cache=p_cache, emb_cache=e_cache)
        sp_full = SpatialBackbonePriors(genes=tuple(genes), spatial_alpha_cal=0.002, spatial_z_threshold=1.5, basal_attenuation=0.017, pair_cache=p_cache, emb_cache=e_cache)

        profiles = {}
        for r in outputs:
            for pop in pops:
                key = (r["arm"], r["patient"], pop)
                if key in profiles:
                    continue
                source = [i for i in inputs if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
                pool = [data_in[i["sample_id"]] for i in source]
                start = [data_in[i["sample_id"]] for i in source if i["patient"] == r["patient"]]
                profiles[key] = (np.mean(start, axis=0), np.median(pool, axis=0))

        groups: dict[tuple[str, str], list[dict]] = {}
        for r in outputs:
            groups.setdefault((r["population"], r["arm"]), []).append(r)

        for (pop, arm), g_rows in sorted(groups.items()):
            n_groups += 1
            partner = pops[1 - pops.index(pop)]
            acc = {k: [] for k in ("ind", "s99", "shr_only", "sf_dir", "p17_full", "cs_dir", "cs_full", "hyb_p18", "top_ind", "top_sf", "top_cs")}
            for r in g_rows:
                donor = r["patient"]
                own, center = profiles[arm, donor, pop]
                o_own, o_center = profiles[arm, donor, partner]
                t = 1.0
                base = center + np.exp(-t) * (own - center)
                truth = data_out[r["sample_id"]]
                states = np.stack([own, o_own])
                targets = np.stack([center, o_center])
                adj = np.array([[0.0, 1.0], [1.0, 0.0]])

                def _roll(op):
                    return op.rollout(states, adj, n_steps=4, dt=t, homeostatic_targets=targets, relaxation_rate=1.0)[0]

                op_shr = SpatialBackboneOperator(sp_shr, SpatialBackboneConfig(step_scale=0.0, z_threshold=1.5))
                op_sfd = SpatialBackboneOperator(sp_dir, SpatialBackboneConfig(step_scale=0.002, z_threshold=1.5))
                op_p17 = SpatialBackboneOperator(sp_full, SpatialBackboneConfig(step_scale=0.002, z_threshold=1.5))

                act_cs = cs_soluble if (arm == "transwell" and cs_soluble is not None) else cs_priors
                act_cs_nb = cs_soluble_nobeta if (arm == "transwell" and cs_soluble_nobeta is not None) else cs_priors_nobeta
                op_csd = PairwiseCytoSigOperator(act_cs_nb, cs_cfg)
                op_csf = PairwiseCytoSigOperator(act_cs, cs_cfg)
                op_hyb = HybridSpatialCytoSigOperator(op_shr, op_csf, hybrid_weight=0.5)

                preds = {
                    "ind": base,
                    "s99": 0.99 * base,
                    "shr_only": _roll(op_shr),
                    "sf_dir": _roll(op_sfd),
                    "p17_full": _roll(op_p17),
                    "cs_dir": _roll(op_csd),
                    "cs_full": _roll(op_csf),
                    "hyb_p18": _roll(op_hyb),
                }
                for k, p in preds.items():
                    m = score_profile(p, truth, own)
                    acc[k].append(m["full_mae"])
                    if k == "ind":
                        acc["top_ind"].append(m["topk_mae"])
                    elif k == "sf_dir":
                        acc["top_sf"].append(m["topk_mae"])
                    elif k == "cs_dir":
                        acc["top_cs"].append(m["topk_mae"])

            m_ind = float(np.mean(acc["ind"]))
            d = {k: float(np.mean(acc[k])) - m_ind for k in ("s99", "shr_only", "sf_dir", "p17_full", "cs_dir", "cs_full", "hyb_p18")}
            for k in totals:
                if d[k] < 0.0:
                    totals[k] += 1
            if d["sf_dir"] < 0.0:
                sf_dir_helps += 1
            if d["cs_dir"] < 0.0:
                cs_dir_helps += 1
            top_sf = float(np.mean(acc["top_sf"])) - float(np.mean(acc["top_ind"]))
            top_cs = float(np.mean(acc["top_cs"])) - float(np.mean(acc["top_ind"]))
            label = f"{study}:{pop}/{arm}"
            print(
                f"{label:<28} | {d['s99']:+9.6f} | {d['shr_only']:+9.6f} | {d['sf_dir']:+9.6f} | "
                f"{d['p17_full']:+9.6f} | {d['cs_dir']:+9.6f} | {d['cs_full']:+9.6f} | {d['hyb_p18']:+9.6f} | "
                f"{top_sf:+12.6f} | {top_cs:+12.6f}"
            )

    print("-" * len(header))
    print(f"Beat independent (out of {n_groups}): " + ", ".join(f"{k}={v}/{n_groups}" for k, v in totals.items()))
    print(f"Pure gene-specific direction (beta=0) beats independent: SpatialFormer={sf_dir_helps}/{n_groups}, CytoSig_P16={cs_dir_helps}/{n_groups}")


if __name__ == "__main__":
    main()

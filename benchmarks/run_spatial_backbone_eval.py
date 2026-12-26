"""Phase 17: Strictly zero-leakage external calibration (GSE228094) and 4-benchmark evaluation
for SpatialBackboneOperator (SpatialFormer inside equilibrium_etd + OOD-gated harness).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frozen_replay import SEED, design, matrix
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from benchmarks.validate_partner_specificity import GSE228094_ARMS, load_gse228094_log_cpm
from simulator.spatial_backbone import (
    SpatialBackboneConfig,
    SpatialBackboneOperator,
    SpatialBackbonePriors,
)


def _load_pair_cache(cache_npz: Path) -> tuple[list[str], dict[tuple[str, str], tuple[np.ndarray, float]]]:
    with np.load(cache_npz, allow_pickle=False) as d:
        genes = [str(g) for g in d["genes"]]
        recs = [str(x) for x in d["rec_digests"]]
        snds = [str(x) for x in d["snd_digests"]]
        deltas = np.asarray(d["deltas"], dtype=np.float64)
        colocs = np.asarray(d["coloc_probs"], dtype=np.float64)
    cache = {(r, s): (deltas[i], float(colocs[i])) for i, (r, s) in enumerate(zip(recs, snds))}
    return genes, cache


def calibrate_on_gse228094(
    counts_gz: Path,
    ens_json: Path,
    sf_cache_npz: Path,
    out_npz: Path,
    basal_attenuation: float = 0.017,
) -> dict:
    """Calibrate (spatial_alpha_cal, spatial_z_threshold) strictly on disjoint GSE228094."""
    ens = json.loads(ens_json.read_text(encoding="utf-8"))
    genes, data = load_gse228094_log_cpm(counts_gz, ens)
    c_genes, cache = _load_pair_cache(sf_cache_npz)
    assert genes == c_genes

    mean_arm = lambda a: np.mean([data[s] for s in GSE228094_ARMS[a]], axis=0)
    a0, m1, m2 = mean_arm("Acontrol"), mean_arm("M1control"), mean_arm("M2control")
    ord228 = np.random.default_rng(SEED).permutation(len(genes))
    adj_rec = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)

    def _eval_params(alpha: float, z_thr: float) -> dict[str, dict[str, float]]:
        priors = SpatialBackbonePriors(
            genes=tuple(genes),
            spatial_alpha_cal=alpha,
            spatial_z_threshold=z_thr,
            basal_attenuation=basal_attenuation,
            ood_coloc_min=0.35,
            ood_coloc_sigma=0.2,
            pair_cache=cache,
        )
        cfg = SpatialBackboneConfig(
            step_scale=alpha,
            z_threshold=z_thr,
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
        )
        op = SpatialBackboneOperator(priors, cfg)

        def _sim(own: np.ndarray, partner: np.ndarray) -> np.ndarray:
            return op.rollout(
                np.stack([own, partner]), adj_rec, n_steps=1, dt=1.0,
                homeostatic_targets=np.stack([own, partner]), relaxation_rate=1.0,
            )[0]

        def _mae(pred: np.ndarray, arm: str) -> float:
            return float(np.mean([np.mean(np.abs(pred - data[s])) for s in GSE228094_ARMS[arm]]))

        pa1, pa2 = _sim(a0, m1), _sim(a0, m2)
        pm1, pm2 = _sim(m1, a0), _sim(m2, a0)
        return {
            "ACoM1": {"cand": _mae(pa1, "ACoM1"), "perm": _mae(_sim(a0, m1[ord228]), "ACoM1"), "swap": _mae(pa2, "ACoM1"), "indep": _mae(a0, "ACoM1"), "s99": _mae(0.99 * a0, "ACoM1")},
            "ACoM2": {"cand": _mae(pa2, "ACoM2"), "perm": _mae(_sim(a0, m2[ord228]), "ACoM2"), "swap": _mae(pa1, "ACoM2"), "indep": _mae(a0, "ACoM2"), "s99": _mae(0.99 * a0, "ACoM2")},
            "M1CoA": {"cand": _mae(pm1, "M1CoA"), "perm": _mae(_sim(m1, a0[ord228]), "M1CoA"), "indep": _mae(m1, "M1CoA"), "s99": _mae(0.99 * m1, "M1CoA")},
            "M2CoA": {"cand": _mae(pm2, "M2CoA"), "perm": _mae(_sim(m2, a0[ord228]), "M2CoA"), "indep": _mae(m2, "M2CoA"), "s99": _mae(0.99 * m2, "M2CoA")},
        }

    # Inner-cal on ACoM1 + M1CoA
    best_score = float("inf")
    best_a, best_z = 0.0, 1.5
    for a_cand in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
        for z_cand in (1.0, 1.5, 2.0, 2.5):
            r = _eval_params(a_cand, z_cand)
            sc = 0.5 * (r["ACoM1"]["cand"] + r["M1CoA"]["cand"])
            if sc < best_score:
                best_score = sc
                best_a, best_z = a_cand, z_cand

    final_res = _eval_params(best_a, best_z)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        spatial_alpha_cal=np.float64(best_a),
        spatial_z_threshold=np.float64(best_z),
        basal_attenuation=np.float64(basal_attenuation),
        ood_coloc_min=np.float64(0.35),
        ood_coloc_sigma=np.float64(0.2),
    )
    return {
        "calibrated_alpha": best_a,
        "calibrated_z_threshold": best_z,
        "basal_attenuation": basal_attenuation,
        "gse228094_arms": final_res,
    }


def eval_benchmark(study: str, init_p: Path, out_p: Path, sheet_p: Path, sf_cache_npz: Path, cal_npz: Path) -> dict:
    HOURS = {"GSE264477": 12, "GSE168405": 96, "GSE359667": 24, "GSE264276": 168}
    rows = design(study, sheet_p)
    pops = STUDY_CONFIG[study]["populations"]
    inputs = [r for r in rows if r["role"] == "initial"]
    outputs = [r for r in rows if r["role"] == "outcome"]
    genes, init_data = matrix(init_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in inputs])
    o_genes, truth = matrix(out_p, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in outputs])
    assert genes == o_genes

    c_genes, cache = _load_pair_cache(sf_cache_npz)
    assert genes == c_genes
    priors = SpatialBackbonePriors.from_npz(genes, cal_npz, pair_cache=cache)
    cfg = SpatialBackboneConfig(
        step_scale=priors.spatial_alpha_cal,
        z_threshold=priors.spatial_z_threshold,
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
    )
    op = SpatialBackboneOperator(priors, cfg)
    order = np.random.default_rng(SEED).permutation(len(genes))
    adj_rec = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)

    profiles, sender_ids = {}, {}
    for r in outputs:
        for pop in pops:
            key = (r["arm"], r["patient"], pop)
            if key in profiles:
                continue
            source = [i for i in inputs if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
            pool = [init_data[i["sample_id"]] for i in source]
            sender_ids[key] = tuple(i["sample_id"] for i in source if i["patient"] == r["patient"])
            start = [init_data[sid] for sid in sender_ids[key]]
            profiles[key] = (np.mean(start, axis=0), np.median(pool, axis=0), np.mean(pool, axis=0))

    groups: dict[tuple[str, str, int], list[dict[str, float]]] = {}
    for r in outputs:
        arm, donor, pop = r["arm"], r["patient"], r["population"]
        partner = pops[1 - pops.index(pop)]
        hrs = int(r["time_hours"])
        if study == "GSE264477" and hrs != 12:
            continue
        t = hrs / HOURS[study]
        own, center, pooled = profiles[arm, donor, pop]
        other = profiles[arm, donor, partner]
        base = center + np.exp(-t) * (own - center)

        def _sim(partner_prof, perm=False):
            p_vec = partner_prof[0][order] if perm else partner_prof[0]
            return op.rollout(
                np.stack([own, p_vec]), adj_rec, n_steps=1, dt=t,
                homeostatic_targets=np.stack([center, partner_prof[1]]), relaxation_rate=1.0,
            )[0]

        y = truth[r["sample_id"]]
        m = {
            "candidate": float(np.mean(np.abs(_sim(other, perm=False) - y))),
            "sender_permutation": float(np.mean(np.abs(_sim(other, perm=True) - y))),
            "independent": float(np.mean(np.abs(base - y))),
            "scale99": float(np.mean(np.abs(0.99 * base - y))),
            "pooled": float(np.mean(np.abs(pooled - y))),
            "direct": float(np.mean(np.abs(((own + other[0]) / 2.0) - y))),
        }
        alternatives = sorted(
            k for k in profiles if k[2] == partner and sender_ids[k] != sender_ids[arm, donor, partner]
        )
        if alternatives:
            new = next((k for k in alternatives if k > (arm, donor, partner)), alternatives[0])
            m["partner_swap"] = float(np.mean(np.abs(_sim(profiles[new], perm=False) - y)))
        groups.setdefault((pop, arm, hrs), []).append(m)

    summary = []
    for (pop, arm, hrs), items in sorted(groups.items()):
        means = {k: float(np.mean([it[k] for it in items])) for k in items[0]}
        ctrls = {k: v for k, v in means.items() if k != "candidate"}
        best_c = min(ctrls, key=ctrls.get)
        summary.append({
            "population": pop,
            "arm": arm,
            "hours": hrs,
            "best_control": best_c,
            "delta": means["candidate"] - ctrls[best_c],
            "mean_mae": means,
        })
    return {"study": study, "groups": summary}


def main() -> None:
    scratch = Path((os.environ.get("CELLDUOREPLAY_SCRATCH_DIR") or os.environ.get("CELL_REPLAY_SCRATCH_DIR", str(REPO_ROOT / "benchmarks/data/phase17_scratch"))))
    sf_dir = scratch / "phase17_sf_caches"
    cal_npz = sf_dir / "spatial_backbone_phase17.npz"

    cal_res = calibrate_on_gse228094(
        scratch / "GSE228094" / "GSE228094_counts.STAR.HUMAN.txt.gz",
        scratch / "GSE228094" / "ens_to_sym.json",
        sf_dir / "GSE228094.sf_cache.npz",
        cal_npz,
    )
    print("=== EXTERNAL CALIBRATION (GSE228094) ===")
    print(json.dumps(cal_res, indent=2))

    data = Path((os.environ.get("CELLDUOREPLAY_DATA_DIR") or os.environ.get("CELL_REPLAY_DATA_DIR", str(REPO_ROOT / "benchmarks/data/benchmarks"))))
    g264 = Path((os.environ.get("CELLDUOREPLAY_GSE264276_DIR") or os.environ.get("CELL_REPLAY_GSE264276_DIR", str(data / "GSE264276"))))
    specs = [
        ("GSE264477", data / "GSE264477" / "initial.tsv", data / "GSE264477" / "outcome.tsv", REPO_ROOT / "benchmarks" / "GSE264477.samples.tsv"),
        ("GSE168405", data / "GSE168405" / "initial.tsv", data / "GSE168405" / "outcome.tsv", data / "GSE168405" / "samples.tsv"),
        ("GSE359667", data / "GSE359667" / "initial.tsv", data / "GSE359667" / "outcome.tsv", data / "GSE359667" / "samples.tsv"),
        ("GSE264276", g264 / "initial.tsv", g264 / "outcome.tsv", g264 / "samples.tsv"),
    ]
    tot_full = tot_s99 = tot_perm = tot_ind = tot_n = 0
    for study, init_p, out_p, sheet_p in specs:
        res = eval_benchmark(study, init_p, out_p, sheet_p, sf_dir / f"{study}.sf_cache.npz", cal_npz)
        print(f"\n=== {study} (SpatialFormer + equilibrium_etd) ===")
        for g in res["groups"]:
            tot_n += 1
            m = g["mean_mae"]
            c = m["candidate"]
            tot_full += int(g["delta"] < 0)
            tot_s99 += int(c < m["scale99"])
            tot_perm += int(c < m["sender_permutation"])
            tot_ind += int(c < m["independent"])
            sw = f" swap={c - m['partner_swap']:+.6f}" if "partner_swap" in m else ""
            print(
                f"  {g['population']:10s} {g['arm']:10s} {g['hours']:3d}h | cand={c:.6f} "
                f"best={g['best_control']:18s} delta={g['delta']:+.6f} | "
                f"vs_s99={c - m['scale99']:+.6f} vs_perm={c - m['sender_permutation']:+.6f}{sw}"
            )
    print(f"\nTOTAL PRIMARY ({tot_n}): full_gate={tot_full}/{tot_n}, vs_scale99={tot_s99}/{tot_n}, vs_sender_perm={tot_perm}/{tot_n}, vs_independent={tot_ind}/{tot_n}")


if __name__ == "__main__":
    main()

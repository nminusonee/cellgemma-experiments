"""Phase 17: Modal T4 SpatialFormer inference for external calibration (GSE228094) and t=0 benchmark pairs.

Strictly zero-leakage:
  - External calibration uses ONLY disjoint GSE228094 (ACoM1/M1CoA inner-cal, ACoM2/M2CoA outer-confirm).
  - Benchmark inference reads ONLY initial.tsv and samples.tsv (t=0 profiles); outcome.tsv is NEVER read.
  - Computes heterotypic-minus-autocrine MLM log-prob shifts + co-localization probabilities for
    real, partner_swap, and PermutedSender (SEED=1729) pairs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frozen_replay import SEED, design, matrix
from benchmarks.run_cytosig_replay import STUDY_CONFIG
from benchmarks.validate_partner_specificity import GSE228094_ARMS, load_gse228094_log_cpm
from modal_apps.cellduoreplay_worker import app, infer_spatialformer_deltas
from simulator.spatial_backbone import _vec_digest


def _collect_study_t0_pairs(study: str, initial_path: Path, sheet_path: Path) -> tuple[list[str], dict[str, list[float]], list[tuple[str, str]], dict[str, np.ndarray]]:
    """Extract t=0 profiles and all (rec, snd) pairs needed for candidate, partner_swap, and PermutedSender."""
    rows = design(study, sheet_path)
    pops = STUDY_CONFIG[study]["populations"]
    inputs = [r for r in rows if r["role"] == "initial"]
    outputs = [r for r in rows if r["role"] == "outcome"]
    genes, data = matrix(initial_path, STUDY_CONFIG[study]["units"], [r["sample_id"] for r in inputs])

    profiles: dict[tuple[str, str, str], np.ndarray] = {}
    sender_ids: dict[tuple[str, str, str], tuple[str, ...]] = {}
    for r in outputs:
        for pop in pops:
            key = (r["arm"], r["patient"], pop)
            if key in profiles:
                continue
            source = [i for i in inputs if i["population"] == pop and i["arm"] in (r["arm"], "shared")]
            sender_ids[key] = tuple(i["sample_id"] for i in source if i["patient"] == r["patient"])
            start = [data[sid] for sid in sender_ids[key]]
            profiles[key] = np.mean(start, axis=0)

    order = np.random.default_rng(SEED).permutation(len(genes))
    vec_map: dict[str, np.ndarray] = {}
    directed_pairs: set[tuple[str, str]] = set()

    def _reg(name: str, vec: np.ndarray) -> str:
        vec_map[name] = vec
        return name

    for r in outputs:
        arm, donor, pop = r["arm"], r["patient"], r["population"]
        partner = pops[1 - pops.index(pop)]
        rec_name = _reg(f"{arm}|{donor}|{pop}", profiles[arm, donor, pop])
        snd_vec = profiles[arm, donor, partner]
        snd_name = _reg(f"{arm}|{donor}|{partner}", snd_vec)
        perm_name = _reg(f"{arm}|{donor}|{partner}|PERM", snd_vec[order])
        directed_pairs.add((rec_name, snd_name))
        directed_pairs.add((rec_name, perm_name))

        alternatives = sorted(
            k for k in profiles if k[2] == partner and sender_ids[k] != sender_ids[arm, donor, partner]
        )
        if alternatives:
            new = next((k for k in alternatives if k > (arm, donor, partner)), alternatives[0])
            swap_name = _reg(f"{new[0]}|{new[1]}|{new[2]}", profiles[new])
            directed_pairs.add((rec_name, swap_name))

    prof_lists = {k: v.astype(float).tolist() for k, v in vec_map.items()}
    return genes, prof_lists, sorted(directed_pairs), vec_map


def _save_pair_cache(out_npz: Path, genes: list[str], vec_map: dict[str, np.ndarray], res: dict) -> None:
    keys_rec: list[str] = []
    keys_snd: list[str] = []
    deltas: list[np.ndarray] = []
    colocs: list[float] = []
    h_autos: list[np.ndarray] = []
    delta_hs: list[np.ndarray] = []
    has_emb = True
    for pair_key, entry in res["pairs"].items():
        rec_id, snd_id = pair_key.split("<-", 1)
        keys_rec.append(_vec_digest(vec_map[rec_id]))
        keys_snd.append(_vec_digest(vec_map[snd_id]))
        deltas.append(np.asarray(entry["delta_z"], dtype=np.float32))
        colocs.append(float(entry["het_pair_prob"]))
        if "h_auto" in entry and "delta_h" in entry:
            h_autos.append(np.asarray(entry["h_auto"], dtype=np.float32))
            delta_hs.append(np.asarray(entry["delta_h"], dtype=np.float32))
        else:
            has_emb = False
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        genes=np.asarray(genes),
        rec_digests=np.asarray(keys_rec),
        snd_digests=np.asarray(keys_snd),
        deltas=np.stack(deltas, axis=0),
        coloc_probs=np.asarray(colocs, dtype=np.float64),
    )
    if has_emb and h_autos:
        payload["h_auto"] = np.stack(h_autos, axis=0)
        payload["delta_h"] = np.stack(delta_hs, axis=0)
    np.savez_compressed(out_npz, **payload)


@app.local_entrypoint(name="run_phase17")
def run_phase17(
    gse228094_counts: str,
    ens_to_sym_json: str,
    data_root: str,
    gse264276_dir: str,
    out_dir: str,
) -> None:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. External GSE228094 (disjoint co-culture for calibration)
    ens = json.loads(Path(ens_to_sym_json).read_text(encoding="utf-8"))
    g228_genes, g228_data = load_gse228094_log_cpm(Path(gse228094_counts), ens)
    mean_arm = lambda a: np.mean([g228_data[s] for s in GSE228094_ARMS[a]], axis=0)
    a0, m1, m2 = mean_arm("Acontrol"), mean_arm("M1control"), mean_arm("M2control")
    ord228 = np.random.default_rng(SEED).permutation(len(g228_genes))
    g228_vecs = {
        "A0": a0, "M1": m1, "M2": m2,
        "A0_PERM": a0[ord228], "M1_PERM": m1[ord228], "M2_PERM": m2[ord228],
    }
    g228_pairs = [
        ("A0", "M1"), ("A0", "M2"), ("A0", "M1_PERM"), ("A0", "M2_PERM"),
        ("M1", "A0"), ("M1", "A0_PERM"), ("M2", "A0"), ("M2", "A0_PERM"),
    ]
    print(f"[Modal T4] Spawning SpatialFormer on external GSE228094 ({len(g228_pairs)} pairs) + 4 t=0 benchmarks in parallel...")
    jobs = [
        (
            "GSE228094",
            g228_genes,
            g228_vecs,
            infer_spatialformer_deltas.spawn(
                gene_names=g228_genes,
                profiles={k: v.astype(float).tolist() for k, v in g228_vecs.items()},
                directed_pairs=g228_pairs,
                tissue="Colon",
                condition="Disease",
            ),
        )
    ]

    # 2. Benchmark t=0 profiles ONLY (strictly zero-leakage: initial.tsv + samples.tsv)
    droot = Path(data_root)
    g264 = Path(gse264276_dir)
    specs = [
        ("GSE264477", droot / "GSE264477" / "initial.tsv", REPO_ROOT / "benchmarks" / "GSE264477.samples.tsv"),
        ("GSE168405", droot / "GSE168405" / "initial.tsv", droot / "GSE168405" / "samples.tsv"),
        ("GSE359667", droot / "GSE359667" / "initial.tsv", droot / "GSE359667" / "samples.tsv"),
        ("GSE264276", g264 / "initial.tsv", g264 / "samples.tsv"),
    ]
    for study, init_p, sheet_p in specs:
        genes, prof_lists, pairs, vec_map = _collect_study_t0_pairs(study, init_p, sheet_p)
        print(f"  Spawned {study} t=0 ({len(pairs)} pairs)")
        jobs.append(
            (
                study,
                genes,
                vec_map,
                infer_spatialformer_deltas.spawn(
                    gene_names=genes,
                    profiles=prof_lists,
                    directed_pairs=pairs,
                    tissue="Colon",
                    condition="Disease",
                ),
            )
        )

    for study, genes, vec_map, call in jobs:
        res = call.get()
        _save_pair_cache(out_p / f"{study}.sf_cache.npz", genes, vec_map, res)
        probs = {k: round(float(v["het_pair_prob"]), 3) for k, v in res["pairs"].items()}
        print(f"  [DONE] {study}: matched={res['matched_vocab_genes']} pair_probs={probs}")


@app.local_entrypoint(name="run_phase18_extract")
def run_phase18_extract(
    corpus_dir: str,
    data_root: str,
    gse264276_dir: str,
    out_dir: str,
) -> None:
    """Phase 18: Extract SpatialFormer deltas + receiver hidden states (h_auto, delta_h) on Modal T4.

    Runs on all disjoint external co-culture studies in corpus_dir plus t=0 initial.tsv profiles
    of the 4 benchmark studies (strictly zero-leakage: outcome.tsv is never read).
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    c_dir = Path(corpus_dir)
    corpus_npz = c_dir / "external_coculture_phase18.npz"
    with np.load(corpus_npz, allow_pickle=False) as d:
        c_genes = [str(g) for g in d["genes"]]
        x_recv_all = np.asarray(d["x_recv_t0"], dtype=np.float64)
        x_snd_all = np.asarray(d["x_snd_t0"], dtype=np.float64)
        study_ids = [str(s) for s in d["study_id"]]
        sample_ids = [str(s) for s in d["sample_id"]]

    jobs = []
    # 1. Disjoint external co-culture studies (grouped by study_id)
    order_c = np.random.default_rng(SEED).permutation(len(c_genes))
    for acc in sorted(set(study_ids)):
        idxs = [i for i, s in enumerate(study_ids) if s == acc]
        vec_map: dict[str, np.ndarray] = {}
        directed_pairs: set[tuple[str, str]] = set()
        for i in idxs:
            sid = sample_ids[i]
            rk = f"{sid}|RECV"
            sk = f"{sid}|SND"
            pk = f"{sid}|SND_PERM"
            vec_map[rk] = x_recv_all[i]
            vec_map[sk] = x_snd_all[i]
            vec_map[pk] = x_snd_all[i][order_c]
            directed_pairs.add((rk, sk))
            directed_pairs.add((rk, pk))
        print(f"  [External] Spawning {acc} ({len(directed_pairs)} pairs, {len(c_genes)} genes)")
        jobs.append(
            (
                acc,
                c_genes,
                vec_map,
                infer_spatialformer_deltas.spawn(
                    gene_names=c_genes,
                    profiles={k: v.astype(float).tolist() for k, v in vec_map.items()},
                    directed_pairs=sorted(directed_pairs),
                    tissue="Colon",
                    condition="Disease",
                    return_embeddings=True,
                ),
            )
        )

    # 2. Benchmark t=0 profiles ONLY (strictly zero-leakage)
    droot = Path(data_root)
    g264 = Path(gse264276_dir)
    specs = [
        ("GSE264477", droot / "GSE264477" / "initial.tsv", REPO_ROOT / "benchmarks" / "GSE264477.samples.tsv"),
        ("GSE168405", droot / "GSE168405" / "initial.tsv", droot / "GSE168405" / "samples.tsv"),
        ("GSE359667", droot / "GSE359667" / "initial.tsv", droot / "GSE359667" / "samples.tsv"),
        ("GSE264276", g264 / "initial.tsv", g264 / "samples.tsv"),
    ]
    for study, init_p, sheet_p in specs:
        genes, prof_lists, pairs, vec_map = _collect_study_t0_pairs(study, init_p, sheet_p)
        print(f"  [Benchmark t=0] Spawning {study} ({len(pairs)} pairs, {len(genes)} genes)")
        jobs.append(
            (
                study,
                genes,
                vec_map,
                infer_spatialformer_deltas.spawn(
                    gene_names=genes,
                    profiles=prof_lists,
                    directed_pairs=pairs,
                    tissue="Colon",
                    condition="Disease",
                    return_embeddings=True,
                ),
            )
        )

    for study, genes, vec_map, call in jobs:
        res = call.get()
        _save_pair_cache(out_p / f"{study}.sf_cache.npz", genes, vec_map, res)
        print(
            f"  [DONE] {study}: matched={res['matched_vocab_genes']} "
            f"emb_dim={res.get('embedding_dim', 0)} pairs={len(res['pairs'])}"
        )

"""Phase 18: Tamper-evident frozen replay evaluation for standalone SpatialFormer head & Hybrid."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frozen_replay import freeze, score


def main() -> None:
    data_dir = Path((os.environ.get("CELLDUOREPLAY_DATA_DIR") or os.environ.get("CELL_REPLAY_DATA_DIR", str(REPO_ROOT / "benchmarks/data/benchmarks"))))
    g264_dir = Path((os.environ.get("CELLDUOREPLAY_GSE264276_DIR") or os.environ.get("CELL_REPLAY_GSE264276_DIR", str(data_dir / "GSE264276"))))
    priors_dir = Path((os.environ.get("CELLDUOREPLAY_PRIORS_DIR") or os.environ.get("CELL_REPLAY_PRIORS_DIR", str(REPO_ROOT / "benchmarks/data/priors"))))
    p16_dir = Path((os.environ.get("CELLDUOREPLAY_P16_DIR") or os.environ.get("CELL_REPLAY_P16_DIR", str(REPO_ROOT / "benchmarks/data/phase16_artifacts"))))
    sf_cache = REPO_ROOT / "benchmarks/data/phase18_sf_cache"
    sp_bundle = REPO_ROOT / "benchmarks/data/phase18_head/spatial_head_phase18.npz"

    specs = [
        ("GSE264477", data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", p16_dir / "neural_response_phase16_human.npz", priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", g264_dir / "initial.tsv", g264_dir / "samples.tsv", g264_dir / "outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    summary_out = {}
    for mode in ("standalone", "hybrid"):
        full_wins = s99_wins = sp_wins = ind_wins = total = 0
        arch_ok = True
        per_study = {}
        print(f"\n=== PHASE 18 FROZEN REPLAY: {mode.upper()} ===")
        with tempfile.TemporaryDirectory() as td:
            for study, init_p, sheet_p, out_p, cal_npz, lr_p, contact_p in specs:
                b = Path(td) / f"{study}_{mode}.npz"
                kw = dict(
                    spatial_bundle=sp_bundle,
                    spatial_cache=sf_cache / f"{study}.sf_cache.npz",
                    dynamics_mode="equilibrium_etd",
                )
                if mode == "hybrid":
                    kw.update(calibrated_npz=cal_npz, lr=lr_p, contact=contact_p, normalize_scale=True)
                pin = freeze(study, init_p, sheet_p, b, **kw)
                res = score(b, pin, out_p)
                if res["archive_match"] is False:
                    arch_ok = False
                prim = [g for g in res["groups"] if g["primary"]]
                st_s99 = st_sp = st_ind = 0
                for g in prim:
                    total += 1
                    m = g["mean_mae"]
                    c = m["candidate"]
                    if g["delta"] < 0:
                        full_wins += 1
                    if c < m["scale99"]:
                        s99_wins += 1
                        st_s99 += 1
                    if c < m["sender_permutation"]:
                        sp_wins += 1
                        st_sp += 1
                    if c < m["independent"]:
                        ind_wins += 1
                        st_ind += 1
                per_study[study] = {
                    "bundle_sha256": pin,
                    "wins": res["wins"],
                    "primary_groups": res["primary_groups"],
                    "vs_scale99": st_s99,
                    "vs_sender_permutation": st_sp,
                    "vs_independent": st_ind,
                    "archive_match": res["archive_match"],
                    "development_follow_up": res["development_follow_up"],
                }
                print(
                    f"  {study}: full={res['wins']}/{res['primary_groups']} "
                    f"scale99={st_s99}/{res['primary_groups']} "
                    f"sender_perm={st_sp}/{res['primary_groups']} "
                    f"indep={st_ind}/{res['primary_groups']} "
                    f"archive_match={res['archive_match']}"
                )
        gate_pass = arch_ok and full_wins > 3 and s99_wins >= 9 and sp_wins >= 9
        summary_out[mode] = {
            "full_gate": f"{full_wins}/{total}",
            "vs_scale99": f"{s99_wins}/{total}",
            "vs_sender_permutation": f"{sp_wins}/{total}",
            "vs_independent": f"{ind_wins}/{total}",
            "archive_ok": arch_ok,
            "gate18_pass": gate_pass,
            "studies": per_study,
        }
        print(
            f"SUMMARY [{mode}]: full_gate={full_wins}/{total}, vs_scale99={s99_wins}/{total}, "
            f"vs_sender_perm={sp_wins}/{total}, vs_independent={ind_wins}/{total}, "
            f"archive_ok={arch_ok}, GATE_18={'GO' if gate_pass else 'NO-GO'}"
        )

    out_json = REPO_ROOT / "benchmarks/data/phase18_head/phase18_frozen_eval.json"
    out_json.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

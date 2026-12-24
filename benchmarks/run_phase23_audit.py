"""Phase 23.3: Post-lock non-regression audit of Phase 23 ligand-induction arms
(`23a_cytokine_dict`, `23b_nichenet_v2`) alongside `edge_context_p20` and `22b_omnipath_grn`
on the 4 Phase 20 benchmark studies (`archive_ok=True`).

Strictly a post-lock audit (PHASE23_PREREG.md was committed BEFORE running this script).
Writes to `benchmarks/data/phase23_audit/phase23_eval.json` (never clobbers prior outputs).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frozen_replay import freeze, score


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--g264-dir", type=Path, required=True)
    ap.add_argument("--priors-dir", type=Path, required=True)
    ap.add_argument("--p16-dir", type=Path, required=True)
    ap.add_argument(
        "--p23-priors-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks/data/phase23_priors",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "benchmarks/data/phase23_audit/phase23_eval.json",
    )
    args = ap.parse_args()

    data_dir = args.data_dir
    g264_dir = args.g264_dir
    priors_dir = args.priors_dir
    p16_dir = args.p16_dir
    p23_dir = args.p23_priors_dir

    specs = [
        ("GSE264477", "mouse", data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", data_dir / "GSE264477/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", "human", data_dir / "GSE168405/initial.tsv", data_dir / "GSE168405/samples.tsv", data_dir / "GSE168405/outcome.tsv", p16_dir / "neural_response_phase16_human.npz", priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", "mouse", data_dir / "GSE359667/initial.tsv", data_dir / "GSE359667/samples.tsv", data_dir / "GSE359667/outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", "mouse", g264_dir / "initial.tsv", g264_dir / "samples.tsv", g264_dir / "outcome.tsv", p16_dir / "neural_response_phase16_mouse.npz", priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    # (label, ligand_induction_mode, source_kind)
    arms = (
        ("edge_context_p20", "none", "none"),
        ("p22b_omnipath_grn", "omnipath_grn_ligands", "omni"),
        ("p23a_cytokine_dict", "cytokine_dict_ligands", "23a"),
        ("p23b_nichenet_v2", "nichenet_v2_ligands", "23b"),
    )

    summary = {}
    for label, lig_mode, src_kind in arms:
        cal_ind = cal_s99 = sp_full = sp_t500 = ind_t500 = sw_full = sw_t500 = sw_tot = tot = 0
        arch_ok = True
        per_study = {}
        print(f"\n=== PHASE 23 AUDIT: {label.upper()} (ligand_induction_mode={lig_mode}) ===", flush=True)
        with tempfile.TemporaryDirectory() as td:
            for study, sp, init_p, sheet_p, out_p, cal_npz, lr_p, contact_p in specs:
                b = Path(td) / f"{study}_{label}.npz"
                sig_p = priors_dir / f"omnipath_sig_{sp}.tsv" if src_kind == "omni" else None
                grn_p = priors_dir / f"omnipath_grn_{sp}.tsv" if src_kind == "omni" else None
                lig_npz = None
                if src_kind == "23a":
                    lig_npz = p23_dir / f"ligand_induction_23a_cytokine_dict_{sp}.npz"
                elif src_kind == "23b":
                    lig_npz = p23_dir / f"ligand_induction_23b_nichenet_v2_{sp}.npz"

                pin = freeze(
                    study, init_p, sheet_p, b,
                    calibrated_npz=cal_npz, lr=lr_p, contact=contact_p,
                    dynamics_mode="equilibrium_etd", normalize_scale=True,
                    use_edge_context=True,
                    omnipath_sig=sig_p, omnipath_grn=grn_p,
                    ligand_induction_npz=lig_npz,
                    ligand_induction_mode=lig_mode,
                )
                res = score(b, pin, out_p)
                if res["archive_match"] is False:
                    arch_ok = False
                cf = res["calibration_floor"]
                sg = res["specificity_gate"]
                tot += cf["primary_groups"]
                cal_ind += cf["vs_independent"]
                cal_s99 += cf["vs_scale99"]
                sp_full += sg["vs_sender_permutation_full"]
                sp_t500 += sg["vs_sender_permutation_top500"]
                ind_t500 += sg["vs_independent_top500"]
                sw_full += sg["vs_partner_swap_full"]
                sw_t500 += sg["vs_partner_swap_top500"]
                sw_tot += sg["partner_swap_groups"]
                per_study[study] = {
                    "bundle_sha256": pin,
                    "archive_match": res["archive_match"],
                    "calibration_floor": cf,
                    "specificity_gate": sg,
                    "direct_minus_transwell": res.get("direct_minus_transwell", {}),
                }
                ct_str = ""
                if res.get("direct_minus_transwell"):
                    ct_str = " | contrast=" + ",".join(
                        f"{k}:{v['mae'] - v['null_mae']:+.6f}" for k, v in res["direct_minus_transwell"].items()
                    )
                print(
                    f"  {study}: [CAL] ind={cf['vs_independent']}/{cf['primary_groups']} s99={cf['vs_scale99']}/{cf['primary_groups']} | "
                    f"[SPEC] perm_full={sg['vs_sender_permutation_full']}/{sg['primary_groups']} "
                    f"perm_t500={sg['vs_sender_permutation_top500']}/{sg['primary_groups']} "
                    f"ind_t500={sg['vs_independent_top500']}/{sg['primary_groups']} "
                    f"swap_t500={sg['vs_partner_swap_top500']}/{sg['partner_swap_groups']} "
                    f"archive_match={res['archive_match']}{ct_str}",
                    flush=True,
                )
        summary[label] = {
            "ligand_induction_mode": lig_mode,
            "archive_ok": arch_ok,
            "calibration_floor": {"vs_independent": f"{cal_ind}/{tot}", "vs_scale99": f"{cal_s99}/{tot}"},
            "specificity_gate": {
                "vs_sender_permutation_full": f"{sp_full}/{tot}",
                "vs_sender_permutation_top500": f"{sp_t500}/{tot}",
                "vs_independent_top500": f"{ind_t500}/{tot}",
                "vs_partner_swap_full": f"{sw_full}/{sw_tot}",
                "vs_partner_swap_top500": f"{sw_t500}/{sw_tot}",
            },
            "studies": per_study,
        }
        print(
            f"SUMMARY [{label}]: [CAL] ind={cal_ind}/{tot}, s99={cal_s99}/{tot} | "
            f"[SPEC] perm_full={sp_full}/{tot}, perm_t500={sp_t500}/{tot}, "
            f"ind_t500={ind_t500}/{tot}, swap_t500={sw_t500}/{sw_tot} | archive_ok={arch_ok}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(f"\nSaved Phase 23 post-lock audit to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

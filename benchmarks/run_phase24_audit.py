"""Phase 24 (Option B): Build compact zero-fit mouse & human `.npz` priors for:
  - `fix2_23a_22b_sign_agree`: edges where experimental 23a and mechanistic 22b agree in sign
  - `fix1b_nn_purified_top5`: sign-purified NicheNet v2 (no +1.0 fallback) sparsified to top-5 per cytokine

Then run the 4-study Phase 20 post-lock frozen-replay audit (`archive_ok=True`) and save to
`benchmarks/data/phase24_audit/phase24_eval.json` (never clobbering Phase 20/22/23 outputs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.frozen_replay import freeze, score
from simulator.pairwise_cytosig import CytoSigPriors


def _build_phase24_priors(
    p16_dir: Path,
    priors_dir: Path,
    p23_dir: Path,
    out_priors_dir: Path,
) -> dict:
    out_priors_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {}

    for sp in ("mouse", "human"):
        cal_npz = p16_dir / f"neural_response_phase16_{sp}.npz"
        lr_p = priors_dir / f"omnipath_lr_{sp}.tsv"
        sig_p = priors_dir / f"omnipath_sig_{sp}.tsv"
        grn_p = priors_dir / f"omnipath_grn_{sp}.tsv"
        p23a_p = p23_dir / f"ligand_induction_23a_cytokine_dict_{sp}.npz"
        p23b_p = p23_dir / f"ligand_induction_23b_nichenet_v2_{sp}.npz"

        with np.load(cal_npz, allow_pickle=False) as z:
            base_genes = [str(g).strip() for g in z["genes"]]
        pr = CytoSigPriors.from_npz(
            base_genes, cal_npz, lr_p, omnipath_sig_path=sig_p, omnipath_grn_path=grn_p
        )
        lig_idx = pr.ligand_induction_gene_idx
        omni_mat = pr.ligand_induction_matrix
        assert lig_idx is not None and omni_mat is not None
        lig_syms = [pr.genes[int(i)].strip().upper() for i in lig_idx.tolist()]
        cytos = list(pr.cytokines)

        def _align(npz_p: Path) -> np.ndarray:
            with np.load(npz_p, allow_pickle=False) as d:
                sl = {str(g).strip().upper(): i for i, g in enumerate(d["ligand_symbols"])}
                sc = {str(c).strip(): j for j, c in enumerate(d["cytokines"])}
                sm = np.asarray(d["ligand_induction_matrix"], dtype=np.float64)
            out = np.zeros((len(lig_syms), len(cytos)), dtype=np.float64)
            for c_i, c_name in enumerate(cytos):
                j = sc.get(c_name)
                if j is None:
                    continue
                for pos, sym in enumerate(lig_syms):
                    i = sl.get(sym)
                    if i is not None:
                        out[pos, c_i] = sm[i, j]
            return out

        raw_23a = _align(p23a_p)
        raw_23b = _align(p23b_p)

        # Fix 2: 23a ∩ 22b sign-agreement intersection
        agree_mask = (np.abs(raw_23a) > 1e-12) & (np.abs(omni_mat) > 1e-12) & (np.sign(raw_23a) == np.sign(omni_mat))
        mat_fix2 = np.where(agree_mask, raw_23a, 0.0)

        # Fix 1b: Sign-purified NicheNet v2 (drop +1.0 fallback) + top-5 per cytokine
        signed_mask = (np.abs(omni_mat) > 1e-12) | (np.abs(raw_23a) > 1e-12)
        nn_pur = np.where(signed_mask, raw_23b, 0.0)
        mat_fix1b = np.zeros_like(nn_pur)
        for c_i in range(nn_pur.shape[1]):
            col = nn_pur[:, c_i]
            nz_i = np.where(np.abs(col) > 1e-12)[0]
            if nz_i.size > 0:
                keep_i = nz_i[np.argsort(-np.abs(col[nz_i]))[:5]]
                mat_fix1b[keep_i, c_i] = col[keep_i]

        manifest[sp] = {}
        for key, mat in (
            ("fix2_23a_22b_sign_agree", mat_fix2),
            ("fix1b_nn_purified_top5", mat_fix1b),
        ):
            dst = out_priors_dir / f"ligand_induction_{key}_{sp}.npz"
            np.savez_compressed(
                dst,
                ligand_symbols=np.asarray(lig_syms, dtype=str),
                cytokines=np.asarray(cytos, dtype=str),
                ligand_induction_matrix=mat.astype(np.float64),
            )
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            nz = np.abs(mat) > 1e-12
            info = {
                "path": str(dst.name),
                "sha256": sha,
                "shape": list(mat.shape),
                "nonzero_cols": int(np.any(nz, axis=0).sum()),
                "nonzero_entries": int(nz.sum()),
                "pos_entries": int((mat > 1e-12).sum()),
                "neg_entries": int((mat < -1e-12).sum()),
            }
            manifest[sp][key] = info
            print(
                f"[{sp:5s} {key:24s}] sha={sha[:12]}.. | cols={info['nonzero_cols']}/{len(cytos)} "
                f"| nz={info['nonzero_entries']} (+{info['pos_entries']}/-{info['neg_entries']})",
                flush=True,
            )

    (out_priors_dir / "phase24_priors_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8", newline="\n"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--g264-dir", type=Path, required=True)
    ap.add_argument("--priors-dir", type=Path, required=True)
    ap.add_argument("--p16-dir", type=Path, required=True)
    ap.add_argument("--p23-priors-dir", type=Path, default=REPO_ROOT / "benchmarks/data/phase23_priors")
    ap.add_argument("--p24-priors-dir", type=Path, default=REPO_ROOT / "benchmarks/data/phase24_priors")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/data/phase24_audit/phase24_eval.json")
    args = ap.parse_args()

    manifest = _build_phase24_priors(args.p16_dir, args.priors_dir, args.p23_priors_dir, args.p24_priors_dir)

    specs = [
        ("GSE264477", "mouse", args.data_dir / "GSE264477/initial.tsv", REPO_ROOT / "benchmarks/GSE264477.samples.tsv", args.data_dir / "GSE264477/outcome.tsv", args.p16_dir / "neural_response_phase16_mouse.npz", args.priors_dir / "omnipath_lr_mouse.tsv", None),
        ("GSE168405", "human", args.data_dir / "GSE168405/initial.tsv", args.data_dir / "GSE168405/samples.tsv", args.data_dir / "GSE168405/outcome.tsv", args.p16_dir / "neural_response_phase16_human.npz", args.priors_dir / "omnipath_lr_human.tsv", None),
        ("GSE359667", "mouse", args.data_dir / "GSE359667/initial.tsv", args.data_dir / "GSE359667/samples.tsv", args.data_dir / "GSE359667/outcome.tsv", args.p16_dir / "neural_response_phase16_mouse.npz", args.priors_dir / "omnipath_lr_mouse.tsv", args.priors_dir / "contact_tm_mouse.tsv"),
        ("GSE264276", "mouse", args.g264_dir / "initial.tsv", args.g264_dir / "samples.tsv", args.g264_dir / "outcome.tsv", args.p16_dir / "neural_response_phase16_mouse.npz", args.priors_dir / "omnipath_lr_mouse.tsv", None),
    ]

    arms = (
        ("fix2_23a_22b_sign_agree", "cytokine_dict_ligands"),
        ("fix1b_nn_purified_top5", "nichenet_v2_ligands"),
    )

    summary = {"priors_manifest": manifest, "arms": {}}
    for label, lig_mode in arms:
        cal_ind = cal_s99 = sp_full = sp_t500 = ind_t500 = sw_full = sw_t500 = sw_tot = tot = 0
        arch_ok = True
        per_study = {}
        print(f"\n=== PHASE 24 AUDIT: {label.upper()} (ligand_induction_mode={lig_mode}) ===", flush=True)
        with tempfile.TemporaryDirectory() as td:
            for study, sp, init_p, sheet_p, out_p, cal_npz, lr_p, contact_p in specs:
                b = Path(td) / f"{study}_{label}.npz"
                lig_npz = args.p24_priors_dir / f"ligand_induction_{label}_{sp}.npz"
                pin = freeze(
                    study, init_p, sheet_p, b,
                    calibrated_npz=cal_npz, lr=lr_p, contact=contact_p,
                    dynamics_mode="equilibrium_etd", normalize_scale=True,
                    use_edge_context=True,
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
        summary["arms"][label] = {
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
    print(f"\nSaved Phase 24 post-lock audit to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

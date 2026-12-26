"""Unit and end-to-end packaging tests for CellduoReplay v1 (Steps 27.4 & 28.5)."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from cellduoreplay.bundle import (
    BUNDLE_FORMAT_VERSION,
    build_v1_bundle,
    fetch_idempotent,
    load_progeny_from_bundle,
    load_v1_operator,
    sha256_file,
)
from cellduoreplay.cli import load_expression_profile, main as cli_main, run_triage
from simulator import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
    __version__,
    build_spatial_adjacency,
    simulate_tissue,
)


def _write_synthetic_v1_sources(tmp: Path) -> dict[str, Path]:
    """Create minimal synthetic p16, OmniPath L-R, synapse, and PROGENy source files."""
    genes = [
        "CD3D",
        "CD3E",
        "CD3G",
        "CD247",
        "B2M",
        "HLA-A",
        "HLA-B",
        "HLA-C",
        "TAPBP",
        "IFNG",
        "IFNGR1",
        "TNF",
        "TNFRSF1A",
        "GZMB",
        "STAT1",
        "CXCL10",
        "NFKBIA",
        "HOUSEKEEPING",
    ]
    cytokines = ["IFNG", "TNF"]
    g2i = {g: i for i, g in enumerate(genes)}
    resp = np.zeros((len(genes), len(cytokines)), dtype=np.float64)
    resp[g2i["STAT1"], 0] = 1.2
    resp[g2i["CXCL10"], 0] = 1.5
    resp[g2i["NFKBIA"], 1] = 1.1

    p16_npz = tmp / "p16_synth.npz"
    np.savez_compressed(
        p16_npz,
        genes=np.asarray(genes, dtype=str),
        cytokines=np.asarray(cytokines, dtype=str),
        response_matrix=resp,
        alpha_cal=np.asarray(0.25, dtype=np.float64),
        competition_power=np.asarray(1, dtype=np.int64),
        ligand_km=np.asarray([1.0, 1.0], dtype=np.float64),
        pathway_competence=np.ones((len(cytokines),), dtype=np.float64),
        gene_confidence=np.full((len(genes),), 0.5, dtype=np.float64),
        basal_attenuation=np.asarray(0.017, dtype=np.float64),
    )

    lr_tsv = tmp / "omnipath_lr_synth.tsv"
    lr_tsv.write_text(
        "source_genesymbol\ttarget_genesymbol\n"
        "IFNG\tIFNGR1\n"
        "TNF\tTNFRSF1A\n",
        encoding="utf-8",
    )

    syn_npz = tmp / "syn_synth.npz"
    syn_genes = ["IFNG", "TNF", "GZMB"]
    syn_w = np.asarray([0.7, 0.5, 0.50990195], dtype=np.float64)
    np.savez_compressed(
        syn_npz,
        genes=np.asarray(syn_genes, dtype=str),
        weights=syn_w,
        s_R=np.asarray(0.5, dtype=np.float64),
    )

    progeny_tsv = tmp / "progeny_synth.tsv"
    progeny_tsv.write_text(
        "genesymbol\tpathway\tweight\tp_value\n"
        "STAT1\tJAK-STAT\t2.5\t1e-6\n"
        "CXCL10\tJAK-STAT\t3.0\t1e-7\n"
        "NFKBIA\tNFkB\t2.2\t1e-5\n"
        "TNF\tNFkB\t1.8\t1e-4\n",
        encoding="utf-8",
    )
    return {
        "genes": genes,
        "p16_npz": p16_npz,
        "lr_tsv": lr_tsv,
        "syn_npz": syn_npz,
        "progeny_tsv": progeny_tsv,
    }


class TestV1Packaging(unittest.TestCase):
    def test_public_version_export(self) -> None:
        self.assertEqual(__version__, "1.0.0")

    def test_spatial_adjacency_kdtree_matches_dense_above_512(self) -> None:
        rng = np.random.default_rng(42)
        coords = rng.uniform(0.0, 10.0, size=(600, 2))
        radius = 1.15
        sigma = 0.6

        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)

        # Unnormalized Gaussian weights (n=600 triggers cKDTree path)
        adj_kd = build_spatial_adjacency(coords, radius=radius, sigma=sigma, row_normalize=False)
        mask = (~np.eye(600, dtype=bool)) & (dist <= radius)
        adj_dense = np.where(mask, np.exp(-0.5 * (dist / sigma) ** 2), 0.0)
        np.testing.assert_allclose(adj_kd, adj_dense, atol=1e-12, rtol=0.0)

        # Row-normalized Gaussian weights
        adj_kd_rn = build_spatial_adjacency(coords, radius=radius, sigma=sigma, row_normalize=True)
        rs = adj_dense.sum(axis=1, keepdims=True)
        adj_dense_rn = np.divide(adj_dense, rs, out=np.zeros_like(adj_dense), where=rs > 0.0)
        np.testing.assert_allclose(adj_kd_rn, adj_dense_rn, atol=1e-12, rtol=0.0)

    def test_simulate_tissue_forwards_edge_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _write_synthetic_v1_sources(Path(td))
            bundle = Path(td) / "cellduoreplay_v1_human.npz"
            build_v1_bundle(
                species="human",
                p16_npz=src["p16_npz"],
                omnipath_lr_tsv=src["lr_tsv"],
                synapse_npz=src["syn_npz"],
                progeny_tsv=src["progeny_tsv"],
                out_path=bundle,
                c_syn=10.0,
                gamma_syn=3,
            )
            genes = src["genes"]
            g2i = {g: i for i, g in enumerate(genes)}
            op, _, _ = load_v1_operator(genes, bundle)

            # 3 cells: [0]=T cell, [1]=cognate target, [2]=non-immune bystander
            x = np.zeros((3, len(genes)), dtype=np.float64)
            for g in ("CD3D", "CD3E", "CD3G", "CD247", "IFNGR1", "TNFRSF1A"):
                x[0, g2i[g]] = 3.0
            x[0, g2i["IFNG"]] = 1.0  # basal priming so synapse induction clears 0.5*RMS paracrine threshold
            for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "IFNGR1", "TNFRSF1A"):
                x[1, g2i[g]] = 3.5
                x[2, g2i[g]] = 3.5

            coords = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]], dtype=np.float64)
            labels = np.array([0, 1, 2], dtype=np.int32)
            ones3 = np.ones((3, 3), dtype=np.float64)
            ec_cog = EdgeContext(
                contact=ones3,
                soluble=ones3,
                cognate=np.array(
                    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
                ),
            )
            ec_zero = EdgeContext(contact=ones3, soluble=ones3, cognate=np.zeros((3, 3), dtype=np.float64))

            res_cog = simulate_tissue(
                op, x, coords, labels, radius=1.0, steps=4, dt=0.25, relaxation_rate=1.0, edge_context=ec_cog
            )
            res_zero = simulate_tissue(
                op, x, coords, labels, radius=1.0, steps=4, dt=0.25, relaxation_rate=1.0, edge_context=ec_zero
            )
            # Cognate T cell induces IFNG/GZMB; zero-cognate does not
            self.assertGreater(res_cog.trajectory[-1, 0, g2i["IFNG"]], res_zero.trajectory[-1, 0, g2i["IFNG"]] + 0.1)
            self.assertGreater(res_cog.trajectory[-1, 0, g2i["GZMB"]], res_zero.trajectory[-1, 0, g2i["GZMB"]] + 0.1)
            # Target cell receives secondary IFNG->STAT1/CXCL10 paracrine cascade
            self.assertGreater(res_cog.trajectory[-1, 1, g2i["CXCL10"]], res_zero.trajectory[-1, 1, g2i["CXCL10"]] + 1e-4)

    def test_single_file_bundle_exact_roundtrip_and_cli_triage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = _write_synthetic_v1_sources(root)
            bundle = root / "cellduoreplay_v1_human.npz"
            meta = build_v1_bundle(
                species="human",
                p16_npz=src["p16_npz"],
                omnipath_lr_tsv=src["lr_tsv"],
                synapse_npz=src["syn_npz"],
                progeny_tsv=src["progeny_tsv"],
                out_path=bundle,
                c_syn=10.0,
                gamma_syn=3,
            )
            self.assertEqual(meta["bundle_version"], BUNDLE_FORMAT_VERSION)
            self.assertEqual(meta["n_progeny_pathways"], 2)

            # Verify from_bundle matches from_npz + manual attach identically
            genes = src["genes"]
            g2i = {g: i for i, g in enumerate(genes)}
            pri_from_bundle = CytoSigPriors.from_bundle(genes, bundle)
            pri_from_npz = CytoSigPriors.from_npz(genes, src["p16_npz"], src["lr_tsv"])
            np.testing.assert_allclose(pri_from_bundle.response_matrix, pri_from_npz.response_matrix, atol=1e-12)
            self.assertEqual(pri_from_bundle.cytokine_lr_edges, pri_from_npz.cytokine_lr_edges)
            self.assertFalse(pri_from_bundle.synapse_use_gene_confidence)
            self.assertAlmostEqual(pri_from_bundle.synapse_tgt_floor, 0.25)

            progeny = load_progeny_from_bundle(bundle)
            self.assertIn("JAK-STAT", progeny)
            self.assertIn("NFkB", progeny)

            # Write effector & target CSVs (including a duplicate gene row to verify summing)
            eff_csv = root / "effector.csv"
            tgt_csv = root / "target.csv"
            eff_lines = ["gene,expr"]
            tgt_lines = ["gene,expr"]
            for g in genes:
                ev = 3.0 if g in ("CD3D", "CD3E", "CD3G", "CD247", "IFNGR1", "TNFRSF1A") else (1.5 if g == "IFNG" else 0.2)
                tv = 3.5 if g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "IFNGR1", "TNFRSF1A") else 0.1
                if g == "CD3D":
                    eff_lines.append("CD3D,1.5")
                    eff_lines.append("CD3D,1.5")
                else:
                    eff_lines.append(f"{g},{ev}")
                tgt_lines.append(f"{g},{tv}")
            eff_csv.write_text("\n".join(eff_lines) + "\n", encoding="utf-8")
            tgt_csv.write_text("\n".join(tgt_lines) + "\n", encoding="utf-8")

            # Verify duplicate summing
            prof_e = load_expression_profile(eff_csv)
            self.assertAlmostEqual(prof_e["CD3D"], 3.0)

            out_json = root / "triage_report.json"
            rc = cli_main(
                [
                    "triage",
                    "--bundle",
                    str(bundle),
                    "--effector-csv",
                    str(eff_csv),
                    "--target-csv",
                    str(tgt_csv),
                    "--alt-cognate",
                    "0.3",
                    "--out-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["safety"]["stability"]["contractive"])
            self.assertGreater(rep["safety"]["gating"]["effector_g_eff"], 0.5)
            self.assertEqual(rep["safety"]["gating"]["target_g_eff"], 0.0)
            self.assertGreater(rep["safety"]["gating"]["target_g_tgt"], 0.5)
            eff_top = [r["gene"] for r in rep["effector"]["q1_genes"]["top_up"]]
            self.assertIn("IFNG", eff_top)
            self.assertIn("GZMB", eff_top)
            tgt_top = [r["gene"] for r in rep["target"]["q1_genes"]["top_up"]]
            self.assertIn("CXCL10", tgt_top)
            self.assertIn("q3_contrast", rep)
            q3_top = [r["gene"] for r in rep["q3_contrast"]["effector_ddx_genes"]["top_up"]]
            self.assertIn("IFNG", q3_top)

            # Non-T-cell effector must produce exact zero synapse activation (g_eff == 0)
            non_t_prof = {g: (3.5 if g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP") else 0.0) for g in genes}
            rep_nt = run_triage(
                bundle_path=bundle,
                effector_profile=non_t_prof,
                target_profile=non_t_prof,
            )
            self.assertEqual(rep_nt["safety"]["gating"]["effector_g_eff"], 0.0)
            self.assertEqual(rep_nt["effector"]["q1_genes"]["n_nonzero_up"], 0)
            self.assertEqual(rep_nt["target"]["q1_genes"]["n_nonzero_up"], 0)

    def test_fetch_idempotent_offline_mock_and_sha_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "mock_prior.tsv"
            payload = b"source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\n"

            class _Resp:
                def __init__(self, data: bytes) -> None:
                    self._buf = [data, b""]

                def read(self, _n: int = -1) -> bytes:
                    return self._buf.pop(0)

                def __enter__(self) -> "_Resp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: _Resp(payload)) as m_open:
                p1, sha1 = fetch_idempotent("https://example.invalid/mock.tsv", dest)
                self.assertEqual(p1, dest)
                self.assertEqual(m_open.call_count, 1)
                self.assertEqual(sha1, sha256_file(dest))

                # Second call with matching SHA is idempotent (zero network calls)
                p2, sha2 = fetch_idempotent(
                    "https://example.invalid/mock.tsv", dest, expected_sha256=sha1
                )
                self.assertEqual(p2, dest)
                self.assertEqual(sha2, sha1)
                self.assertEqual(m_open.call_count, 1)

                # Bad expected SHA raises ValueError and does not corrupt existing path
                with self.assertRaises(ValueError):
                    fetch_idempotent(
                        "https://example.invalid/mock.tsv",
                        dest,
                        expected_sha256="0" * 64,
                    )

    def test_phase28_twoway_bundle_cli_flags_and_scope_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = _write_synthetic_v1_sources(root)
            fast_npz = root / "p28_fast_synth.npz"
            np.savez_compressed(
                fast_npz,
                genes=np.asarray(["IFNG", "TNF"], dtype=str),
                weights=np.asarray([0.8, 0.6], dtype=np.float64),
                s_R=np.asarray(1.5, dtype=np.float64),
            )
            bundle = root / "cellduoreplay_v1_human_p28.npz"
            meta = build_v1_bundle(
                species="human",
                p16_npz=src["p16_npz"],
                omnipath_lr_tsv=src["lr_tsv"],
                synapse_npz=src["syn_npz"],
                synapse_fast_npz=fast_npz,
                progeny_tsv=src["progeny_tsv"],
                out_path=bundle,
                c_syn=8.0,
                c_fast=3.0,
                fast_rate_mult=6.0,
                gamma_syn=3,
                checkpoint_scale=2.0,
                adhesion_scale=0.25,
                autocrine_mode="delta_occ",
            )
            self.assertEqual(meta["autocrine_mode"], "delta_occ")
            self.assertEqual(meta["n_fast_synapse_genes"], 2)
            self.assertAlmostEqual(meta["fast_rate_mult"], 6.0)
            self.assertAlmostEqual(meta["adhesion_scale"], 0.25)

            genes = list(src["genes"]) + ["PDCD1", "CD274", "PDCD1LG2", "ICAM1"] + [
                f"BG{i}" for i in range(60)
            ]
            eff_prof = {
                g: (
                    3.0
                    if g in ("CD3D", "CD3E", "CD3G", "CD247", "IFNGR1", "TNFRSF1A", "PDCD1")
                    else (0.1 if not g.startswith("BG") else 0.0)
                )
                for g in genes
            }
            tgt_prof = {
                g: (
                    3.5
                    if g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP", "IFNGR1", "TNFRSF1A", "CD274", "ICAM1")
                    else (0.1 if not g.startswith("BG") else 0.0)
                )
                for g in genes
            }

            # Acute 6h run: zero scope warnings, strong Q4 target feedback, checkpoint blockade contrast
            rep_6h = run_triage(
                bundle_path=bundle,
                effector_profile=eff_prof,
                target_profile=tgt_prof,
                hours=6.0,
                checkpoint_blockade=1.0,
                alt_checkpoint_blockade=0.0,
            )
            self.assertEqual(rep_6h["warnings"], [])
            self.assertEqual(rep_6h["config"]["autocrine_mode"], "delta_occ")
            self.assertGreater(rep_6h["target"]["q4_feedback_max_abs"], 1e-4)
            self.assertGreater(rep_6h["target"]["q4_feedback_genes"]["n_nonzero_up"], 0)
            self.assertIn("q3_contrast", rep_6h)
            q3_eff_top = {r["gene"]: r["delta"] for r in rep_6h["q3_contrast"]["effector_ddx_genes"]["top_up"]}
            self.assertIn("IFNG", q3_eff_top)
            self.assertGreater(q3_eff_top["IFNG"], 0.0)

            # Chronic 168h run: must emit scope warning and contract under target_replenished=False
            eff_csv = root / "eff_p28.csv"
            tgt_csv = root / "tgt_p28.csv"
            eff_csv.write_text(
                "gene,expr\n" + "\n".join(f"{g},{v}" for g, v in eff_prof.items()) + "\n",
                encoding="utf-8",
            )
            tgt_csv.write_text(
                "gene,expr\n" + "\n".join(f"{g},{v}" for g, v in tgt_prof.items()) + "\n",
                encoding="utf-8",
            )
            out_rep = root / "triage_168h_rep.json"
            out_clr = root / "triage_168h_clr.json"
            self.assertEqual(
                cli_main(
                    [
                        "triage",
                        "--bundle",
                        str(bundle),
                        "--effector-csv",
                        str(eff_csv),
                        "--target-csv",
                        str(tgt_csv),
                        "--hours",
                        "168",
                        "--checkpoint-blockade",
                        "1.0",
                        "--target-replenished",
                        "--out-json",
                        str(out_rep),
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "triage",
                        "--bundle",
                        str(bundle),
                        "--effector-csv",
                        str(eff_csv),
                        "--target-csv",
                        str(tgt_csv),
                        "--hours",
                        "168",
                        "--checkpoint-blockade",
                        "1.0",
                        "--no-target-replenished",
                        "--out-json",
                        str(out_clr),
                    ]
                ),
                0,
            )
            j_rep = json.loads(out_rep.read_text(encoding="utf-8"))
            j_clr = json.loads(out_clr.read_text(encoding="utf-8"))
            self.assertEqual(len(j_rep["warnings"]), 1)
            self.assertEqual(len(j_clr["warnings"]), 1)
            self.assertIn("6h-72h", j_clr["warnings"][0])
            self.assertTrue(j_rep["config"]["target_replenished"])
            self.assertFalse(j_clr["config"]["target_replenished"])
            ifng_rep = {r["gene"]: r["delta"] for r in j_rep["effector"]["q1_genes"]["top_up"]}["IFNG"]
            ifng_clr = {r["gene"]: r["delta"] for r in j_clr["effector"]["q1_genes"]["top_up"]}.get("IFNG", 0.0)
            self.assertLess(ifng_clr, ifng_rep)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Phase 22 prior-driven ligand induction modes and exact intercellular loop gain."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.frozen_replay import PermutedSender
from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_toy_priors(with_omni: bool = True) -> CytoSigPriors:
    genes = ("IFNG", "IFNGR1", "TNF", "TNFRSF1A", "STAT1", "NFKB1", "BG1", "BG2")
    cytokines = ("IFNG", "TNFA")
    # Pre-threshold ligand drives sit below 0.25 under multi-cytokine dilution, while STAT1/NFKB1 > 0.25
    resp = np.array(
        [
            [0.0, 0.20],   # IFNG (canonical ligand, idx 0)
            [0.0, 0.0],    # IFNGR1
            [0.20, 0.0],   # TNF (canonical ligand, idx 2)
            [0.0, 0.0],    # TNFRSF1A
            [1.5, 0.1],    # STAT1
            [0.1, 1.5],    # NFKB1
            [0.15, 0.10],  # BG1 (non-ligand below 0.25 -> must stay 0!)
            [0.05, 0.05],  # BG2
        ],
        dtype=np.float64,
    )
    edges = (
        ((0, 1),),  # IFNG -> IFNGR1
        ((2, 3),),  # TNF -> TNFRSF1A
    )
    lig_idx = np.array([0, 2], dtype=np.int64) if with_omni else None
    # Signed OmniPath induction: IFNG induces TNF (+0.2), TNFA represses IFNG (-0.2) (signed loop!)
    lig_mat = np.array([[0.0, -0.20], [0.20, 0.0]], dtype=np.float64) if with_omni else None
    return CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=edges,
        gene_confidence=np.ones(len(genes), dtype=np.float64),
        ligand_induction_gene_idx=lig_idx,
        ligand_induction_matrix=lig_mat,
    )


class LigandInductionPhase22Test(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = _make_toy_priors(with_omni=True)
        self.states0 = np.array(
            [
                [3.0, 1.0, 0.5, 3.0, 1.0, 1.0, 2.0, 1.0],
                [0.5, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        self.adj_two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        self.adj_one = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)

    def test_default_none_backward_compatible(self) -> None:
        p_no_omni = _make_toy_priors(with_omni=False)
        op0 = PairwiseCytoSigOperator(p_no_omni, PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd"))
        op1 = PairwiseCytoSigOperator(self.priors, PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", ligand_induction_mode="none"))
        y0 = op0.rollout(self.states0, self.adj_two, n_steps=4, dt=1.0, homeostatic_targets=self.states0)
        y1 = op1.rollout(self.states0, self.adj_two, n_steps=4, dt=1.0, homeostatic_targets=self.states0)
        np.testing.assert_allclose(y0, y1, atol=1e-12)

    def test_fail_closed_when_omni_missing_or_invalid_mode(self) -> None:
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(ligand_induction_mode="bogus")
        p_no_omni = _make_toy_priors(with_omni=False)
        for mode in ("omnipath_grn_ligands", "cytosig_plus_omnipath_ligands"):
            with self.assertRaises(ValueError):
                PairwiseCytoSigOperator(p_no_omni, PairwiseCytoSigConfig(ligand_induction_mode=mode))

    def test_non_ligand_background_genes_remain_thresholded(self) -> None:
        for mode in ("unthresh_cytosig_ligands", "omnipath_grn_ligands", "cytosig_plus_omnipath_ligands"):
            op = PairwiseCytoSigOperator(
                self.priors,
                PairwiseCytoSigConfig(response_threshold=0.25, ligand_induction_mode=mode),
            )
            msg_0 = op.pairwise_message(self.states0[0], self.states0[1])
            msg_1 = op.pairwise_message(self.states0[1], self.states0[0])
            # BG1 (idx 6) and BG2 (idx 7) have raw drive < 0.25 -> must remain strictly 0.0
            self.assertEqual(msg_0[6], 0.0)
            self.assertEqual(msg_0[7], 0.0)
            self.assertEqual(msg_1[6], 0.0)
            self.assertEqual(msg_1[7], 0.0)
            # Canonical ligand TNF (idx 2) is positively induced on cell 1 in all 3 modes
            self.assertGreater(msg_1[2], 0.0)

    def test_three_modes_restore_reciprocal_feedback_and_respect_edge_context(self) -> None:
        op_base = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(response_threshold=0.25, dynamics_mode="equilibrium_etd", step_scale=1.0),
        )
        y2_base = op_base.rollout(self.states0, self.adj_two, n_steps=4, dt=1.0, homeostatic_targets=self.states0)[0]
        y1_base = op_base.rollout(self.states0, self.adj_one, n_steps=4, dt=1.0, homeostatic_targets=self.states0)[0]
        # Baseline clips ligand drive (< 0.25) to zero -> two_way == one_way
        np.testing.assert_allclose(y2_base, y1_base, atol=1e-12)

        ctx_zero = EdgeContext(soluble=np.zeros((2, 2)))
        for mode in ("unthresh_cytosig_ligands", "omnipath_grn_ligands", "cytosig_plus_omnipath_ligands"):
            op = PairwiseCytoSigOperator(
                self.priors,
                PairwiseCytoSigConfig(
                    response_threshold=0.25,
                    dynamics_mode="equilibrium_etd",
                    step_scale=1.0,
                    ligand_induction_mode=mode,
                ),
            )
            y2 = op.rollout(self.states0, self.adj_two, n_steps=4, dt=1.0, homeostatic_targets=self.states0)[0]
            y1 = op.rollout(self.states0, self.adj_one, n_steps=4, dt=1.0, homeostatic_targets=self.states0)[0]
            if mode != "cytosig_plus_omnipath_ligands":
                # In this toy, +0.20 (CytoSig) and -0.20 (OmniPath) intentionally cancel on IFNG in 22c,
                # while TNF (+0.20 + +0.20) reinforces on cell 1 -> cell 0 still gets non-zero feedback!
                self.assertGreater(float(np.max(np.abs(y2 - y1))), 1e-4)
            else:
                self.assertGreater(float(np.max(np.abs(y2 - y1))), 1e-4)
            # Zero soluble EdgeContext must silence ligand induction too
            msg_zero = op.pairwise_message(self.states0[0], self.states0[1], soluble=0.0)
            np.testing.assert_allclose(msg_zero, 0.0, atol=1e-12)
            rho_full = op.estimate_intercellular_loop_gain(self.states0, self.adj_two)
            rho_zero = op.estimate_intercellular_loop_gain(self.states0, self.adj_two, edge_context=ctx_zero)
            self.assertEqual(rho_zero, 0.0)
            if mode != "cytosig_plus_omnipath_ligands":
                self.assertGreater(rho_full, 0.0)
                self.assertLess(rho_full, 1.0)

    def test_permuted_sender_routes_ligand_induction_through_permuted_sender(self) -> None:
        cfg = PairwiseCytoSigConfig(
            response_threshold=0.25,
            dynamics_mode="equilibrium_etd",
            step_scale=1.0,
            ligand_induction_mode="omnipath_grn_ligands",
        )
        op_real = PairwiseCytoSigOperator(self.priors, cfg)
        op_perm = PermutedSender(self.priors, cfg)
        m_perm = op_perm.pairwise_message(self.states0[0], self.states0[1])
        m_expected = op_real.pairwise_message(self.states0[0], self.states0[1][op_perm.order])
        np.testing.assert_allclose(m_perm, m_expected, atol=1e-12)

    def test_build_ligand_induction_prior_drops_ambiguous_and_complex_edges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            lr_p = d / "lr.tsv"
            sig_p = d / "sig.tsv"
            grn_p = d / "grn.tsv"
            lr_p.write_text(
                "source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\nTNF\tTNFRSF1A\n",
                encoding="utf-8",
            )
            sig_p.write_text(
                "source_genesymbol\ttarget_genesymbol\tis_directed\tis_stimulation\tis_inhibition\n"
                "IFNGR1\tSTAT1\tTrue\tTrue\tFalse\n"
                "STAT1\tIFNGR1\tTrue\tTrue\tFalse\n"  # self-backtrack candidate
                "TNFRSF1A\tNFKB1\tTrue\tTrue\tTrue\n"  # ambiguous both True -> must be dropped
                "TNFRSF1A\tCOMPLEX:A_B\tTrue\tTrue\tFalse\n",  # complex -> must be dropped
                encoding="utf-8",
            )
            grn_p.write_text(
                "source_genesymbol\ttarget_genesymbol\tis_directed\tis_stimulation\tis_inhibition\n"
                "STAT1\tTNF\tTrue\tTrue\tFalse\n"
                "NFKB1\tIFNG\tTrue\tTrue\tFalse\n",
                encoding="utf-8",
            )
            idx, mat = CytoSigPriors.build_ligand_induction_prior(
                self.priors.genes,
                self.priors.cytokines,
                self.priors.cytokine_lr_edges,
                self.priors.response_matrix,
                lr_p,
                sig_p,
                grn_p,
                gene_confidence=self.priors.gene_confidence,
            )
            np.testing.assert_array_equal(idx, np.array([0, 2], dtype=np.int64))
            # IFNG -> IFNGR1 -> STAT1 -> TNF is valid (+), normalized to median R_lig col norm = 0.20
            self.assertAlmostEqual(mat[1, 0], 0.20, places=6)
            # TNFA had only ambiguous/complex edges -> zero column (no NaN)
            np.testing.assert_allclose(mat[:, 1], 0.0, atol=1e-12)

    def test_phase23_modes_fail_closed_and_load_compact_npz(self) -> None:
        p_no_mat = _make_toy_priors(with_omni=False)
        for mode in ("cytokine_dict_ligands", "nichenet_v2_ligands"):
            with self.assertRaises(ValueError):
                PairwiseCytoSigOperator(p_no_mat, PairwiseCytoSigConfig(ligand_induction_mode=mode))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            npz_p = d / "lig_ind.npz"
            # Raw matrix with arbitrary scale -> loader must column-L2 match to median R_lig norm = 0.20
            np.savez_compressed(
                npz_p,
                ligand_symbols=np.array(["IFNG", "TNF"], dtype=str),
                cytokines=np.array(["IFNG", "TNFA"], dtype=str),
                ligand_induction_matrix=np.array([[0.0, -2.0], [4.0, 0.0]], dtype=np.float64),
            )
            idx, mat = CytoSigPriors.load_ligand_induction_npz(
                self.priors.genes,
                self.priors.cytokines,
                self.priors.cytokine_lr_edges,
                self.priors.response_matrix,
                npz_p,
                gene_confidence=self.priors.gene_confidence,
            )
            np.testing.assert_array_equal(idx, np.array([0, 2], dtype=np.int64))
            self.assertAlmostEqual(mat[1, 0], 0.20, places=6)
            self.assertAlmostEqual(mat[0, 1], -0.20, places=6)

            # Fail closed on all-zero matrix
            bad_p = d / "zero.npz"
            np.savez_compressed(
                bad_p,
                ligand_symbols=np.array(["IFNG", "TNF"], dtype=str),
                cytokines=np.array(["IFNG", "TNFA"], dtype=str),
                ligand_induction_matrix=np.zeros((2, 2), dtype=np.float64),
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.load_ligand_induction_npz(
                    self.priors.genes,
                    self.priors.cytokines,
                    self.priors.cytokine_lr_edges,
                    self.priors.response_matrix,
                    bad_p,
                )

    def test_phase23_modes_feedback_context_and_permuted_sender(self) -> None:
        ctx_zero = EdgeContext(soluble=np.zeros((2, 2)))
        for mode in ("cytokine_dict_ligands", "nichenet_v2_ligands"):
            cfg = PairwiseCytoSigConfig(
                response_threshold=0.25,
                dynamics_mode="equilibrium_etd",
                step_scale=1.0,
                ligand_induction_mode=mode,
            )
            op = PairwiseCytoSigOperator(self.priors, cfg)
            op_perm = PermutedSender(self.priors, cfg)
            # Non-ligand background genes stay strictly 0
            msg_0 = op.pairwise_message(self.states0[0], self.states0[1])
            self.assertEqual(msg_0[6], 0.0)
            self.assertEqual(msg_0[7], 0.0)
            # Reciprocal feedback restored
            y2 = op.rollout(self.states0, self.adj_two, n_steps=4, dt=1.0, homeostatic_targets=self.states0)[0]
            y1 = op.rollout(self.states0, self.adj_one, n_steps=4, dt=1.0, homeostatic_targets=self.states0)[0]
            self.assertGreater(float(np.max(np.abs(y2 - y1))), 1e-4)
            # EdgeContext soluble=0 silences it and yields rho=0
            np.testing.assert_allclose(op.pairwise_message(self.states0[0], self.states0[1], soluble=0.0), 0.0, atol=1e-12)
            rho = op.estimate_intercellular_loop_gain(self.states0, self.adj_two)
            self.assertGreater(rho, 0.0)
            self.assertLess(rho, 1.0)
            self.assertEqual(op.estimate_intercellular_loop_gain(self.states0, self.adj_two, edge_context=ctx_zero), 0.0)
            # PermutedSender parity
            m_perm = op_perm.pairwise_message(self.states0[0], self.states0[1])
            m_exp = op.pairwise_message(self.states0[0], self.states0[1][op_perm.order])
            np.testing.assert_allclose(m_perm, m_exp, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

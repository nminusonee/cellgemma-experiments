"""Unit tests for Phase 25 cognate-synapse effector activation channel."""
from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_priors(syn_scale: float = 2.0, syn_power: int = 1) -> CytoSigPriors:
    genes = ("CD3D", "CD3E", "B2M", "ICAM1", "IFNG", "IFNGR1", "TNF", "TNFRSF1A", "ISG15", "GAPDH")
    cytokines = ("IFNG", "TNFA")
    resp = np.zeros((len(genes), 2), dtype=np.float64)
    resp[8, 0] = 1.0  # ISG15 driven by IFNG
    lr = (
        ((4, 5),),  # IFNG -> IFNGR1
        ((6, 7),),  # TNF -> TNFRSF1A
    )
    return CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=lr,
        synapse_gene_idx=np.array([4, 6], dtype=np.int64),
        synapse_weights=np.array([0.8, 0.6], dtype=np.float64),
        synapse_scale=syn_scale,
        synapse_cognate_power=syn_power,
        synapse_tcr_gene_idx=np.array([0, 1], dtype=np.int64),
        synapse_tgt_gene_idx=np.array([2, 3], dtype=np.int64),
    )


class TestSynapseActivation(unittest.TestCase):
    def test_default_off_backward_compatible(self) -> None:
        priors = _make_priors(syn_scale=2.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 2.0])
        tumor = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])
        m_off = op_off.pairwise_message(tcell, tumor, contact=1.0, cognate=1.0)
        m_on = op_on.pairwise_message(tcell, tumor, contact=1.0, cognate=1.0)
        self.assertEqual(m_off[4], 0.0)
        self.assertGreater(m_on[4], 0.5)
        self.assertGreater(m_on[6], 0.3)

    def test_non_tcell_receiver_is_exactly_zero(self) -> None:
        priors = _make_priors(syn_scale=2.0)
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 2.0])
        tumor = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])
        m_neo = op.pairwise_message(tumor, tcell, contact=1.0, cognate=1.0)
        self.assertEqual(m_neo[4], 0.0)
        self.assertEqual(m_neo[6], 0.0)

    def test_transwell_and_cognate_gating(self) -> None:
        priors = _make_priors(syn_scale=2.0, syn_power=2)
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 2.0])
        tumor = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])
        m_tw = op.pairwise_message(tcell, tumor, contact=0.0, cognate=1.0)
        self.assertEqual(m_tw[4], 0.0)
        m_cog = op.pairwise_message(tcell, tumor, contact=1.0, cognate=1.0)
        m_nc = op.pairwise_message(tcell, tumor, contact=1.0, cognate=0.3)
        self.assertAlmostEqual(m_nc[4], m_cog[4] * (0.3 ** 2), places=10)

    def test_fail_closed_missing_prior(self) -> None:
        priors = CytoSigPriors(
            genes=("IFNG", "IFNGR1"),
            cytokines=("IFNG",),
            response_matrix=np.zeros((2, 1)),
            cytokine_lr_edges=(((0, 1),),),
        )
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))

    def test_n_cell_permutation_invariance(self) -> None:
        priors = _make_priors(syn_scale=2.0)
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 2.0])
        t1 = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])
        t2 = np.array([0.0, 0.0, 3.0, 2.0, 0.0, 4.0, 0.0, 4.0, 0.0, 2.0])
        adj = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((3, 3)), soluble=np.ones((3, 3)), cognate=np.ones((3, 3)))
        s_a = np.stack([tcell, t1, t2])
        s_b = np.stack([tcell, t2, t1])
        np.testing.assert_allclose(op.aggregate_messages(s_a, adj, ctx)[0], op.aggregate_messages(s_b, adj, ctx)[0])

    def test_loop_gain_invariant_to_synapse_source(self) -> None:
        priors = _make_priors(syn_scale=4.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0])
        tumor = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])
        states = np.stack([tcell, tumor])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
        rho_off = op_off.estimate_intercellular_loop_gain(states, adj, edge_context=ctx)
        rho_on = op_on.estimate_intercellular_loop_gain(states, adj, edge_context=ctx)
        self.assertAlmostEqual(rho_off, rho_on, places=12)
        self.assertLess(rho_on, 1.0)

    def test_single_cd3_subunit_does_not_leak(self) -> None:
        """Off-lineage expression of a single CD3 subunit (e.g. CD3D-only in hepatocytes) must give 0."""
        priors = _make_priors(syn_scale=4.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        hep = np.array([5.0, 0.0, 4.0, 4.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0])  # CD3D=5, CD3E=0
        imac = np.array([0.0, 0.0, 5.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])
        np.testing.assert_array_equal(
            op_on.pairwise_message(hep, imac, contact=1.0, cognate=1.0),
            op_off.pairwise_message(hep, imac, contact=1.0, cognate=1.0),
        )

    def test_single_target_marker_does_not_leak(self) -> None:
        """Sender expressing only one of B2M/ICAM1 must not trigger synapse burst."""
        priors = _make_priors(syn_scale=4.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0])
        partial_tgt = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0])  # B2M=5, ICAM1=0
        np.testing.assert_array_equal(
            op_on.pairwise_message(tcell, partial_tgt, contact=1.0, cognate=1.0),
            op_off.pairwise_message(tcell, partial_tgt, contact=1.0, cognate=1.0),
        )

    def test_trace_bulk_cd3_background_does_not_leak(self) -> None:
        """Non-T-cell bulk RNA-seq with trace positive CD3* reads below 0.25*RMS must give exact 0."""
        priors = _make_priors(syn_scale=4.0)
        cfg_off = PairwiseCytoSigConfig(normalize_scale=True, synapse_activation_mode="none")
        cfg_on = PairwiseCytoSigConfig(normalize_scale=True, synapse_activation_mode="cognate_tcell_ligands")
        op_off = PairwiseCytoSigOperator(priors, cfg_off)
        op_on = PairwiseCytoSigOperator(priors, cfg_on)
        # Non-T liver cell with CD3D=0.8 (above floor) and trace CD3E=0.05 (< 0.25*RMS)
        hsc = np.array([0.8, 0.05, 4.0, 3.0, 0.0, 1.0, 0.0, 1.0, 0.0, 5.0])
        ico = np.array([0.0, 0.0, 4.0, 3.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0])
        np.testing.assert_array_equal(
            op_on.pairwise_message(hsc, ico, contact=1.0, cognate=1.0),
            op_off.pairwise_message(hsc, ico, contact=1.0, cognate=1.0),
        )

    def test_synapse_fires_with_juxtacrine_mask_and_zero_paracrine_sender(self) -> None:
        """Cognate synapse must still fire when is_juxtacrine is set and sender has zero paracrine ligands."""
        priors = replace(_make_priors(syn_scale=4.0), is_juxtacrine=np.array([False, True], dtype=bool))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = np.array([5.0, 5.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0])
        # Minimal target probe: B2M=1, ICAM1=1, zero paracrine/juxtacrine CytoSig ligands
        probe = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        msg = op_on.pairwise_message(tcell, probe, contact=1.0, cognate=1.0)
        self.assertGreater(msg[4], 0.5)  # IFNG induced


if __name__ == "__main__":
    unittest.main()

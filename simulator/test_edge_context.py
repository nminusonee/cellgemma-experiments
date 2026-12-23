"""Unit tests for Phase 20.1 EdgeContext (contact, soluble, cognate, dose) in PairwiseCytoSigOperator."""
from __future__ import annotations

import unittest

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_two_channel_priors() -> CytoSigPriors:
    genes = ("LIG_P", "REC_P", "LIG_J", "REC_J", "TGT_P", "TGT_J")
    resp = np.zeros((6, 2), dtype=np.float64)
    resp[4, 0] = 2.0  # paracrine target
    resp[5, 1] = 2.0  # juxtacrine target
    return CytoSigPriors(
        genes=genes,
        cytokines=("PARA_C", "JUXT_C"),
        response_matrix=resp,
        cytokine_lr_edges=(((0, 1),), ((2, 3),)),
        is_juxtacrine=np.array([False, True], dtype=bool),
        juxtacrine_scale=1.0,
        basal_attenuation=0.017,
    )


class TestEdgeContext(unittest.TestCase):
    def test_default_edge_context_matches_none(self) -> None:
        priors = _make_two_channel_priors()
        cfg = PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", step_scale=0.5, response_threshold=0.0)
        op = PairwiseCytoSigOperator(priors, cfg)
        states = np.array([
            [0.0, 2.0, 0.0, 2.0, 1.0, 1.0],
            [2.0, 0.0, 2.0, 0.0, 1.0, 1.0],
        ], dtype=np.float64)
        adj = np.array([[0.0, 1.0], [1.0, 0.0]])
        out_none = op.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states)
        out_ones = op.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, edge_context=EdgeContext())
        np.testing.assert_allclose(out_none, out_ones, atol=1e-12)

    def test_contact_zero_silences_juxtacrine_only(self) -> None:
        priors = _make_two_channel_priors()
        cfg = PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", step_scale=0.5, response_threshold=0.0)
        op = PairwiseCytoSigOperator(priors, cfg)
        states = np.array([
            [0.0, 2.0, 0.0, 2.0, 1.0, 1.0],
            [2.0, 0.0, 2.0, 0.0, 1.0, 1.0],
        ], dtype=np.float64)
        adj = np.array([[0.0, 1.0], [0.0, 0.0]])
        ctx = EdgeContext(contact=np.zeros((2, 2)))
        msg = op.aggregate_messages(states, adj, edge_context=ctx)[0]
        self.assertGreater(msg[4], 0.0)  # paracrine still active
        self.assertEqual(msg[5], 0.0)    # juxtacrine silenced

    def test_cognate_zero_silences_both_channels(self) -> None:
        priors = _make_two_channel_priors()
        cfg = PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", step_scale=0.5, response_threshold=0.0)
        op = PairwiseCytoSigOperator(priors, cfg)
        states = np.array([
            [0.0, 2.0, 0.0, 2.0, 1.0, 1.0],
            [2.0, 0.0, 2.0, 0.0, 1.0, 1.0],
        ], dtype=np.float64)
        adj = np.array([[0.0, 1.0], [0.0, 0.0]])
        ctx = EdgeContext(cognate=np.zeros((2, 2)))
        msg = op.aggregate_messages(states, adj, edge_context=ctx)[0]
        np.testing.assert_allclose(msg, 0.0, atol=1e-12)

    def test_validation_rejects_bad_shape_and_bounds(self) -> None:
        with self.assertRaises(ValueError):
            EdgeContext(contact=np.ones((3, 3))).validate(2)
        with self.assertRaises(ValueError):
            EdgeContext(cognate=np.full((2, 2), 1.5)).validate(2)
        with self.assertRaises(ValueError):
            EdgeContext(dose=np.full((2, 2), -0.1)).validate(2)

    def test_list_coercion_and_scalar_validation_and_post_hill_linearity(self) -> None:
        priors = _make_two_channel_priors()
        cfg = PairwiseCytoSigConfig(
            dynamics_mode="equilibrium_etd", step_scale=0.5, response_threshold=0.0, competition_power=2
        )
        op = PairwiseCytoSigOperator(priors, cfg)
        states = np.array([
            [0.0, 2.0, 0.0, 2.0, 1.0, 1.0],
            [2.0, 0.0, 2.0, 0.0, 1.0, 1.0],
        ], dtype=np.float64)
        adj = np.array([[0.0, 1.0], [0.0, 0.0]])
        # Nested Python list is coerced in __post_init__ without crashing factors()
        ctx_half = EdgeContext(soluble=[[0.5, 0.5], [0.5, 0.5]])
        msg_full = op.aggregate_messages(states, adj)[0]
        msg_half = op.aggregate_messages(states, adj, edge_context=ctx_half)[0]
        # Post-Hill linear scaling: paracrine target (idx 4) scales by 0.5 even at competition_power=2
        self.assertAlmostEqual(msg_half[4], 0.5 * msg_full[4], places=10)
        # Direct scalar NaN/out-of-bounds rejected
        with self.assertRaises(ValueError):
            op.pairwise_message(states[0], states[1], cognate=float("nan"))
        with self.assertRaises(ValueError):
            op.pairwise_message(states[0], states[1], dose=-0.5)


if __name__ == "__main__":
    unittest.main()

"""Unit tests verifying contractive stability of iterative two-way rollout."""
from __future__ import annotations

import unittest

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_feedback_priors() -> CytoSigPriors:
    """Two-cytokine reciprocal feedback toy system (IFNG <-> TNFA + target genes)."""
    genes = ("IFNG", "IFNGR1", "TNF", "TNFRSF1A", "STAT1", "NFKB1")
    cytokines = ("IFNG", "TNFA")
    # IFNG induces TNF & STAT1; TNFA induces IFNG & NFKB1 (true bidirectional loop)
    resp = np.array(
        [
            [0.0, 0.4],   # IFNG
            [0.1, 0.0],   # IFNGR1
            [0.4, 0.0],   # TNF
            [0.0, 0.1],   # TNFRSF1A
            [2.0, 0.2],   # STAT1
            [0.2, 2.0],   # NFKB1
        ],
        dtype=np.float64,
    )
    edges = (
        ((0, 1),),  # IFNG -> IFNGR1
        ((2, 3),),  # TNF -> TNFRSF1A
    )
    return CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=edges,
        gene_confidence=np.array([0.8, 0.8, 0.8, 0.8, 1.0, 1.0], dtype=np.float64),
    )


class IterativeStabilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = _make_feedback_priors()
        # Cell 0: high IFNG + TNFRSF1A; Cell 1: high TNF + IFNGR1
        self.states0 = np.array(
            [
                [4.0, 0.5, 0.5, 3.0, 1.0, 1.0],
                [0.5, 3.0, 4.0, 0.5, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    def test_long_horizon_bounded_vs_additive_blowup(self) -> None:
        op_etd = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        op_add = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="additive",
            ),
        )
        traj_etd = op_etd.rollout(
            self.states0, self.adj, n_steps=100, dt=20.0, homeostatic_targets=self.states0, return_trajectory=True
        )
        traj_add = op_add.rollout(
            self.states0, self.adj, n_steps=100, dt=20.0, return_trajectory=True
        )
        # Equilibrium ETD converges to a finite fixed point well inside (0, 20)
        self.assertLess(float(np.max(np.abs(traj_etd[-1] - traj_etd[50]))), 1e-3)
        self.assertLess(float(np.max(traj_etd[-1])), 10.0)
        # Legacy additive drifts linearly without bound (still climbing past step 50)
        self.assertGreater(float(np.max(traj_add[-1])), 15.0)
        self.assertGreater(float(np.max(np.abs(traj_add[-1] - traj_add[50]))), 5.0)

    def test_etd2_step_size_convergence(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        x4 = op.rollout(self.states0, self.adj, n_steps=4, dt=2.0, homeostatic_targets=self.states0)
        x8 = op.rollout(self.states0, self.adj, n_steps=8, dt=2.0, homeostatic_targets=self.states0)
        x16 = op.rollout(self.states0, self.adj, n_steps=16, dt=2.0, homeostatic_targets=self.states0)
        x32 = op.rollout(self.states0, self.adj, n_steps=32, dt=2.0, homeostatic_targets=self.states0)
        err_4_8 = float(np.max(np.abs(x4 - x8)))
        err_16_32 = float(np.max(np.abs(x16 - x32)))
        self.assertLess(err_16_32, err_4_8 * 0.2)

    def test_feedback_lipschitz_is_contractive(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
            ),
        )
        lip = op.estimate_feedback_lipschitz(self.states0, self.adj)
        self.assertGreater(lip, 0.0)
        self.assertLess(lip, 1.0)

    def test_chained_markov_consistency(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
            ),
        )
        direct = op.rollout(self.states0, self.adj, n_steps=8, dt=1.0, homeostatic_targets=self.states0)
        mid = op.rollout(self.states0, self.adj, n_steps=4, dt=0.5, homeostatic_targets=self.states0)
        chained = op.rollout(mid, self.adj, n_steps=4, dt=0.5, homeostatic_targets=self.states0)
        np.testing.assert_allclose(chained, direct, atol=1e-12)

    def test_scale_normalized_engagement_invariance(self) -> None:
        op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(normalize_scale=True, response_threshold=0.0),
        )
        a1 = op.cytokine_activity(self.states0[0], self.states0[1])
        a3 = op.cytokine_activity(3.0 * self.states0[0], 3.0 * self.states0[1])
        np.testing.assert_allclose(a1, a3, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

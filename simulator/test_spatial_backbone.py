"""Unit tests for SpatialBackboneOperator inside the equilibrium_etd + OOD-gated harness."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.spatial_backbone import (
    SpatialBackboneConfig,
    SpatialBackboneOperator,
    SpatialBackbonePriors,
    _vec_digest,
)


def _toy_pair_fn(rec: np.ndarray, snd: np.ndarray) -> tuple[np.ndarray, float]:
    # Smooth synthetic directional delta + co-localization probability
    delta = 0.25 * (snd - rec)
    coloc = float(1.0 / (1.0 + np.exp(-0.5 * (float(np.mean(snd)) - 1.0))))
    return delta, coloc


class SpatialBackboneOperatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.genes = tuple(f"G{i}" for i in range(12))
        self.priors = SpatialBackbonePriors(
            genes=self.genes,
            spatial_alpha_cal=0.1,
            spatial_z_threshold=0.5,
            basal_attenuation=0.017,
            ood_coloc_min=0.4,
            ood_coloc_sigma=0.2,
        )
        self.x0 = np.array(
            [
                [0.5, 1.0, 2.0, 3.0, 0.0, 1.5, 2.5, 0.2, 1.1, 0.8, 2.2, 0.4],
                [3.0, 2.5, 0.5, 0.2, 2.0, 1.0, 0.3, 2.8, 0.4, 3.1, 0.6, 2.4],
            ],
            dtype=np.float64,
        )
        self.adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    def test_autocrine_invariance(self) -> None:
        op = SpatialBackboneOperator(self.priors, pair_fn=_toy_pair_fn)
        msg = op.pairwise_message(self.x0[0], self.x0[0])
        np.testing.assert_allclose(msg, np.zeros_like(msg), atol=1e-15)

    def test_etd2_step_size_convergence(self) -> None:
        op = SpatialBackboneOperator(
            self.priors,
            SpatialBackboneConfig(step_scale=0.1, z_threshold=0.5, integrator="etd2"),
            pair_fn=_toy_pair_fn,
        )
        x4 = op.rollout(self.x0, self.adj, n_steps=4, dt=1.0, homeostatic_targets=self.x0)
        x8 = op.rollout(self.x0, self.adj, n_steps=8, dt=1.0, homeostatic_targets=self.x0)
        x16 = op.rollout(self.x0, self.adj, n_steps=16, dt=1.0, homeostatic_targets=self.x0)
        self.assertLess(float(np.max(np.abs(x8 - x16))), float(np.max(np.abs(x4 - x8))) * 0.4)

    def test_ood_coloc_gate_attenuates_low_coloc(self) -> None:
        op = SpatialBackboneOperator(self.priors, pair_fn=_toy_pair_fn)
        self.assertGreater(op._ood_coloc_gate(0.8), 0.75)
        self.assertLess(op._ood_coloc_gate(0.05), 0.02)

    def test_pair_cache_and_npz_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz = Path(td) / "sp.npz"
            np.savez(
                npz,
                spatial_alpha_cal=np.float64(0.08),
                spatial_z_threshold=np.float64(1.2),
                basal_attenuation=np.float64(0.017),
                ood_coloc_min=np.float64(0.3),
                ood_coloc_sigma=np.float64(0.25),
            )
            delta, coloc = _toy_pair_fn(self.x0[0], self.x0[1])
            cache = {(_vec_digest(self.x0[0]), _vec_digest(self.x0[1])): (delta, coloc)}
            loaded = SpatialBackbonePriors.from_npz(self.genes, npz, pair_cache=cache)
            self.assertAlmostEqual(loaded.spatial_alpha_cal, 0.08)
            self.assertAlmostEqual(loaded.spatial_z_threshold, 1.2)
            op = SpatialBackboneOperator(loaded)
            msg = op.pairwise_message(self.x0[0], self.x0[1])
            self.assertEqual(msg.shape, (len(self.genes),))
            self.assertGreater(float(np.max(np.abs(msg))), 0.0)


if __name__ == "__main__":
    unittest.main()

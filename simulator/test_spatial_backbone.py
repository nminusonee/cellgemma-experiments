"""Unit tests for SpatialBackboneOperator inside the equilibrium_etd + OOD-gated harness."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.spatial_backbone import (
    HybridSpatialCytoSigOperator,
    SpatialBackboneConfig,
    SpatialBackboneOperator,
    SpatialBackbonePriors,
    _vec_digest,
    load_spatial_pair_cache,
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

    def test_phase18_temporal_head_autocrine_and_ood_gate(self) -> None:
        rng = np.random.default_rng(42)
        D, H, R, G = 8, 6, 4, len(self.genes)
        priors = SpatialBackbonePriors(
            genes=self.genes,
            spatial_alpha_cal=0.0,
            spatial_z_threshold=1.5,
            basal_attenuation=0.0,
            W_proj1=rng.normal(0.0, 0.3, size=(H, 2 * D)),
            b_proj1=np.zeros(H),
            W_proj2=rng.normal(0.0, 0.3, size=(R, H)),
            b_proj2=np.zeros(R),
            W_dec=rng.normal(0.0, 0.3, size=(G, R)),
            head_scale=0.5,
            ood_emb_mean=np.zeros(D),
            ood_emb_std=np.ones(D),
            ood_emb_d0=1.0,
            ood_emb_sigma=0.5,
        )
        h_in = np.full(D, 0.5)
        h_ood = np.full(D, 5.0)
        dh = np.ones(D) * 0.4

        op_in = SpatialBackboneOperator(priors, pair_fn=_toy_pair_fn, emb_fn=lambda r, s: (h_in, dh))
        op_ood = SpatialBackboneOperator(priors, pair_fn=_toy_pair_fn, emb_fn=lambda r, s: (h_ood, dh))
        op_zero_dh = SpatialBackboneOperator(priors, pair_fn=_toy_pair_fn, emb_fn=lambda r, s: (h_in, np.zeros(D)))

        # Autocrine invariance: receiver == sender OR delta_h == 0 -> exact zero
        np.testing.assert_allclose(op_in._eval_temporal_head(self.x0[0], self.x0[0]), 0.0, atol=1e-15)
        np.testing.assert_allclose(op_zero_dh._eval_temporal_head(self.x0[0], self.x0[1]), 0.0, atol=1e-15)

        out_in = op_in._eval_temporal_head(self.x0[0], self.x0[1])
        out_ood = op_ood._eval_temporal_head(self.x0[0], self.x0[1])
        self.assertGreater(float(np.max(np.abs(out_in))), 1e-4)
        self.assertLess(float(np.max(np.abs(out_ood))), float(np.max(np.abs(out_in))) * 1e-4)

    def test_phase18_npz_roundtrip_and_hybrid_operator(self) -> None:
        rng = np.random.default_rng(7)
        D, H, R, G = 6, 4, 3, len(self.genes)
        with tempfile.TemporaryDirectory() as td:
            npz = Path(td) / "head.npz"
            cache_npz = Path(td) / "cache.sf_cache.npz"
            np.savez(
                npz,
                spatial_alpha_cal=np.float64(0.02),
                spatial_z_threshold=np.float64(1.0),
                basal_attenuation=np.float64(0.017),
                W_proj1=rng.normal(0.0, 0.2, size=(H, 2 * D)),
                b_proj1=np.zeros(H),
                W_proj2=rng.normal(0.0, 0.2, size=(R, H)),
                b_proj2=np.zeros(R),
                W_dec=rng.normal(0.0, 0.2, size=(G, R)),
                head_genes=np.asarray(self.genes),
                head_scale=np.float64(0.25),
                ood_emb_mean=np.zeros(D),
                ood_emb_std=np.ones(D),
                ood_emb_d0=np.float64(1.2),
                ood_emb_sigma=np.float64(1.0),
                hybrid_weight=np.float64(0.6),
            )
            delta, coloc = _toy_pair_fn(self.x0[0], self.x0[1])
            delta_rev, coloc_rev = _toy_pair_fn(self.x0[1], self.x0[0])
            np.savez(
                cache_npz,
                genes=np.asarray(self.genes),
                rec_digests=np.asarray([_vec_digest(self.x0[0]), _vec_digest(self.x0[1])]),
                snd_digests=np.asarray([_vec_digest(self.x0[1]), _vec_digest(self.x0[0])]),
                deltas=np.stack([delta, delta_rev], axis=0),
                coloc_probs=np.asarray([coloc, coloc_rev], dtype=np.float64),
                h_auto=np.zeros((2, D), dtype=np.float64),
                delta_h=np.ones((2, D), dtype=np.float64) * 0.2,
            )
            p_cache, e_cache = load_spatial_pair_cache(cache_npz, self.genes)
            loaded = SpatialBackbonePriors.from_npz(self.genes, npz, pair_cache=p_cache, emb_cache=e_cache)
            self.assertAlmostEqual(loaded.head_scale, 0.25)
            self.assertAlmostEqual(loaded.hybrid_weight, 0.6)
            sp_op = SpatialBackboneOperator(loaded)

            # Test hybrid_weight=1.0 (exact parity with sp_op) and 0.6 with a dynamic second operator
            dyn_op = SpatialBackboneOperator(loaded, pair_fn=_toy_pair_fn)
            hyb_full = HybridSpatialCytoSigOperator(sp_op, dyn_op, hybrid_weight=1.0)
            y_sp = sp_op.rollout(self.x0, self.adj, n_steps=4, dt=1.0, homeostatic_targets=self.x0)
            y_hyb_full = hyb_full.rollout(self.x0, self.adj, n_steps=4, dt=1.0, homeostatic_targets=self.x0)
            np.testing.assert_allclose(y_hyb_full, y_sp, atol=1e-12)

            hyb_mix = HybridSpatialCytoSigOperator(sp_op, dyn_op, hybrid_weight=loaded.hybrid_weight)
            y_mix = hyb_mix.rollout(self.x0, self.adj, n_steps=4, dt=1.0, homeostatic_targets=self.x0)
            self.assertEqual(y_mix.shape, self.x0.shape)
            self.assertTrue(np.all(np.isfinite(y_mix)))


if __name__ == "__main__":
    unittest.main()

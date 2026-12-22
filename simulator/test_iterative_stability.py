"""Unit tests verifying contractive stability of iterative two-way rollout."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)
from simulator.spatial_rollout import build_spatial_adjacency, make_ring_layout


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

    def test_invalid_config_enum_raises(self) -> None:
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(dynamics_mode="bogus")

    def test_negative_dt_and_nan_states_raise(self) -> None:
        op = PairwiseCytoSigOperator(self.priors, PairwiseCytoSigConfig())
        with self.assertRaises(ValueError):
            op.step(self.states0, self.adj, dt=-0.1)
        with self.assertRaises(ValueError):
            op.rollout(self.states0, self.adj, n_steps=2, dt=-0.1)
        nan_states = self.states0.copy()
        nan_states[0, 0] = np.nan
        with self.assertRaises(ValueError):
            op.rollout(nan_states, self.adj, n_steps=2, dt=1.0)

    def test_spatial_adjacency_invalid_sigma_raises(self) -> None:
        coords = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            build_spatial_adjacency(coords, radius=1.5, sigma=0.0)

    def test_make_ring_layout_zero_rings_empty_shapes(self) -> None:
        coords, labels = make_ring_layout("mixed", rings=0)
        self.assertEqual(coords.shape, (0, 2))
        self.assertEqual(labels.shape, (0,))

    def test_from_npz_round_trips_calibration_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npz_path = tmp_dir / "cal.npz"
            lr_path = tmp_dir / "lr.tsv"
            np.savez(
                npz_path,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                gene_confidence=self.priors.gene_confidence,
                alpha_cal=np.array(0.37, dtype=np.float64),
                gamma_cal_per_hour=np.array(0.12, dtype=np.float64),
            )
            lr_path.write_text("source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\n", encoding="utf-8")
            loaded = CytoSigPriors.from_npz(self.priors.genes, npz_path, lr_path)
            self.assertAlmostEqual(loaded.alpha_cal, 0.37)
            self.assertAlmostEqual(loaded.gamma_cal_per_hour, 0.12)
            self.assertEqual(loaded.cytokines, self.priors.cytokines)
            self.assertIsNone(loaded.ligand_km)
            self.assertIsNone(loaded.competition_power)
            self.assertIsNone(loaded.pathway_competence_edges)
            np.testing.assert_allclose(loaded.response_matrix, self.priors.response_matrix)

    def _make_phase16_priors(self) -> CytoSigPriors:
        return CytoSigPriors(
            genes=self.priors.genes,
            cytokines=self.priors.cytokines,
            response_matrix=self.priors.response_matrix,
            cytokine_lr_edges=self.priors.cytokine_lr_edges,
            gene_confidence=self.priors.gene_confidence,
            ligand_km=np.array([0.5, 1.5], dtype=np.float64),
            competition_power=2,
            # IFNG -> STAT1 (idx 4); TNFA -> NFKB1 (idx 5)
            pathway_competence_edges=(((4, 1.0),), ((5, 1.0),)),
            pathway_competence_km=0.25,
        )

    def test_phase16_etd2_step_size_convergence(self) -> None:
        p16 = self._make_phase16_priors()
        op = PairwiseCytoSigOperator(
            p16,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                normalize_scale=True,
                dynamics_mode="equilibrium_etd",
                integrator="etd2",
                competition_power=2,
            ),
        )
        x4 = op.rollout(self.states0, self.adj, n_steps=4, dt=2.0, homeostatic_targets=self.states0)
        x8 = op.rollout(self.states0, self.adj, n_steps=8, dt=2.0, homeostatic_targets=self.states0)
        x16 = op.rollout(self.states0, self.adj, n_steps=16, dt=2.0, homeostatic_targets=self.states0)
        x32 = op.rollout(self.states0, self.adj, n_steps=32, dt=2.0, homeostatic_targets=self.states0)
        err_4_8 = float(np.max(np.abs(x4 - x8)))
        err_16_32 = float(np.max(np.abs(x16 - x32)))
        self.assertLess(err_16_32, err_4_8 * 0.2)

    def test_phase16_scale_normalized_engagement_invariance(self) -> None:
        p16 = self._make_phase16_priors()
        op = PairwiseCytoSigOperator(
            p16,
            PairwiseCytoSigConfig(
                normalize_scale=True,
                response_threshold=0.0,
                competition_power=2,
            ),
        )
        a1 = op.cytokine_activity(self.states0[0], self.states0[1])
        a3 = op.cytokine_activity(3.5 * self.states0[0], 3.5 * self.states0[1])
        np.testing.assert_allclose(a1, a3, atol=1e-12)
        m1 = op.pairwise_message(self.states0[0], self.states0[1])
        m3 = op.pairwise_message(3.5 * self.states0[0], 3.5 * self.states0[1])
        np.testing.assert_allclose(m1, m3, atol=1e-12)

    def test_phase16_feedback_lipschitz_contractive(self) -> None:
        p16 = self._make_phase16_priors()
        op = PairwiseCytoSigOperator(
            p16,
            PairwiseCytoSigConfig(
                step_scale=0.5,
                response_threshold=0.0,
                normalize_scale=True,
                dynamics_mode="equilibrium_etd",
                competition_power=2,
            ),
        )
        lip = op.estimate_feedback_lipschitz(self.states0, self.adj)
        self.assertGreater(lip, 0.0)
        self.assertLess(lip, 1.0)

    def test_phase16_smooth_competition_sharpens_and_validates(self) -> None:
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(competition_power=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(competition_power=0)
        with self.assertRaises(ValueError):
            PairwiseCytoSigConfig(competition_power=True)  # type: ignore[arg-type]

        # Dominant IFNG vs weak background TNFA: p=2 increases STAT1/NFKB1 ratio over p=1
        rec = np.array([0.0, 4.0, 0.0, 0.5, 2.0, 2.0], dtype=np.float64)
        snd = np.array([4.0, 0.0, 0.5, 0.0, 1.0, 1.0], dtype=np.float64)
        op1 = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(response_threshold=0.0, competition_power=1),
        )
        op2 = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(response_threshold=0.0, competition_power=2),
        )
        m1 = op1.pairwise_message(rec, snd)
        m2 = op2.pairwise_message(rec, snd)
        self.assertGreater(m2[4] / m2[5], m1[4] / m1[5])

    def test_phase16_programmatic_omnipath_competence_and_npz_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path = tmp_dir / "lr.tsv"
            sig_path = tmp_dir / "sig.tsv"
            lr_path.write_text(
                "source_genesymbol\ttarget_genesymbol\n"
                "IFNG\tIFNGR1\n"
                "TNF\tTNFRSF1A\n",
                encoding="utf-8",
            )
            sig_path.write_text(
                "source_genesymbol\ttarget_genesymbol\tis_directed\tis_stimulation\tis_inhibition\n"
                "IFNGR1\tSTAT1\tTrue\tTrue\tFalse\n"
                "TNFRSF1A\tNFKB1\tTrue\tTrue\tFalse\n"
                "IFNGR1\tNFKB1\tTrue\tTrue\tFalse\n",
                encoding="utf-8",
            )
            c_idx, g_syms, weights = CytoSigPriors.build_pathway_competence(
                lr_path, sig_path, self.priors.cytokines
            )
            # STAT1 is unique to IFNG (df=1), NFKB1 is shared (df=2) -> STAT1 gets 2/3, NFKB1 gets 1/3
            ifng_mask = c_idx == 0
            ifng_map = {str(g): float(w) for g, w in zip(g_syms[ifng_mask], weights[ifng_mask])}
            self.assertAlmostEqual(ifng_map["STAT1"], 2.0 / 3.0, places=6)
            self.assertAlmostEqual(ifng_map["NFKB1"], 1.0 / 3.0, places=6)

            # Round-trip via .npz
            npz_path = tmp_dir / "p16.npz"
            np.savez(
                npz_path,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                ligand_km=np.array([0.5, 1.0], dtype=np.float64),
                competition_power=np.int64(2),
                pathway_comp_cyto_idx=c_idx,
                pathway_comp_genes=g_syms,
                pathway_comp_weights=weights,
                pathway_comp_km=np.float64(0.3),
            )
            loaded = CytoSigPriors.from_npz(self.priors.genes, npz_path, lr_path)
            self.assertEqual(loaded.competition_power, 2)
            self.assertAlmostEqual(loaded.pathway_competence_km, 0.3)
            np.testing.assert_allclose(loaded.ligand_km, [0.5, 1.0])
            self.assertIsNotNone(loaded.pathway_competence_edges)
            assert loaded.pathway_competence_edges is not None
            self.assertAlmostEqual(sum(w for _, w in loaded.pathway_competence_edges[0]), 1.0)

            # Fail-closed checks: ligand_km < 0.25, non-integer competition_power, partial pathway keys
            bad_lkm = tmp_dir / "bad_lkm.npz"
            np.savez(
                bad_lkm,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                ligand_km=np.array([0.1, 1.0], dtype=np.float64),
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.priors.genes, bad_lkm, lr_path)

            bad_p = tmp_dir / "bad_p.npz"
            np.savez(
                bad_p,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                competition_power=np.float64(1.5),
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.priors.genes, bad_p, lr_path)

            bad_pw = tmp_dir / "bad_pw.npz"
            np.savez(
                bad_pw,
                genes=np.array(self.priors.genes),
                cytokines=np.array(self.priors.cytokines),
                response_matrix=self.priors.response_matrix,
                pathway_comp_cyto_idx=c_idx,
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.priors.genes, bad_pw, lr_path)


if __name__ == "__main__":
    unittest.main()

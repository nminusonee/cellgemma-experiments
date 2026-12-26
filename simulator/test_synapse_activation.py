"""Unit tests for Phase 25/27 cognate-synapse effector activation, coupled stability, and hardening."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_priors(
    syn_scale: float = 2.0,
    syn_power: int = 1,
    ifng_drives_icam1: float = 0.0,
    basal_attenuation: float | None = None,
) -> CytoSigPriors:
    genes = (
        "CD3D",
        "CD3E",
        "CD3G",
        "CD247",
        "B2M",
        "ICAM1",
        "IFNG",
        "IFNGR1",
        "TNF",
        "TNFRSF1A",
        "ISG15",
        "GAPDH",
    )
    cytokines = ("IFNG", "TNFA")
    resp = np.zeros((len(genes), 2), dtype=np.float64)
    resp[10, 0] = 1.0  # ISG15 driven by IFNG
    if ifng_drives_icam1 != 0.0:
        resp[5, 0] = ifng_drives_icam1  # ICAM1 driven by IFNG
    lr = (
        ((6, 7),),  # IFNG -> IFNGR1
        ((8, 9),),  # TNF -> TNFRSF1A
    )
    return CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=lr,
        basal_attenuation=basal_attenuation,
        synapse_gene_idx=np.array([6, 8], dtype=np.int64),
        synapse_weights=np.array([0.8, 0.6], dtype=np.float64),
        synapse_scale=syn_scale,
        synapse_cognate_power=syn_power,
        synapse_tcr_gene_idx=np.array([0, 1, 2, 3], dtype=np.int64),
        synapse_tgt_gene_idx=np.array([4, 5], dtype=np.int64),
    )


def _tcell_vec(ifng: float = 1.0, tnf: float = 1.0) -> np.ndarray:
    return np.array([5.0, 5.0, 5.0, 5.0, 1.0, 1.0, ifng, 1.0, tnf, 1.0, 0.0, 2.0], dtype=np.float64)


def _tumor_vec(b2m: float = 5.0, icam1: float = 5.0) -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 0.0, b2m, icam1, 0.0, 5.0, 0.0, 5.0, 0.0, 2.0], dtype=np.float64)


class TestSynapseActivation(unittest.TestCase):
    def test_default_off_backward_compatible(self) -> None:
        priors = _make_priors(syn_scale=2.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        m_off = op_off.pairwise_message(_tcell_vec(), _tumor_vec(), contact=1.0, cognate=1.0)
        m_on = op_on.pairwise_message(_tcell_vec(), _tumor_vec(), contact=1.0, cognate=1.0)
        self.assertEqual(m_off[6], 0.0)
        self.assertGreater(m_on[6], 0.5)
        self.assertGreater(m_on[8], 0.3)

    def test_non_tcell_receiver_is_exactly_zero(self) -> None:
        priors = _make_priors(syn_scale=2.0)
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        m_neo = op.pairwise_message(_tumor_vec(), _tcell_vec(), contact=1.0, cognate=1.0)
        self.assertEqual(m_neo[6], 0.0)
        self.assertEqual(m_neo[8], 0.0)

    def test_transwell_and_cognate_gating(self) -> None:
        priors = _make_priors(syn_scale=2.0, syn_power=2)
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell, tumor = _tcell_vec(), _tumor_vec()
        m_tw = op.pairwise_message(tcell, tumor, contact=0.0, cognate=1.0)
        self.assertEqual(m_tw[6], 0.0)
        m_cog = op.pairwise_message(tcell, tumor, contact=1.0, cognate=1.0)
        m_nc = op.pairwise_message(tcell, tumor, contact=1.0, cognate=0.3)
        self.assertAlmostEqual(m_nc[6], m_cog[6] * (0.3 ** 2), places=10)

    def test_fail_closed_missing_prior(self) -> None:
        priors = CytoSigPriors(
            genes=("IFNG", "IFNGR1"),
            cytokines=("IFNG",),
            response_matrix=np.zeros((2, 1)),
            cytokine_lr_edges=(((0, 1),),),
        )
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))

    def test_fail_closed_partial_tcr_subunits_and_explicit_override(self) -> None:
        priors = replace(_make_priors(syn_scale=2.0), synapse_tcr_gene_idx=np.array([0, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        op_ok = PairwiseCytoSigOperator(
            priors,
            PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands", allow_partial_tcr_subunits=True),
        )
        self.assertGreater(op_ok.pairwise_message(_tcell_vec(), _tumor_vec())[6], 0.5)

    def test_fail_closed_synapse_validation_bounds_power_and_duplicates(self) -> None:
        base = _make_priors(syn_scale=2.0)
        cfg = PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands")
        # Invalid cognate power
        for bad_pow in (0, -1, True):
            with self.assertRaises(ValueError):
                PairwiseCytoSigOperator(replace(base, synapse_cognate_power=bad_pow), cfg)  # type: ignore[arg-type]
        # Out-of-bounds indices
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(replace(base, synapse_gene_idx=np.array([6, 99], dtype=np.int64)), cfg)
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(replace(base, synapse_tcr_gene_idx=np.array([0, 1, 2, 99], dtype=np.int64)), cfg)
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(replace(base, synapse_tgt_gene_idx=np.array([4, 99], dtype=np.int64)), cfg)
        # Duplicate TCR/TGT indices rejected
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(replace(base, synapse_tcr_gene_idx=np.array([0, 1, 2, 2], dtype=np.int64)), cfg)
        with self.assertRaises(ValueError):
            PairwiseCytoSigOperator(replace(base, synapse_tgt_gene_idx=np.array([4, 4], dtype=np.int64)), cfg)
        # Duplicate synapse_gene_idx accumulates cleanly via np.add.at (not silent overwrite)
        dup = replace(
            base,
            synapse_gene_idx=np.array([6, 6], dtype=np.int64),
            synapse_weights=np.array([0.4, 0.4], dtype=np.float64),
        )
        m_single = PairwiseCytoSigOperator(base, cfg).pairwise_message(_tcell_vec(), _tumor_vec())
        m_dup = PairwiseCytoSigOperator(dup, cfg).pairwise_message(_tcell_vec(), _tumor_vec())
        self.assertAlmostEqual(m_dup[6], m_single[6], places=12)

    def test_juxtacrine_scale_defaults_fail_closed_to_zero(self) -> None:
        priors = replace(
            _make_priors(syn_scale=0.0),
            is_juxtacrine=np.array([False, True], dtype=bool),
            juxtacrine_scale=None,
        )
        priors.response_matrix[11, 1] = 2.0  # TNFA (marked juxtacrine) -> GAPDH
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(response_threshold=0.0))
        msg = op.pairwise_message(_tumor_vec(), _tcell_vec(ifng=0.0, tnf=5.0))
        self.assertEqual(msg[11], 0.0)

    def test_n_cell_permutation_invariance(self) -> None:
        priors = _make_priors(syn_scale=2.0)
        op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = _tcell_vec()
        t1 = _tumor_vec(5.0, 5.0)
        t2 = _tumor_vec(3.0, 2.0)
        adj = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((3, 3)), soluble=np.ones((3, 3)), cognate=np.ones((3, 3)))
        s_a = np.stack([tcell, t1, t2])
        s_b = np.stack([tcell, t2, t1])
        np.testing.assert_allclose(op.aggregate_messages(s_a, adj, ctx)[0], op.aggregate_messages(s_b, adj, ctx)[0])

    def test_loop_gain_invariant_to_synapse_source(self) -> None:
        priors = _make_priors(syn_scale=4.0, ifng_drives_icam1=0.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        states = np.stack([_tcell_vec(ifng=0.0, tnf=0.0), _tumor_vec()])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
        rho_off = op_off.estimate_intercellular_loop_gain(states, adj, edge_context=ctx)
        rho_on = op_on.estimate_intercellular_loop_gain(states, adj, edge_context=ctx)
        self.assertAlmostEqual(rho_off, rho_on, places=12)
        self.assertLess(rho_on, 1.0)

    def test_true_coupled_synapse_loop_gain_detects_ifng_icam1_feedback(self) -> None:
        """When IFNG drives ICAM1 on target, estimate_intercellular_loop_gain catches CD8[IFNG]->Tumor[ICAM1]->CD8[IFNG]."""
        priors = _make_priors(syn_scale=4.0, ifng_drives_icam1=1.2, basal_attenuation=0.017)
        cfg = PairwiseCytoSigConfig(
            normalize_scale=True,
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
            step_scale=1.0,
            response_threshold=0.0,
            synapse_activation_mode="cognate_tcell_ligands",
        )
        op_off = PairwiseCytoSigOperator(priors, replace(cfg, synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, cfg)
        states = np.stack([_tcell_vec(ifng=1.0, tnf=0.0), _tumor_vec(b2m=4.0, icam1=0.5)])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        rho_off = op_off.estimate_intercellular_loop_gain(states, adj, edge_context=ctx, homeostatic_targets=states)
        rho_on = op_on.estimate_intercellular_loop_gain(states, adj, edge_context=ctx, homeostatic_targets=states)
        self.assertGreater(rho_on, rho_off + 1e-3)

        stab = op_on.check_rollout_stability(states, adj, n_steps=4, dt=1.0, edge_context=ctx)
        self.assertIn("t0", stab)
        self.assertIn("t_end", stab)
        self.assertGreater(stab["max_rho_off"], 1e-3)
        self.assertTrue(np.isfinite(stab["max_real_eig_total"]))

    def test_analyze_coupled_stability_detects_noncontractive_synapse_loop(self) -> None:
        """Deliberately amplified IFNG -> ICAM1 -> IFNG loop (unclipped interior) must give rho_off > 1."""
        priors = _make_priors(syn_scale=15.0, ifng_drives_icam1=5.0, basal_attenuation=0.017)
        cfg = PairwiseCytoSigConfig(
            normalize_scale=False,
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
            step_scale=3.0,
            max_expression=200.0,
            response_threshold=0.0,
            synapse_activation_mode="cognate_tcell_ligands",
        )
        op = PairwiseCytoSigOperator(priors, cfg)
        states = np.stack([_tcell_vec(ifng=0.5, tnf=0.0), _tumor_vec(b2m=4.0, icam1=0.4)])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
        res = op.analyze_coupled_stability(states, adj, edge_context=ctx, homeostatic_targets=states, freeze_basal_load=False)
        self.assertGreater(res["rho_off"], 1.0)
        self.assertFalse(res["contractive"])

    def test_to_bundle_round_trip_preserves_basal_lkm_and_pathway_comp(self) -> None:
        priors = replace(
            _make_priors(syn_scale=2.5, syn_power=3, basal_attenuation=0.017),
            ligand_km=np.array([0.4, 0.8], dtype=np.float64),
            competition_power=2,
            pathway_competence_edges=(((10, 1.0),), ((11, 1.0),)),
            pathway_competence_km=0.35,
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            npz_path = d / "full_bundle.npz"
            lr_path = d / "lr.tsv"
            lr_path.write_text("source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\nTNF\tTNFRSF1A\n", encoding="utf-8")
            priors.to_bundle(npz_path)
            loaded = CytoSigPriors.from_npz(priors.genes, npz_path, lr_path)
            self.assertAlmostEqual(loaded.basal_attenuation, 0.017)
            self.assertEqual(loaded.competition_power, 2)
            self.assertAlmostEqual(loaded.pathway_competence_km, 0.35)
            np.testing.assert_allclose(loaded.ligand_km, [0.4, 0.8])
            self.assertEqual(loaded.pathway_competence_edges, (((10, 1.0),), ((11, 1.0),)))

    def test_eval_pairwise_subset_matches_full_message(self) -> None:
        priors = _make_priors(syn_scale=3.0, syn_power=2, ifng_drives_icam1=0.8, basal_attenuation=0.017)
        cfg = PairwiseCytoSigConfig(
            normalize_scale=True,
            edge_aggregation="expressed_mean",
            competition_power=2,
            synapse_activation_mode="cognate_tcell_ligands",
        )
        op = PairwiseCytoSigOperator(priors, cfg)
        sub_idx = op._coupled_subspace_indices()
        tcell, tumor = _tcell_vec(ifng=1.5, tnf=0.8), _tumor_vec(b2m=4.0, icam1=1.2)
        for rec, snd in ((tcell, tumor), (tumor, tcell)):
            full_msg, full_load = op._pairwise_message_and_activity(rec, snd, contact=1.0, soluble=0.8, cognate=0.7)
            sub_msg, sub_load = op._eval_pairwise_subset(rec, snd, sub_idx, contact=1.0, soluble=0.8, cognate=0.7)
            np.testing.assert_allclose(sub_msg, full_msg[sub_idx], atol=1e-13)
            self.assertAlmostEqual(sub_load, full_load, places=13)

    def test_frozen_basal_load_eliminates_silent_gene_phantom_drift(self) -> None:
        """During rollout with basal_attenuation > 0, sig_d = p_two - p_cb must be exact 0.0 on silent genes."""
        priors = _make_priors(syn_scale=4.0, ifng_drives_icam1=1.0, basal_attenuation=0.017)
        cfg = PairwiseCytoSigConfig(
            normalize_scale=True,
            edge_aggregation="expressed_mean",
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
            step_scale=1.5,
            synapse_activation_mode="cognate_tcell_ligands",
        )
        op_two = PairwiseCytoSigOperator(priors, cfg)
        op_cb = PairwiseCytoSigOperator(
            replace(priors, response_matrix=np.zeros_like(priors.response_matrix)),
            replace(cfg, synapse_activation_mode="none"),
        )
        states = np.stack([_tcell_vec(ifng=0.5, tnf=0.5), _tumor_vec(b2m=4.0, icam1=0.6)])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        end_two = op_two.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=2.0, edge_context=ctx)
        end_cb = op_cb.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=2.0, edge_context=ctx)
        sig_tcell = end_two[0] - end_cb[0]
        # GAPDH (idx 11), CD3D..CD247 (0..3), B2M (4) receive zero signaling drive -> exact 0.0
        for silent_idx in (0, 1, 2, 3, 4, 11):
            self.assertEqual(sig_tcell[silent_idx], 0.0)
        # IFNG (idx 6) is strongly induced
        self.assertGreater(sig_tcell[6], 0.5)

    def test_thread_safety_bit_identity(self) -> None:
        """Concurrent rollout calls on a shared operator instance must be bit-for-bit identical."""
        priors = _make_priors(syn_scale=3.0, ifng_drives_icam1=0.7, basal_attenuation=0.017)
        cfg = PairwiseCytoSigConfig(
            normalize_scale=True,
            dynamics_mode="equilibrium_etd",
            integrator="etd2",
            synapse_activation_mode="cognate_tcell_ligands",
        )
        op = PairwiseCytoSigOperator(priors, cfg)
        self.assertFalse(hasattr(op, "_last_active_load"))
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
        cases = [
            np.stack([_tcell_vec(ifng=0.2 * k, tnf=0.1 * k), _tumor_vec(b2m=3.0 + 0.3 * k, icam1=1.0 + 0.2 * k)])
            for k in range(1, 9)
        ]
        expected = [
            op.rollout(st, adj, n_steps=4, dt=1.0, homeostatic_targets=st, edge_context=ctx)
            for st in cases
        ]
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(op.rollout, st, adj, 4, 1.0, st, 1.0, False, ctx)
                for st in cases * 3
            ]
            got = [f.result() for f in futs]
        self.assertFalse(hasattr(op, "_last_active_load"))
        for i, arr in enumerate(got):
            np.testing.assert_array_equal(arr, expected[i % len(cases)])

    def test_to_bundle_from_npz_round_trip_with_synapse(self) -> None:
        priors = _make_priors(syn_scale=3.5, syn_power=3, ifng_drives_icam1=0.5, basal_attenuation=0.017)
        priors = replace(priors, alpha_cal=2.5, competition_power=2, juxtacrine_scale=0.0)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            npz_path = d / "bundle.npz"
            lr_path = d / "lr.tsv"
            lr_path.write_text("source_genesymbol\ttarget_genesymbol\nIFNG\tIFNGR1\nTNF\tTNFRSF1A\n", encoding="utf-8")
            priors.to_bundle(npz_path)
            loaded = CytoSigPriors.from_npz(priors.genes, npz_path, lr_path)
            self.assertAlmostEqual(loaded.synapse_scale, 3.5)
            self.assertEqual(loaded.synapse_cognate_power, 3)
            np.testing.assert_array_equal(loaded.synapse_gene_idx, priors.synapse_gene_idx)
            np.testing.assert_allclose(loaded.synapse_weights, priors.synapse_weights)
            np.testing.assert_array_equal(loaded.synapse_tcr_gene_idx, priors.synapse_tcr_gene_idx)
            np.testing.assert_array_equal(loaded.synapse_tgt_gene_idx, priors.synapse_tgt_gene_idx)
            # Also verify synapse_tgt_floor & synapse_use_gene_confidence round-trip and runtime behavior
            p27 = replace(priors, synapse_tgt_floor=0.25, synapse_use_gene_confidence=False, gene_confidence=np.full(len(priors.genes), 0.1))
            npz_p27 = d / "bundle_p27.npz"
            p27.to_bundle(npz_p27)
            loaded_p27 = CytoSigPriors.from_npz(priors.genes, npz_p27, lr_path)
            self.assertAlmostEqual(loaded_p27.synapse_tgt_floor, 0.25)
            self.assertFalse(loaded_p27.synapse_use_gene_confidence)
            op_decoupled = PairwiseCytoSigOperator(
                loaded_p27, PairwiseCytoSigConfig(normalize_scale=True, synapse_activation_mode="cognate_tcell_ligands")
            )
            op_coupled = PairwiseCytoSigOperator(
                replace(loaded_p27, synapse_use_gene_confidence=True),
                PairwiseCytoSigConfig(normalize_scale=True, synapse_activation_mode="cognate_tcell_ligands"),
            )
            m_dec = op_decoupled.pairwise_message(_tcell_vec(), _tumor_vec())
            m_cpl = op_coupled.pairwise_message(_tcell_vec(), _tumor_vec())
            # Decoupled ignores 0.1 gene_confidence -> 10x larger synapse drive on IFNG
            self.assertAlmostEqual(m_dec[6], 10.0 * m_cpl[6], places=10)
            # Floor-protected target gate rejects trace target marker below 0.25*RMS
            trace_tgt = _tumor_vec(b2m=5.0, icam1=0.05)
            m_trace = op_decoupled.pairwise_message(_tcell_vec(ifng=0.0, tnf=0.0), trace_tgt)
            self.assertEqual(m_trace[6], 0.0)
            # Also verify 1-element 1D scalar arrays (NumPy 2.x safety)
            npz_1d = d / "bundle_1d.npz"
            with np.load(npz_path, allow_pickle=False) as z:
                raw = {k: z[k] for k in z.files}
            raw["alpha_cal"] = np.array([2.5], dtype=np.float64)
            raw["synapse_scale"] = np.array([3.5], dtype=np.float64)
            raw["synapse_cognate_power"] = np.array([3], dtype=np.int64)
            np.savez_compressed(npz_1d, **raw)
            loaded_1d = CytoSigPriors.from_npz(priors.genes, npz_1d, lr_path)
            self.assertAlmostEqual(loaded_1d.alpha_cal, 2.5)
            self.assertAlmostEqual(loaded_1d.synapse_scale, 3.5)
            self.assertEqual(loaded_1d.synapse_cognate_power, 3)

    def test_single_cd3_subunit_does_not_leak(self) -> None:
        """Off-lineage expression of a single CD3 subunit (e.g. CD3D-only in hepatocytes) must give 0."""
        priors = _make_priors(syn_scale=4.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        hep = np.array([5.0, 0.0, 0.0, 0.0, 4.0, 4.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0])  # CD3D=5 only
        imac = _tumor_vec()
        np.testing.assert_array_equal(
            op_on.pairwise_message(hep, imac, contact=1.0, cognate=1.0),
            op_off.pairwise_message(hep, imac, contact=1.0, cognate=1.0),
        )

    def test_single_target_marker_does_not_leak(self) -> None:
        """Sender expressing only one of B2M/ICAM1 must not trigger synapse burst."""
        priors = _make_priors(syn_scale=4.0)
        op_off = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="none"))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = _tcell_vec(ifng=0.0, tnf=0.0)
        partial_tgt = _tumor_vec(b2m=5.0, icam1=0.0)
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
        hsc = np.array([0.8, 0.05, 0.04, 0.03, 4.0, 3.0, 0.0, 1.0, 0.0, 1.0, 0.0, 5.0])
        ico = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 3.0, 0.0, 5.0, 0.0, 5.0, 0.0, 5.0])
        np.testing.assert_array_equal(
            op_on.pairwise_message(hsc, ico, contact=1.0, cognate=1.0),
            op_off.pairwise_message(hsc, ico, contact=1.0, cognate=1.0),
        )

    def test_synapse_fires_with_juxtacrine_mask_and_zero_paracrine_sender(self) -> None:
        """Cognate synapse must still fire when is_juxtacrine is set and sender has zero paracrine ligands."""
        priors = replace(_make_priors(syn_scale=4.0), is_juxtacrine=np.array([False, True], dtype=bool))
        op_on = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(synapse_activation_mode="cognate_tcell_ligands"))
        tcell = _tcell_vec(ifng=0.0, tnf=0.0)
        probe = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        msg = op_on.pairwise_message(tcell, probe, contact=1.0, cognate=1.0)
        self.assertGreater(msg[6], 0.5)  # IFNG induced


if __name__ == "__main__":
    unittest.main()

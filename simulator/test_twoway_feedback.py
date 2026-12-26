"""Unit tests for Phase 28 bidirectional two-way feedback physics & channels."""
from __future__ import annotations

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


def _make_twoway_priors(
    *,
    syn_scale: float = 2.0,
    syn_fast_scale: float = 3.0,
    syn_fast_rate_mult: float = 4.0,
    chk_scale: float = 1.5,
    adh_scale: float = 0.25,
    basal_attenuation: float = 0.017,
    autocrine_mode: str | None = "excess_first",
) -> CytoSigPriors:
    genes = (
        "CD3D",       # 0
        "CD3E",       # 1
        "CD3G",       # 2
        "CD247",      # 3
        "B2M",        # 4
        "HLA-A",      # 5
        "HLA-B",      # 6
        "TAPBP",      # 7
        "ICAM1",      # 8
        "IFNG",       # 9
        "IFNGR1",     # 10
        "TNF",        # 11
        "TNFRSF1A",   # 12
        "ISG15",      # 13
        "CXCL10",     # 14
        "CD274",      # 15 (PD-L1)
        "PDCD1LG2",   # 16 (PD-L2)
        "PDCD1",      # 17 (PD-1)
        "NR4A1",      # 18 (intracellular TCR TF)
        "GAPDH",      # 19 (silent housekeeping)
    )
    cytokines = ("IFNG", "TNFA")
    resp = np.zeros((len(genes), 2), dtype=np.float64)
    # IFNG drives tumor ISGs, CD274 (PD-L1), and ICAM1
    resp[13, 0] = 2.0   # ISG15
    resp[14, 0] = 2.2   # CXCL10
    resp[15, 0] = 1.5   # CD274
    resp[8, 0] = 1.2    # ICAM1
    # TNF drives CXCL10 modestly
    resp[14, 1] = 1.0
    lr = (
        ((9, 10),),   # IFNG -> IFNGR1
        ((11, 12),),  # TNF -> TNFRSF1A
    )
    return CytoSigPriors(
        genes=genes,
        cytokines=cytokines,
        response_matrix=resp,
        cytokine_lr_edges=lr,
        ligand_km=np.array([0.25, 0.25], dtype=np.float64),
        competition_power=2,
        basal_attenuation=basal_attenuation,
        synapse_gene_idx=np.array([18], dtype=np.int64),
        synapse_weights=np.array([1.0], dtype=np.float64),
        synapse_scale=syn_scale,
        synapse_cognate_power=3,
        synapse_tcr_gene_idx=np.array([0, 1, 2, 3], dtype=np.int64),
        synapse_tgt_gene_idx=np.array([4, 5, 6, 7], dtype=np.int64),
        synapse_tgt_floor=0.25,
        synapse_use_gene_confidence=False,
        autocrine_mode=autocrine_mode,
        synapse_fast_gene_idx=np.array([9, 11], dtype=np.int64),
        synapse_fast_weights=np.array([0.8, 0.6], dtype=np.float64),
        synapse_fast_scale=syn_fast_scale,
        synapse_fast_rate_mult=syn_fast_rate_mult,
        checkpoint_rec_gene_idx=np.array([17], dtype=np.int64),
        checkpoint_lig_gene_idx=np.array([15, 16], dtype=np.int64),
        checkpoint_scale=chk_scale,
        checkpoint_km=0.5,
        checkpoint_floor=0.25,
        synapse_adh_gene_idx=np.array([8], dtype=np.int64),
        synapse_adh_scale=adh_scale,
        synapse_adh_floor=0.25,
    )


def _tcell(*, ifng: float = 0.0, tnf: float = 0.0, pdcd1: float = 0.0) -> np.ndarray:
    x = np.zeros(20, dtype=np.float64)
    x[0:4] = 4.0       # CD3D/E/G/247
    x[4:8] = 2.0       # MHC-I
    x[9] = ifng
    x[10] = 1.5        # IFNGR1
    x[11] = tnf
    x[12] = 1.5        # TNFRSF1A
    x[17] = pdcd1
    x[19] = 3.0        # GAPDH
    return x


def _tumor(
    *,
    b2m: float = 4.0,
    ifngr1: float = 4.0,
    ifng_bg: float = 0.0,
    cd274: float = 0.0,
    pdcd1lg2: float = 0.0,
    icam1: float = 0.2,
) -> np.ndarray:
    x = np.zeros(20, dtype=np.float64)
    x[4] = b2m
    x[5:8] = 4.0       # HLA-A, HLA-B, TAPBP
    x[8] = icam1
    x[9] = ifng_bg
    x[10] = ifngr1
    x[12] = 3.0        # TNFRSF1A
    x[15] = cd274
    x[16] = pdcd1lg2
    x[19] = 3.0        # GAPDH
    return x


def _make_cfg(**overrides) -> PairwiseCytoSigConfig:
    base = dict(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=1.5,
        competition_power=2,
        response_threshold=0.25,
        synapse_activation_mode="cognate_tcell_ligands",
        autocrine_mode="excess_first",
    )
    base.update(overrides)
    return PairwiseCytoSigConfig(**base)


class TestTwoWayFeedback(unittest.TestCase):
    def test_excess_first_homotypic_invariance_and_trace_bg_recovery(self) -> None:
        priors = _make_twoway_priors(syn_scale=0.0, syn_fast_scale=0.0, chk_scale=0.0, adh_scale=0.0)
        op_leg = PairwiseCytoSigOperator(priors, _make_cfg(synapse_activation_mode="none", autocrine_mode="legacy_post_sat"))
        op_exc = PairwiseCytoSigOperator(priors, _make_cfg(synapse_activation_mode="none", autocrine_mode="excess_first"))

        # Exact homotypic invariance: receiver == sender -> 0.0
        mel = _tumor(ifng_bg=0.15)
        np.testing.assert_array_equal(op_exc.cytokine_activity(mel, mel), np.zeros(2))
        np.testing.assert_array_equal(op_exc.pairwise_message(mel, mel), np.zeros(20))

        # Mel624-like trace tumor IFNG background + modest 6h T-cell IFNG burst
        t_modest = _tcell(ifng=0.6)
        act_leg = op_leg.cytokine_activity(mel, t_modest)[0]
        act_exc = op_exc.cytokine_activity(mel, t_modest)[0]
        self.assertGreater(act_exc, 1.5 * act_leg)

        # delta_occ: exact homotypic invariance, recovers trace-bg IFNG, AND suppresses saturated constitutive autocrine
        op_occ = PairwiseCytoSigOperator(priors, _make_cfg(synapse_activation_mode="none", autocrine_mode="delta_occ"))
        np.testing.assert_array_equal(op_occ.cytokine_activity(mel, mel), np.zeros(2))
        act_occ = op_occ.cytokine_activity(mel, t_modest)[0]
        self.assertGreater(act_occ, 1.4 * act_leg)
        # Constitutive high autocrine ligand (both tumor & T express high IFNG): delta_occ suppresses unlike excess_first
        mel_hi = _tumor(ifng_bg=5.0)
        t_hi = _tcell(ifng=7.0)
        self.assertLess(op_occ.cytokine_activity(mel_hi, t_hi)[0], 0.5 * op_exc.cytokine_activity(mel_hi, t_hi)[0])

    def test_6h_fast_burst_twoway_gt_oneway_isg_cascade(self) -> None:
        priors = _make_twoway_priors(syn_scale=2.0, syn_fast_scale=4.0, syn_fast_rate_mult=4.0, chk_scale=0.0, adh_scale=0.0)
        op_fast = PairwiseCytoSigOperator(priors, _make_cfg())
        op_slow_only = PairwiseCytoSigOperator(replace(priors, synapse_fast_rate_mult=1.0), _make_cfg())
        op_cb = PairwiseCytoSigOperator(
            replace(priors, response_matrix=np.zeros_like(priors.response_matrix)),
            _make_cfg(synapse_activation_mode="none"),
        )

        # Basal T cell has 0 IFNG/TNF; at 6h (rate=0.25), fast channel must induce strong T->Tumor ISGs
        states = np.stack([_tcell(ifng=0.0, tnf=0.0), _tumor(ifng_bg=0.05)])
        adj_two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        adj_one_tgt = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        end_two = op_fast.rollout(states, adj_two, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=0.25, edge_context=ctx)
        end_one_tgt = op_fast.rollout(states, adj_one_tgt, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=0.25, edge_context=ctx)
        end_slow = op_slow_only.rollout(states, adj_two, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=0.25, edge_context=ctx)
        end_cb = op_cb.rollout(states, adj_two, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=0.25, edge_context=ctx)

        # Fast channel surges IFNG much stronger at 6h while intracellular NR4A1 stays on slow timescale
        self.assertGreater(end_two[0, 9], end_slow[0, 9] * 2.0)
        self.assertAlmostEqual(end_two[0, 18], end_slow[0, 18], delta=0.01)
        # Tumor ISG15 & CXCL10 show genuine two_way > one_way cascade at 6h
        self.assertGreater(end_two[1, 13], end_one_tgt[1, 13] + 0.1)
        self.assertGreater(end_two[1, 14], end_one_tgt[1, 14] + 0.1)
        # Silent GAPDH has exact 0.0 drift vs cb_only
        self.assertEqual(end_two[0, 19] - end_cb[0, 19], 0.0)
        self.assertEqual(end_two[1, 19] - end_cb[1, 19], 0.0)

    def test_checkpoint_brake_and_anti_pd1_rescue(self) -> None:
        priors = _make_twoway_priors(syn_scale=2.0, syn_fast_scale=3.0, chk_scale=2.0, adh_scale=0.0)
        op = PairwiseCytoSigOperator(priors, _make_cfg())
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ones = np.ones((2, 2), dtype=np.float64)

        # PD-1+ T cell with PD-L1+ tumor vs PD-L1- tumor vs anti-PD-1 blockade
        st_pdl1_hi = np.stack([_tcell(pdcd1=3.0), _tumor(cd274=3.0)])
        st_pdl1_lo = np.stack([_tcell(pdcd1=3.0), _tumor(cd274=0.0)])
        st_pdl2_hi = np.stack([_tcell(pdcd1=3.0), _tumor(cd274=0.0, pdcd1lg2=3.0)])

        ctx_active = EdgeContext(contact=ones, soluble=ones, cognate=ones, checkpoint_blockade=np.zeros((2, 2)))
        ctx_block = EdgeContext(contact=ones, soluble=ones, cognate=ones, checkpoint_blockade=ones)

        end_hi = op.rollout(st_pdl1_hi, adj, n_steps=4, dt=1.0, homeostatic_targets=st_pdl1_hi, relaxation_rate=1.0, edge_context=ctx_active)
        end_lo = op.rollout(st_pdl1_lo, adj, n_steps=4, dt=1.0, homeostatic_targets=st_pdl1_lo, relaxation_rate=1.0, edge_context=ctx_active)
        end_pdl2 = op.rollout(st_pdl2_hi, adj, n_steps=4, dt=1.0, homeostatic_targets=st_pdl2_hi, relaxation_rate=1.0, edge_context=ctx_active)
        end_blk = op.rollout(st_pdl1_hi, adj, n_steps=4, dt=1.0, homeostatic_targets=st_pdl1_hi, relaxation_rate=1.0, edge_context=ctx_block)

        # PD-L1 or PD-L2 inhibits T-cell IFNG & NR4A1
        self.assertLess(end_hi[0, 9], end_lo[0, 9] * 0.6)
        self.assertLess(end_hi[0, 18], end_lo[0, 18] * 0.6)
        self.assertLess(end_pdl2[0, 9], end_lo[0, 9] * 0.6)
        # Complete anti-PD-1/PD-L1 blockade rescues T-cell activation back to PD-L1-low level
        self.assertGreater(end_blk[0, 9], end_hi[0, 9] * 1.5)
        self.assertGreater(end_blk[0, 18], end_hi[0, 18] * 1.5)
        # Adaptive negative feedback: even with basal cd274=0, T[IFNG] induces tumor CD274 -> brakes T in two_way
        adj_one_t = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        end_one_t = op.rollout(st_pdl1_lo, adj_one_t, n_steps=4, dt=1.0, homeostatic_targets=st_pdl1_lo, relaxation_rate=1.0, edge_context=ctx_active)
        self.assertGreater(end_lo[1, 15], 0.25)   # tumor induced CD274
        self.assertLess(end_lo[0, 18], end_one_t[0, 18])  # negative feedback braked T cell in two_way vs one_way

    def test_bounded_adhesion_reinforcement_bidirectional_q4(self) -> None:
        priors = _make_twoway_priors(syn_scale=2.0, syn_fast_scale=3.0, chk_scale=0.0, adh_scale=0.4)
        # Strong IFNG -> ICAM1 induction on the 20-gene fixture so ICAM1 clears the 0.25*RMS floor
        resp = priors.response_matrix.copy()
        resp[8, 0] = 3.5
        priors = replace(priors, response_matrix=resp)
        op = PairwiseCytoSigOperator(priors, _make_cfg())
        states = np.stack([_tcell(), _tumor(icam1=0.5)])
        adj_two = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        adj_one_t = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        adj_one_tum = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        end_two = op.rollout(states, adj_two, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)
        end_one_t = op.rollout(states, adj_one_t, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)
        end_one_tum = op.rollout(states, adj_one_tum, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)

        # Tumor induced ICAM1 -> reinforces T-cell NR4A1 & IFNG (two_way > one_way on BOTH sides!)
        self.assertGreater(end_two[1, 8], 1.5)
        self.assertGreater(end_two[0, 18], end_one_t[0, 18] + 0.05)
        self.assertGreater(end_two[1, 13], end_one_tum[1, 13] + 0.1)

    def test_b2m_ko_and_ifngr1_ko_counterfactuals(self) -> None:
        priors = _make_twoway_priors(syn_scale=2.0, syn_fast_scale=3.0, chk_scale=1.0, adh_scale=0.2)
        op = PairwiseCytoSigOperator(priors, _make_cfg())
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        st_wt = np.stack([_tcell(pdcd1=1.0), _tumor(b2m=4.0, ifngr1=4.0)])
        st_b2m_ko = np.stack([_tcell(pdcd1=1.0), _tumor(b2m=0.0, ifngr1=4.0)])
        st_ifngr_ko = np.stack([_tcell(pdcd1=1.0), _tumor(b2m=4.0, ifngr1=0.0)])

        end_wt = op.rollout(st_wt, adj, n_steps=4, dt=1.0, homeostatic_targets=st_wt, relaxation_rate=1.0, edge_context=ctx)
        end_b2m = op.rollout(st_b2m_ko, adj, n_steps=4, dt=1.0, homeostatic_targets=st_b2m_ko, relaxation_rate=1.0, edge_context=ctx)
        end_ifngr = op.rollout(st_ifngr_ko, adj, n_steps=4, dt=1.0, homeostatic_targets=st_ifngr_ko, relaxation_rate=1.0, edge_context=ctx)

        # B2M-KO abolishes cognate T-cell synapse burst AND downstream tumor ISGs
        self.assertEqual(end_b2m[0, 9], 0.0)
        self.assertEqual(end_b2m[0, 18], 0.0)
        self.assertEqual(end_b2m[1, 13], 0.0)
        # IFNGR1-KO leaves T-cell synapse burst active, but abolishes tumor ISG15 & CD274 induction
        self.assertGreater(end_ifngr[0, 9], 1.0)
        self.assertEqual(end_ifngr[1, 13], 0.0)
        self.assertEqual(end_ifngr[1, 15], 0.0)
        # WT has both T activation and tumor ISG15 induction
        self.assertGreater(end_wt[0, 9], 1.0)
        self.assertGreater(end_wt[1, 13], 0.5)

    def test_single_challenge_target_viability_contraction_at_168h(self) -> None:
        priors = _make_twoway_priors(syn_scale=2.0, syn_fast_scale=3.0, chk_scale=0.0, adh_scale=0.0)
        op_rep = PairwiseCytoSigOperator(priors, _make_cfg(target_replenished=True))
        op_clr = PairwiseCytoSigOperator(priors, _make_cfg(target_replenished=False, viability_kill_rate=0.6))
        states = np.stack([_tcell(), _tumor()])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ones = np.ones((2, 2), dtype=np.float64)
        ctx_cog = EdgeContext(contact=ones, soluble=ones, cognate=ones)
        ctx_nc = EdgeContext(contact=ones, soluble=ones, cognate=np.full((2, 2), 0.3))

        # At 168h (rate = 7.0), single-challenge clearance contracts T-cell effector burst substantially
        end_rep_24 = op_rep.rollout(states, adj, n_steps=8, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx_cog)
        end_rep_168 = op_rep.rollout(states, adj, n_steps=16, dt=1.0, homeostatic_targets=states, relaxation_rate=7.0, edge_context=ctx_cog)
        end_clr_168 = op_clr.rollout(states, adj, n_steps=16, dt=1.0, homeostatic_targets=states, relaxation_rate=7.0, edge_context=ctx_cog)

        self.assertGreater(end_rep_168[0, 9], end_rep_24[0, 9] * 0.9)
        self.assertLess(end_clr_168[0, 9], end_rep_168[0, 9] * 0.3)
        self.assertLess(end_clr_168[0, 18], end_rep_168[0, 18] * 0.5)

        # Non-cognate UTD does not clear targets -> minimal difference vs replenished
        end_rep_nc = op_rep.rollout(states, adj, n_steps=16, dt=1.0, homeostatic_targets=states, relaxation_rate=7.0, edge_context=ctx_nc)
        end_clr_nc = op_clr.rollout(states, adj, n_steps=16, dt=1.0, homeostatic_targets=states, relaxation_rate=7.0, edge_context=ctx_nc)
        self.assertGreater(end_clr_nc[0, 18], end_rep_nc[0, 18] * 0.90)

    def test_exact_subset_parity_and_coupled_stability(self) -> None:
        priors = _make_twoway_priors(syn_scale=2.0, syn_fast_scale=3.0, chk_scale=1.5, adh_scale=0.3)
        op = PairwiseCytoSigOperator(priors, _make_cfg())
        sub_idx = op._coupled_subspace_indices()
        # Subspace must include checkpoint, adhesion, and fast synapse genes
        for req_idx in (8, 9, 11, 15, 16, 17, 18):
            self.assertIn(req_idx, sub_idx.tolist())

        t = _tcell(ifng=1.2, tnf=0.5, pdcd1=2.0)
        tum = _tumor(cd274=2.0, pdcd1lg2=0.8, icam1=1.5)
        for rec, snd in ((t, tum), (tum, t)):
            for blk in (0.0, 0.5, 1.0):
                full_m, full_l = op._pairwise_message_and_activity(
                    rec, snd, contact=1.0, soluble=0.9, cognate=0.8, checkpoint_blockade=blk
                )
                sub_m, sub_l = op._eval_pairwise_subset(
                    rec, snd, sub_idx, contact=1.0, soluble=0.9, cognate=0.8, checkpoint_blockade=blk
                )
                np.testing.assert_allclose(sub_m, full_m[sub_idx], atol=1e-13)
                self.assertAlmostEqual(sub_l, full_l, places=13)

        states = np.stack([t, tum])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
        stb = op.check_rollout_stability(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)
        self.assertTrue(stb["contractive"])
        self.assertLess(stb["max_rho_off"], 1.0)
        self.assertLess(stb["max_real_eig_total"], 1.0)

    def test_zero_non_tcell_leak_across_all_phase28_channels(self) -> None:
        priors = _make_twoway_priors(syn_scale=4.0, syn_fast_scale=5.0, syn_fast_rate_mult=4.0, chk_scale=2.0, adh_scale=0.5)
        op_on = PairwiseCytoSigOperator(priors, _make_cfg(target_replenished=False))
        op_off = PairwiseCytoSigOperator(priors, _make_cfg(synapse_activation_mode="none", target_replenished=True))

        # Two non-T-cell populations (e.g. fibroblast + tumor, trace CD3 below 0.25*RMS)
        non_t1 = _tumor(cd274=2.0, icam1=2.0)
        non_t1[0] = 0.05  # trace CD3D only
        non_t2 = _tumor(cd274=1.0, icam1=1.0)
        states = np.stack([non_t1, non_t2])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))

        end_on = op_on.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)
        end_off = op_off.rollout(states, adj, n_steps=4, dt=1.0, homeostatic_targets=states, relaxation_rate=1.0, edge_context=ctx)
        np.testing.assert_array_equal(end_on, end_off)

    def test_bundle_round_trip_preserves_all_phase28_fields(self) -> None:
        priors = _make_twoway_priors(
            syn_scale=2.5,
            syn_fast_scale=3.2,
            syn_fast_rate_mult=3.5,
            chk_scale=1.75,
            adh_scale=0.35,
            autocrine_mode="excess_first",
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bpath = d / "p28_bundle.npz"
            priors.to_bundle(bpath)
            loaded = CytoSigPriors.from_bundle(priors.genes, bpath)
            self.assertEqual(loaded.autocrine_mode, "excess_first")
            self.assertAlmostEqual(loaded.synapse_fast_scale, 3.2)
            self.assertAlmostEqual(loaded.synapse_fast_rate_mult, 3.5)
            np.testing.assert_array_equal(loaded.synapse_fast_gene_idx, priors.synapse_fast_gene_idx)
            np.testing.assert_allclose(loaded.synapse_fast_weights, priors.synapse_fast_weights)
            self.assertAlmostEqual(loaded.checkpoint_scale, 1.75)
            self.assertAlmostEqual(loaded.checkpoint_km, 0.5)
            self.assertAlmostEqual(loaded.checkpoint_floor, 0.25)
            np.testing.assert_array_equal(loaded.checkpoint_rec_gene_idx, priors.checkpoint_rec_gene_idx)
            np.testing.assert_array_equal(loaded.checkpoint_lig_gene_idx, priors.checkpoint_lig_gene_idx)
            self.assertAlmostEqual(loaded.synapse_adh_scale, 0.35)
            self.assertAlmostEqual(loaded.synapse_adh_floor, 0.25)
            np.testing.assert_array_equal(loaded.synapse_adh_gene_idx, priors.synapse_adh_gene_idx)

            # Bit-identical rollout after round-trip
            op1 = PairwiseCytoSigOperator(priors, _make_cfg())
            op2 = PairwiseCytoSigOperator(loaded, _make_cfg())
            st = np.stack([_tcell(pdcd1=1.5), _tumor(cd274=1.5, icam1=1.0)])
            adj = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
            ctx = EdgeContext(contact=np.ones((2, 2)), soluble=np.ones((2, 2)), cognate=np.ones((2, 2)))
            np.testing.assert_allclose(
                op1.rollout(st, adj, n_steps=4, dt=1.0, homeostatic_targets=st, edge_context=ctx),
                op2.rollout(st, adj, n_steps=4, dt=1.0, homeostatic_targets=st, edge_context=ctx),
                atol=1e-13,
            )

    def test_edge_context_checkpoint_blockade_validation(self) -> None:
        with self.assertRaises(ValueError):
            EdgeContext(checkpoint_blockade=np.array([[0.0, 1.5], [0.0, 0.0]])).validate(2)
        with self.assertRaises(ValueError):
            EdgeContext(checkpoint_blockade=np.array([[0.0, -0.1], [0.0, 0.0]])).validate(2)
        with self.assertRaises(ValueError):
            EdgeContext(checkpoint_blockade=np.zeros((3, 3))).validate(2)
        ec = EdgeContext(checkpoint_blockade=np.array([[0.0, 0.75], [0.25, 0.0]]))
        ec.validate(2)
        self.assertEqual(ec.checkpoint_blockade_factor(0, 1), 0.75)
        self.assertEqual(EdgeContext().checkpoint_blockade_factor(0, 1), 0.0)


if __name__ == "__main__":
    unittest.main()

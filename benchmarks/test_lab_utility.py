"""Unit tests for benchmarks/lab_utility.py anti-gaming and mathematical invariants."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.lab_utility import (
    TCELL_EFFECTOR_GENES,
    check_safety_guardrails,
    compute_signal_delta,
    load_progeny,
    score_q1,
    score_q2,
    score_q3a_ranking,
    score_q3b_ddx,
    score_q4_feedback_lift,
)


class TestLabUtilityMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.n_genes = 400
        self.genes = [f"G{i}" for i in range(self.n_genes - len(TCELL_EFFECTOR_GENES))] + list(TCELL_EFFECTOR_GENES)
        self.g2i = {g.upper(): i for i, g in enumerate(self.genes)}
        # Synthetic 4-pathway PROGENy (12 disjoint genes each)
        self.progeny = {
            f"PW{p}": {f"G{p * 20 + j}": 1.0 if j < 10 else -1.0 for j in range(12)}
            for p in range(4)
        }

    def test_cb_only_scores_zero_on_q1_q2_q3b(self) -> None:
        """Homeostatic/basal-only baseline (cb_only) MUST score exact 0.0 on Q1, Q2, and Q3b."""
        own = np.linspace(0.0, 5.0, self.n_genes)
        cb_hi = own * 0.98 + 0.1  # non-trivial regression-to-mean / shrinkage
        cb_lo = own * 0.98 + 0.1
        obs_hi = own.copy()
        obs_hi[:40] += 1.5
        obs_lo = own.copy()
        obs_lo[:40] += 0.2

        sig_cb = compute_signal_delta(cb_hi, cb_hi)
        q1 = score_q1(sig_cb, obs_hi - own)
        self.assertEqual(q1["prec_up_20"], 0.0)
        self.assertEqual(q1["prec_up_50"], 0.0)
        self.assertEqual(q1["enr_up_20"], 0.0)
        self.assertEqual(q1["dir_top20"], 0.0)
        self.assertEqual(q1["auprc_up"], 0.0)

        q2 = score_q2(sig_cb, obs_hi - own, self.g2i, self.progeny)
        self.assertEqual(q2["progeny_sp"], 0.0)
        self.assertEqual(q2["progeny_top3_hit"], 0.0)
        self.assertEqual(q2["combined_sp"], 0.0)
        self.assertEqual(q2["effector_sign_match"], 0.0)

        q3b = score_q3b_ddx(cb_hi - own, cb_lo - own, obs_hi - own, obs_lo - own, self.g2i, self.progeny)
        self.assertEqual(q3b["ddx_prec_up_20"], 0.0)
        self.assertEqual(q3b["ddx_auprc_up"], 0.0)
        self.assertEqual(q3b["ddx_progeny_sp"], 0.0)

    def test_perfect_vs_receiver_bias_and_tie_safe_auprc(self) -> None:
        """Perfect predictor beats receiver-bias / permuted sender; ties are averaged cleanly."""
        obs_d = np.zeros(self.n_genes)
        obs_d[:25] = 2.0
        obs_d[25:50] = -1.0

        # Perfect predictor
        sig_good = np.zeros(self.n_genes)
        sig_good[:25] = np.linspace(3.0, 1.0, 25)
        q1_good = score_q1(sig_good, obs_d)
        self.assertEqual(q1_good["prec_up_20"], 1.0)
        self.assertAlmostEqual(q1_good["auprc_up"], 1.0, places=6)
        self.assertEqual(q1_good["dir_top20"], 1.0)

        # Synthetic receiver-bias gaming: uniform constant positive boost across all genes
        sig_uniform = np.full(self.n_genes, 0.5)
        q1_unif = score_q1(sig_uniform, obs_d)
        # Uniform tie across all 400 genes should give AUPRC ~ base_rate = 25/400 = 0.0625
        self.assertAlmostEqual(q1_unif["auprc_up"], 25.0 / self.n_genes, places=3)
        self.assertGreater(q1_good["auprc_up"], q1_unif["auprc_up"] * 10.0)

    def test_q2_captures_orthogonal_tcell_effector_program(self) -> None:
        """Even when PROGENy pathways are silent, Q2 combined_sp & effector_sign_match catch T-cell activation."""
        obs_d = np.zeros(self.n_genes)
        sig_d = np.zeros(self.n_genes)
        for g in ("IFNG", "GZMB", "PRF1", "TNF", "CSF2", "IL2"):
            obs_d[self.g2i[g]] = 3.0
            sig_d[self.g2i[g]] = 1.5
        q2 = score_q2(sig_d, obs_d, self.g2i, self.progeny)
        self.assertEqual(q2["progeny_sp"], 0.0)
        self.assertGreater(q2["effector_pred"], 0.0)
        self.assertGreater(q2["effector_obs"], 0.0)
        self.assertEqual(q2["effector_sign_match"], 1.0)
        self.assertEqual(q2["effector_gene_dir"], 1.0)
        self.assertGreater(q2["combined_sp"], 0.5)

    def test_q3a_ranking_rejects_constant_predictions(self) -> None:
        r_const = score_q3a_ranking([1.0, 1.0, 1.0, 1.0], [0.5, 1.2, 2.0, 3.1])
        self.assertEqual(r_const["pairwise_acc"], 0.0)
        self.assertEqual(r_const["spearman"], 0.0)

        r_good = score_q3a_ranking([0.2, 0.5, 1.1, 2.4], [0.5, 1.2, 2.0, 3.1])
        self.assertEqual(r_good["pairwise_acc"], 1.0)
        self.assertAlmostEqual(r_good["spearman"], 1.0, places=6)

    def test_q4_lift_and_safety_guardrails(self) -> None:
        u2 = [{"prec_up_20": 0.55, "progeny_sp": 0.60}, {"prec_up_20": 0.50, "progeny_sp": 0.55}]
        u1 = [{"prec_up_20": 0.45, "progeny_sp": 0.50}, {"prec_up_20": 0.50, "progeny_sp": 0.45}]
        q4 = score_q4_feedback_lift(u2, u1, keys=("prec_up_20", "progeny_sp"))
        self.assertAlmostEqual(q4["lift_prec_up_20"], 0.05, places=6)
        self.assertEqual(q4["wins_prec_up_20"], 1.0)
        self.assertEqual(q4["ties_prec_up_20"], 1.0)
        self.assertEqual(q4["wins_progeny_sp"], 2.0)

        own = np.zeros(100)
        obs = np.zeros(100)
        obs[:20] = 2.0
        cb = np.zeros(100)
        pred_ok = np.zeros(100)
        pred_ok[:20] = 1.0
        g_ok = check_safety_guardrails(pred_ok, cb, obs, own, max_rho=0.05, non_tcell_max_abs_diff=0.0)
        self.assertTrue(g_ok["all_guardrails_pass"])

        pred_blow = np.full(100, 5.0)
        g_bad = check_safety_guardrails(pred_blow, cb, obs, own, max_rho=0.05)
        self.assertFalse(g_bad["all_guardrails_pass"])
        self.assertFalse(g_bad["non_blowup_ok"])

        g_leak = check_safety_guardrails(pred_ok, cb, obs, own, max_rho=0.05, non_tcell_max_abs_diff=1e-6)
        self.assertFalse(g_leak["leak_ok"])
        self.assertFalse(g_leak["all_guardrails_pass"])

    def test_load_progeny_long_and_wide(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_long = Path(td) / "long.tsv"
            p_long.write_text(
                "genesymbol\tlabel\tvalue\trecord_id\n"
                "STAT1\tpathway\tJAK-STAT\tr1\n"
                "STAT1\tweight\t3.5\tr1\n"
                "STAT1\tp_value\t0.001\tr1\n"
                "IRF1\tpathway\tJAK-STAT\tr2\n"
                "IRF1\tweight\t2.1\tr2\n"
                "IRF1\tp_value\t0.01\tr2\n",
                encoding="utf-8",
            )
            pw = load_progeny(p_long, top_n=1)
            self.assertEqual(pw, {"JAK-STAT": {"STAT1": 3.5}})

            p_wide = Path(td) / "wide.tsv"
            p_wide.write_text(
                "genesymbol\tpathway\tweight\tp_value\n"
                "STAT1\tJAK-STAT\t3.5\t0.001\n"
                "IRF1\tJAK-STAT\t2.1\t0.01\n",
                encoding="utf-8",
            )
            pw2 = load_progeny(p_wide, top_n=2)
            self.assertEqual(pw2, {"JAK-STAT": {"STAT1": 3.5, "IRF1": 2.1}})


if __name__ == "__main__":
    unittest.main()

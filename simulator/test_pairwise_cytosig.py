"""Unit tests for PairwiseCytoSigOperator."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


class PairwiseCytoSigOperatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.genes = ["Ifng", "Ifngr1", "Stat1", "Cd274", "Repressed", "Housekeeping"]
        self.cytosig = root / "cytosig.tsv"
        self.lr = root / "lr.tsv"

        self.cytosig.write_text(
            "IFNG\tTNFA\n"
            "STAT1\t2.0\t0.1\n"
            "CD274\t1.5\t0.2\n"
            "REPRESSED\t-1.0\t0.0\n"
            "HOUSEKEEPING\t0.02\t0.01\n",
            encoding="utf-8",
        )
        self.lr.write_text(
            "source_genesymbol\ttarget_genesymbol\n"
            "Ifng\tIfngr1\n",
            encoding="utf-8",
        )
        self.priors = CytoSigPriors.from_files(self.genes, self.cytosig, self.lr)
        self.op = PairwiseCytoSigOperator(
            self.priors,
            PairwiseCytoSigConfig(step_scale=0.5, response_threshold=0.1),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_two_cell_ifng_response(self) -> None:
        # Cell 0 = melanoma (Ifngr1=4, Ifng=0); Cell 1 = CD8 (Ifng=4, Ifngr1=0)
        mel = np.array([0.0, 4.0, 1.0, 0.5, 2.0, 3.0])
        cd8 = np.array([4.0, 0.0, 1.0, 0.5, 2.0, 3.0])
        adj = np.array([[0.0, 1.0], [1.0, 0.0]])
        nxt = self.op.step(np.stack([mel, cd8]), adj, dt=1.0)

        # Melanoma upregulates Stat1 & Cd274, downregulates Repressed, leaves Housekeeping unchanged
        self.assertGreater(nxt[0, 2], mel[2])
        self.assertGreater(nxt[0, 3], mel[3])
        self.assertLess(nxt[0, 4], mel[4])
        self.assertEqual(nxt[0, 5], mel[5])
        # CD8 has Ifngr1=0, so no IFNG response
        np.testing.assert_allclose(nxt[1], cd8)

    def test_autocrine_subtraction(self) -> None:
        x = np.array([4.0, 4.0, 1.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(self.op.pairwise_message(x, x), np.zeros_like(x))

    def test_n_cell_permutation_invariance(self) -> None:
        rng = np.random.default_rng(1)
        states = rng.uniform(0.0, 4.0, size=(5, len(self.genes)))
        adj = np.ones((5, 5)) - np.eye(5)
        out = self.op.step(states, adj)
        perm = np.array([3, 0, 4, 1, 2])
        np.testing.assert_allclose(self.op.step(states[perm], adj[np.ix_(perm, perm)]), out[perm])

    def test_juxtacrine_channel_does_not_dilute_paracrine(self) -> None:
        # Add an active juxtacrine ligand (Jag1 -> Notch1) to the same gene panel
        genes = [*self.genes, "Jag1", "Notch1"]
        lr_juxt = Path(self.tmp.name) / "lr_juxt.tsv"
        lr_juxt.write_text(
            "source_genesymbol\ttarget_genesymbol\n"
            "Ifng\tIfngr1\n"
            "Jag1\tNotch1\n",
            encoding="utf-8",
        )
        base_priors = CytoSigPriors.from_files(genes, self.cytosig, lr_juxt)
        resp_juxt = np.column_stack([base_priors.response_matrix, np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])])
        npz_path = Path(self.tmp.name) / "juxt_zero.npz"
        np.savez(
            npz_path,
            genes=np.asarray([g.upper() for g in genes]),
            cytokines=np.asarray([*base_priors.cytokines, "JAG1"]),
            response_matrix=resp_juxt,
            is_juxtacrine=np.asarray([False, False, True]),
            juxtacrine_scale=np.asarray(0.0, dtype=np.float64),
        )
        priors_zero = CytoSigPriors.from_npz(genes, npz_path, lr_juxt)
        cfg = PairwiseCytoSigConfig(step_scale=0.5, response_threshold=0.1)
        rec = np.array([0.0, 4.0, 1.0, 0.5, 2.0, 3.0, 0.0, 4.0])
        snd = np.array([4.0, 0.0, 1.0, 0.5, 2.0, 3.0, 4.0, 0.0])

        # With juxtacrine_scale=0.0, paracrine message must be bit-for-bit identical (zero dilution)
        msg_base = PairwiseCytoSigOperator(base_priors, cfg).pairwise_message(rec, snd)
        msg_zero = PairwiseCytoSigOperator(priors_zero, cfg).pairwise_message(rec, snd)
        np.testing.assert_allclose(msg_zero, msg_base, rtol=0.0, atol=1e-15)

        # With positive juxtacrine_scale, juxtacrine adds strictly on top of paracrine
        npz_pos = Path(self.tmp.name) / "juxt_pos.npz"
        np.savez(
            npz_pos,
            genes=np.asarray([g.upper() for g in genes]),
            cytokines=np.asarray([*base_priors.cytokines, "JAG1"]),
            response_matrix=resp_juxt,
            is_juxtacrine=np.asarray([False, False, True]),
            juxtacrine_scale=np.asarray(0.5, dtype=np.float64),
        )
        priors_pos = CytoSigPriors.from_npz(genes, npz_pos, lr_juxt)
        msg_pos = PairwiseCytoSigOperator(priors_pos, cfg).pairwise_message(rec, snd)
        self.assertGreater(msg_pos[2], msg_base[2])

    def test_juxtacrine_npz_fail_closed(self) -> None:
        bad_npz = Path(self.tmp.name) / "bad_juxt.npz"
        np.savez(
            bad_npz,
            genes=np.asarray([g.upper() for g in self.genes]),
            cytokines=np.asarray(["IFNG", "TNFA"]),
            response_matrix=self.priors.response_matrix,
            is_juxtacrine=np.asarray([False, True]),
            juxtacrine_scale=np.asarray(-0.1, dtype=np.float64),
        )
        with self.assertRaises(ValueError):
            CytoSigPriors.from_npz(self.genes, bad_npz, self.lr)

    def test_basal_attenuation_zero_when_unstimulated_and_active_when_signaled(self) -> None:
        npz_path = Path(self.tmp.name) / "basal_att.npz"
        np.savez(
            npz_path,
            genes=np.asarray([g.upper() for g in self.genes]),
            cytokines=np.asarray(["IFNG", "TNFA"]),
            response_matrix=self.priors.response_matrix,
            basal_attenuation=np.asarray(0.02, dtype=np.float64),
        )
        priors = CytoSigPriors.from_npz(self.genes, npz_path, self.lr)
        cfg = PairwiseCytoSigConfig(step_scale=0.5, response_threshold=0.1, dynamics_mode="equilibrium_etd")
        op = PairwiseCytoSigOperator(priors, cfg)

        mel = np.array([0.0, 4.0, 1.0, 0.5, 2.0, 3.0])
        cd8 = np.array([4.0, 0.0, 1.0, 0.5, 2.0, 3.0])
        # Zero adjacency -> zero signaling load -> exact homeostatic target (no attenuation)
        eq_zero = op.equilibrium_target(np.stack([mel, cd8]), np.zeros((2, 2)), np.stack([mel, cd8]))
        np.testing.assert_allclose(eq_zero, np.stack([mel, cd8]), atol=1e-15)

        # Coupled adjacency -> melanoma receives IFNG load (Housekeeping slightly attenuated), CD8 has 0 load
        eq_coupled = op.equilibrium_target(
            np.stack([mel, cd8]), np.array([[0.0, 1.0], [1.0, 0.0]]), np.stack([mel, cd8])
        )
        self.assertLess(eq_coupled[0, 5], mel[5])
        # Active signaling saturates near full beta_comp (matching GSE129486 calibration parity)
        self.assertAlmostEqual(eq_coupled[0, 5], mel[5] * (1.0 - 0.02), places=3)
        np.testing.assert_allclose(eq_coupled[1], cd8, atol=1e-15)

        # Subclass overriding pairwise_message (like frozen_replay.PermutedSender) must also affect load
        class ZeroSenderOp(PairwiseCytoSigOperator):
            def pairwise_message(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
                return super().pairwise_message(receiver, np.zeros_like(sender))

        op_zero_snd = ZeroSenderOp(priors, cfg)
        eq_zero_snd = op_zero_snd.equilibrium_target(
            np.stack([mel, cd8]), np.array([[0.0, 1.0], [1.0, 0.0]]), np.stack([mel, cd8])
        )
        np.testing.assert_allclose(eq_zero_snd[0], mel, atol=1e-15)

        # Fail-closed validation for out-of-range basal_attenuation
        bad_att = Path(self.tmp.name) / "bad_att.npz"
        np.savez(
            bad_att,
            genes=np.asarray([g.upper() for g in self.genes]),
            cytokines=np.asarray(["IFNG", "TNFA"]),
            response_matrix=self.priors.response_matrix,
            basal_attenuation=np.asarray(0.5, dtype=np.float64),
        )
        with self.assertRaises(ValueError):
            CytoSigPriors.from_npz(self.genes, bad_att, self.lr)


if __name__ == "__main__":
    unittest.main()

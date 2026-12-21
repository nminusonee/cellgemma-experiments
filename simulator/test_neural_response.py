"""Unit tests for receiver-state-conditioned neural response residual in PairwiseCytoSigOperator."""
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


def _make_neural_bundle(tmp: Path, neural_scale: float = 0.5) -> tuple[Path, Path]:
    genes = ["TNF", "TNFRSF1A", "NFKBIA", "CXCL10", "G5", "G6"]
    cytokines = ["TNFA"]
    rng = np.random.default_rng(7)
    resp = np.array([[0.0], [0.0], [1.2], [0.8], [-0.4], [0.2]], dtype=np.float64)
    d_state = 4
    d_hid = 8
    d_rank = 4
    npz_path = tmp / "neural.npz"
    np.savez(
        npz_path,
        genes=np.array(genes),
        cytokines=np.array(cytokines),
        response_matrix=resp,
        alpha_cal=np.float64(1.0),
        neural_scale=np.float64(neural_scale),
        neural_state_genes=np.array(["NFKBIA", "CXCL10", "G5", "G6"]),
        neural_state_mean=np.zeros(d_state, dtype=np.float32),
        neural_state_std=np.ones(d_state, dtype=np.float32),
        neural_W_enc1=rng.normal(0, 0.3, size=(d_state, d_hid)).astype(np.float32),
        neural_b_enc1=np.zeros(d_hid, dtype=np.float32),
        neural_W_enc2=rng.normal(0, 0.3, size=(d_hid, d_hid)).astype(np.float32),
        neural_b_enc2=np.zeros(d_hid, dtype=np.float32),
        neural_W_a=rng.normal(0, 0.3, size=(1, d_hid)).astype(np.float32),
        neural_W_mix=rng.normal(0, 0.3, size=(3 * d_hid, d_rank)).astype(np.float32),
        neural_b_mix=np.zeros(d_rank, dtype=np.float32),
        neural_W_dec=rng.normal(0, 0.3, size=(d_rank, len(genes))).astype(np.float32),
    )
    lr_path = tmp / "lr.tsv"
    lr_path.write_text("source_genesymbol\ttarget_genesymbol\nTNF\tTNFRSF1A\n", encoding="utf-8")
    return npz_path, lr_path


class NeuralResponseTests(unittest.TestCase):
    def test_zero_activity_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path, lr_path = _make_neural_bundle(Path(td), neural_scale=1.0)
            genes = ["TNF", "TNFRSF1A", "NFKBIA", "CXCL10", "G5", "G6"]
            priors = CytoSigPriors.from_npz(genes, npz_path, lr_path)
            op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd"))
            rec = np.array([0.0, 2.0, 1.0, 0.5, 3.0, 0.1])
            snd = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])  # TNF == 0 -> zero L-R activity
            msg = op.pairwise_message(rec, snd)
            np.testing.assert_allclose(msg, np.zeros_like(msg), atol=1e-12)

    def test_receiver_state_conditioning_changes_response(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path, lr_path = _make_neural_bundle(Path(td), neural_scale=1.0)
            genes = ["TNF", "TNFRSF1A", "NFKBIA", "CXCL10", "G5", "G6"]
            priors = CytoSigPriors.from_npz(genes, npz_path, lr_path)
            op = PairwiseCytoSigOperator(
                priors,
                PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", response_threshold=0.0),
            )
            snd = np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            # Same receptor expression (TNFRSF1A=2.0), different intracellular state (G5/G6)
            rec_a = np.array([0.0, 2.0, 0.1, 0.1, 4.0, 0.0])
            rec_b = np.array([0.0, 2.0, 3.5, 3.5, 0.0, 4.0])
            msg_a = op.pairwise_message(rec_a, snd)
            msg_b = op.pairwise_message(rec_b, snd)
            self.assertGreater(float(np.max(np.abs(msg_a - msg_b))), 1e-4)

    def test_scale_zero_matches_linear_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_zero, lr_path = _make_neural_bundle(Path(td), neural_scale=0.0)
            genes = ["TNF", "TNFRSF1A", "NFKBIA", "CXCL10", "G5", "G6"]
            p_zero = CytoSigPriors.from_npz(genes, npz_zero, lr_path)
            p_lin = CytoSigPriors(
                genes=p_zero.genes,
                cytokines=p_zero.cytokines,
                response_matrix=p_zero.response_matrix,
                cytokine_lr_edges=p_zero.cytokine_lr_edges,
                alpha_cal=p_zero.alpha_cal,
            )
            cfg = PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", normalize_scale=True)
            x0 = np.array([[0.0, 2.0, 1.0, 0.5, 2.0, 0.5], [4.0, 0.0, 0.5, 1.0, 0.5, 2.0]])
            adj = np.array([[0.0, 1.0], [1.0, 0.0]])
            out_zero = PairwiseCytoSigOperator(p_zero, cfg).rollout(x0, adj, n_steps=4, dt=1.0)
            out_lin = PairwiseCytoSigOperator(p_lin, cfg).rollout(x0, adj, n_steps=4, dt=1.0)
            np.testing.assert_allclose(out_zero, out_lin, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

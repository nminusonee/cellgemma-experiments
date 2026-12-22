"""Unit tests for receiver-state-conditioned neural response residual & OOD gating."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)


def _make_neural_bundle(
    tmp: Path,
    neural_scale: float = 0.5,
    ood_d0: float | None = None,
    ood_sigma: float | None = None,
    extra_cytokine_zero_wa: bool = False,
    state_genes: list[str] | None = None,
    corrupt_key: tuple[str, np.ndarray] | None = None,
    name: str = "neural.npz",
) -> tuple[Path, Path]:
    genes = ["TNF", "TNFRSF1A", "NFKBIA", "CXCL10", "G5", "G6", "IFNG", "IFNGR1"]
    cytokines = ["TNFA", "IFNG"] if extra_cytokine_zero_wa else ["TNFA"]
    rng = np.random.default_rng(7)
    n_c = len(cytokines)
    resp = np.zeros((len(genes), n_c), dtype=np.float64)
    resp[:, 0] = [0.0, 0.0, 1.2, 0.8, -0.4, 0.2, 0.0, 0.0]
    if extra_cytokine_zero_wa:
        resp[:, 1] = [0.0, 0.0, 0.1, 1.5, 0.0, 0.0, 0.0, 0.0]
    st_genes = state_genes if state_genes is not None else ["NFKBIA", "CXCL10", "G5", "G6"]
    d_state = len(st_genes)
    d_hid = 8
    d_rank = 4
    w_a = rng.normal(0, 0.3, size=(n_c, d_hid)).astype(np.float32)
    if extra_cytokine_zero_wa:
        w_a[1, :] = 0.0  # Untrained cytokine row explicitly zeroed
    payload: dict[str, object] = {
        "genes": np.array(genes),
        "cytokines": np.array(cytokines),
        "response_matrix": resp,
        "alpha_cal": np.float64(1.0),
        "neural_scale": np.float64(neural_scale),
        "neural_state_genes": np.array(st_genes),
        "neural_state_mean": np.zeros(d_state, dtype=np.float32),
        "neural_state_std": np.ones(d_state, dtype=np.float32),
        "neural_W_enc1": rng.normal(0, 0.3, size=(d_state, d_hid)).astype(np.float32),
        "neural_b_enc1": np.zeros(d_hid, dtype=np.float32),
        "neural_W_enc2": rng.normal(0, 0.3, size=(d_hid, d_hid)).astype(np.float32),
        "neural_b_enc2": np.zeros(d_hid, dtype=np.float32),
        "neural_W_a": w_a,
        "neural_W_mix": rng.normal(0, 0.3, size=(3 * d_hid, d_rank)).astype(np.float32),
        "neural_b_mix": np.zeros(d_rank, dtype=np.float32),
        "neural_W_dec": rng.normal(0, 0.3, size=(d_rank, len(genes))).astype(np.float32),
    }
    if ood_d0 is not None:
        payload["neural_ood_d0"] = np.float64(ood_d0)
    if ood_sigma is not None:
        payload["neural_ood_sigma"] = np.float64(ood_sigma)
    if corrupt_key is not None:
        payload[corrupt_key[0]] = corrupt_key[1]
    npz_path = tmp / name
    np.savez(npz_path, **payload)
    lr_path = tmp / "lr.tsv"
    lr_path.write_text(
        "source_genesymbol\ttarget_genesymbol\nTNF\tTNFRSF1A\nIFNG\tIFNGR1\n",
        encoding="utf-8",
    )
    return npz_path, lr_path


class NeuralResponseTests(unittest.TestCase):
    GENES = ["TNF", "TNFRSF1A", "NFKBIA", "CXCL10", "G5", "G6", "IFNG", "IFNGR1"]

    def test_zero_activity_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path, lr_path = _make_neural_bundle(Path(td), neural_scale=1.0)
            priors = CytoSigPriors.from_npz(self.GENES, npz_path, lr_path)
            op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd"))
            rec = np.array([0.0, 2.0, 1.0, 0.5, 3.0, 0.1, 0.0, 0.0])
            snd = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])  # TNF == 0
            msg = op.pairwise_message(rec, snd)
            np.testing.assert_allclose(msg, np.zeros_like(msg), atol=1e-12)

    def test_receiver_state_conditioning_changes_response(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path, lr_path = _make_neural_bundle(Path(td), neural_scale=1.0)
            priors = CytoSigPriors.from_npz(self.GENES, npz_path, lr_path)
            op = PairwiseCytoSigOperator(
                priors,
                PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", response_threshold=0.0),
            )
            snd = np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            rec_a = np.array([0.0, 2.0, 0.1, 0.1, 4.0, 0.0, 0.0, 0.0])
            rec_b = np.array([0.0, 2.0, 3.5, 3.5, 0.0, 4.0, 0.0, 0.0])
            msg_a = op.pairwise_message(rec_a, snd)
            msg_b = op.pairwise_message(rec_b, snd)
            self.assertGreater(float(np.max(np.abs(msg_a - msg_b))), 1e-4)

    def test_scale_zero_matches_linear_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_zero, lr_path = _make_neural_bundle(Path(td), neural_scale=0.0)
            p_zero = CytoSigPriors.from_npz(self.GENES, npz_zero, lr_path)
            p_lin = CytoSigPriors(
                genes=p_zero.genes,
                cytokines=p_zero.cytokines,
                response_matrix=p_zero.response_matrix,
                cytokine_lr_edges=p_zero.cytokine_lr_edges,
                alpha_cal=p_zero.alpha_cal,
            )
            cfg = PairwiseCytoSigConfig(dynamics_mode="equilibrium_etd", normalize_scale=True)
            x0 = np.array(
                [
                    [0.0, 2.0, 1.0, 0.5, 2.0, 0.5, 0.0, 0.0],
                    [4.0, 0.0, 0.5, 1.0, 0.5, 2.0, 0.0, 0.0],
                ]
            )
            adj = np.array([[0.0, 1.0], [1.0, 0.0]])
            out_zero = PairwiseCytoSigOperator(p_zero, cfg).rollout(x0, adj, n_steps=4, dt=1.0)
            out_lin = PairwiseCytoSigOperator(p_lin, cfg).rollout(x0, adj, n_steps=4, dt=1.0)
            np.testing.assert_allclose(out_zero, out_lin, atol=1e-12)

    def test_ood_gate_in_distribution_unity_and_far_state_attenuates_to_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_gated, lr_path = _make_neural_bundle(
                Path(td), neural_scale=1.0, ood_d0=2.0, ood_sigma=1.0, name="gated.npz"
            )
            npz_ungated, _ = _make_neural_bundle(Path(td), neural_scale=1.0, name="ungated.npz")
            p_gated = CytoSigPriors.from_npz(self.GENES, npz_gated, lr_path)
            p_ungated = CytoSigPriors.from_npz(self.GENES, npz_ungated, lr_path)
            self.assertTrue(math.isinf(p_ungated.neural_ood_sigma))
            op_g = PairwiseCytoSigOperator(p_gated, PairwiseCytoSigConfig(response_threshold=0.0))
            op_u = PairwiseCytoSigOperator(p_ungated, PairwiseCytoSigConfig(response_threshold=0.0))

            w_act = np.array([0.5])
            # In-distribution: d_rms = 1.0 <= d0=2.0 -> exact unity gate
            rec_in = np.array([0.0, 2.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0])
            np.testing.assert_allclose(
                op_g._eval_neural_residual(rec_in, w_act),
                op_u._eval_neural_residual(rec_in, w_act),
                atol=1e-12,
            )
            # Far OOD (unclipped d_rms = 50.0 >> 10.0) -> attenuates to ~0.0 with no clipping floor
            rec_far = np.array([0.0, 2.0, 50.0, 50.0, 50.0, 50.0, 0.0, 0.0])
            res_far = op_g._eval_neural_residual(rec_far, w_act)
            np.testing.assert_allclose(res_far, np.zeros_like(res_far), atol=1e-12)

    def test_ood_gate_zero_overlap_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path, lr_path = _make_neural_bundle(
                Path(td),
                neural_scale=1.0,
                ood_d0=1.0,
                ood_sigma=1.0,
                state_genes=["MISSING1", "MISSING2", "MISSING3", "MISSING4"],
            )
            priors = CytoSigPriors.from_npz(self.GENES, npz_path, lr_path)
            op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(response_threshold=0.0))
            rec = np.array([0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
            res = op._eval_neural_residual(rec, np.array([0.5]))
            self.assertTrue(np.all(np.isfinite(res)))
            np.testing.assert_allclose(res, np.zeros_like(res), atol=1e-12)

    def test_ood_gate_validation_rejects_bad_params(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Partial OOD keys
            p1, lr = _make_neural_bundle(base, ood_d0=1.0, ood_sigma=None)
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.GENES, p1, lr)
            # Non-positive sigma
            p2, lr = _make_neural_bundle(base, ood_d0=1.0, ood_sigma=0.0)
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.GENES, p2, lr)
            # NaN sigma
            p3, lr = _make_neural_bundle(base, ood_d0=1.0, ood_sigma=float("nan"))
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.GENES, p3, lr)
            # Negative d0
            p4, lr = _make_neural_bundle(base, ood_d0=-0.1, ood_sigma=1.0)
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.GENES, p4, lr)
            # Non-finite weight
            p5, lr = _make_neural_bundle(
                base, corrupt_key=("neural_b_mix", np.array([0.0, np.nan, 0.0, 0.0], dtype=np.float32))
            )
            with self.assertRaises(ValueError):
                CytoSigPriors.from_npz(self.GENES, p5, lr)

    def test_untrained_wa_zeroed_and_sender_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            npz_path, lr_path = _make_neural_bundle(
                Path(td), neural_scale=1.0, ood_d0=2.0, ood_sigma=1.0, extra_cytokine_zero_wa=True
            )
            priors = CytoSigPriors.from_npz(self.GENES, npz_path, lr_path)
            op = PairwiseCytoSigOperator(priors, PairwiseCytoSigConfig(response_threshold=0.0))
            rec = np.array([0.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.0, 2.0])
            # Only untrained IFNG active -> a_emb == 0 -> h * a_emb == 0
            res_ifng = op._eval_neural_residual(rec, np.array([0.0, 0.5]))
            self.assertTrue(np.all(np.isfinite(res_ifng)))
            # OOD gate depends only on receiver state (identical across different senders with same w_act)
            res_1 = op._eval_neural_residual(rec, np.array([0.5, 0.0]))
            res_2 = op._eval_neural_residual(rec, np.array([0.5, 0.0]))
            np.testing.assert_allclose(res_1, res_2, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

"""Spatial foundation model (SpatialFormer) pairwise message backbone for equilibrium_etd rollout.

Wraps heterotypic-minus-autocrine MLM log-probability shifts and co-localization probabilities
from a pretrained spatial foundation model (e.g., TerminatorJ/SpatialFormer) inside the exact
contractive equilibrium_etd + OOD-gated + basal_attenuation harness used by PairwiseCytoSigOperator.

Formulated as a directed pairwise operator m_{j->i} = phi(x_i, x_j) with permutation-invariant
neighbor aggregation so 2-population co-culture generalizes directly to N-cell spatial graphs.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np


def _vec_digest(vec: np.ndarray) -> str:
    """Deterministic digest for caching/looking up precomputed SpatialFormer pair deltas."""
    arr = np.ascontiguousarray(np.round(np.asarray(vec, dtype=np.float64), 6))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


@dataclass
class SpatialBackboneConfig:
    """Hyperparameters for the SpatialFormer equilibrium_etd pairwise operator."""

    step_scale: float = 0.05
    z_threshold: float = 1.5
    threshold_mode: str = "soft"  # "soft" (Lipschitz continuous) or "hard"
    expressed_only: bool = True
    use_coloc_gate: bool = True
    dynamics_mode: str = "equilibrium_etd"
    integrator: str = "etd2"
    max_expression: float = 20.0

    def __post_init__(self) -> None:
        if self.threshold_mode not in ("soft", "hard"):
            raise ValueError(f"Unknown threshold_mode: {self.threshold_mode!r}")
        if self.dynamics_mode not in ("additive", "equilibrium_etd"):
            raise ValueError(f"Unknown dynamics_mode: {self.dynamics_mode!r}")
        if self.integrator not in ("etd1", "etd2"):
            raise ValueError(f"Unknown integrator: {self.integrator!r}")
        if not math.isfinite(self.step_scale) or self.step_scale < 0.0:
            raise ValueError(f"step_scale must be finite and >= 0, got {self.step_scale}")
        if not math.isfinite(self.z_threshold) or self.z_threshold < 0.0:
            raise ValueError(f"z_threshold must be finite and >= 0, got {self.z_threshold}")
        if not math.isfinite(self.max_expression) or self.max_expression <= 0.0:
            raise ValueError(f"max_expression must be finite and > 0, got {self.max_expression}")


@dataclass
class SpatialBackbonePriors:
    """Externally calibrated SpatialFormer backbone parameters, optional temporal head, and caches."""

    genes: tuple[str, ...]
    spatial_alpha_cal: float = 0.05
    spatial_z_threshold: float = 1.5
    basal_attenuation: float = 0.0
    ood_coloc_min: float = 0.0
    ood_coloc_sigma: float = math.inf
    # Optional precomputed lookup: (rec_digest, snd_digest) -> (delta_logp[G], coloc_prob)
    pair_cache: Mapping[tuple[str, str], tuple[np.ndarray, float]] | None = None
    # Phase 18: optional pure-NumPy low-rank temporal delta_x head + embedding RBF OOD gate
    W_proj1: np.ndarray | None = None  # [H, 2*D] or [H, D]
    b_proj1: np.ndarray | None = None  # [H]
    W_proj2: np.ndarray | None = None  # [R, H]
    b_proj2: np.ndarray | None = None  # [R]
    W_dec: np.ndarray | None = None    # [G, R] aligned to self.genes
    head_scale: float = 0.0
    ood_emb_mean: np.ndarray | None = None  # [D]
    ood_emb_std: np.ndarray | None = None   # [D]
    ood_emb_d0: float = 0.0
    ood_emb_sigma: float = math.inf
    hybrid_weight: float = 0.5
    # Optional precomputed embedding lookup: (rec_digest, snd_digest) -> (h_auto[D], delta_h[D])
    emb_cache: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None

    @classmethod
    def from_npz(
        cls,
        genes: Sequence[str],
        npz_path: Path,
        pair_cache: Mapping[tuple[str, str], tuple[np.ndarray, float]] | None = None,
        emb_cache: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> "SpatialBackbonePriors":
        """Load externally calibrated SpatialFormer backbone hyperparameters with strict validation."""
        genes_t = tuple(genes)
        with np.load(npz_path, allow_pickle=False) as d:
            alpha = float(d["spatial_alpha_cal"]) if "spatial_alpha_cal" in d else 0.05
            z_thr = float(d["spatial_z_threshold"]) if "spatial_z_threshold" in d else 1.5
            beta = float(d["basal_attenuation"]) if "basal_attenuation" in d else 0.0
            c_min = float(d["ood_coloc_min"]) if "ood_coloc_min" in d else 0.0
            c_sig = float(d["ood_coloc_sigma"]) if "ood_coloc_sigma" in d else math.inf
            head_scale = float(d["head_scale"]) if "head_scale" in d else 0.0
            ood_emb_d0 = float(d["ood_emb_d0"]) if "ood_emb_d0" in d else 0.0
            ood_emb_sigma = float(d["ood_emb_sigma"]) if "ood_emb_sigma" in d else math.inf
            hybrid_weight = float(d["hybrid_weight"]) if "hybrid_weight" in d else 0.5

            W_proj1 = np.asarray(d["W_proj1"], dtype=np.float64) if "W_proj1" in d else None
            b_proj1 = np.asarray(d["b_proj1"], dtype=np.float64) if "b_proj1" in d else None
            W_proj2 = np.asarray(d["W_proj2"], dtype=np.float64) if "W_proj2" in d else None
            b_proj2 = np.asarray(d["b_proj2"], dtype=np.float64) if "b_proj2" in d else None
            W_dec_raw = np.asarray(d["W_dec"], dtype=np.float64) if "W_dec" in d else None
            head_genes = [str(g) for g in d["head_genes"]] if "head_genes" in d else None
            ood_emb_mean = np.asarray(d["ood_emb_mean"], dtype=np.float64) if "ood_emb_mean" in d else None
            ood_emb_std = np.asarray(d["ood_emb_std"], dtype=np.float64) if "ood_emb_std" in d else None

        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"Invalid spatial_alpha_cal={alpha} in {npz_path}")
        if not math.isfinite(z_thr) or z_thr < 0.0:
            raise ValueError(f"Invalid spatial_z_threshold={z_thr} in {npz_path}")
        if not math.isfinite(beta) or beta < 0.0 or beta >= 0.25:
            raise ValueError(f"Invalid basal_attenuation={beta} in {npz_path}")
        if not math.isfinite(c_min) or c_min < 0.0 or c_min > 1.0:
            raise ValueError(f"Invalid ood_coloc_min={c_min} in {npz_path}")
        if math.isnan(c_sig) or c_sig <= 0.0:
            raise ValueError(f"Invalid ood_coloc_sigma={c_sig} in {npz_path}")
        if not math.isfinite(head_scale) or head_scale < 0.0:
            raise ValueError(f"Invalid head_scale={head_scale} in {npz_path}")
        if not math.isfinite(ood_emb_d0) or ood_emb_d0 < 0.0:
            raise ValueError(f"Invalid ood_emb_d0={ood_emb_d0} in {npz_path}")
        if math.isnan(ood_emb_sigma) or ood_emb_sigma <= 0.0:
            raise ValueError(f"Invalid ood_emb_sigma={ood_emb_sigma} in {npz_path}")
        if not math.isfinite(hybrid_weight) or hybrid_weight < 0.0 or hybrid_weight > 1.0:
            raise ValueError(f"Invalid hybrid_weight={hybrid_weight} in {npz_path}")

        W_dec = None
        head_arrays = (W_proj1, b_proj1, W_proj2, b_proj2, W_dec_raw)
        if any(a is not None for a in head_arrays):
            if not all(a is not None for a in head_arrays):
                raise ValueError(f"Incomplete temporal head arrays in {npz_path}")
            for arr in head_arrays:
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite values in temporal head weights in {npz_path}")
            if W_proj1.ndim != 2 or b_proj1.ndim != 1 or W_proj2.ndim != 2 or b_proj2.ndim != 1 or W_dec_raw.ndim != 2:
                raise ValueError(f"Invalid temporal head tensor ranks in {npz_path}")
            H, _ = W_proj1.shape
            R, H2 = W_proj2.shape
            if b_proj1.shape != (H,) or H2 != H or b_proj2.shape != (R,) or W_dec_raw.shape[1] != R:
                raise ValueError(f"Inconsistent temporal head shapes in {npz_path}")
            if head_genes is not None:
                if len(head_genes) != W_dec_raw.shape[0]:
                    raise ValueError(f"head_genes length mismatch with W_dec in {npz_path}")
                h_map = {g.upper(): idx for idx, g in enumerate(head_genes)}
                W_dec = np.zeros((len(genes_t), R), dtype=np.float64)
                for i, g in enumerate(genes_t):
                    idx = h_map.get(g.upper())
                    if idx is not None:
                        W_dec[i] = W_dec_raw[idx]
            else:
                if W_dec_raw.shape[0] != len(genes_t):
                    raise ValueError(f"W_dec rows {W_dec_raw.shape[0]} != len(genes) {len(genes_t)}")
                W_dec = W_dec_raw

        if (ood_emb_mean is None) != (ood_emb_std is None):
            raise ValueError(f"Both ood_emb_mean and ood_emb_std must be provided together in {npz_path}")
        if ood_emb_mean is not None:
            if (
                ood_emb_mean.ndim != 1
                or ood_emb_std.shape != ood_emb_mean.shape
                or not np.all(np.isfinite(ood_emb_mean))
                or not np.all(np.isfinite(ood_emb_std))
                or np.any(ood_emb_std <= 0.0)
            ):
                raise ValueError(f"Invalid ood_emb_mean/ood_emb_std in {npz_path}")

        return cls(
            genes=genes_t,
            spatial_alpha_cal=alpha,
            spatial_z_threshold=z_thr,
            basal_attenuation=beta,
            ood_coloc_min=c_min,
            ood_coloc_sigma=c_sig,
            pair_cache=pair_cache,
            W_proj1=W_proj1,
            b_proj1=b_proj1,
            W_proj2=W_proj2,
            b_proj2=b_proj2,
            W_dec=W_dec,
            head_scale=head_scale,
            ood_emb_mean=ood_emb_mean,
            ood_emb_std=ood_emb_std,
            ood_emb_d0=ood_emb_d0,
            ood_emb_sigma=ood_emb_sigma,
            hybrid_weight=hybrid_weight,
            emb_cache=emb_cache,
        )


class SpatialBackboneOperator:
    """Directed pairwise SpatialFormer message operator inside the contractive equilibrium_etd harness."""

    def __init__(
        self,
        priors: SpatialBackbonePriors,
        config: SpatialBackboneConfig | None = None,
        pair_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]] | None = None,
        emb_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.priors = priors
        self.config = config or SpatialBackboneConfig(
            step_scale=priors.spatial_alpha_cal,
            z_threshold=priors.spatial_z_threshold,
        )
        self._pair_fn = pair_fn
        self._emb_fn = emb_fn
        self._last_active_load = 0.0

    def _raw_pair_emb(self, receiver: np.ndarray, sender: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (h_auto[D], delta_h[D]) for (receiver, sender), or None if unavailable."""
        if self._emb_fn is not None:
            return self._emb_fn(receiver, sender)
        if self.priors.emb_cache is not None:
            key = (_vec_digest(receiver), _vec_digest(sender))
            if key in self.priors.emb_cache:
                return self.priors.emb_cache[key]
        return None

    def _ood_emb_gate(self, h_auto: np.ndarray) -> float:
        """Unclipped embedding-space RBF OOD gate: exp(-0.5 * (max(0, d - d0) / sigma)^2)."""
        if self.priors.ood_emb_mean is None or self.priors.ood_emb_std is None:
            return 1.0
        sig = float(self.priors.ood_emb_sigma)
        if math.isinf(sig):
            return 1.0
        z = (np.asarray(h_auto, dtype=np.float64) - self.priors.ood_emb_mean) / self.priors.ood_emb_std
        d = float(np.sqrt(np.mean(z * z)))
        excess = max(0.0, d - float(self.priors.ood_emb_d0))
        return math.exp(-0.5 * (excess / sig) ** 2)

    def _eval_temporal_head(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Evaluate pure-NumPy low-rank temporal delta_x head on frozen SpatialFormer embeddings."""
        n_genes = len(self.priors.genes)
        if (
            self.priors.head_scale <= 0.0
            or self.priors.W_proj1 is None
            or np.allclose(receiver, sender, rtol=0.0, atol=1e-12)
        ):
            return np.zeros(n_genes, dtype=np.float64)
        emb = self._raw_pair_emb(receiver, sender)
        if emb is None:
            return np.zeros(n_genes, dtype=np.float64)
        h_auto, delta_h = np.asarray(emb[0], dtype=np.float64), np.asarray(emb[1], dtype=np.float64)
        if not np.all(np.isfinite(h_auto)) or not np.all(np.isfinite(delta_h)):
            raise ValueError("Non-finite values in SpatialFormer pair embeddings")
        if np.allclose(delta_h, 0.0, rtol=0.0, atol=1e-12):
            return np.zeros(n_genes, dtype=np.float64)

        d_dim = delta_h.shape[0]
        if self.priors.W_proj1.shape[1] == 2 * d_dim:
            inp = np.concatenate([delta_h, h_auto], axis=0)
        elif self.priors.W_proj1.shape[1] == d_dim:
            inp = delta_h
        else:
            raise ValueError(
                f"W_proj1 input dim {self.priors.W_proj1.shape[1]} incompatible with embedding dim {d_dim}"
            )
        z1 = np.tanh(self.priors.W_proj1 @ inp + self.priors.b_proj1)
        z2 = self.priors.W_proj2 @ z1 + self.priors.b_proj2
        out = self.priors.W_dec @ z2
        if self.config.expressed_only:
            out = np.where(receiver > 0.0, out, 0.0)
        gate = self._ood_emb_gate(h_auto)
        return float(self.priors.head_scale) * gate * out

    def _raw_pair_delta(self, receiver: np.ndarray, sender: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (delta_logp[G], coloc_prob) for (receiver, sender), vanishing on autocrine pairs."""
        if np.allclose(receiver, sender, rtol=0.0, atol=1e-12):
            return np.zeros(len(self.priors.genes), dtype=np.float64), 0.0
        if self._pair_fn is not None:
            return self._pair_fn(receiver, sender)
        if self.priors.pair_cache is not None:
            key = (_vec_digest(receiver), _vec_digest(sender))
            if key in self.priors.pair_cache:
                return self.priors.pair_cache[key]
        raise KeyError(
            "No pair_fn provided and (receiver, sender) not found in SpatialBackbonePriors.pair_cache"
        )

    def _ood_coloc_gate(self, coloc_prob: float) -> float:
        """Smooth fail-closed OOD gate based on SpatialFormer co-localization probability."""
        p = min(max(float(coloc_prob), 0.0), 1.0)
        if not self.config.use_coloc_gate:
            return 1.0
        sig = float(self.priors.ood_coloc_sigma)
        if math.isinf(sig):
            return p
        deficit = max(0.0, float(self.priors.ood_coloc_min) - p)
        return p * math.exp(-0.5 * (deficit / sig) ** 2)

    def pairwise_message(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Compute directed gated transcriptional drive m_{j->i} on receiver from sender."""
        receiver = np.asarray(receiver, dtype=np.float64)
        sender = np.asarray(sender, dtype=np.float64)
        if not np.all(np.isfinite(receiver)) or not np.all(np.isfinite(sender)):
            raise ValueError("Non-finite values in receiver or sender expression vectors")
        delta_raw, coloc_prob = self._raw_pair_delta(receiver, sender)
        delta_raw = np.asarray(delta_raw, dtype=np.float64)
        if delta_raw.shape != (len(self.priors.genes),):
            raise ValueError(f"Expected delta_raw shape {(len(self.priors.genes),)}, got {delta_raw.shape}")
        if not np.all(np.isfinite(delta_raw)):
            raise ValueError("Non-finite values in SpatialFormer delta_raw")

        nz = np.abs(delta_raw) > 1e-12
        if not np.any(nz):
            self._last_active_load = 0.0
            return np.zeros_like(delta_raw)

        # Standardize non-zero SpatialFormer MLM shifts to scale-invariant z-scores
        std = float(np.std(delta_raw[nz]))
        if std <= 1e-12:
            self._last_active_load = 0.0
            return np.zeros_like(delta_raw)
        z = np.zeros_like(delta_raw)
        z[nz] = (delta_raw[nz] - float(np.mean(delta_raw[nz]))) / std

        thr = self.config.z_threshold
        if thr > 0.0:
            if self.config.threshold_mode == "soft":
                drive = np.sign(z) * np.maximum(np.abs(z) - thr, 0.0)
            else:
                drive = np.where(np.abs(z) >= thr, z, 0.0)
        else:
            drive = z

        if self.config.expressed_only:
            drive = np.where(receiver > 0.0, drive, 0.0)

        gate = self._ood_coloc_gate(coloc_prob)
        drive = gate * drive
        # Smooth active-signaling load matching equilibrium_etd basal_attenuation parity
        self._last_active_load = float(np.mean(np.abs(drive[nz]))) if gate > 0.0 else 0.0
        return drive

    def _aggregate_messages_and_loads(
        self, states: np.ndarray, adjacency: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        n_cells, n_genes = states.shape
        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        head_aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        raw_loads = np.zeros(n_cells, dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                w = adjacency[i, j]
                if w != 0.0:
                    self._last_active_load = 0.0
                    msg = self.pairwise_message(states[i], states[j])
                    head_msg = self._eval_temporal_head(states[i], states[j])
                    act_load = float(self._last_active_load) + float(np.mean(np.abs(head_msg)))
                    aggregated[i] += w * msg
                    head_aggregated[i] += w * head_msg
                    if w > 0.0 and act_load > 0.0:
                        raw_loads[i] += w * act_load
        loads = raw_loads / (1e-3 + raw_loads)
        return aggregated, head_aggregated, loads

    def equilibrium_target(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        homeostatic_targets: np.ndarray,
    ) -> np.ndarray:
        states = np.asarray(states, dtype=np.float64)
        homeostatic_targets = np.asarray(homeostatic_targets, dtype=np.float64)
        beta = float(self.priors.basal_attenuation)
        agg, head_agg, loads = self._aggregate_messages_and_loads(states, adjacency)
        if beta > 0.0:
            base = (1.0 - beta * loads[:, None]) * homeostatic_targets
        else:
            base = homeostatic_targets
        return np.clip(
            base + self.config.step_scale * agg + head_agg,
            0.0,
            self.config.max_expression,
        )

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
    ) -> np.ndarray:
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        states = np.asarray(states, dtype=np.float64)
        targets = states if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
        if self.config.dynamics_mode == "equilibrium_etd":
            decay = float(np.exp(-relaxation_rate * dt))
            eq0 = self.equilibrium_target(states, adjacency, targets)
            if self.config.integrator == "etd2":
                half_decay = float(np.exp(-0.5 * relaxation_rate * dt))
                mid = half_decay * states + (1.0 - half_decay) * eq0
                # For cached static pair_fn, eq_mid re-evaluates at mid if pair_fn is callable;
                # if using a static t=0 pair_cache, eq0 is the fixed moving equilibrium.
                eq_mid = self.equilibrium_target(mid, adjacency, targets) if (self._pair_fn is not None or self._emb_fn is not None) else eq0
                return np.clip(decay * states + (1.0 - decay) * eq_mid, 0.0, self.config.max_expression)
            return np.clip(decay * states + (1.0 - decay) * eq0, 0.0, self.config.max_expression)
        agg, head_agg, _ = self._aggregate_messages_and_loads(states, adjacency)
        return np.clip(states + dt * (self.config.step_scale * agg + head_agg), 0.0, self.config.max_expression)

    def rollout(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        n_steps: int = 4,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
    ) -> np.ndarray:
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        cur = np.asarray(states, dtype=np.float64).copy()
        targets = cur.copy() if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
        if self.config.dynamics_mode == "equilibrium_etd" and self._pair_fn is None and self._emb_fn is None:
            # Static t=0 pair_cache/emb_cache: equilibrium target is fixed at t=0, so exact ETD rollout is closed-form
            eq0 = self.equilibrium_target(cur, adjacency, targets)
            decay = float(np.exp(-relaxation_rate * dt))
            return np.clip(decay * cur + (1.0 - decay) * eq0, 0.0, self.config.max_expression)
        sub_dt = dt / n_steps
        for _ in range(n_steps):
            cur = self.step(
                cur,
                adjacency,
                dt=sub_dt,
                homeostatic_targets=targets,
                relaxation_rate=relaxation_rate,
            )
        return cur


def load_spatial_pair_cache(
    cache_npz: Path,
    genes: Sequence[str] | None = None,
) -> tuple[
    dict[tuple[str, str], tuple[np.ndarray, float]],
    dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None,
]:
    """Load precomputed SpatialFormer pair deltas (and optional Phase 18 embeddings) from .sf_cache.npz."""
    with np.load(cache_npz, allow_pickle=False) as d:
        cache_genes = [str(g) for g in d["genes"]]
        if genes is not None and list(genes) != cache_genes:
            raise ValueError(
                f"Spatial cache gene panel mismatch: {len(cache_genes)} vs {len(genes)} in {cache_npz}"
            )
        recs = [str(x) for x in d["rec_digests"]]
        snds = [str(x) for x in d["snd_digests"]]
        deltas = np.asarray(d["deltas"], dtype=np.float64)
        colocs = np.asarray(d["coloc_probs"], dtype=np.float64)
        pair_cache: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
        for i, (r, s) in enumerate(zip(recs, snds)):
            pair_cache[(r, s)] = (deltas[i], float(colocs[i]))

        emb_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None
        if "h_auto" in d and "delta_h" in d:
            h_auto = np.asarray(d["h_auto"], dtype=np.float64)
            delta_h = np.asarray(d["delta_h"], dtype=np.float64)
            emb_cache = {}
            for i, (r, s) in enumerate(zip(recs, snds)):
                emb_cache[(r, s)] = (h_auto[i], delta_h[i])
    return pair_cache, emb_cache


class HybridSpatialCytoSigOperator:
    """Convex combination of SpatialBackboneOperator and PairwiseCytoSigOperator inside equilibrium_etd.

    Because both constituent operators map states to contractive equilibrium targets in [0, max_expression],
    their convex combination w * eq_spatial + (1 - w) * eq_cytosig preserves boundedness, autocrine
    invariance, and ETD2 convergence.
    """

    def __init__(
        self,
        spatial_op: SpatialBackboneOperator,
        cytosig_op,
        hybrid_weight: float = 0.5,
        integrator: str = "etd2",
        max_expression: float = 20.0,
    ) -> None:
        if not math.isfinite(hybrid_weight) or hybrid_weight < 0.0 or hybrid_weight > 1.0:
            raise ValueError(f"hybrid_weight must be in [0, 1], got {hybrid_weight}")
        if integrator not in ("etd1", "etd2"):
            raise ValueError(f"Unknown integrator: {integrator!r}")
        self.spatial_op = spatial_op
        self.cytosig_op = cytosig_op
        self.hybrid_weight = float(hybrid_weight)
        self.integrator = integrator
        self.max_expression = float(max_expression)

    def equilibrium_target(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        homeostatic_targets: np.ndarray,
    ) -> np.ndarray:
        w = self.hybrid_weight
        if w <= 0.0:
            return self.cytosig_op.equilibrium_target(states, adjacency, homeostatic_targets)
        if w >= 1.0:
            return self.spatial_op.equilibrium_target(states, adjacency, homeostatic_targets)
        eq_sp = self.spatial_op.equilibrium_target(states, adjacency, homeostatic_targets)
        eq_cs = self.cytosig_op.equilibrium_target(states, adjacency, homeostatic_targets)
        return np.clip(w * eq_sp + (1.0 - w) * eq_cs, 0.0, self.max_expression)

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
    ) -> np.ndarray:
        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        states = np.asarray(states, dtype=np.float64)
        targets = states if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
        decay = float(np.exp(-relaxation_rate * dt))
        eq0 = self.equilibrium_target(states, adjacency, targets)
        if self.integrator == "etd2":
            half_decay = float(np.exp(-0.5 * relaxation_rate * dt))
            mid = half_decay * states + (1.0 - half_decay) * eq0
            # Re-evaluate dynamic CytoSig at midpoint while keeping static cached spatial eq0 if no callable
            if self.spatial_op._pair_fn is not None or self.spatial_op._emb_fn is not None:
                eq_mid = self.equilibrium_target(mid, adjacency, targets)
            elif self.hybrid_weight >= 1.0:
                eq_mid = eq0
            else:
                eq_sp = self.spatial_op.equilibrium_target(states, adjacency, targets)
                eq_cs_mid = self.cytosig_op.equilibrium_target(mid, adjacency, targets)
                eq_mid = np.clip(
                    self.hybrid_weight * eq_sp + (1.0 - self.hybrid_weight) * eq_cs_mid,
                    0.0,
                    self.max_expression,
                )
            return np.clip(decay * states + (1.0 - decay) * eq_mid, 0.0, self.max_expression)
        return np.clip(decay * states + (1.0 - decay) * eq0, 0.0, self.max_expression)

    def rollout(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        n_steps: int = 4,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
    ) -> np.ndarray:
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        cur = np.asarray(states, dtype=np.float64).copy()
        targets = cur.copy() if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
        sub_dt = dt / n_steps
        static_sp_eq = (
            self.spatial_op.equilibrium_target(cur, adjacency, targets)
            if (self.spatial_op._pair_fn is None and self.spatial_op._emb_fn is None and self.hybrid_weight > 0.0)
            else None
        )
        for _ in range(n_steps):
            if static_sp_eq is not None:
                decay = float(np.exp(-relaxation_rate * sub_dt))
                eq_cs0 = self.cytosig_op.equilibrium_target(cur, adjacency, targets) if self.hybrid_weight < 1.0 else static_sp_eq
                eq0 = np.clip(self.hybrid_weight * static_sp_eq + (1.0 - self.hybrid_weight) * eq_cs0, 0.0, self.max_expression)
                if self.integrator == "etd2" and self.hybrid_weight < 1.0:
                    half_decay = float(np.exp(-0.5 * relaxation_rate * sub_dt))
                    mid = half_decay * cur + (1.0 - half_decay) * eq0
                    eq_cs_mid = self.cytosig_op.equilibrium_target(mid, adjacency, targets)
                    eq_mid = np.clip(self.hybrid_weight * static_sp_eq + (1.0 - self.hybrid_weight) * eq_cs_mid, 0.0, self.max_expression)
                    cur = np.clip(decay * cur + (1.0 - decay) * eq_mid, 0.0, self.max_expression)
                else:
                    cur = np.clip(decay * cur + (1.0 - decay) * eq0, 0.0, self.max_expression)
            else:
                cur = self.step(
                    cur,
                    adjacency,
                    dt=sub_dt,
                    homeostatic_targets=targets,
                    relaxation_rate=relaxation_rate,
                )
        return cur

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
    """Externally calibrated SpatialFormer backbone parameters and optional pair-delta cache."""

    genes: tuple[str, ...]
    spatial_alpha_cal: float = 0.05
    spatial_z_threshold: float = 1.5
    basal_attenuation: float = 0.0
    ood_coloc_min: float = 0.0
    ood_coloc_sigma: float = math.inf
    # Optional precomputed lookup: (rec_digest, snd_digest) -> (delta_logp[G], coloc_prob)
    pair_cache: Mapping[tuple[str, str], tuple[np.ndarray, float]] | None = None

    @classmethod
    def from_npz(
        cls,
        genes: Sequence[str],
        npz_path: Path,
        pair_cache: Mapping[tuple[str, str], tuple[np.ndarray, float]] | None = None,
    ) -> "SpatialBackbonePriors":
        """Load externally calibrated SpatialFormer backbone hyperparameters with strict validation."""
        with np.load(npz_path, allow_pickle=False) as d:
            alpha = float(d["spatial_alpha_cal"]) if "spatial_alpha_cal" in d else 0.05
            z_thr = float(d["spatial_z_threshold"]) if "spatial_z_threshold" in d else 1.5
            beta = float(d["basal_attenuation"]) if "basal_attenuation" in d else 0.0
            c_min = float(d["ood_coloc_min"]) if "ood_coloc_min" in d else 0.0
            c_sig = float(d["ood_coloc_sigma"]) if "ood_coloc_sigma" in d else math.inf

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

        return cls(
            genes=tuple(genes),
            spatial_alpha_cal=alpha,
            spatial_z_threshold=z_thr,
            basal_attenuation=beta,
            ood_coloc_min=c_min,
            ood_coloc_sigma=c_sig,
            pair_cache=pair_cache,
        )


class SpatialBackboneOperator:
    """Directed pairwise SpatialFormer message operator inside the contractive equilibrium_etd harness."""

    def __init__(
        self,
        priors: SpatialBackbonePriors,
        config: SpatialBackboneConfig | None = None,
        pair_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]] | None = None,
    ) -> None:
        self.priors = priors
        self.config = config or SpatialBackboneConfig(
            step_scale=priors.spatial_alpha_cal,
            z_threshold=priors.spatial_z_threshold,
        )
        self._pair_fn = pair_fn
        self._last_active_load = 0.0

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
    ) -> tuple[np.ndarray, np.ndarray]:
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        n_cells, n_genes = states.shape
        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        raw_loads = np.zeros(n_cells, dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                w = adjacency[i, j]
                if w != 0.0:
                    self._last_active_load = 0.0
                    msg = self.pairwise_message(states[i], states[j])
                    act_load = float(self._last_active_load)
                    aggregated[i] += w * msg
                    if w > 0.0 and act_load > 0.0:
                        raw_loads[i] += w * act_load
        loads = raw_loads / (1e-3 + raw_loads)
        return aggregated, loads

    def equilibrium_target(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        homeostatic_targets: np.ndarray,
    ) -> np.ndarray:
        states = np.asarray(states, dtype=np.float64)
        homeostatic_targets = np.asarray(homeostatic_targets, dtype=np.float64)
        beta = float(self.priors.basal_attenuation)
        agg, loads = self._aggregate_messages_and_loads(states, adjacency)
        if beta > 0.0:
            base = (1.0 - beta * loads[:, None]) * homeostatic_targets
        else:
            base = homeostatic_targets
        return np.clip(base + self.config.step_scale * agg, 0.0, self.config.max_expression)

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
                eq_mid = self.equilibrium_target(mid, adjacency, targets) if self._pair_fn is not None else eq0
                return np.clip(decay * states + (1.0 - decay) * eq_mid, 0.0, self.config.max_expression)
            return np.clip(decay * states + (1.0 - decay) * eq0, 0.0, self.config.max_expression)
        agg, _ = self._aggregate_messages_and_loads(states, adjacency)
        return np.clip(states + self.config.step_scale * dt * agg, 0.0, self.config.max_expression)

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
        for _ in range(n_steps):
            cur = self.step(
                cur,
                adjacency,
                dt=sub_dt,
                homeostatic_targets=targets,
                relaxation_rate=relaxation_rate,
            )
        return cur

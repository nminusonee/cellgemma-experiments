"""N-cell 2D spatial tissue simulator powered by PairwiseCytoSigOperator.

Scales the validated 2-population pairwise cytokine-response operator to arbitrary
N-cell tissue geometries using distance-weighted paracrine diffusion graphs
(zero self-coupling, permutation-invariant neighbor aggregation).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulator.pairwise_cytosig import PairwiseCytoSigOperator


def build_spatial_adjacency(
    coords: np.ndarray,
    radius: float,
    sigma: float | None = None,
    row_normalize: bool = True,
) -> np.ndarray:
    """Build an (N, N) paracrine coupling matrix from 2D/3D cell coordinates.

    Cells within `radius` (excluding self) interact with Gaussian weight
    exp(-d^2 / (2 * sigma^2)). When `row_normalize` is True, each cell's incoming
    weights sum to at most 1 (preserving calibrated cytokine load across densities).
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"Expected 2D coordinate array (N, D), got shape {pts.shape}")
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if radius <= 0:
        raise ValueError("radius must be positive")
    sig = float(sigma) if sigma is not None else radius / 2.0

    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    mask = (dist > 0.0) & (dist <= radius)
    weights = np.where(mask, np.exp(-0.5 * (dist / sig) ** 2), 0.0)
    if row_normalize:
        row_sums = weights.sum(axis=1, keepdims=True)
        weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 0.0)
    return weights


def make_ring_layout(layout: str, rings: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2-population concentric ring layouts matching simulator/lab.html.

    Layouts:
      - 'mixed': alternating population 0 and 1 around each ring
      - 'clustered': alternating 60-degree wedges of population 0 and 1
      - 'separated': population 0 on the left half (x < 0), population 1 on the right (x >= 0)

    Returns (coords[N, 2], labels[N] in {0, 1}).
    """
    if layout not in ("mixed", "clustered", "separated"):
        raise ValueError(f"Unknown layout: {layout}")

    coords_list: list[tuple[float, float]] = []
    labels_list: list[int] = []
    for r in range(1, rings + 1):
        n_pts = 6 * r
        for k in range(n_pts):
            theta = 2.0 * math.pi * k / n_pts
            x = r * math.cos(theta)
            y = r * math.sin(theta)
            coords_list.append((x, y))
            if layout == "mixed":
                labels_list.append(k % 2)
            elif layout == "clustered":
                wedge = int((theta / (math.pi / 3.0)) % 6)
                labels_list.append(wedge % 2)
            else:  # separated
                labels_list.append(0 if x < 0.0 else 1)
    return np.asarray(coords_list, dtype=np.float64), np.asarray(labels_list, dtype=np.int32)


@dataclass
class SpatialSimulationResult:
    trajectory: np.ndarray  # float64[steps + 1, N, G]
    adjacency: np.ndarray   # float64[N, N]
    labels: np.ndarray      # int32[N]


def simulate_tissue(
    operator: PairwiseCytoSigOperator,
    initial_states: np.ndarray,
    coords: np.ndarray,
    labels: np.ndarray,
    radius: float = 1.5,
    steps: int = 2,
    dt: float = 0.5,
    relaxation_rate: float = 1.0,
) -> SpatialSimulationResult:
    """Roll out an N-cell spatial tissue for `steps` coupled iterations."""
    states = np.asarray(initial_states, dtype=np.float64)
    adj = build_spatial_adjacency(coords, radius=radius)
    traj = operator.rollout(
        states,
        adj,
        n_steps=steps,
        dt=steps * dt,
        homeostatic_targets=states,
        relaxation_rate=relaxation_rate if operator.config.dynamics_mode == "equilibrium_etd" else 0.0,
        return_trajectory=True,
    )
    return SpatialSimulationResult(
        trajectory=traj,
        adjacency=adj,
        labels=np.asarray(labels, dtype=np.int32),
    )

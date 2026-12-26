"""Cell Replay Lab: Contractive 2-cell -> N-cell immune-target interaction simulator."""
from __future__ import annotations

from simulator.pairwise_cytosig import (
    CYTOSIG_LIGAND_ALIASES,
    CytoSigPriors,
    EdgeContext,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)
from simulator.spatial_rollout import (
    SpatialSimulationResult,
    build_spatial_adjacency,
    make_ring_layout,
    simulate_tissue,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CYTOSIG_LIGAND_ALIASES",
    "CytoSigPriors",
    "EdgeContext",
    "PairwiseCytoSigConfig",
    "PairwiseCytoSigOperator",
    "SpatialSimulationResult",
    "build_spatial_adjacency",
    "make_ring_layout",
    "simulate_tissue",
]

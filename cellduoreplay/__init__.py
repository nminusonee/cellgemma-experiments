"""CellduoReplay v1 Immune-Target Co-Culture Triage CLI & Self-Contained Prior Bundles."""
from __future__ import annotations

from cellduoreplay.bundle import (
    BUNDLE_FORMAT_VERSION,
    MHC_I_TARGET_GENES,
    TCR_SUBUNIT_GENES,
    build_v1_bundle,
    load_progeny_from_bundle,
    load_v1_operator,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BUNDLE_FORMAT_VERSION",
    "MHC_I_TARGET_GENES",
    "TCR_SUBUNIT_GENES",
    "build_v1_bundle",
    "load_progeny_from_bundle",
    "load_v1_operator",
]

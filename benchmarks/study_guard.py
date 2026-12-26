"""Opened-study burn-table guard enforcing prospective and calibration eligibility."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "study_registry.json"

PROSPECTIVE_FORBIDDEN_CLASSES = frozenset(
    {
        "EXTERNAL_PRIOR",
        "CALIBRATION_OPENED",
        "DEV_OPENED_IMMUNE_TARGET",
        "DEV_OPENED_NON_IMMUNE",
    }
)

CALIBRATION_FORBIDDEN_CLASSES = frozenset(
    {
        "DEV_OPENED_IMMUNE_TARGET",
        "DEV_OPENED_NON_IMMUNE",
        "CANDIDATE_UNTOUCHED",
    }
)


def _normalize_accession(accession: str) -> str:
    if not isinstance(accession, str):
        raise ValueError(f"Study accession must be a string, got {type(accession).__name__}")
    norm = accession.strip().upper()
    if not norm:
        raise ValueError("Study accession must be a non-empty string")
    return norm


def load_registry(path: Path | str | None = None) -> dict[str, list[str]]:
    """Load the study burn-table registry JSON."""
    reg_path = DEFAULT_REGISTRY_PATH if path is None else Path(path)
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Study registry must be a JSON object: {reg_path}")
    out: dict[str, list[str]] = {}
    for burn_class, accessions in data.items():
        if not isinstance(burn_class, str) or not isinstance(accessions, list):
            raise ValueError(f"Invalid burn-class entry {burn_class!r} in {reg_path}")
        out[burn_class] = [str(acc) for acc in accessions]
    return out


def assert_no_overlap(registry: Mapping[str, Sequence[str]] | None = None) -> None:
    """Verify every accession belongs to at most one burn class (case-insensitive)."""
    reg = load_registry() if registry is None else registry
    seen: dict[str, str] = {}
    for burn_class, accessions in reg.items():
        for acc in accessions:
            norm = _normalize_accession(acc)
            if norm in seen:
                raise ValueError(
                    f"Duplicate/overlapping study accession {acc!r} found in "
                    f"{seen[norm]!r} and {burn_class!r}"
                )
            seen[norm] = burn_class


def classify_study(
    accession: str,
    registry: Mapping[str, Sequence[str]] | None = None,
) -> str | None:
    """Return the burn class for `accession` (case-insensitive), or None if absent."""
    reg = load_registry() if registry is None else registry
    assert_no_overlap(reg)
    norm = _normalize_accession(accession)
    for burn_class, accessions in reg.items():
        for acc in accessions:
            if _normalize_accession(acc) == norm:
                return burn_class
    return None


def assert_prospective_eligible(
    accession: str,
    registry: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Fail closed if `accession` is burned and ineligible for prospective validation."""
    burn_class = classify_study(accession, registry=registry)
    if burn_class in PROSPECTIVE_FORBIDDEN_CLASSES:
        raise RuntimeError(
            f"FAIL-CLOSED: Study {accession!r} is permanently burned as {burn_class} "
            "and cannot be used as a prospective holdout."
        )


def assert_calibration_eligible(
    accession: str,
    registry: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Fail closed if `accession` is ineligible for scalar/hyperparameter calibration."""
    burn_class = classify_study(accession, registry=registry)
    if burn_class in CALIBRATION_FORBIDDEN_CLASSES:
        raise RuntimeError(
            f"FAIL-CLOSED: Study {accession!r} is classified as {burn_class} "
            "and cannot be used for calibration."
        )

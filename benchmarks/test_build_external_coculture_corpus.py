"""Unit tests for benchmarks/build_external_coculture_corpus.py (zero-leakage & log1p(CPM) invariants)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.build_external_coculture_corpus import (
    DEFAULT_STUDIES,
    FORBIDDEN_STUDIES,
    _norm_abundance_to_log1p_cpm,
    assert_not_forbidden,
    build_external_coculture_corpus,
)


class TestBuildExternalCocultureCorpus(unittest.TestCase):
    def test_forbidden_studies_guard_raises_value_error(self) -> None:
        self.assertEqual(
            FORBIDDEN_STUDIES,
            frozenset({"GSE264477", "GSE168405", "GSE359667", "GSE264276"}),
        )
        for bad in sorted(FORBIDDEN_STUDIES):
            with self.assertRaises(ValueError):
                assert_not_forbidden(bad)
            with self.assertRaises(ValueError):
                assert_not_forbidden(f"/tmp/data/{bad.lower()}/counts.tsv.gz")
            with self.assertRaises(ValueError):
                build_external_coculture_corpus(studies=("GSE228094", bad))

    def test_default_studies_disjoint_from_forbidden(self) -> None:
        self.assertTrue(FORBIDDEN_STUDIES.isdisjoint(set(DEFAULT_STUDIES)))
        self.assertIn("GSE228094", DEFAULT_STUDIES)
        self.assertGreaterEqual(len(DEFAULT_STUDIES), 4)

    def test_log1p_cpm_normalization_invariants(self) -> None:
        rng = np.random.default_rng(7)
        raw = {f"G{i:04d}": rng.uniform(0.0, 500.0, size=3) for i in range(5005)}
        genes, mat = _norm_abundance_to_log1p_cpm(raw, "counts")
        self.assertEqual(len(genes), 5005)
        self.assertEqual(mat.shape, (3, 5005))
        self.assertTrue(np.all(np.isfinite(mat)))
        cpm_sums = np.expm1(mat).sum(axis=1)
        np.testing.assert_allclose(cpm_sums, np.full(3, 1e6), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()

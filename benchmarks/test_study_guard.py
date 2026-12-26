"""Unit tests for benchmarks/study_guard.py and benchmarks/study_registry.json."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.study_guard import (
    assert_calibration_eligible,
    assert_no_overlap,
    assert_prospective_eligible,
    classify_study,
    load_registry,
)


class TestStudyGuard(unittest.TestCase):
    def test_default_registry_matches_burn_table_and_has_no_overlap(self) -> None:
        reg = load_registry()
        required_burned = {
            "EXTERNAL_PRIOR": {
                "GSE160311",
                "GSE129486",
                "GSE318807",
                "GSE147405",
                "GSE314128",
                "GSE186650",
                "ZENODO:23896882",
                "ZENODO:7074291",
            },
            "CALIBRATION_OPENED": {"GSE284664", "GSE223987", "GSE228094"},
            "DEV_OPENED_IMMUNE_TARGET": {
                "GSE264477",
                "GSE185214",
                "GSE255888",
                "GSE205864",
                "GSE272885",
            },
            "DEV_OPENED_NON_IMMUNE": {
                "GSE168405",
                "GSE359667",
                "GSE264276",
                "GSE135382",
                "GSE200084",
                "GSE307755",
                "GSE205864:DRG+B16",
            },
        }
        for cls_name, req_set in required_burned.items():
            self.assertTrue(req_set.issubset(set(reg[cls_name])), f"Missing required burned studies in {cls_name}")
        self.assertIn("CANDIDATE_UNTOUCHED", reg)
        assert_no_overlap(reg)

    def test_classify_study_case_insensitive_normalization(self) -> None:
        self.assertEqual(classify_study("gse272885"), "DEV_OPENED_IMMUNE_TARGET")
        self.assertEqual(classify_study("  gse205864:drg+b16 "), "DEV_OPENED_NON_IMMUNE")
        self.assertEqual(classify_study("zenodo:23896882"), "EXTERNAL_PRIOR")
        self.assertEqual(classify_study("gse284664"), "CALIBRATION_OPENED")
        self.assertIsNone(classify_study("GSE999999"))

    def test_assert_prospective_eligible_blocks_all_burned_classes(self) -> None:
        for burned in (
            "GSE160311",
            "zenodo:7074291",
            "GSE284664",
            "gse223987",
            "GSE272885",
            "gse205864",
            "GSE168405",
            "gse205864:drg+b16",
        ):
            with self.subTest(accession=burned):
                with self.assertRaises(RuntimeError):
                    assert_prospective_eligible(burned)

        # Untouched candidate (synthetic registry) and unregistered brand-new accessions are eligible
        syn_reg = {"CANDIDATE_UNTOUCHED": ["GSE888888"]}
        assert_prospective_eligible("GSE888888", registry=syn_reg)
        assert_prospective_eligible("gse888888", registry=syn_reg)
        assert_prospective_eligible("GSE999999")

    def test_assert_calibration_eligible_blocks_dev_and_untouched(self) -> None:
        for forbidden in (
            "GSE264477",
            "gse272885",
            "GSE168405",
            "gse205864:drg+b16",
        ):
            with self.subTest(accession=forbidden):
                with self.assertRaises(RuntimeError):
                    assert_calibration_eligible(forbidden)

        syn_reg = {"CANDIDATE_UNTOUCHED": ["GSE888888"]}
        with self.assertRaises(RuntimeError):
            assert_calibration_eligible("GSE888888", registry=syn_reg)

        assert_calibration_eligible("GSE284664")
        assert_calibration_eligible("GSE160311")
        assert_calibration_eligible("GSE999999")

    def test_assert_no_overlap_rejects_cross_class_and_duplicate_entries(self) -> None:
        with self.assertRaises(ValueError):
            assert_no_overlap(
                {
                    "EXTERNAL_PRIOR": ["GSE160311"],
                    "CALIBRATION_OPENED": ["gse160311"],
                }
            )
        with self.assertRaises(ValueError):
            assert_no_overlap({"EXTERNAL_PRIOR": ["GSE160311", "gse160311"]})
        with self.assertRaises(ValueError):
            assert_no_overlap({"EXTERNAL_PRIOR": ["  "]})

    def test_empty_accession_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            classify_study("   ")
        with self.assertRaises(ValueError):
            assert_prospective_eligible("")

    def test_load_registry_custom_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "reg.json"
            p.write_text(json.dumps({"CANDIDATE_UNTOUCHED": ["GSE111111"]}), encoding="utf-8")
            reg = load_registry(p)
            self.assertEqual(classify_study("gse111111", registry=reg), "CANDIDATE_UNTOUCHED")


if __name__ == "__main__":
    unittest.main()

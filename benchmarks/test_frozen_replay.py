import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from frozen_replay import ROOT, SAMPLE_SPEC, freeze, score


class FrozenReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.sheet = self.d / "samples.tsv"
        self.initial = self.d / "initial.tsv"
        self.outcome = self.d / "outcome.tsv"
        self.bundle = self.d / "predictions.npz"
        self.lr = self.d / "lr.tsv"
        self.centroid = self.d / "centroid.tsv"
        self.contact = self.d / "contact.tsv"
        self.lr.write_text("source_genesymbol\ttarget_genesymbol\nL\tR\nM\tR\n")
        self.centroid.write_text("L\tM\nX\t2\t3\n")
        self.contact.write_text("ligand\treceptor\tsource\nL\tR\tfixture\nM\tR\tfixture\n")
        with self.sheet.open("w") as f:
            csv.writer(f, delimiter="\t").writerows([
                ["sample_id", "population", "arm", "role", "time_hours"], *SAMPLE_SPEC])
        self.write_matrix(self.initial, [s[0] for s in SAMPLE_SPEC if s[3] == "initial"])

    def write_matrix(self, path, ids, offset=0):
        with path.open("w") as f:
            csv.writer(f, delimiter="\t").writerows([
                ["Geneid", *ids],
                ["L", *[100 if "MT3" in s else 1 for s in ids]],
                ["M", *[1 if "MT3" in s else 100 for s in ids]],
                ["R", *[20] * len(ids)],
                ["X", *[offset + i + 1 for i in range(len(ids))]]])

    def pdac(self, contact=None):
        pin = freeze("GSE359667", self.initial, self.sheet, self.bundle,
                     self.centroid, self.lr, contact)
        self.write_matrix(self.outcome, [s[0] for s in SAMPLE_SPEC if s[3] == "outcome"])
        return pin

    def test_identical_arms_fail_contrast(self):
        self.assertFalse(self.outcome.exists())
        result = score(self.bundle, self.pdac(), self.outcome)
        self.assertEqual(result["primary_groups"], 4)
        self.assertFalse(result["development_follow_up"])
        for c in result["direct_minus_transwell"].values():
            self.assertEqual(c["max_abs_prediction"], 0)
            self.assertEqual(c["mae"], c["null_mae"])
        json.dumps(result, allow_nan=False)

    def test_contact_mask_only_affects_transwell(self):
        self.pdac()
        with np.load(self.bundle) as data:
            reference = data["candidate"]
        self.bundle = self.d / "masked.npz"
        result = score(self.bundle, self.pdac(self.contact), self.outcome)
        with np.load(self.bundle) as data:
            np.testing.assert_array_equal(reference[:6], data["candidate"][:6])
            np.testing.assert_allclose(data["candidate"][6:], data["independent"][6:])
            np.testing.assert_array_equal(data["scale99"], .99 * data["independent"])
        for c in result["direct_minus_transwell"].values():
            self.assertGreater(c["max_abs_prediction"], 0)
        self.assertEqual(len(result["groups"][0]["leave_one_out_delta"]), 3)

    def test_tamper_and_overwrite(self):
        pin = self.pdac()
        with self.assertRaises(FileExistsError):
            self.pdac()
        with self.bundle.open("ab") as f:
            f.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "digest"):
            score(self.bundle, pin, self.outcome)

    def test_invalid_outcomes(self):
        pin = self.pdac()
        original = self.outcome.read_text()
        for value in ("B", "R"):
            self.outcome.write_text(original.replace("\nX\t", "\n" + value + "\t"))
            with self.assertRaises(ValueError):
                score(self.bundle, pin, self.outcome)
        self.outcome.write_text(original.replace("\nX\t1\t", "\nX\tnan\t"))
        with self.assertRaises(ValueError):
            score(self.bundle, pin, self.outcome)

    def test_shared_sender_is_not_a_swap(self):
        sheet = ROOT / "GSE264477.samples.tsv"
        with sheet.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.write_matrix(self.initial, [r["sample_id"] for r in rows if r["role"] == "initial"])
        pin = freeze("GSE264477", self.initial, sheet, self.bundle, self.centroid, self.lr)
        self.write_matrix(self.outcome, [r["sample_id"] for r in rows if r["role"] == "outcome"])
        result = score(self.bundle, pin, self.outcome)
        self.assertFalse(result["archive_match"])
        self.assertFalse(result["development_follow_up"])
        for group in result["groups"]:
            self.assertEqual("partner_swap" in group["mean_mae"], group["population"] == "CD8")
            self.assertIn("sender_permutation", group["mean_mae"])
        self.assertEqual(result["primary_groups"], 4)

    def test_reject_unmatched_contact(self):
        self.contact.write_text("ligand\treceptor\tsource\nQ\tR\tfixture\n")
        with self.assertRaisesRegex(ValueError, "No sourced"):
            self.pdac(self.contact)

    def test_controls_only_never_pass(self):
        pin = freeze("GSE359667", self.initial, self.sheet, self.bundle)
        self.write_matrix(self.outcome, [s[0] for s in SAMPLE_SPEC if s[3] == "outcome"])
        self.assertFalse(score(self.bundle, pin, self.outcome)["development_follow_up"])

    def test_calibrated_npz_etd2_round_trip(self):
        npz = self.d / "calibrated.npz"
        np.savez_compressed(
            npz,
            genes=np.array(["X"]),
            cytokines=np.array(["L", "M"]),
            response_matrix=np.array([[2.0, 3.0]], dtype=np.float64),
            gene_confidence=np.array([1.0], dtype=np.float64),
            alpha_cal=np.array(0.5, dtype=np.float64),
            gamma_cal_per_hour=np.array(0.9, dtype=np.float64),
        )
        pin = freeze(
            "GSE359667",
            self.initial,
            self.sheet,
            self.bundle,
            lr=self.lr,
            contact=self.contact,
            calibrated_npz=npz,
            dynamics_mode="equilibrium_etd",
            normalize_scale=True,
            steps=8,
        )
        self.write_matrix(self.outcome, [s[0] for s in SAMPLE_SPEC if s[3] == "outcome"])
        result = score(self.bundle, pin, self.outcome)
        self.assertEqual(result["metadata"]["config"]["dynamics_mode"], "equilibrium_etd")
        self.assertEqual(result["metadata"]["config"]["step_scale"], 0.5)
        self.assertIn("calibrated_npz", result["metadata"]["source_sha256"])
        for c in result["direct_minus_transwell"].values():
            self.assertGreater(c["max_abs_prediction"], 0.0)

    def test_spatial_bundle_and_hybrid_round_trip(self):
        from frozen_replay import SEED, design, matrix
        from simulator.spatial_backbone import _vec_digest

        rows = design("GSE359667", self.sheet)
        genes, data = matrix(self.initial, "counts", [r["sample_id"] for r in rows if r["role"] == "initial"])
        pdac = np.mean([data[r["sample_id"]] for r in rows if r["role"] == "initial" and r["population"] == "pdac"], axis=0)
        mac = np.mean([data[r["sample_id"]] for r in rows if r["role"] == "initial" and r["population"] == "macrophage"], axis=0)
        order = np.random.default_rng(SEED).permutation(len(genes))
        pairs = [(pdac, mac), (mac, pdac), (pdac, mac[order]), (mac, pdac[order])]

        sp_cache = self.d / "sp_cache.npz"
        np.savez_compressed(
            sp_cache,
            genes=np.array(genes),
            rec_digests=np.array([_vec_digest(r) for r, _ in pairs]),
            snd_digests=np.array([_vec_digest(s) for _, s in pairs]),
            deltas=np.stack([0.1 * (s - r) for r, s in pairs]),
            coloc_probs=np.array([0.8, 0.8, 0.2, 0.2], dtype=np.float64),
            h_auto=np.zeros((len(pairs), 4), dtype=np.float64),
            delta_h=np.ones((len(pairs), 4), dtype=np.float64) * 0.2,
        )
        sp_bundle = self.d / "sp_bundle.npz"
        np.savez_compressed(
            sp_bundle,
            spatial_alpha_cal=np.float64(0.02),
            spatial_z_threshold=np.float64(0.5),
            basal_attenuation=np.float64(0.017),
            hybrid_weight=np.float64(0.5),
        )
        pin = freeze(
            "GSE359667",
            self.initial,
            self.sheet,
            self.bundle,
            spatial_bundle=sp_bundle,
            spatial_cache=sp_cache,
            dynamics_mode="equilibrium_etd",
        )
        self.write_matrix(self.outcome, [s[0] for s in SAMPLE_SPEC if s[3] == "outcome"])
        result = score(self.bundle, pin, self.outcome)
        self.assertIn("spatial_bundle", result["metadata"]["source_sha256"])
        self.assertIn("spatial_cache", result["metadata"]["source_sha256"])
        self.assertEqual(result["primary_groups"], 4)

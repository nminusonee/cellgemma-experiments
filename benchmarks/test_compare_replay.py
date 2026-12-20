import csv
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_replay import ROOT, STUDIES, compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "candidate.tsv"
        with (ROOT / "GSE264477.controls.tsv").open() as handle:
            self.rows = [dict(r, model="trial") for r in csv.DictReader(handle, delimiter="\t")
                         if r["model"] == "pooled"]

    def write(self, rows):
        with self.path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0], delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    def test_archived_exchange(self):
        groups = [g for study in STUDIES for g in compare(study)]
        self.assertEqual(sum(g.n for g in groups), 22)
        self.assertEqual(sum(g.primary for g in groups), 6)
        self.assertTrue(all(g.delta > 0 and not g.better for g in groups))
        stroma = next(g for g in groups if g.population == "stromal")
        self.assertEqual(stroma.best_controls, "independent")
        self.assertEqual(stroma.delta.quantize(Decimal("0.00000001")), Decimal("0.08082721"))

    def test_exact_ties(self):
        self.write(reversed(self.rows))
        for group in compare("GSE264477", self.path, "trial"):
            self.assertEqual(group.best_controls, "pooled,independent")
            self.assertEqual(group.delta, 0)
            self.assertFalse(group.better)

    def run_cli(self):
        return subprocess.run([sys.executable, "-B", ROOT / "compare_replay.py",
                               "--study", "GSE264477", "--model", "trial",
                               "--candidate", self.path], capture_output=True, text=True)

    def test_primary_only_and_one_losing_group(self):
        for row in self.rows:
            row["mae"] = "0" if row["hours"] == "12" else "1"
        self.write(self.rows)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("4/4 primary groups. Historical scores only. Follow up: unverified", result.stderr)
        next(r for r in self.rows if r["hours"] == "12")["mae"] = "1"
        self.write(self.rows)
        self.assertIn("3/4 primary groups. Historical scores only. Follow up: unverified", self.run_cli().stderr)

    def test_reject_incomplete_or_invalid_results(self):
        for change in ({"population": "wrong"}, {"hours": "24"}, {"genes": "5"},
                       {"mae": "NaN"}, {"mae": "-1"}, {"mae": "inf"},
                       {"model": "other"}, {"sample": "unknown"}):
            with self.subTest(change=change):
                self.write([dict(self.rows[0], **change), *self.rows[1:]])
                with self.assertRaises(ValueError):
                    list(compare("GSE264477", self.path, "trial"))
        for rows in (self.rows[1:], self.rows + self.rows[:1]):
            self.write(rows)
            result = self.run_cli()
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")

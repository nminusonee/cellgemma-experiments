import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from score_controls import metrics, score


class Controls(unittest.TestCase):
    def test_ranking_and_direction(self):
        self.assertEqual(metrics([1, 1], [1, 1], [0, 2]), (1, 0, None))
        self.assertAlmostEqual(metrics([1, 1], [0, 2], [2, 0])[2], -1)
        with self.assertRaises(ValueError):
            metrics([0], [float("nan")], [0])

    @unittest.skipUnless(
        sys.platform == "linux" and shutil.which("bwrap") is not None,
        "Requires Linux bwrap sandbox",
    )
    def test_isolated_freeze(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial = root / "initial.tsv"
            design = root / "design.tsv"
            outcome = root / "outcome.tsv"
            initial.write_text("Geneid\ta\tb\ng\t1\t2\n")
            design.write_text(
                "sample_id\tpopulation\tarm\ttime_hours\trole\n"
                "a\tA\tWT\t0\tinitial\nb\tB\tWT\t0\tinitial\n"
                "c\tA\tWT\t12\toutcome\nd\tB\tWT\t12\toutcome\n")
            predictions = []
            for value in (1, 20):
                outcome.write_text(f"Geneid\tc\td\ng\t{value}\t2\n")
                predictions.append(subprocess.check_output(
                    ["sh", "benchmarks/freeze_controls.sh", initial, design, "RPKM"],
                    cwd=Path(__file__).resolve().parents[1]))
            self.assertEqual(*predictions)
            frozen = json.loads(predictions[0])
            self.assertEqual(len(score(frozen, design, outcome)), 12)
            del frozen["samples"]["c"]["models"]["exchange"]
            with self.assertRaises(ValueError):
                score(frozen, design, outcome)

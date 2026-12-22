"""Compare full-panel MAEs with the frozen development controls."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
# Study, primary endpoint, uncoupled comparators. Direct uses both populations
# but no exchange. One-way exchange is an ablation, not an uncoupled control.
STUDIES = {
    "GSE264477": (12, ("pooled", "independent", "direct")),
    "GSE168405": (96, ("pooled", "patient", "independent", "direct")),
}
DYNAMICS = ("exchange", "first_receives", "second_receives")
FIELDS = {"population", "arm", "hours", "model", "sample", "genes", "mae"}


class Summary(NamedTuple):
    study: str
    population: str
    arm: str
    hours: int
    primary: bool
    n: int
    model: str
    mae: Decimal
    minimum: Decimal
    maximum: Decimal
    best_controls: str
    best_mae: Decimal
    delta: Decimal
    better: bool


def read_scores(path, reference, models):
    """Require exactly one score per expected sample and model, including 6 h."""
    scores = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        header = reader.fieldnames or []
        if not FIELDS <= set(header) or len(header) != len(set(header)):
            raise ValueError(f"{path}: missing or duplicate columns")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            sample, model = row["sample"], row["model"]
            if None in row or None in row.values() or sample not in reference or model not in models:
                raise ValueError(f"{where}: malformed row or unexpected sample/model")
            if (sample, model) in scores:
                raise ValueError(f"{where}: duplicate {sample}/{model}")
            expected = reference[sample]
            for field, key in (("population", "population"), ("arm", "arm"),
                               ("hours", "time_hours"), ("genes", "measured_genes")):
                if row[field] != str(expected[key]):
                    raise ValueError(f"{where}: {field} mismatch for {sample}")
            try:
                value = Decimal(row["mae"])
            except InvalidOperation as exc:
                raise ValueError(f"{where}: invalid MAE") from exc
            if (not value.is_finite() or value < 0 or value > sys.float_info.max
                    or value.as_tuple().exponent < -8):
                raise ValueError(f"{where}: invalid MAE")
            if model == "pooled" and value != Decimal(str(expected["mae_log1p"])):
                raise ValueError(f"{where}: archived pooled MAE mismatch")
            scores[sample, model] = value
    for sample in reference:
        for model in models:
            if (sample, model) not in scores:
                raise ValueError(f"{path}: missing {sample}/{model}")
    return scores


def compare(study, candidate=None, name="exchange"):
    hours, controls = STUDIES[study]
    samples = json.loads((ROOT / f"{study}.persistence.json").read_text())["by_sample"]
    reference = {r["sample_id"]: r for r in samples}
    if not reference or len(reference) != len(samples):
        raise ValueError("Invalid reference samples")
    baseline = read_scores(ROOT / f"{study}.controls.tsv", reference, controls + DYNAMICS)
    if candidate is None:
        if name not in DYNAMICS:
            raise ValueError("Supply a candidate file for a new model")
        predictions = baseline
    else:
        if not name.strip() or name in controls:
            raise ValueError("Candidate name must be distinct from controls")
        predictions = read_scores(candidate, reference, [name])
    groups = defaultdict(list)
    for sample, row in reference.items():
        groups[row["population"], row["arm"], row["time_hours"]].append(sample)
    if not any(key[2] == hours for key in groups):
        raise ValueError("No primary endpoint")
    for (pop, arm, time), ids in sorted(groups.items()):
        errors = [predictions[i, name] for i in ids]
        means = {m: mean(baseline[i, m] for i in ids) for m in controls}
        best = min(means.values())
        winners = ",".join(m for m in controls if means[m] == best)
        delta = mean(errors) - best
        yield Summary(study, pop, arm, time, time == hours, len(ids), name,
                      mean(errors), min(errors), max(errors), winners, best, delta, delta < 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Frozen replay NPZ (study in manifest)")
    parser.add_argument("--sha256", help="Digest recorded before opening outcomes")
    parser.add_argument("--outcome", type=Path)
    parser.add_argument("--study", choices=(*STUDIES, "GSE359667", "GSE264276"))
    parser.add_argument("--model", default="exchange")
    parser.add_argument("--candidate", type=Path, help="Single-model score TSV for --study")
    args = parser.parse_args()
    if args.bundle or args.outcome or args.sha256:
        if not (args.bundle and args.outcome and args.sha256) or args.candidate or args.model != "exchange":
            parser.error("Use --bundle, --sha256 and --outcome together without a score TSV")
        from frozen_replay import score
        try:
            report = score(args.bundle, args.sha256, args.outcome)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        if args.study and args.study != report["metadata"]["study"]:
            parser.error("Study mismatch")
        print(json.dumps(report, allow_nan=False, indent=2))
        return
    if args.study in ("GSE359667", "GSE264276"):
        parser.error(f"{args.study} requires --bundle, --sha256 and --outcome")
    if args.candidate and not args.study:
        parser.error("--candidate requires --study")
    studies = [args.study] if args.study else STUDIES
    try:
        rows = [r for study in studies for r in compare(study, args.candidate, args.model)]
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(Summary._fields)
    for row in rows:
        writer.writerow([f"{v:.10f}" if isinstance(v, Decimal) else v for v in row])
    primary = [r for r in rows if r.primary]
    wins = sum(r.better for r in primary)
    print(f"{args.model} improved {wins}/{len(primary)} primary groups. "
          "Historical scores only. Follow up: unverified", file=sys.stderr)


if __name__ == "__main__":
    main()

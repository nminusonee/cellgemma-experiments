"""Partition GSE264276 (mouse primary HSC + ICO 3D Matrigel direct co-culture)
into zero-leakage initial.tsv, outcome.tsv, and samples.tsv.

See docs/PREREGISTRATION_GSE264276.md for pre-registered arm selection and exclusions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from collections import OrderedDict
from pathlib import Path

SAMPLE_SPEC = [
    # Initial 3D Matrigel monocultures (day 7 matched baseline, t=0)
    ("C1", "HSC", "direct", "initial", 0),
    ("C2", "HSC", "direct", "initial", 0),
    ("C3", "HSC", "direct", "initial", 0),
    ("E1", "ICO", "direct", "initial", 0),
    ("E2", "ICO", "direct", "initial", 0),
    ("E3", "ICO", "direct", "initial", 0),
    # Outcome: 3D Matrigel direct co-culture (day 7, 168h, FACS tdTomato-/tdTomato+)
    ("HSC_D1", "HSC", "direct", "outcome", 168),
    ("HSC_D2", "HSC", "direct", "outcome", 168),
    ("HSC_D3", "HSC", "direct", "outcome", 168),
    ("org_D1", "ICO", "direct", "outcome", 168),
    ("org_D2", "ICO", "direct", "outcome", 168),
    ("org_D3", "ICO", "direct", "outcome", 168),
]


def _format_count(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to GSE264276_Count_QC-raw-count_tab.txt.gz",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_cols = [s[0] for s in SAMPLE_SPEC if s[3] == "initial"]
    out_cols = [s[0] for s in SAMPLE_SPEC if s[3] == "outcome"]
    keep_cols = init_cols + out_cols

    # Sum raw counts across the small number of duplicate gene_name rows (full-panel, zero filtering).
    aggregated: OrderedDict[str, list[float]] = OrderedDict()
    with gzip.open(args.input, "rt", encoding="utf-8", newline="") as fin:
        reader = csv.reader(fin, delimiter="\t")
        header = [h.strip() for h in next(reader)]
        col_idx = {name: i for i, name in enumerate(header)}
        if "gene_name" not in col_idx:
            raise ValueError("Missing 'gene_name' column in GSE264276 count table")
        missing = [c for c in keep_cols if c not in col_idx]
        if missing:
            raise ValueError(f"Missing columns in GSE264276 matrix: {missing}")

        g_idx = col_idx["gene_name"]
        k_indices = [col_idx[c] for c in keep_cols]
        for row in reader:
            if not row:
                continue
            gene = row[g_idx].strip()
            if not gene:
                continue
            vals = [float(row[i]) for i in k_indices]
            if gene in aggregated:
                acc = aggregated[gene]
                for j, v in enumerate(vals):
                    acc[j] += v
            else:
                aggregated[gene] = vals

    n_init = len(init_cols)
    with (
        (args.out_dir / "initial.tsv").open("w", encoding="utf-8", newline="") as fi,
        (args.out_dir / "outcome.tsv").open("w", encoding="utf-8", newline="") as fo,
    ):
        wi = csv.writer(fi, delimiter="\t", lineterminator="\n")
        wo = csv.writer(fo, delimiter="\t", lineterminator="\n")
        wi.writerow(["Geneid", *init_cols])
        wo.writerow(["Geneid", *out_cols])
        for gene, vals in aggregated.items():
            wi.writerow([gene, *(_format_count(v) for v in vals[:n_init])])
            wo.writerow([gene, *(_format_count(v) for v in vals[n_init:])])

    with (args.out_dir / "samples.tsv").open("w", encoding="utf-8", newline="") as fs:
        ws = csv.writer(fs, delimiter="\t", lineterminator="\n")
        ws.writerow(["sample_id", "population", "arm", "role", "time_hours"])
        for sid, pop, arm, role, hrs in SAMPLE_SPEC:
            ws.writerow([sid, pop, arm, role, hrs])

    print(
        f"Partitioned GSE264276: {len(aggregated)} unique genes, "
        f"{len(init_cols)} initial, {len(out_cols)} outcome -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()

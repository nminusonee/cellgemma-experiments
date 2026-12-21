"""Build externally annotated contact-dependent ligand-receptor priors from OmniPath."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

_TRUTHY = {"true", "1", "yes"}
_FALSY = {"false", "0", "no"}


def _is_true(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY


def _is_false(value: str | None) -> bool:
    return (value or "").strip().lower() in _FALSY


def _format_source(databases: set[str]) -> str:
    specific = sorted(db for db in databases if db and db != "OmniPath")
    if specific:
        return "OmniPath:" + ",".join(specific)
    return "OmniPath"


def load_contact_ligands(
    intercell_path: Path,
    *,
    include_secreted: bool = False,
    category: str | None = None,
    require_transmembrane: bool = True,
) -> dict[str, str]:
    """Return {UPPER_LIGAND: formatted_source} for qualifying OmniPath intercell rows."""
    ligand_dbs: dict[str, set[str]] = defaultdict(set)
    with intercell_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = set(reader.fieldnames or ())
        tm_col = (
            "plasma_membrane_transmembrane"
            if "plasma_membrane_transmembrane" in fieldnames
            else "transmembrane"
        )
        required = {"genesymbol", "database", "secreted"}
        if require_transmembrane:
            required.add(tm_col)
        if category is not None:
            required.add("category")
        missing = required - fieldnames
        if missing:
            raise ValueError(
                f"Intercell file {intercell_path} missing required columns {sorted(missing)} "
                f"(found {sorted(fieldnames)})"
            )

        has_transmitter = "transmitter" in fieldnames
        for row in reader:
            if not row:
                continue
            if has_transmitter and not _is_true(row.get("transmitter")):
                continue
            if require_transmembrane and not _is_true(row.get(tm_col)):
                continue
            if not include_secreted and not _is_false(row.get("secreted")):
                continue
            if category is not None and (row.get("category") or "").strip() != category:
                continue
            gene = (row.get("genesymbol") or "").strip().upper()
            if not gene:
                continue
            db = (row.get("database") or "").strip()
            ligand_dbs[gene].add(db or "OmniPath")

    return {gene: _format_source(dbs) for gene, dbs in ligand_dbs.items()}


def build_contact_priors(
    intercell_path: Path,
    lr_path: Path,
    output_path: Path,
    *,
    include_secreted: bool = False,
    category: str | None = None,
    require_transmembrane: bool = True,
) -> int:
    """Filter OmniPath L-R pairs to contact-annotated ligands and write ligand/receptor/source TSV."""
    ligand_sources = load_contact_ligands(
        intercell_path,
        include_secreted=include_secreted,
        category=category,
        require_transmembrane=require_transmembrane,
    )

    pairs: set[tuple[str, str, str]] = set()
    with lr_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = set(reader.fieldnames or ())
        if not {"source_genesymbol", "target_genesymbol"}.issubset(fieldnames):
            raise ValueError(
                f"OmniPath L-R file {lr_path} missing required columns (found {sorted(fieldnames)})"
            )
        for row in reader:
            if not row:
                continue
            ligand = (row.get("source_genesymbol") or "").strip().upper()
            receptor = (row.get("target_genesymbol") or "").strip().upper()
            if not ligand or not receptor or ligand == receptor:
                continue
            source = ligand_sources.get(ligand)
            if source:
                pairs.add((ligand, receptor, source))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["ligand", "receptor", "source"])
        for row in sorted(pairs):
            writer.writerow(row)
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intercell-tsv", type=Path, required=True)
    parser.add_argument("--lr-tsv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-secreted",
        action="store_true",
        help="Include ligands also annotated as secreted/sheddable (default: non-secreted only).",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Optional OmniPath intercell category filter (e.g. cell_surface_ligand).",
    )
    parser.add_argument(
        "--no-require-transmembrane",
        action="store_true",
        help="Do not require plasma_membrane_transmembrane=True (useful with --category).",
    )
    args = parser.parse_args()
    n_pairs = build_contact_priors(
        args.intercell_tsv,
        args.lr_tsv,
        args.output,
        include_secreted=args.include_secreted,
        category=args.category,
        require_transmembrane=not args.no_require_transmembrane,
    )
    print(f"Wrote {n_pairs} contact L-R pairs -> {args.output}")


if __name__ == "__main__":
    main()

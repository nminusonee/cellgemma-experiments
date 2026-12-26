"""Phase 28 Metadata-Only GEO Search (Zero Expression Downloads).

Searches NCBI GEO via E-utilities (esearch/esummary, db=gds) and inspects ONLY
/suppl/ directory listings and SOFT series headers (never downloads expression matrices)
for untouched studies disjoint from benchmarks/study_registry.json across three tracks:
  - checkpoint : anti-PD-1 / anti-PD-L1 T-cell + tumor co-cultures (1 for Step 28.2 CALIBRATION_OPENED, separate for Step 28.4)
  - twosided   : two-sided immune-target co-cultures (n >= 3, true t=0/monoculture baselines)
  - escape     : tumor-escape (B2M-KO / JAK1-KO / IFNGR1-KO / IFNGR2-KO / PD-L1-KO) immune-target co-cultures (n >= 3)

Enforces benchmarks.study_guard.assert_prospective_eligible on every returned accession.
Zero hardcoded local paths; zero PII.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.study_guard import assert_prospective_eligible, classify_study, load_registry

OUT_JSON = REPO / "benchmarks" / "data" / "phase28_holdout_candidates.json"
OUT_MD = REPO / "benchmarks" / "data" / "phase28_holdout_candidates.md"

# Also exclude previously audited non-registry GEO studies from Phase 18-25
EXTRA_EXCLUDED = frozenset(
    {
        "GSE326562", "GSE313826", "GSE186235", "GSE278522", "GSE298358",
        "GSE243039", "GSE231310", "GSE271170", "GSE242428",
    }
)

TRACK_QUERIES: dict[str, list[str]] = {
    "checkpoint": [
        '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("anti-PD-1"[All Fields] OR "anti-PD1"[All Fields] OR "nivolumab"[All Fields] OR "pembrolizumab"[All Fields] OR "anti-PD-L1"[All Fields] OR "atezolizumab"[All Fields] OR "PD-1 blockade"[All Fields]) AND ("T cell"[All Fields] OR "CAR-T"[All Fields] OR "CD8"[All Fields] OR "PBMC"[All Fields] OR "TIL"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
        '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("PD-L1"[All Fields] OR "CD274"[All Fields] OR "PD-1"[All Fields]) AND ("blockade"[All Fields] OR "isotype"[All Fields]) AND ("T cell"[All Fields] OR "CD8"[All Fields]) AND ("tumor"[All Fields] OR "cancer"[All Fields] OR "melanoma"[All Fields] OR "organoid"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
    ],
    "twosided": [
        '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("sorted"[All Fields] OR "FACS"[All Fields] OR "single-cell"[All Fields] OR "scRNA-seq"[All Fields]) AND ("T cell"[All Fields] OR "CD8"[All Fields] OR "CAR-T"[All Fields] OR "OT-I"[All Fields] OR "TCR"[All Fields]) AND ("tumor"[All Fields] OR "melanoma"[All Fields] OR "cancer"[All Fields] OR "organoid"[All Fields]) AND ("monoculture"[All Fields] OR "alone"[All Fields] OR "0h"[All Fields] OR "untreated"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
        '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("OT-I"[All Fields] OR "OT-1"[All Fields] OR "NY-ESO"[All Fields] OR "MART-1"[All Fields] OR "CAR-T"[All Fields]) AND ("sorted"[All Fields] OR "FACS"[All Fields] OR "single-cell"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
    ],
    "escape": [
        '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("B2M"[All Fields] OR "IFNGR1"[All Fields] OR "IFNGR2"[All Fields] OR "JAK1"[All Fields] OR "JAK2"[All Fields] OR "STAT1"[All Fields]) AND ("knockout"[All Fields] OR "KO"[All Fields] OR "CRISPR"[All Fields] OR "deficient"[All Fields]) AND ("T cell"[All Fields] OR "CD8"[All Fields] OR "CAR-T"[All Fields] OR "OT-I"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
        '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("antigen presentation"[All Fields] OR "MHC-I"[All Fields] OR "MHC class I"[All Fields] OR "IFN-gamma"[All Fields] OR "IFNG"[All Fields]) AND ("knockout"[All Fields] OR "KO"[All Fields]) AND ("T cell"[All Fields] OR "CD8"[All Fields] OR "OT-I"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
    ],
}


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "CellduoReplay/1.0 (metadata-only)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_text(url: str, max_bytes: int = 256_000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "CellduoReplay/1.0 (metadata-only)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read(max_bytes).decode("utf-8", errors="replace")


def esearch_gds(term: str, retmax: int = 60) -> list[str]:
    q = urllib.parse.urlencode({"db": "gds", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"})
    data = _fetch_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{q}")
    return data.get("esearchresult", {}).get("idlist", [])


def esummary_gds(uids: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(0, len(uids), 40):
        chunk = uids[i : i + 40]
        q = urllib.parse.urlencode({"db": "gds", "id": ",".join(chunk), "retmode": "json"})
        data = _fetch_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{q}")
        res = data.get("result", {})
        for uid in chunk:
            rec = res.get(uid)
            if rec:
                out.append(rec)
        time.sleep(0.35)
    return out


def list_suppl_files(acc: str) -> list[tuple[str, str]]:
    """List GEO /suppl/ directory filenames and sizes without downloading any expression file."""
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/"
    try:
        html = _fetch_text(url)
    except Exception:
        return []
    files: list[tuple[str, str]] = []
    for m in re.finditer(r'href="([^"?/][^"]*)"[^>]*>[^<]+</a>\s+\S+\s+\S+\s+(\S+)', html):
        fname, fsize = m.group(1), m.group(2)
        if fname != "Parent Directory":
            files.append((fname, fsize))
    return files


def score_rec(rec: dict[str, Any], track: str) -> tuple[int, list[str]]:
    title = (rec.get("title") or "").lower()
    summ = (rec.get("summary") or "").lower()
    text = title + " " + summ
    n_s = int(rec.get("n_samples") or 0)
    if n_s < 6:
        return -10, ["too_few_samples"]

    score = 0
    tags: list[str] = [f"n={n_s}"]
    if 8 <= n_s <= 120:
        score += 2
    elif n_s > 120:
        score += 1

    if any(k in text for k in ("co-culture", "coculture", "co-cultured", "cocultured")):
        score += 3
        tags.append("coculture")
    if any(k in text for k in ("t cell", "t-cell", "car-t", "cd8", "ot-i", "ot-1", "tcr", "til")):
        score += 2
        tags.append("tcell")
    if any(k in text for k in ("tumor", "cancer", "melanoma", "glioma", "glioblastoma", "carcinoma", "leukemia", "organoid", "b16", "mc38", "a549", "k562", "nalm6")):
        score += 2
        tags.append("tumor")
    if any(k in text for k in ("sorted", "facs", "macs", "single-cell", "single cell", "scrna", "10x")):
        score += 2
        tags.append("sorted_or_sc")
    if any(k in text for k in ("monoculture", "mono-culture", "alone", "unstimulated", "0h", "0 h", "baseline", "without t", "no t cell")):
        score += 2
        tags.append("baseline")

    if track == "checkpoint":
        if any(k in text for k in ("anti-pd-1", "anti-pd1", "nivolumab", "pembrolizumab", "anti-pd-l1", "atezolizumab", "pd-1 blockade", "pd-l1 blockade")):
            score += 4
            tags.append("anti_pd1_pdl1")
        if any(k in text for k in ("isotype", "igg", "vehicle", "control", "untreated")):
            score += 2
            tags.append("has_ctrl")
    elif track == "escape":
        if any(k in text for k in ("b2m", "ifngr1", "ifngr2", "jak1", "jak2", "stat1")):
            score += 4
            tags.append("escape_gene")
        if any(k in text for k in ("knockout", "ko", "crispr", "deficient", "sg")):
            score += 2
            tags.append("ko")
    elif track == "twosided":
        if any(k in text for k in ("both", "two-way", "reciprocal", "sorted", "facs", "single-cell", "scrna")):
            score += 3
            tags.append("two_sided_capable")
        if any(k in text for k in ("6h", "12h", "24h", "48h", "72h", "18h", "16h")):
            score += 2
            tags.append("acute_window")

    if any(k in text for k in ("atac-seq", "chip-seq", "methylation", "crispr screen", "sgrna", "guide rna library")):
        score -= 4
        tags.append("non_rnaseq_penalty")
    return score, tags


def main() -> None:
    reg = load_registry()
    results_by_track: dict[str, list[dict[str, Any]]] = {}

    for track, queries in TRACK_QUERIES.items():
        uids: list[str] = []
        seen_u: set[str] = set()
        for qi, q in enumerate(queries, 1):
            hits = esearch_gds(q, retmax=60)
            for u in hits:
                if u not in seen_u:
                    seen_u.add(u)
                    uids.append(u)
            print(f"[{track}] query {qi}: {len(hits)} hits ({len(uids)} unique)", flush=True)
            time.sleep(0.35)

        recs = esummary_gds(uids)
        cands: list[dict[str, Any]] = []
        seen_acc: set[str] = set()
        for rec in recs:
            acc = str(rec.get("accession") or "").strip().upper()
            if not acc.startswith("GSE") or acc in seen_acc or acc in EXTRA_EXCLUDED:
                continue
            if classify_study(acc, registry=reg) is not None:
                continue
            assert_prospective_eligible(acc, registry=reg)
            seen_acc.add(acc)
            org = str(rec.get("taxon") or "")
            if "Homo sapiens" not in org and "Mus musculus" not in org:
                continue
            sc, tags = score_rec(rec, track)
            if sc < 7:
                continue
            cands.append(
                {
                    "accession": acc,
                    "track": track,
                    "score": sc,
                    "tags": tags,
                    "organism": org,
                    "n_samples": int(rec.get("n_samples") or 0),
                    "pdat": str(rec.get("pdat") or ""),
                    "title": str(rec.get("title") or "").strip(),
                    "summary": str(rec.get("summary") or "").strip(),
                }
            )
        cands.sort(key=lambda c: (-c["score"], -c["n_samples"], c["accession"]))
        top = cands[:15]
        print(f"[{track}] {len(cands)} eligible candidates (>=7); checking /suppl/ for top {len(top)}...", flush=True)
        for c in top:
            c["suppl_files"] = list_suppl_files(c["accession"])
            time.sleep(0.2)
        results_by_track[track] = top

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"date": str(date.today()), "tracks": results_by_track}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    lines = [
        "# Phase 28 Untouched GEO Candidates (Metadata-Only Search)",
        "",
        f"> Date: {date.today()} | **Zero expression files downloaded.** Verified against `benchmarks/study_registry.json` via `study_guard.assert_prospective_eligible`.",
        "",
    ]
    for track, top in results_by_track.items():
        lines.append(f"## Track: `{track}` ({len(top)} shown)")
        lines.append("")
        lines.append("| Rank | Accession | Score | Organism | `n` | Date | Tags | Title | Key `/suppl/` Files |")
        lines.append("| :---: | :--- | :---: | :--- | :---: | :---: | :--- | :--- | :--- |")
        for r, c in enumerate(top, 1):
            sf = ", ".join(f"`{fn}` ({sz})" for fn, sz in c["suppl_files"][:3]) or "*(none)*"
            tclean = c["title"].replace("|", "/")
            lines.append(
                f"| {r} | `{c['accession']}` | {c['score']} | {c['organism']} | {c['n_samples']} | {c['pdat']} | "
                f"{', '.join(c['tags'])} | {tclean} | {sf} |"
            )
        lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_MD} and {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

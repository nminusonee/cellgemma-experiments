"""Phase 25 Metadata-Only GEO Holdout Search (Zero Expression Downloads).
Searches NCBI GEO via E-utilities (esearch/esummary, db=gds) and checks /suppl/ FTP
directory listings ONLY (never downloads expression matrices) for new untouched
two-sided time-course co-culture datasets disjoint from all previously used studies.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_MD = REPO / "benchmarks" / "data" / "phase25_holdout_candidates.md"
OUT_JSON = REPO / "benchmarks" / "data" / "phase25_holdout_candidates.json"

EXCLUDED = {
    # 4 primary benchmarks
    "GSE264477", "GSE168405", "GSE359667", "GSE264276",
    # Phase 18 external co-culture corpus
    "GSE228094", "GSE326562", "GSE313826", "GSE186235", "GSE278522", "GSE298358",
    # Phase 20 context calibration
    "GSE223987", "GSE314128", "GSE186650",
    # Phase 21-24 time-course / diagnostic / opened holdout
    "GSE135382", "GSE200084", "GSE185214",
    # Previously audited / one-sided / non-co-culture
    "GSE243039", "GSE160311", "GSE231310", "GSE271170",
}

QUERIES = [
    '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("time course"[All Fields] OR "time-course"[All Fields] OR "kinetics"[All Fields] OR "24h"[All Fields] OR "48h"[All Fields] OR "72h"[All Fields]) AND ("scRNA-seq"[All Fields] OR "single-cell"[All Fields] OR "single cell"[All Fields]) AND ("T cell"[All Fields] OR "CAR-T"[All Fields] OR "NK cell"[All Fields] OR "macrophage"[All Fields] OR "dendritic"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND gse[ETYP]',
    '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("transwell"[All Fields] OR "direct contact"[All Fields]) AND ("T cell"[All Fields] OR "macrophage"[All Fields] OR "dendritic"[All Fields] OR "fibroblast"[All Fields]) AND ("Homo sapiens"[Organism] OR "Mus musculus"[Organism]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
    '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("monoculture"[All Fields] OR "mono-culture"[All Fields]) AND ("organoid"[All Fields] OR "spheroid"[All Fields] OR "tumor"[All Fields]) AND ("T cell"[All Fields] OR "CAR-T"[All Fields] OR "macrophage"[All Fields] OR "PBMC"[All Fields]) AND ("single cell"[All Fields] OR "scRNA-seq"[All Fields] OR "sorted"[All Fields]) AND gse[ETYP]',
    '("co-culture"[All Fields] OR "coculture"[All Fields]) AND ("0h"[All Fields] OR "0 h"[All Fields] OR "day 0"[All Fields]) AND ("24h"[All Fields] OR "48h"[All Fields] OR "72h"[All Fields] OR "day 3"[All Fields]) AND ("T cell"[All Fields] OR "macrophage"[All Fields] OR "dendritic"[All Fields]) AND ("Expression profiling by high throughput sequencing"[DataSet Type]) AND gse[ETYP]',
]


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "CellReplayLab/1.0 (metadata-only)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "CellReplayLab/1.0 (metadata-only)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read(256_000).decode("utf-8", errors="replace")


def esearch_gds(term: str, retmax: int = 80) -> list[str]:
    q = urllib.parse.urlencode({"db": "gds", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"})
    data = _fetch_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{q}")
    return data.get("esearchresult", {}).get("idlist", [])


def esummary_gds(uids: list[str]) -> list[dict]:
    out = []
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
    """List GEO /suppl/ directory filenames and sizes without downloading any file."""
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/"
    try:
        html = _fetch_text(url)
    except Exception:
        return []
    files = []
    for m in re.finditer(r'href="([^"?/][^"]*)"[^>]*>[^<]+</a>\s+\S+\s+\S+\s+(\S+)', html):
        fname, fsize = m.group(1), m.group(2)
        if fname != "Parent Directory":
            files.append((fname, fsize))
    return files


def score_candidate(rec: dict) -> tuple[int, list[str]]:
    title = (rec.get("title") or "").lower()
    summ = (rec.get("summary") or "").lower()
    text = title + " " + summ
    n_s = int(rec.get("n_samples") or 0)
    score = 0
    tags = []

    if n_s < 6:
        return -10, ["too_few_samples"]
    if 8 <= n_s <= 120:
        score += 2
        tags.append(f"n={n_s}")
    elif n_s > 120:
        score += 1
        tags.append(f"n={n_s}")

    if any(k in text for k in ("single-cell", "single cell", "scrna", "10x", "cite-seq", "sorted", "facs")):
        score += 3
        tags.append("two_sided_capable")
    if any(k in text for k in ("time course", "time-course", "timepoint", "time point", "kinetics", "temporal", "longitudinal")):
        score += 3
        tags.append("time_course")
    if sum(1 for k in ("0h", "3h", "6h", "12h", "24h", "48h", "72h", "day 0", "day 1", "day 2", "day 3", "d0", "d1", "d2", "d3") if re.search(rf"\b{k}\b", text)) >= 2:
        score += 2
        tags.append("multi_tp")
    if any(k in text for k in ("monoculture", "mono-culture", "alone", "untreated", "baseline")):
        score += 2
        tags.append("has_mono_ctrl")
    if any(k in text for k in ("transwell", "direct contact", "non-cognate", "antigen", "cognate", "peptide", "allogeneic", "isotype", "control car")):
        score += 3
        tags.append("context_axis")
    if any(k in text for k in ("t cell", "t-cell", "car-t", "macrophage", "dendritic", "nk cell", "pbmc")):
        score += 2
        tags.append("immune")
    if any(k in text for k in ("tumor", "cancer", "melanoma", "glioblastoma", "organoid", "spheroid", "epithelial", "fibroblast", "stroma", "endothelial")):
        score += 2
        tags.append("target_or_stroma")
    # Penalize pure in vivo / spatial-only without co-culture or bacterial
    if any(k in text for k in ("bacteria", "sars-cov", "microbiome", "yeast")):
        score -= 5
    return score, tags


def main() -> None:
    all_uids: list[str] = []
    seen_uids: set[str] = set()
    for idx, q in enumerate(QUERIES, 1):
        uids = esearch_gds(q, retmax=80)
        new_cnt = 0
        for u in uids:
            if u not in seen_uids:
                seen_uids.add(u)
                all_uids.append(u)
                new_cnt += 1
        print(f"Query {idx}: {len(uids)} hits ({new_cnt} new)", flush=True)
        time.sleep(0.35)

    recs = esummary_gds(all_uids)
    candidates = []
    seen_acc: set[str] = set()
    for rec in recs:
        acc = str(rec.get("accession") or "").strip()
        if not acc.startswith("GSE") or acc in EXCLUDED or acc in seen_acc:
            continue
        seen_acc.add(acc)
        org = str(rec.get("taxon") or "")
        if "Homo sapiens" not in org and "Mus musculus" not in org:
            continue
        sc, tags = score_candidate(rec)
        if sc < 7:
            continue
        candidates.append({
            "accession": acc,
            "score": sc,
            "tags": tags,
            "organism": org,
            "n_samples": int(rec.get("n_samples") or 0),
            "pdat": str(rec.get("pdat") or ""),
            "title": str(rec.get("title") or "").strip(),
            "summary": str(rec.get("summary") or "").strip(),
        })

    candidates.sort(key=lambda c: (-c["score"], -c["n_samples"], c["accession"]))
    top = candidates[:20]
    print(f"Found {len(candidates)} scored candidates (>=7); inspecting /suppl/ listings for top {len(top)}...", flush=True)

    for c in top:
        c["suppl_files"] = list_suppl_files(c["accession"])
        time.sleep(0.2)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"date": str(date.today()), "excluded": sorted(EXCLUDED), "candidates": top}, indent=2), encoding="utf-8", newline="\n")

    lines = [
        "# Phase 25 Untouched Holdout Candidates (Metadata-Only GEO Search)",
        "",
        f"> Date: {date.today()} | **Zero expression files downloaded.** Only NCBI `esearch`/`esummary` metadata and `/suppl/` directory listings were inspected.",
        f"> Strictly excludes all 4 benchmarks, Phase 18/20 external studies, and Phase 21–24 (`GSE135382`, `GSE200084`, `GSE185214`).",
        "",
        "| Rank | Accession | Score | Organism | `n` GSMs | Date | Tags | Title | Key `/suppl/` Files |",
        "| :---: | :--- | :---: | :--- | :---: | :---: | :--- | :--- | :--- |",
    ]
    for rank, c in enumerate(top, 1):
        sf = ", ".join(f"`{fn}` ({sz})" for fn, sz in c["suppl_files"][:3]) or "*(none listed)*"
        title_clean = c["title"].replace("|", "/")
        lines.append(
            f"| {rank} | `{c['accession']}` | {c['score']} | {c['organism']} | {c['n_samples']} | {c['pdat']} | "
            f"{', '.join(c['tags'])} | {title_clean} | {sf} |"
        )
    lines.append("")
    lines.append("## Top Candidate Summaries")
    lines.append("")
    for rank, c in enumerate(top[:10], 1):
        lines.append(f"### {rank}. `{c['accession']}` — {c['organism']} (`n={c['n_samples']}`, `{c['pdat']}`, score `{c['score']}`)")
        lines.append(f"- **Title:** {c['title']}")
        lines.append(f"- **Tags:** {', '.join(c['tags'])}")
        lines.append(f"- **Summary:** {c['summary'][:600]}{'...' if len(c['summary']) > 600 else ''}")
        if c["suppl_files"]:
            lines.append("- **Suppl files:** " + ", ".join(f"`{fn}` ({sz})" for fn, sz in c["suppl_files"][:6]))
        lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_MD} and {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

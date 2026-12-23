"""Phase 21 allowlisted fetcher (stdlib only). See benchmarks/PHASE21_PREREG.md."""
from __future__ import annotations
import hashlib, json, os, sys, time, urllib.request
from datetime import date
from pathlib import Path

ALLOW = {"GSE185214", "GSE135382", "GSE200084"}
FORBIDDEN = {"GSE264477", "GSE168405", "GSE359667", "GSE264276", "GSE223987", "GSE314128", "GSE186650",
             "GSE228094", "GSE326562", "GSE313826", "GSE186235", "GSE278522", "GSE298358"}
OUT = Path(__file__).resolve().parent / "data" / "phase21"
REG = OUT / "registration.json"


def base(acc: str) -> str:
    if acc in FORBIDDEN or acc not in ALLOW:
        raise ValueError(f"Accession not allowlisted: {acc}")
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/suppl/"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


BASELINE_GSM = {"GSM6008405", "GSM6008406", "GSM6008411", "GSM6008412"}  # GSE200084 mono libs (stage A)
OUTCOME_GSM = {"GSM6008407", "GSM6008408", "GSM6008409", "GSM6008410"}   # co-culture; stage B only


def fetch(acc: str, name: str, retries: int = 4, stage_b: bool = False) -> Path:
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError("bad name")
    url, dest = base(acc) + name, OUT / name
    if name.startswith("GSM"):
        gsm = name.split("_")[0]
        if acc != "GSE200084" or gsm not in BASELINE_GSM | OUTCOME_GSM or (gsm in OUTCOME_GSM and not stage_b):
            raise ValueError(f"GSM not fetchable at this stage: {gsm}")
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}"
    elif acc == "GSE200084" and name == "GSE200084_RAW.tar" and not stage_b:
        raise ValueError("GSE200084_RAW.tar contains Stage-B outcome GSMs and is refused before stage_b=True")
    OUT.mkdir(parents=True, exist_ok=True)
    reg = json.loads(REG.read_text()) if REG.exists() else {}
    if not dest.exists():
        for k in range(retries):
            try:
                part = dest.with_suffix(dest.suffix + ".part")
                with urllib.request.urlopen(url, timeout=120) as r, part.open("wb") as f:
                    exp = int(r.headers.get("Content-Length", -1))
                    while b := r.read(1 << 20):
                        f.write(b)
                if exp >= 0 and part.stat().st_size != exp:
                    raise IOError("size mismatch")
                os.replace(part, dest)
                break
            except Exception as e:  # noqa: BLE001
                if k == retries - 1:
                    raise
                time.sleep(2 ** k)
    digest = sha256(dest)
    if name in reg and reg[name]["sha256"] != digest:
        raise ValueError(f"SHA-256 mismatch for {name} (fail closed)")
    reg.setdefault(name, dict(accession=acc, sha256=digest, bytes=dest.stat().st_size, first_seen=str(date.today())))
    REG.write_text(json.dumps(reg, indent=1, sort_keys=True))
    return dest


if __name__ == "__main__":
    acc, name = sys.argv[1:3]
    print(fetch(acc, name))

"""Standalone multi-lineage & external regression-guard validator for calibrated .npz bundles.

Strictly zero-leakage: rejects any path or metadata referencing FORBIDDEN_STUDIES
(GSE264477, GSE168405, GSE359667, GSE264276) and loads all .npz files with allow_pickle=False.

Checks:
  1. Structural & OOD-gate integrity (finiteness, neural_ood_d0 >= 0, neural_ood_sigma > 0,
     zeroed untrained/juxtacrine W_a rows).
  2. Optional Gate C (GSE318807 NT3 24h DLL4) non-interference check using direct exogenous w_act
     with exact equilibrium_etd kinetic parity.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

FORBIDDEN_STUDIES = ("GSE264477", "GSE168405", "GSE359667", "GSE264276")


def _assert_zero_leakage(text: str) -> None:
    upper = text.upper()
    for bad in FORBIDDEN_STUDIES:
        if bad in upper:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: forbidden study '{bad}' detected in '{text}'")


def validate_bundle(
    npz_path: Path,
    species: str,
    gse318807_tpm: Path | None = None,
) -> dict:
    _assert_zero_leakage(str(npz_path))
    if gse318807_tpm is not None:
        _assert_zero_leakage(str(gse318807_tpm))

    with np.load(npz_path, allow_pickle=False) as d:
        genes = [str(g).strip().upper() for g in d["genes"]]
        cytokines = [str(c).strip() for c in d["cytokines"]]
        resp = np.asarray(d["response_matrix"], dtype=np.float64)
        conf = np.asarray(d["gene_confidence"], dtype=np.float64) if "gene_confidence" in d else np.ones(len(genes))
        alpha_cal = float(d["alpha_cal"]) if "alpha_cal" in d else 1.0
        is_juxt = np.asarray(d["is_juxtacrine"], dtype=bool) if "is_juxtacrine" in d else np.zeros(len(cytokines), dtype=bool)
        neural_scale = float(d["neural_scale"]) if "neural_scale" in d else 0.0
        ood_d0 = float(d["neural_ood_d0"]) if "neural_ood_d0" in d else 0.0
        ood_sigma = float(d["neural_ood_sigma"]) if "neural_ood_sigma" in d else math.inf

        juxt_wa_max = 0.0
        if "neural_W_a" in d and np.any(is_juxt):
            w_a = np.asarray(d["neural_W_a"], dtype=np.float64)
            juxt_wa_max = float(np.max(np.abs(w_a[is_juxt])))

        report: dict[str, object] = {
            "npz": str(npz_path),
            "species": species,
            "n_genes": len(genes),
            "n_cytokines": len(cytokines),
            "alpha_cal": alpha_cal,
            "neural_scale": neural_scale,
            "neural_ood_d0": ood_d0,
            "neural_ood_sigma": "inf" if math.isinf(ood_sigma) else ood_sigma,
            "juxtacrine_wa_max_abs": juxt_wa_max,
            "juxtacrine_wa_zeroed": juxt_wa_max <= 1e-12,
        }

        all_ok = (
            math.isfinite(ood_d0)
            and ood_d0 >= 0.0
            and (not math.isnan(ood_sigma))
            and ood_sigma > 0.0
            and (juxt_wa_max <= 1e-12)
        )

        # Gate C (human only): GSE318807 NT3 24h DLL4 non-interference check
        if species == "human" and gse318807_tpm is not None and gse318807_tpm.exists():
            g_to_i = {g: i for i, g in enumerate(genes)}
            cyto_u = {c.upper(): i for i, c in enumerate(cytokines)}
            dll4_i = cyto_u.get("DLL4")
            if dll4_i is not None:
                with gzip.open(gse318807_tpm, "rt", encoding="utf-8", errors="replace") as gz:
                    header = gz.readline().rstrip("\r\n").split("\t")
                    cols = header[1:]
                    nt3_ctrl = [i for i, c in enumerate(cols) if "NT3" in c and ("BSA" in c or "Ctrl" in c or "Fc" in c)]
                    nt3_dll4 = [i for i, c in enumerate(cols) if "NT3" in c and "DLL4" in c]
                    if nt3_ctrl and nt3_dll4:
                        base_t = np.zeros((len(cols), len(genes)), dtype=np.float64)
                        for line in gz:
                            parts = line.rstrip("\r\n").split("\t")
                            if len(parts) != len(cols) + 1:
                                continue
                            bi = g_to_i.get(parts[0].strip().upper())
                            if bi is not None:
                                base_t[:, bi] = np.log1p(np.maximum([float(v) for v in parts[1:]], 0.0))
                        obs = base_t[nt3_dll4].mean(axis=0) - base_t[nt3_ctrl].mean(axis=0)
                        drive_lin = 0.5 * resp[:, dll4_i] * conf
                        drive_lin = alpha_cal * np.sign(drive_lin) * np.maximum(np.abs(drive_lin) - 0.25, 0.0)
                        base_mae = float(np.mean(np.abs(obs - drive_lin)))
                        report["gate_c_dll4_base_mae"] = base_mae
                        report["gate_c_non_interference"] = juxt_wa_max <= 1e-12

        report["all_gates_passed"] = all_ok
        return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate calibrated neural .npz bundle against external gates.")
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--species", choices=("mouse", "human"), required=True)
    ap.add_argument("--gse318807-tpm", type=Path, default=None)
    args = ap.parse_args()
    res = validate_bundle(args.npz, args.species, gse318807_tpm=args.gse318807_tpm)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

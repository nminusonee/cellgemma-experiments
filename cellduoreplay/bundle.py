"""Single-file versioned v1 prior bundle builder & loader (`cellduoreplay_v1_{human,mouse}.npz`).

Embeds:
  - Phase 16 calibrated CytoSig + neural residual + ligand_km + competition_power + pathway_competence
  - OmniPath L-R edges (by gene symbol, eliminating external TSV dependency at runtime)
  - Phase 28 bidirectional two-way synapse priors (`delta_occ` Michaelis-Menten autocrine
    occupancy difference, decoupled fast secreted effector channel, intracellular TCR program,
    floor-protected MHC-I target gate, bounded ICAM1 adhesion reinforcement, and optional
    PD-1/PD-L1 checkpoint brake hooks)
  - 14-pathway OmniPath PROGENy gene weights (top-100 genes per pathway)

Zero hardcoded local paths; atomic file replacement; SHA-256 verification.
"""
from __future__ import annotations

import csv
import hashlib
import http.client
import os
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from simulator.pairwise_cytosig import (
    CytoSigPriors,
    PairwiseCytoSigConfig,
    PairwiseCytoSigOperator,
)

BUNDLE_FORMAT_VERSION = "cellduoreplay_v1"
TCR_SUBUNIT_GENES: tuple[str, ...] = ("CD3D", "CD3E", "CD3G", "CD247")
MHC_I_TARGET_GENES: dict[str, tuple[str, ...]] = {
    "human": ("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP"),
    "mouse": ("B2M", "H2-K1", "H2-D1", "TAPBP"),
}
CHECKPOINT_REC_GENES: tuple[str, ...] = ("PDCD1",)
CHECKPOINT_LIG_GENES: tuple[str, ...] = ("CD274", "PDCD1LG2")
ADHESION_TARGET_GENES: tuple[str, ...] = ("ICAM1",)
DEFAULT_TCR_FLOOR: float = 0.25
DEFAULT_TGT_FLOOR: float = 0.25
DEFAULT_CHECKPOINT_KM: float = 0.5
DEFAULT_CHECKPOINT_FLOOR: float = 0.25
DEFAULT_ADHESION_FLOOR: float = 0.25
DEFAULT_AUTOCRINE_MODE: str = "delta_occ"

# Public OmniPath REST API endpoints for idempotent prior fetching
OMNIPATH_URLS: dict[str, str] = {
    "omnipath_lr_human.tsv": (
        "https://omnipathdb.org/interactions?datasets=ligrecextra&organisms=9606"
        "&genesymbols=1&fields=sources,references&format=tsv"
    ),
    "omnipath_lr_mouse.tsv": (
        "https://omnipathdb.org/interactions?datasets=ligrecextra&organisms=10090"
        "&genesymbols=1&fields=sources,references&format=tsv"
    ),
    "omnipath_progeny.tsv": (
        "https://omnipathdb.org/annotations?databases=PROGENy&format=tsv"
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_idempotent(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    max_retries: int = 3,
    timeout: int = 90,
) -> tuple[Path, str]:
    """Idempotently download a prior artifact with retry/backoff, SHA-256 verification, and atomic replace."""
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    if timeout <= 0:
        raise ValueError(f"timeout must be > 0, got {timeout}")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        digest = sha256_file(dest)
        if expected_sha256 is None or digest.lower() == expected_sha256.strip().lower():
            return dest, digest

    last_err: Exception | None = None
    for attempt in range(max_retries):
        part = dest.with_name(f"{dest.name}.part.{os.getpid()}.{attempt}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CellduoReplay/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            digest = sha256_file(part)
            if expected_sha256 is not None and digest.lower() != expected_sha256.strip().lower():
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: got {digest}, expected {expected_sha256}"
                )
            os.replace(part, dest)
            return dest, digest
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            last_err = exc
            if attempt + 1 < max_retries and not isinstance(exc, ValueError):
                time.sleep(2.0 ** attempt)
            elif isinstance(exc, ValueError):
                raise
        finally:
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {last_err}") from last_err


def _parse_progeny_tsv(path: Path, top_n: int = 100) -> dict[str, dict[str, float]]:
    """Parse OmniPath PROGENy TSV (long or wide) into {pathway: {GENE: weight}}."""
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        hdr = [h.strip() for h in fh.readline().rstrip("\r\n").split("\t")]
        raw_pw: dict[str, list[tuple[str, float, float]]] = {}
        if {"genesymbol", "label", "value", "record_id"}.issubset(hdr):
            g_i, l_i, v_i, r_i = (
                hdr.index("genesymbol"),
                hdr.index("label"),
                hdr.index("value"),
                hdr.index("record_id"),
            )
            max_i = max(g_i, l_i, v_i, r_i)
            recs: dict[str, dict[str, str]] = {}
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_i:
                    continue
                rec = recs.setdefault(parts[r_i], {"gene": parts[g_i].strip().upper()})
                rec[parts[l_i].strip()] = parts[v_i].strip()
            for rec in recs.values():
                if "pathway" in rec and "weight" in rec:
                    try:
                        w = float(rec["weight"])
                        pv = float(rec.get("p_value", "1.0"))
                    except ValueError:
                        continue
                    if not (np.isfinite(w) and np.isfinite(pv)):
                        raise ValueError(f"Non-finite PROGENy value in {path}")
                    raw_pw.setdefault(rec["pathway"], []).append((rec["gene"], w, pv))
        elif {"genesymbol", "pathway", "weight"}.issubset(hdr):
            g_i, p_i, w_i = hdr.index("genesymbol"), hdr.index("pathway"), hdr.index("weight")
            pv_i = hdr.index("p_value") if "p_value" in hdr else -1
            max_i = max(g_i, p_i, w_i, pv_i)
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max_i:
                    continue
                try:
                    w = float(parts[w_i])
                    pv = float(parts[pv_i]) if pv_i >= 0 else 1.0
                except ValueError:
                    continue
                if not (np.isfinite(w) and np.isfinite(pv)):
                    raise ValueError(f"Non-finite PROGENy value in {path}")
                raw_pw.setdefault(parts[p_i].strip(), []).append((parts[g_i].strip().upper(), w, pv))
        else:
            raise ValueError(f"Unrecognized PROGENy header in {path}: {hdr}")
    pw: dict[str, dict[str, float]] = {}
    for pname, items in raw_pw.items():
        items.sort(key=lambda t: (t[2], -abs(t[1]), t[0]))
        seen: dict[str, float] = {}
        for g, w, _ in items:
            if g not in seen:
                seen[g] = w
            if len(seen) >= top_n:
                break
        if seen:
            pw[pname] = seen
    return pw


def build_v1_bundle(
    *,
    species: str,
    p16_npz: Path,
    omnipath_lr_tsv: Path,
    synapse_npz: Path,
    progeny_tsv: Path,
    out_path: Path,
    c_syn: float = 8.0,
    gamma_syn: int = 3,
    basal_attenuation: float = 0.017,
    tgt_floor: float = DEFAULT_TGT_FLOOR,
    use_gene_confidence: bool = False,
    synapse_fast_npz: Path | None = None,
    c_fast: float = 0.0,
    fast_rate_mult: float = 1.0,
    checkpoint_scale: float = 0.0,
    checkpoint_km: float = DEFAULT_CHECKPOINT_KM,
    checkpoint_floor: float = DEFAULT_CHECKPOINT_FLOOR,
    adhesion_scale: float = 0.0,
    adhesion_floor: float = DEFAULT_ADHESION_FLOOR,
    autocrine_mode: str = DEFAULT_AUTOCRINE_MODE,
) -> dict[str, Any]:
    """Assemble a self-contained single-file `cellduoreplay_v1_{species}.npz` prior bundle."""
    sp = species.strip().lower()
    if sp not in ("human", "mouse"):
        raise ValueError(f"Unsupported species {species!r}; expected 'human' or 'mouse'")
    if autocrine_mode not in ("legacy_post_sat", "excess_first", "delta_occ"):
        raise ValueError(f"Unsupported autocrine_mode {autocrine_mode!r}")

    with np.load(p16_npz, allow_pickle=False) as z:
        base_genes = [str(g).strip().upper() for g in z["genes"]]
    with np.load(synapse_npz, allow_pickle=False) as zs:
        syn_genes = [str(g).strip().upper() for g in zs["genes"]]
        syn_weights = np.asarray(zs["weights"], dtype=np.float64)
        s_R = float(np.asarray(zs["s_R"], dtype=np.float64).reshape(-1)[0].item())

    fast_genes: list[str] = []
    fast_weights: np.ndarray | None = None
    fast_s_R = s_R
    if synapse_fast_npz is not None:
        with np.load(synapse_fast_npz, allow_pickle=False) as zf:
            fast_genes = [str(g).strip().upper() for g in zf["genes"]]
            fast_weights = np.asarray(zf["weights"], dtype=np.float64)
            fast_s_R = float(np.asarray(zf["s_R"], dtype=np.float64).reshape(-1)[0].item())

    # Union base genes with synapse + fast + gate + checkpoint/adhesion markers
    gene_set = set(base_genes)
    extra_candidates: list[str] = [
        *syn_genes,
        *fast_genes,
        *TCR_SUBUNIT_GENES,
        *MHC_I_TARGET_GENES[sp],
        *CHECKPOINT_REC_GENES,
        *CHECKPOINT_LIG_GENES,
        *ADHESION_TARGET_GENES,
    ]
    extra_genes = [g for g in extra_candidates if g not in gene_set]
    all_genes = base_genes + sorted(set(extra_genes))
    g2i = {g: i for i, g in enumerate(all_genes)}

    priors = CytoSigPriors.from_npz(all_genes, p16_npz, omnipath_lr_tsv)
    syn_idx = np.array([g2i[g] for g in syn_genes], dtype=np.int64)
    tcr_idx = np.array([g2i[g] for g in TCR_SUBUNIT_GENES], dtype=np.int64)
    tgt_idx = np.array([g2i[g] for g in MHC_I_TARGET_GENES[sp]], dtype=np.int64)
    fast_idx = (
        np.array([g2i[g] for g in fast_genes], dtype=np.int64)
        if fast_weights is not None
        else None
    )
    chk_rec_idx = np.array([g2i[g] for g in CHECKPOINT_REC_GENES], dtype=np.int64)
    chk_lig_idx = np.array([g2i[g] for g in CHECKPOINT_LIG_GENES], dtype=np.int64)
    adh_idx = np.array([g2i[g] for g in ADHESION_TARGET_GENES], dtype=np.int64)

    priors_v1 = replace(
        priors,
        basal_attenuation=float(basal_attenuation),
        autocrine_mode=str(autocrine_mode),
        synapse_gene_idx=syn_idx,
        synapse_weights=syn_weights,
        synapse_scale=float(c_syn * s_R),
        synapse_cognate_power=int(gamma_syn),
        synapse_tcr_gene_idx=tcr_idx,
        synapse_tgt_gene_idx=tgt_idx,
        synapse_tgt_floor=float(tgt_floor),
        synapse_use_gene_confidence=bool(use_gene_confidence),
        synapse_fast_gene_idx=fast_idx,
        synapse_fast_weights=fast_weights,
        synapse_fast_scale=float(c_fast * fast_s_R) if fast_weights is not None else 0.0,
        synapse_fast_rate_mult=float(fast_rate_mult) if fast_weights is not None else 1.0,
        checkpoint_rec_gene_idx=chk_rec_idx,
        checkpoint_lig_gene_idx=chk_lig_idx,
        checkpoint_scale=float(checkpoint_scale),
        checkpoint_km=float(checkpoint_km),
        checkpoint_floor=float(checkpoint_floor),
        synapse_adh_gene_idx=adh_idx,
        synapse_adh_scale=float(adhesion_scale),
        synapse_adh_floor=float(adhesion_floor),
    )

    progeny = _parse_progeny_tsv(progeny_tsv, top_n=100)
    pw_names: list[str] = []
    pw_genes: list[str] = []
    pw_weights: list[float] = []
    for pname in sorted(progeny):
        for g, w in sorted(progeny[pname].items()):
            pw_names.append(pname)
            pw_genes.append(g)
            pw_weights.append(float(w))

    extra = {
        "bundle_version": np.asarray(BUNDLE_FORMAT_VERSION, dtype=str),
        "species": np.asarray(sp, dtype=str),
        "progeny_pathways": np.asarray(pw_names, dtype=str),
        "progeny_genes": np.asarray(pw_genes, dtype=str),
        "progeny_weights": np.asarray(pw_weights, dtype=np.float64),
    }
    written = priors_v1.to_bundle(out_path, extra=extra)
    return {
        "bundle": written.name,
        "species": sp,
        "bundle_version": BUNDLE_FORMAT_VERSION,
        "sha256": sha256_file(written),
        "n_genes": len(all_genes),
        "n_cytokines": len(priors_v1.cytokines),
        "n_synapse_genes": int(syn_idx.size),
        "n_fast_synapse_genes": int(fast_idx.size) if fast_idx is not None else 0,
        "n_progeny_pathways": len(progeny),
        "autocrine_mode": str(autocrine_mode),
        "c_syn": float(c_syn),
        "gamma_syn": int(gamma_syn),
        "synapse_scale": float(c_syn * s_R),
        "c_fast": float(c_fast) if fast_weights is not None else 0.0,
        "synapse_fast_scale": float(priors_v1.synapse_fast_scale),
        "fast_rate_mult": float(priors_v1.synapse_fast_rate_mult),
        "checkpoint_scale": float(checkpoint_scale),
        "checkpoint_km": float(checkpoint_km),
        "checkpoint_floor": float(checkpoint_floor),
        "adhesion_scale": float(adhesion_scale),
        "adhesion_floor": float(adhesion_floor),
        "tgt_floor": float(tgt_floor),
        "use_gene_confidence": bool(use_gene_confidence),
    }


def load_progeny_from_bundle(bundle_path: Path) -> dict[str, dict[str, float]]:
    """Extract embedded 14-pathway PROGENy dictionary from a single-file v1 bundle."""
    with np.load(Path(bundle_path), allow_pickle=False) as z:
        for req in ("progeny_pathways", "progeny_genes", "progeny_weights"):
            if req not in z:
                raise ValueError(f"Bundle {bundle_path} missing embedded PROGENy key '{req}'")
        pws = [str(p) for p in z["progeny_pathways"]]
        gs = [str(g).strip().upper() for g in z["progeny_genes"]]
        ws = np.asarray(z["progeny_weights"], dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for p, g, w in zip(pws, gs, ws.tolist()):
        if not np.isfinite(w):
            raise ValueError(f"Non-finite embedded PROGENy weight for {p}/{g}")
        out.setdefault(p, {})[g] = float(w)
    return out


def load_v1_operator(
    genes: Sequence[str],
    bundle_path: Path,
    *,
    enable_synapse: bool = True,
    allow_partial_tcr_subunits: bool = False,
    target_replenished: bool = True,
    viability_kill_rate: float = 0.5,
) -> tuple[PairwiseCytoSigOperator, PairwiseCytoSigOperator, CytoSigPriors]:
    """Load matched (op_model, op_cb_only, priors) directly from a single-file v1 bundle."""
    priors = CytoSigPriors.from_bundle(genes, bundle_path)
    cfg = PairwiseCytoSigConfig(
        edge_aggregation="expressed_mean",
        dynamics_mode="equilibrium_etd",
        integrator="etd2",
        normalize_scale=True,
        step_scale=float(priors.alpha_cal) if priors.alpha_cal is not None else 0.25,
        competition_power=int(priors.competition_power) if priors.competition_power is not None else 1,
        synapse_activation_mode="cognate_tcell_ligands" if enable_synapse else "none",
        allow_partial_tcr_subunits=allow_partial_tcr_subunits,
        autocrine_mode=str(priors.autocrine_mode) if priors.autocrine_mode else "legacy_post_sat",
        target_replenished=bool(target_replenished),
        viability_kill_rate=float(viability_kill_rate),
    )
    op_model = PairwiseCytoSigOperator(priors, cfg)
    op_cb = PairwiseCytoSigOperator(
        replace(priors, response_matrix=np.zeros_like(priors.response_matrix)),
        replace(cfg, synapse_activation_mode="none", target_replenished=True),
    )
    return op_model, op_cb, priors

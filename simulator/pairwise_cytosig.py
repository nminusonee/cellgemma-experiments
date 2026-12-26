"""Pairwise L-R -> Experimental Cytokine-Response (CytoSig) cell interaction operator.

Combines:
  1. OmniPath ligand-receptor pairs (heterotypic-minus-autocrine engagement)
  2. CytoSig experimental cytokine-perturbation transcriptomic response centroids
     (20,591 human cytokine treatment experiments across 43 cytokines, Jiang et al. 2021)

Formulated as a directed pairwise operator m_{j->i} = phi(x_i, x_j) with permutation-invariant
neighbor aggregation so 2-population co-culture generalizes directly to N-cell spatial graphs.
"""
from __future__ import annotations

import csv
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Thread-local fallback used only when a legacy subclass overrides pairwise_message()
# without overriding _pairwise_message_and_activity().
_LEGACY_LOAD_TLS = threading.local()


def _scalar_float(arr: Any, name: str, path: Path) -> float:
    """NumPy 2.x safe scalar float extraction for 0D or 1-element 1D .npz arrays."""
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size != 1:
        raise ValueError(f"Expected scalar '{name}' in {path}, got shape {np.asarray(arr).shape}")
    return float(flat[0].item())

# Standard HGNC symbol mapping for CytoSig cytokine column names
CYTOSIG_LIGAND_ALIASES: dict[str, tuple[str, ...]] = {
    "Activin A": ("INHBA",),
    "CD40L": ("CD40LG",),
    "GCSF": ("CSF3",),
    "GMCSF": ("CSF2",),
    "IFN1": ("IFNA1", "IFNA2", "IFNB1"),
    "IFNL": ("IFNL1", "IFNL2", "IFNL3"),
    "IL12": ("IL12A", "IL12B"),
    "IL36": ("IL36A", "IL36B", "IL36G"),
    "MCSF": ("CSF1",),
    "NO": ("NOS2",),
    "TNFA": ("TNF",),
    "TRAIL": ("TNFSF10",),
    "TWEAK": ("TNFSF12",),
}


@dataclass
class CytoSigPriors:
    """Aligned CytoSig response matrix and OmniPath L-R edges per cytokine."""

    genes: tuple[str, ...]
    cytokines: tuple[str, ...]
    response_matrix: np.ndarray  # float64[G, C] experimental delta expression per cytokine
    # Per-cytokine list of (ligand_gene_idx, receptor_gene_idx) pairs
    cytokine_lr_edges: tuple[tuple[tuple[int, int], ...], ...]
    # Optional per-gene confidence weights in [0, 1] for closed-loop error damping
    gene_confidence: np.ndarray | None = None
    # Optional externally calibrated physical parameters (stored in .npz bundles)
    alpha_cal: float | None = None
    gamma_cal_per_hour: float | None = None
    # Optional boolean mask [C] separating juxtacrine contact ligands from soluble CytoSig cytokines
    is_juxtacrine: np.ndarray | None = None
    # Optional externally calibrated amplitude multiplier for the juxtacrine channel
    juxtacrine_scale: float | None = None
    # Optional externally calibrated signaling-load-dependent basal attenuation (compositional shift)
    basal_attenuation: float | None = None
    # Optional receiver-state-conditioned neural residual weights (pure-NumPy .npz export)
    neural_weights: dict[str, np.ndarray] | None = None
    neural_scale: float = 0.0
    # Optional smooth RBF out-of-distribution (OOD) receiver-state gate parameters
    neural_ood_d0: float = 0.0
    neural_ood_sigma: float = math.inf
    # Phase 16: Optional RMS-normalized per-ligand saturation half-maxima K_l >= 0.25 [C]
    ligand_km: np.ndarray | None = None
    # Phase 16: Optional integer cytokine competition exponent (e.g. 2) stored in .npz
    competition_power: int | None = None
    # Phase 16: Optional programmatic OmniPath downstream receptor-pathway competence
    # Per-cytokine tuple of (effector_gene_idx, normalized_weight) pairs
    pathway_competence_edges: tuple[tuple[tuple[int, float], ...], ...] | None = None
    pathway_competence_km: float = 0.25
    # Phase 22: Optional compact OmniPath Sig->GRN cytokine->canonical-ligand induction prior
    # ligand_induction_gene_idx: int64[L], ligand_induction_matrix: float64[L, C]
    ligand_induction_gene_idx: np.ndarray | None = None
    ligand_induction_matrix: np.ndarray | None = None
    # Phase 25: Optional cognate-synapse effector activation prior (canonical ligands L only)
    # synapse_gene_idx: int64[S], synapse_weights: float64[S] (unit-L2 normalized)
    synapse_gene_idx: np.ndarray | None = None
    synapse_weights: np.ndarray | None = None
    synapse_scale: float = 0.0
    synapse_cognate_power: int = 1
    synapse_tcr_gene_idx: np.ndarray | None = None
    synapse_tgt_gene_idx: np.ndarray | None = None
    # Phase 27: Per-marker RMS floor for g_tgt (0.25 for MHC-I gate; 0.0 legacy) and CytoSig confidence decoupling
    synapse_tgt_floor: float = 0.0
    synapse_use_gene_confidence: bool = True
    # Phase 28: Bidirectional two-way operator channels (all default to OFF / legacy)
    autocrine_mode: str | None = None
    # Decoupled fast secreted effector channel (e.g. IFNG/TNF/CSF2/IL2/LTA at 6h)
    synapse_fast_gene_idx: np.ndarray | None = None
    synapse_fast_weights: np.ndarray | None = None
    synapse_fast_scale: float = 0.0
    synapse_fast_rate_mult: float = 1.0
    # Adaptive inhibitory checkpoint brake (e.g. PDCD1 receiver <-> CD274/PDCD1LG2 sender)
    checkpoint_rec_gene_idx: np.ndarray | None = None
    checkpoint_lig_gene_idx: np.ndarray | None = None
    checkpoint_scale: float = 0.0
    checkpoint_km: float = 0.5
    checkpoint_floor: float = 0.25
    # Bounded adhesion reinforcement (e.g. ICAM1 sender)
    synapse_adh_gene_idx: np.ndarray | None = None
    synapse_adh_scale: float = 0.0
    synapse_adh_floor: float = 0.25

    @staticmethod
    def _load_lr_edges(
        omnipath_lr_path: Path,
        cytokines: Sequence[str],
        upper_to_indices: Mapping[str, Sequence[int]],
    ) -> tuple[tuple[tuple[int, int], ...], ...]:
        lig_to_receptors: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fieldnames = set(reader.fieldnames or ())
            if not {"source_genesymbol", "target_genesymbol"}.issubset(fieldnames):
                raise ValueError(
                    f"OmniPath L-R file {omnipath_lr_path} missing required columns "
                    f"(found {sorted(fieldnames)})"
                )
            for row in reader:
                if not row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if src and tgt and src != tgt:
                    lig_to_receptors.setdefault(src, set()).add(tgt)

        cyto_edges: list[tuple[tuple[int, int], ...]] = []
        for c_name in cytokines:
            lig_syms = CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),))
            pairs: set[tuple[int, int]] = set()
            for l_sym in lig_syms:
                l_indices = upper_to_indices.get(l_sym, ())
                if not l_indices:
                    continue
                rec_syms = lig_to_receptors.get(l_sym, set())
                for r_sym in rec_syms:
                    for r_idx in upper_to_indices.get(r_sym, ()):
                        for l_idx in l_indices:
                            if l_idx != r_idx:
                                pairs.add((l_idx, r_idx))
            cyto_edges.append(tuple(sorted(pairs)))
        return tuple(cyto_edges)

    @staticmethod
    def build_pathway_competence(
        omnipath_lr_path: Path,
        omnipath_sig_path: Path,
        cytokines: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Programmatically derive per-cytokine 1-hop downstream effector weights from OmniPath.

        Returns (cyto_idx[E], gene_symbols[E], weights[E]) with per-cytokine weights summing to 1.0.
        Zero hand-selection: every cytokine's receptors are mapped to signed directed 1-hop
        signaling targets in OmniPath and weighted by inverse cytokine frequency (IDF).
        """
        lig_to_receptors: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if src and tgt and src != tgt:
                    lig_to_receptors.setdefault(src, set()).add(tgt)

        rec_to_effectors: dict[str, set[str]] = {}
        with omnipath_sig_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                src = (row.get("source_genesymbol") or "").strip().upper()
                tgt = (row.get("target_genesymbol") or "").strip().upper()
                if not src or not tgt or src == tgt:
                    continue
                directed = row.get("is_directed", "1") in ("1", "True", "true")
                stim = row.get("is_stimulation") in ("1", "True", "true")
                inhib = row.get("is_inhibition") in ("1", "True", "true")
                if directed and (stim or inhib):
                    rec_to_effectors.setdefault(src, set()).add(tgt)

        raw_counts: list[dict[str, float]] = []
        effector_df: dict[str, int] = {}
        for c_name in cytokines:
            lig_syms = set(CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),)))
            rec_syms: set[str] = set()
            for l_sym in lig_syms:
                rec_syms.update(lig_to_receptors.get(l_sym, set()))
            counts: dict[str, float] = {}
            for r_sym in rec_syms:
                for eff in rec_to_effectors.get(r_sym, set()):
                    if eff in lig_syms or eff in rec_syms:
                        continue
                    counts[eff] = counts.get(eff, 0.0) + 1.0
            for eff in counts:
                effector_df[eff] = effector_df.get(eff, 0) + 1
            raw_counts.append(counts)

        c_indices: list[int] = []
        g_syms: list[str] = []
        weights: list[float] = []
        for c_idx, counts in enumerate(raw_counts):
            if not counts:
                continue
            scored = {g: cnt / float(effector_df[g]) for g, cnt in counts.items()}
            total = sum(scored.values())
            if total <= 0.0:
                continue
            for g in sorted(scored):
                c_indices.append(c_idx)
                g_syms.append(g)
                weights.append(scored[g] / total)

        return (
            np.asarray(c_indices, dtype=np.int32),
            np.asarray(g_syms, dtype=str),
            np.asarray(weights, dtype=np.float64),
        )

    @staticmethod
    def build_ligand_induction_prior(
        genes: Sequence[str],
        cytokines: Sequence[str],
        cytokine_lr_edges: Sequence[Sequence[tuple[int, int]]],
        response_matrix: np.ndarray,
        omnipath_lr_path: Path,
        omnipath_sig_path: Path,
        omnipath_grn_path: Path,
        gene_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Programmatically build compact signed OmniPath Receptor->Sig(1-2 hop)->GRN->Ligand prior.

        Returns (ligand_gene_idx[L], B_omni[L, C]) with columns L2-scaled to the prior median L2 norm
        of (gene_confidence * response_matrix) on canonical ligand rows (zero fitted parameters).
        """
        lig_idx = np.asarray(
            sorted({l_i for edges in cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
        if lig_idx.size == 0:
            raise ValueError("Cannot build ligand induction prior: no canonical ligand genes in cytokine_lr_edges")

        lig_to_rec: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fnames = set(reader.fieldnames or ())
            if not {"source_genesymbol", "target_genesymbol"}.issubset(fnames):
                raise ValueError(f"OmniPath LR file {omnipath_lr_path} missing required columns")
            for row in reader:
                if not row:
                    continue
                s = (row.get("source_genesymbol") or "").strip().upper()
                t = (row.get("target_genesymbol") or "").strip().upper()
                if s and t and s != t:
                    lig_to_rec.setdefault(s, set()).add(t)

        def _load_signed_adj(path: Path) -> dict[str, list[tuple[str, float]]]:
            signs: dict[tuple[str, str], set[float]] = {}
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                fnames = set(reader.fieldnames or ())
                req = {"source_genesymbol", "target_genesymbol", "is_stimulation", "is_inhibition"}
                if not req.issubset(fnames):
                    raise ValueError(f"OmniPath signed file {path} missing required columns {sorted(req - fnames)}")
                for row in reader:
                    if not row:
                        continue
                    s = (row.get("source_genesymbol") or "").strip().upper()
                    t = (row.get("target_genesymbol") or "").strip().upper()
                    if not s or not t or s == t or "_" in s or "_" in t or "COMPLEX:" in s or "COMPLEX:" in t:
                        continue
                    if row.get("is_directed", "1") not in ("1", "True", "true"):
                        continue
                    st = row.get("is_stimulation") in ("1", "True", "true")
                    inh = row.get("is_inhibition") in ("1", "True", "true")
                    # Strictly unambiguous sign: drop rows where both stimulation and inhibition are True
                    if st and not inh:
                        signs.setdefault((s, t), set()).add(1.0)
                    elif inh and not st:
                        signs.setdefault((s, t), set()).add(-1.0)
            in_deg: dict[str, int] = {}
            for (s, t), sg in signs.items():
                if len(sg) == 1:
                    in_deg[t] = in_deg.get(t, 0) + 1
            adj: dict[str, list[tuple[str, float]]] = {}
            for (s, t), sg in signs.items():
                if len(sg) == 1:
                    adj.setdefault(s, []).append((t, next(iter(sg)) / math.sqrt(float(in_deg[t]))))
            return adj

        sig_adj = _load_signed_adj(omnipath_sig_path)
        grn_adj = _load_signed_adj(omnipath_grn_path)

        sym_to_lig_pos: dict[str, list[int]] = {}
        for pos, gi in enumerate(lig_idx.tolist()):
            sym_to_lig_pos.setdefault(str(genes[gi]).strip().upper(), []).append(pos)
        target_set = set(sym_to_lig_pos)

        mat = np.zeros((lig_idx.size, len(cytokines)), dtype=np.float64)
        for c_i, c_name in enumerate(cytokines):
            own_syms = set(CYTOSIG_LIGAND_ALIASES.get(c_name, (c_name.upper(),)))
            recs: set[str] = set()
            for ls in own_syms:
                recs.update(lig_to_rec.get(ls, set()))
            if not recs:
                continue
            tf_scores: dict[str, float] = {}
            w0 = 1.0 / math.sqrt(float(len(recs)))
            for r in recs:
                tf_scores[r] = tf_scores.get(r, 0.0) + w0
                for h1, s1 in sig_adj.get(r, ()):
                    tf_scores[h1] = tf_scores.get(h1, 0.0) + w0 * s1
                    for h2, s2 in sig_adj.get(h1, ()):
                        if h2 == r:
                            continue  # exclude 2-hop self-backtrack r -> h1 -> r
                        tf_scores[h2] = tf_scores.get(h2, 0.0) + 0.5 * w0 * s1 * s2
            for tf, tf_w in tf_scores.items():
                for tgt, g_w in grn_adj.get(tf, ()):
                    if tgt in target_set:
                        for pos in sym_to_lig_pos[tgt]:
                            mat[pos, c_i] += tf_w * g_w

        if not np.any(np.abs(mat) > 1e-12):
            raise ValueError(
                f"OmniPath Sig->GRN ligand induction matrix is all-zero for {omnipath_sig_path.name} / {omnipath_grn_path.name}"
            )

        # Prior scale-matching (zero fitted parameters): match per-column L2 norm to median L2 norm of
        # (gene_confidence * response_matrix) restricted to canonical ligand rows.
        resp_lig = np.asarray(response_matrix[lig_idx], dtype=np.float64)
        if gene_confidence is not None:
            resp_lig = resp_lig * np.asarray(gene_confidence[lig_idx], dtype=np.float64)[:, None]
        resp_col_norms = np.linalg.norm(resp_lig, axis=0)
        nz_resp = resp_col_norms[resp_col_norms > 1e-12]
        target_norm = float(np.median(nz_resp)) if nz_resp.size > 0 else 1.0

        for c_i in range(len(cytokines)):
            nrm = float(np.linalg.norm(mat[:, c_i]))
            if nrm > 1e-12:
                mat[:, c_i] = mat[:, c_i] * (target_norm / nrm)
            else:
                mat[:, c_i] = 0.0

        if not np.all(np.isfinite(mat)):
            raise ValueError("Non-finite values in OmniPath ligand induction matrix")
        return lig_idx, mat

    @staticmethod
    def load_ligand_induction_npz(
        genes: Sequence[str],
        cytokines: Sequence[str],
        cytokine_lr_edges: Sequence[Sequence[tuple[int, int]]],
        response_matrix: np.ndarray,
        npz_path: Path,
        gene_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load a pre-extracted compact (L, C) ligand-induction prior (.npz) and align to genes/cytokines.

        Re-applies zero-fit column L2 scale-matching to the prior median L2 norm of
        (gene_confidence * response_matrix) on canonical ligand rows for exact parity with 22b.
        """
        lig_idx = np.asarray(
            sorted({l_i for edges in cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
        if lig_idx.size == 0:
            raise ValueError("Cannot load ligand induction prior: no canonical ligand genes in cytokine_lr_edges")

        with np.load(npz_path, allow_pickle=False) as data:
            for req in ("ligand_symbols", "cytokines", "ligand_induction_matrix"):
                if req not in data:
                    raise ValueError(f"Ligand induction bundle {npz_path} missing required key '{req}'")
            src_ligs = [str(g).strip().upper() for g in data["ligand_symbols"]]
            src_cytos = [str(c).strip() for c in data["cytokines"]]
            src_mat = np.asarray(data["ligand_induction_matrix"], dtype=np.float64)

        if src_mat.shape != (len(src_ligs), len(src_cytos)):
            raise ValueError(
                f"ligand_induction_matrix shape {src_mat.shape} does not match ({len(src_ligs)}, {len(src_cytos)})"
            )
        if not np.all(np.isfinite(src_mat)):
            raise ValueError(f"Non-finite values in ligand_induction_matrix of {npz_path}")

        src_lig_map = {sym: i for i, sym in enumerate(src_ligs)}
        src_cyto_map = {c: j for j, c in enumerate(src_cytos)}
        src_cyto_upper = {c.upper(): j for j, c in enumerate(src_cytos)}

        mat = np.zeros((lig_idx.size, len(cytokines)), dtype=np.float64)
        for c_i, c_name in enumerate(cytokines):
            sc_j = src_cyto_map.get(c_name, src_cyto_upper.get(c_name.upper()))
            if sc_j is None:
                continue
            for pos, gi in enumerate(lig_idx.tolist()):
                g_sym = str(genes[gi]).strip().upper()
                sl_i = src_lig_map.get(g_sym)
                if sl_i is not None:
                    mat[pos, c_i] = src_mat[sl_i, sc_j]

        if not np.any(np.abs(mat) > 1e-12):
            raise ValueError(f"Aligned ligand induction matrix from {npz_path} is all-zero (fail closed)")

        resp_lig = np.asarray(response_matrix[lig_idx], dtype=np.float64)
        if gene_confidence is not None:
            resp_lig = resp_lig * np.asarray(gene_confidence[lig_idx], dtype=np.float64)[:, None]
        resp_col_norms = np.linalg.norm(resp_lig, axis=0)
        nz_resp = resp_col_norms[resp_col_norms > 1e-12]
        target_norm = float(np.median(nz_resp)) if nz_resp.size > 0 else 1.0

        for c_i in range(len(cytokines)):
            nrm = float(np.linalg.norm(mat[:, c_i]))
            if nrm > 1e-12:
                mat[:, c_i] = mat[:, c_i] * (target_norm / nrm)
            else:
                mat[:, c_i] = 0.0

        if not np.all(np.isfinite(mat)):
            raise ValueError(f"Non-finite values after scaling ligand induction matrix from {npz_path}")
        return lig_idx, mat

    @classmethod
    def from_bundle(cls, genes: Sequence[str], bundle_path: Path) -> "CytoSigPriors":
        """Load a self-contained single-file v1 bundle (.npz) with embedded L-R edges and synapse priors."""
        bundle_path = Path(bundle_path)
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)

        with np.load(bundle_path, allow_pickle=False) as data:
            for req in ("lr_edge_cyto_idx", "lr_edge_ligands", "lr_edge_receptors", "cytokines"):
                if req not in data:
                    raise ValueError(f"Self-contained bundle {bundle_path} missing required key '{req}'")
            cytokines = tuple(str(c).strip() for c in data["cytokines"])
            lr_c = np.asarray(data["lr_edge_cyto_idx"], dtype=np.int64)
            lr_l = [str(g).strip().upper() for g in data["lr_edge_ligands"]]
            lr_r = [str(g).strip().upper() for g in data["lr_edge_receptors"]]
            if not (lr_c.ndim == 1 and len(lr_c) == len(lr_l) == len(lr_r)):
                raise ValueError(f"Mismatched embedded L-R edge arrays in {bundle_path}")

        per_cyto: list[set[tuple[int, int]]] = [set() for _ in cytokines]
        for c_i, l_sym, r_sym in zip(lr_c.tolist(), lr_l, lr_r):
            if not (0 <= c_i < len(cytokines)):
                raise ValueError(f"Out-of-range lr_edge_cyto_idx={c_i} in {bundle_path}")
            l_idxs = upper_to_indices.get(l_sym, ())
            r_idxs = upper_to_indices.get(r_sym, ())
            for li in l_idxs:
                for ri in r_idxs:
                    if li != ri:
                        per_cyto[c_i].add((li, ri))
        cyto_edges = tuple(tuple(sorted(pairs)) for pairs in per_cyto)

        # Reuse from_npz validation by loading base fields via a temporary empty-LR bypass
        loaded = cls._from_npz_core(gene_tuple, upper_to_indices, bundle_path, cyto_edges)
        return loaded

    @classmethod
    def _from_npz_core(
        cls,
        gene_tuple: tuple[str, ...],
        upper_to_indices: Mapping[str, Sequence[int]],
        npz_path: Path,
        cyto_edges: tuple[tuple[tuple[int, int], ...], ...],
        *,
        omnipath_lr_path: Path | None = None,
        omnipath_sig_path: Path | None = None,
        omnipath_grn_path: Path | None = None,
        ligand_induction_npz_path: Path | None = None,
    ) -> "CytoSigPriors":
        """Shared validated .npz loader used by both from_npz() and single-file from_bundle()."""

        with np.load(npz_path, allow_pickle=False) as data:
            for req in ("genes", "cytokines", "response_matrix"):
                if req not in data:
                    raise ValueError(f"Calibrated bundle {npz_path} missing required key '{req}'")
            src_genes = [str(g).strip().upper() for g in data["genes"]]
            cytokines = tuple(str(c).strip() for c in data["cytokines"])
            src_resp = np.asarray(data["response_matrix"], dtype=np.float64)
            if src_resp.shape != (len(src_genes), len(cytokines)):
                raise ValueError(
                    f"response_matrix shape {src_resp.shape} does not match "
                    f"({len(src_genes)}, {len(cytokines)})"
                )
            if not np.all(np.isfinite(src_resp)):
                raise ValueError(f"Non-finite values in response_matrix of {npz_path}")

            src_conf = None
            if "gene_confidence" in data:
                src_conf = np.asarray(data["gene_confidence"], dtype=np.float64)
                if src_conf.shape != (len(src_genes),):
                    raise ValueError(
                        f"gene_confidence shape {src_conf.shape} does not match ({len(src_genes)},)"
                    )
                if not np.all(np.isfinite(src_conf)) or np.any(src_conf < 0.0) or np.any(src_conf > 1.0):
                    raise ValueError(f"gene_confidence in {npz_path} must be finite and in [0, 1]")

            alpha_cal = None
            if "alpha_cal" in data:
                val = _scalar_float(data["alpha_cal"], "alpha_cal", npz_path)
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid alpha_cal={val} in {npz_path}")
                alpha_cal = val

            gamma_cal = None
            if "gamma_cal_per_hour" in data:
                val = _scalar_float(data["gamma_cal_per_hour"], "gamma_cal_per_hour", npz_path)
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid gamma_cal_per_hour={val} in {npz_path}")
                gamma_cal = val

            is_juxtacrine = None
            if "is_juxtacrine" in data:
                mask = np.asarray(data["is_juxtacrine"], dtype=bool)
                if mask.shape != (len(cytokines),):
                    raise ValueError(
                        f"is_juxtacrine shape {mask.shape} does not match ({len(cytokines)},)"
                    )
                is_juxtacrine = mask

            juxtacrine_scale = None
            if "juxtacrine_scale" in data:
                val = _scalar_float(data["juxtacrine_scale"], "juxtacrine_scale", npz_path)
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError(f"Invalid juxtacrine_scale={val} in {npz_path}")
                juxtacrine_scale = val

            basal_attenuation = None
            if "basal_attenuation" in data:
                val = _scalar_float(data["basal_attenuation"], "basal_attenuation", npz_path)
                if not np.isfinite(val) or val < 0.0 or val >= 0.25:
                    raise ValueError(f"Invalid basal_attenuation={val} in {npz_path}")
                basal_attenuation = val

            ligand_km = None
            if "ligand_km" in data:
                lkm = np.asarray(data["ligand_km"], dtype=np.float64)
                if lkm.shape != (len(cytokines),):
                    raise ValueError(
                        f"ligand_km shape {lkm.shape} does not match ({len(cytokines)},)"
                    )
                if not np.all(np.isfinite(lkm)) or np.any(lkm < 0.25):
                    raise ValueError(f"ligand_km in {npz_path} must be finite and >= 0.25")
                ligand_km = lkm

            competition_power = None
            if "competition_power" in data:
                raw_p = _scalar_float(data["competition_power"], "competition_power", npz_path)
                if not math.isfinite(raw_p) or raw_p < 1.0 or raw_p != int(raw_p):
                    raise ValueError(
                        f"competition_power in {npz_path} must be an integer >= 1, got {raw_p}"
                    )
                competition_power = int(raw_p)

            raw_pw_comp: tuple[np.ndarray, list[str], np.ndarray] | None = None
            pathway_competence_km = 0.25
            pw_keys = ("pathway_comp_cyto_idx", "pathway_comp_genes", "pathway_comp_weights")
            has_pw = [k in data for k in pw_keys]
            if any(has_pw) and not all(has_pw):
                raise ValueError(
                    f"Partial pathway competence metadata in {npz_path}: all of {pw_keys} must be present"
                )
            if all(has_pw):
                pw_c = np.asarray(data["pathway_comp_cyto_idx"], dtype=np.int64)
                pw_g = [str(g).strip().upper() for g in data["pathway_comp_genes"]]
                pw_w = np.asarray(data["pathway_comp_weights"], dtype=np.float64)
                if not (pw_c.ndim == 1 and pw_w.ndim == 1 and len(pw_c) == len(pw_g) == len(pw_w)):
                    raise ValueError(f"Mismatched pathway competence array shapes in {npz_path}")
                if len(pw_c) > 0:
                    if np.any(pw_c < 0) or np.any(pw_c >= len(cytokines)):
                        raise ValueError(f"Out-of-range pathway_comp_cyto_idx in {npz_path}")
                    if not np.all(np.isfinite(pw_w)) or np.any(pw_w < 0.0):
                        raise ValueError(f"Invalid pathway_comp_weights in {npz_path}")
                raw_pw_comp = (pw_c, pw_g, pw_w)
            if "pathway_comp_km" in data:
                pkm = _scalar_float(data["pathway_comp_km"], "pathway_comp_km", npz_path)
                if not math.isfinite(pkm) or pkm < 0.25:
                    raise ValueError(f"Invalid pathway_comp_km={pkm} in {npz_path} (must be >= 0.25)")
                pathway_competence_km = pkm

            neural_scale = 0.0
            neural_ood_d0 = 0.0
            neural_ood_sigma = math.inf
            raw_neural: dict[str, np.ndarray] | None = None
            if "neural_W_enc1" in data:
                req_n = (
                    "neural_state_genes",
                    "neural_state_mean",
                    "neural_state_std",
                    "neural_W_enc1",
                    "neural_b_enc1",
                    "neural_W_enc2",
                    "neural_b_enc2",
                    "neural_W_a",
                    "neural_W_mix",
                    "neural_b_mix",
                    "neural_W_dec",
                )
                for rk in req_n:
                    if rk not in data:
                        raise ValueError(f"Neural bundle {npz_path} missing key '{rk}'")
                raw_neural = {k: np.asarray(data[k]) for k in req_n}
                for nk in req_n[1:]:
                    arr = np.asarray(raw_neural[nk], dtype=np.float64)
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Non-finite values in '{nk}' of {npz_path}")
                if not np.all(np.asarray(raw_neural["neural_state_std"], dtype=np.float64) > 0.0):
                    raise ValueError(f"Non-positive neural_state_std in {npz_path}")
                if "neural_scale" in data:
                    val = _scalar_float(data["neural_scale"], "neural_scale", npz_path)
                    if not np.isfinite(val) or val < 0.0:
                        raise ValueError(f"Invalid neural_scale={val} in {npz_path}")
                    neural_scale = val
                has_d0 = "neural_ood_d0" in data
                has_sig = "neural_ood_sigma" in data
                if has_d0 != has_sig:
                    raise ValueError(
                        f"Partial OOD gate metadata in {npz_path}: both neural_ood_d0 and neural_ood_sigma must be present or absent"
                    )
                if has_d0 and has_sig:
                    d0_val = _scalar_float(data["neural_ood_d0"], "neural_ood_d0", npz_path)
                    sig_val = _scalar_float(data["neural_ood_sigma"], "neural_ood_sigma", npz_path)
                    if not math.isfinite(d0_val) or d0_val < 0.0:
                        raise ValueError(f"Invalid neural_ood_d0={d0_val} in {npz_path}")
                    if math.isnan(sig_val) or sig_val <= 0.0:
                        raise ValueError(f"Invalid neural_ood_sigma={sig_val} in {npz_path}")
                    neural_ood_d0 = d0_val
                    neural_ood_sigma = sig_val

            raw_synapse: dict[str, Any] | None = None
            syn_keys = ("synapse_genes", "synapse_weights")
            has_syn = [k in data for k in syn_keys]
            if any(has_syn) and not all(has_syn):
                raise ValueError(
                    f"Partial synapse metadata in {npz_path}: both synapse_genes and synapse_weights must be present"
                )
            if all(has_syn):
                sg = [str(g).strip().upper() for g in data["synapse_genes"]]
                sw = np.asarray(data["synapse_weights"], dtype=np.float64)
                if sw.ndim != 1 or len(sg) != sw.size:
                    raise ValueError(f"Mismatched synapse_genes / synapse_weights shapes in {npz_path}")
                if not np.all(np.isfinite(sw)):
                    raise ValueError(f"Non-finite synapse_weights in {npz_path}")
                s_sc = 0.0
                if "synapse_scale" in data:
                    s_sc = _scalar_float(data["synapse_scale"], "synapse_scale", npz_path)
                    if not math.isfinite(s_sc) or s_sc < 0.0:
                        raise ValueError(f"Invalid synapse_scale={s_sc} in {npz_path}")
                s_pow = 1
                if "synapse_cognate_power" in data:
                    raw_sp = _scalar_float(data["synapse_cognate_power"], "synapse_cognate_power", npz_path)
                    if not math.isfinite(raw_sp) or raw_sp < 1.0 or raw_sp != int(raw_sp):
                        raise ValueError(f"Invalid synapse_cognate_power={raw_sp} in {npz_path}")
                    s_pow = int(raw_sp)
                tcr_syms = (
                    [str(g).strip().upper() for g in data["synapse_tcr_genes"]]
                    if "synapse_tcr_genes" in data
                    else ["CD3D", "CD3E", "CD3G", "CD247"]
                )
                tgt_syms = (
                    [str(g).strip().upper() for g in data["synapse_tgt_genes"]]
                    if "synapse_tgt_genes" in data
                    else ["B2M", "ICAM1"]
                )
                s_tgt_floor = 0.0
                if "synapse_tgt_floor" in data:
                    s_tgt_floor = _scalar_float(data["synapse_tgt_floor"], "synapse_tgt_floor", npz_path)
                    if not math.isfinite(s_tgt_floor) or s_tgt_floor < 0.0:
                        raise ValueError(f"Invalid synapse_tgt_floor={s_tgt_floor} in {npz_path}")
                s_use_conf = True
                if "synapse_use_gene_confidence" in data:
                    raw_uc = np.asarray(data["synapse_use_gene_confidence"]).reshape(-1)
                    if raw_uc.size != 1:
                        raise ValueError(f"Expected scalar 'synapse_use_gene_confidence' in {npz_path}")
                    s_use_conf = bool(raw_uc[0].item())
                raw_synapse = {
                    "genes": sg,
                    "weights": sw,
                    "scale": s_sc,
                    "power": s_pow,
                    "tcr_genes": tcr_syms,
                    "tgt_genes": tgt_syms,
                    "tgt_floor": s_tgt_floor,
                    "use_gene_confidence": s_use_conf,
                }

            autocrine_mode_val: str | None = None
            if "autocrine_mode" in data:
                am_arr = np.asarray(data["autocrine_mode"]).reshape(-1)
                if am_arr.size != 1:
                    raise ValueError(
                        f"autocrine_mode in {npz_path} must be scalar (size 1), got size {am_arr.size}"
                    )
                am_str = str(am_arr[0].item()).strip()
                if am_str not in ("legacy_post_sat", "excess_first", "delta_occ"):
                    raise ValueError(f"Invalid autocrine_mode={am_str!r} in {npz_path}")
                autocrine_mode_val = am_str

            raw_syn_fast: dict[str, Any] | None = None
            fast_keys = ("synapse_fast_genes", "synapse_fast_weights")
            has_fast = [k in data for k in fast_keys]
            if any(has_fast) and not all(has_fast):
                raise ValueError(
                    f"Partial synapse_fast metadata in {npz_path}: both synapse_fast_genes and synapse_fast_weights required"
                )
            if all(has_fast):
                fg = [str(g).strip().upper() for g in data["synapse_fast_genes"]]
                fw = np.asarray(data["synapse_fast_weights"], dtype=np.float64)
                if fw.ndim != 1 or len(fg) != fw.size:
                    raise ValueError(f"Mismatched synapse_fast_genes / synapse_fast_weights shapes in {npz_path}")
                if not np.all(np.isfinite(fw)):
                    raise ValueError(f"Non-finite synapse_fast_weights in {npz_path}")
                f_sc = 0.0
                if "synapse_fast_scale" in data:
                    f_sc = _scalar_float(data["synapse_fast_scale"], "synapse_fast_scale", npz_path)
                    if not math.isfinite(f_sc) or f_sc < 0.0:
                        raise ValueError(f"Invalid synapse_fast_scale={f_sc} in {npz_path}")
                f_rm = 1.0
                if "synapse_fast_rate_mult" in data:
                    f_rm = _scalar_float(data["synapse_fast_rate_mult"], "synapse_fast_rate_mult", npz_path)
                    if not math.isfinite(f_rm) or f_rm <= 0.0:
                        raise ValueError(f"Invalid synapse_fast_rate_mult={f_rm} in {npz_path}")
                raw_syn_fast = {"genes": fg, "weights": fw, "scale": f_sc, "rate_mult": f_rm}

            raw_checkpoint: dict[str, Any] | None = None
            chk_keys = ("checkpoint_rec_genes", "checkpoint_lig_genes")
            has_chk = [k in data for k in chk_keys]
            if any(has_chk) and not all(has_chk):
                raise ValueError(
                    f"Partial checkpoint metadata in {npz_path}: both checkpoint_rec_genes and checkpoint_lig_genes required"
                )
            if all(has_chk):
                crg = [str(g).strip().upper() for g in data["checkpoint_rec_genes"]]
                clg = [str(g).strip().upper() for g in data["checkpoint_lig_genes"]]
                chk_sc = 0.0
                if "checkpoint_scale" in data:
                    chk_sc = _scalar_float(data["checkpoint_scale"], "checkpoint_scale", npz_path)
                    if not math.isfinite(chk_sc) or chk_sc < 0.0:
                        raise ValueError(f"Invalid checkpoint_scale={chk_sc} in {npz_path}")
                chk_km = 0.5
                if "checkpoint_km" in data:
                    chk_km = _scalar_float(data["checkpoint_km"], "checkpoint_km", npz_path)
                    if not math.isfinite(chk_km) or chk_km <= 0.0:
                        raise ValueError(f"Invalid checkpoint_km={chk_km} in {npz_path}")
                chk_fl = 0.25
                if "checkpoint_floor" in data:
                    chk_fl = _scalar_float(data["checkpoint_floor"], "checkpoint_floor", npz_path)
                    if not math.isfinite(chk_fl) or chk_fl < 0.0:
                        raise ValueError(f"Invalid checkpoint_floor={chk_fl} in {npz_path}")
                raw_checkpoint = {
                    "rec_genes": crg,
                    "lig_genes": clg,
                    "scale": chk_sc,
                    "km": chk_km,
                    "floor": chk_fl,
                }

            raw_adhesion: dict[str, Any] | None = None
            if "synapse_adh_genes" in data:
                ag = [str(g).strip().upper() for g in data["synapse_adh_genes"]]
                adh_sc = 0.0
                if "synapse_adh_scale" in data:
                    adh_sc = _scalar_float(data["synapse_adh_scale"], "synapse_adh_scale", npz_path)
                    if not math.isfinite(adh_sc) or adh_sc < 0.0:
                        raise ValueError(f"Invalid synapse_adh_scale={adh_sc} in {npz_path}")
                adh_fl = 0.25
                if "synapse_adh_floor" in data:
                    adh_fl = _scalar_float(data["synapse_adh_floor"], "synapse_adh_floor", npz_path)
                    if not math.isfinite(adh_fl) or adh_fl < 0.0:
                        raise ValueError(f"Invalid synapse_adh_floor={adh_fl} in {npz_path}")
                raw_adhesion = {"genes": ag, "scale": adh_sc, "floor": adh_fl}

        resp = np.zeros((len(gene_tuple), len(cytokines)), dtype=np.float64)
        conf = np.ones(len(gene_tuple), dtype=np.float64) if src_conf is not None else None
        for row_i, g_upper in enumerate(src_genes):
            targets = upper_to_indices.get(g_upper)
            if not targets:
                continue
            for idx in targets:
                resp[idx] = src_resp[row_i]
                if conf is not None and src_conf is not None:
                    conf[idx] = float(src_conf[row_i])

        aligned_neural: dict[str, np.ndarray] | None = None
        if raw_neural is not None:
            st_genes = [str(g).strip().upper() for g in raw_neural["neural_state_genes"]]
            st_idx = np.array(
                [upper_to_indices[g][0] if g in upper_to_indices else -1 for g in st_genes],
                dtype=np.int64,
            )
            src_w_dec = np.asarray(raw_neural["neural_W_dec"], dtype=np.float64)  # [R, G_src]
            aligned_w_dec = np.zeros((src_w_dec.shape[0], len(gene_tuple)), dtype=np.float64)
            for row_i, g_upper in enumerate(src_genes):
                targets = upper_to_indices.get(g_upper)
                if not targets:
                    continue
                for idx in targets:
                    aligned_w_dec[:, idx] = src_w_dec[:, row_i]
            aligned_neural = {
                "state_gene_idx": st_idx,
                "state_mean": np.asarray(raw_neural["neural_state_mean"], dtype=np.float64),
                "state_std": np.maximum(np.asarray(raw_neural["neural_state_std"], dtype=np.float64), 1e-6),
                "W_enc1": np.asarray(raw_neural["neural_W_enc1"], dtype=np.float64),
                "b_enc1": np.asarray(raw_neural["neural_b_enc1"], dtype=np.float64),
                "W_enc2": np.asarray(raw_neural["neural_W_enc2"], dtype=np.float64),
                "b_enc2": np.asarray(raw_neural["neural_b_enc2"], dtype=np.float64),
                "W_a": np.asarray(raw_neural["neural_W_a"], dtype=np.float64),
                "W_mix": np.asarray(raw_neural["neural_W_mix"], dtype=np.float64),
                "b_mix": np.asarray(raw_neural["neural_b_mix"], dtype=np.float64),
                "W_dec": aligned_w_dec,
            }

        pathway_comp_edges: tuple[tuple[tuple[int, float], ...], ...] | None = None
        if raw_pw_comp is not None:
            pw_c, pw_g, pw_w = raw_pw_comp
            per_cyto: list[dict[int, float]] = [{} for _ in cytokines]
            for c_i, g_sym, w_val in zip(pw_c.tolist(), pw_g, pw_w.tolist()):
                if w_val <= 0.0:
                    continue
                targets = upper_to_indices.get(g_sym)
                if not targets:
                    continue
                # Split weight evenly if duplicate gene symbol exists on panel
                share = w_val / float(len(targets))
                for idx in targets:
                    per_cyto[c_i][idx] = per_cyto[c_i].get(idx, 0.0) + share
            normed: list[tuple[tuple[int, float], ...]] = []
            for d_map in per_cyto:
                tot = sum(d_map.values())
                if tot > 0.0:
                    normed.append(tuple(sorted((idx, w / tot) for idx, w in d_map.items())))
                else:
                    normed.append(())
            pathway_comp_edges = tuple(normed)

        if (omnipath_sig_path is None) != (omnipath_grn_path is None):
            raise ValueError("Supply both omnipath_sig_path and omnipath_grn_path together, or neither")
        if ligand_induction_npz_path is not None and omnipath_sig_path is not None:
            raise ValueError(
                "Supply either (omnipath_sig_path, omnipath_grn_path) or ligand_induction_npz_path, not both"
            )
        lig_ind_idx: np.ndarray | None = None
        lig_ind_mat: np.ndarray | None = None
        if omnipath_sig_path is not None and omnipath_grn_path is not None:
            if omnipath_lr_path is None:
                raise ValueError("omnipath_lr_path is required when building ligand induction from sig/grn")
            lig_ind_idx, lig_ind_mat = cls.build_ligand_induction_prior(
                gene_tuple,
                cytokines,
                cyto_edges,
                resp,
                omnipath_lr_path,
                omnipath_sig_path,
                omnipath_grn_path,
                gene_confidence=conf,
            )
        elif ligand_induction_npz_path is not None:
            lig_ind_idx, lig_ind_mat = cls.load_ligand_induction_npz(
                gene_tuple,
                cytokines,
                cyto_edges,
                resp,
                ligand_induction_npz_path,
                gene_confidence=conf,
            )
        syn_gene_idx: np.ndarray | None = None
        syn_weights: np.ndarray | None = None
        syn_scale = 0.0
        syn_power = 1
        syn_tcr_idx: np.ndarray | None = None
        syn_tgt_idx: np.ndarray | None = None
        syn_tgt_floor = 0.0
        syn_use_conf = True
        if raw_synapse is not None:
            s_idx_list: list[int] = []
            s_w_list: list[float] = []
            for g_sym, w_val in zip(raw_synapse["genes"], raw_synapse["weights"].tolist()):
                targets = upper_to_indices.get(g_sym)
                if not targets:
                    continue
                for idx in targets:
                    s_idx_list.append(idx)
                    s_w_list.append(float(w_val))
            syn_gene_idx = np.asarray(s_idx_list, dtype=np.int64)
            syn_weights = np.asarray(s_w_list, dtype=np.float64)
            syn_scale = float(raw_synapse["scale"])
            syn_power = int(raw_synapse["power"])
            tcr_list = [upper_to_indices[g][0] for g in raw_synapse["tcr_genes"] if g in upper_to_indices]
            tgt_list = [upper_to_indices[g][0] for g in raw_synapse["tgt_genes"] if g in upper_to_indices]
            syn_tcr_idx = np.asarray(list(dict.fromkeys(tcr_list)), dtype=np.int64)
            syn_tgt_idx = np.asarray(list(dict.fromkeys(tgt_list)), dtype=np.int64)
            syn_tgt_floor = float(raw_synapse["tgt_floor"])
            syn_use_conf = bool(raw_synapse["use_gene_confidence"])

        syn_fast_idx: np.ndarray | None = None
        syn_fast_w: np.ndarray | None = None
        syn_fast_scale = 0.0
        syn_fast_rm = 1.0
        if raw_syn_fast is not None:
            f_idx_list: list[int] = []
            f_w_list: list[float] = []
            for g_sym, w_val in zip(raw_syn_fast["genes"], raw_syn_fast["weights"].tolist()):
                targets = upper_to_indices.get(g_sym)
                if not targets:
                    continue
                for idx in targets:
                    f_idx_list.append(idx)
                    f_w_list.append(float(w_val))
            syn_fast_idx = np.asarray(f_idx_list, dtype=np.int64)
            syn_fast_w = np.asarray(f_w_list, dtype=np.float64)
            syn_fast_scale = float(raw_syn_fast["scale"])
            syn_fast_rm = float(raw_syn_fast["rate_mult"])

        chk_rec_idx: np.ndarray | None = None
        chk_lig_idx: np.ndarray | None = None
        chk_scale = 0.0
        chk_km_val = 0.5
        chk_floor_val = 0.25
        if raw_checkpoint is not None:
            cr_list = [upper_to_indices[g][0] for g in raw_checkpoint["rec_genes"] if g in upper_to_indices]
            cl_list = [upper_to_indices[g][0] for g in raw_checkpoint["lig_genes"] if g in upper_to_indices]
            chk_rec_idx = np.asarray(list(dict.fromkeys(cr_list)), dtype=np.int64)
            chk_lig_idx = np.asarray(list(dict.fromkeys(cl_list)), dtype=np.int64)
            chk_scale = float(raw_checkpoint["scale"])
            chk_km_val = float(raw_checkpoint["km"])
            chk_floor_val = float(raw_checkpoint["floor"])

        adh_idx: np.ndarray | None = None
        adh_scale = 0.0
        adh_floor_val = 0.25
        if raw_adhesion is not None:
            a_list = [upper_to_indices[g][0] for g in raw_adhesion["genes"] if g in upper_to_indices]
            adh_idx = np.asarray(list(dict.fromkeys(a_list)), dtype=np.int64)
            adh_scale = float(raw_adhesion["scale"])
            adh_floor_val = float(raw_adhesion["floor"])

        return cls(
            genes=gene_tuple,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=cyto_edges,
            gene_confidence=conf,
            alpha_cal=alpha_cal,
            gamma_cal_per_hour=gamma_cal,
            is_juxtacrine=is_juxtacrine,
            juxtacrine_scale=juxtacrine_scale,
            basal_attenuation=basal_attenuation,
            neural_weights=aligned_neural,
            neural_scale=neural_scale,
            neural_ood_d0=neural_ood_d0,
            neural_ood_sigma=neural_ood_sigma,
            ligand_km=ligand_km,
            competition_power=competition_power,
            pathway_competence_edges=pathway_comp_edges,
            pathway_competence_km=pathway_competence_km,
            ligand_induction_gene_idx=lig_ind_idx,
            ligand_induction_matrix=lig_ind_mat,
            synapse_gene_idx=syn_gene_idx,
            synapse_weights=syn_weights,
            synapse_scale=syn_scale,
            synapse_cognate_power=syn_power,
            synapse_tcr_gene_idx=syn_tcr_idx,
            synapse_tgt_gene_idx=syn_tgt_idx,
            synapse_tgt_floor=syn_tgt_floor,
            synapse_use_gene_confidence=syn_use_conf,
            autocrine_mode=autocrine_mode_val,
            synapse_fast_gene_idx=syn_fast_idx,
            synapse_fast_weights=syn_fast_w,
            synapse_fast_scale=syn_fast_scale,
            synapse_fast_rate_mult=syn_fast_rm,
            checkpoint_rec_gene_idx=chk_rec_idx,
            checkpoint_lig_gene_idx=chk_lig_idx,
            checkpoint_scale=chk_scale,
            checkpoint_km=chk_km_val,
            checkpoint_floor=chk_floor_val,
            synapse_adh_gene_idx=adh_idx,
            synapse_adh_scale=adh_scale,
            synapse_adh_floor=adh_floor_val,
        )

    @classmethod
    def from_npz(
        cls,
        genes: Sequence[str],
        npz_path: Path,
        omnipath_lr_path: Path,
        *,
        omnipath_sig_path: Path | None = None,
        omnipath_grn_path: Path | None = None,
        ligand_induction_npz_path: Path | None = None,
    ) -> "CytoSigPriors":
        """Load a Modal-calibrated CytoSig+PROGENy+OmniPath bundle (.npz) with strict validation."""
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)
        with np.load(npz_path, allow_pickle=False) as data:
            if "cytokines" not in data:
                raise ValueError(f"Calibrated bundle {npz_path} missing required key 'cytokines'")
            cytokines = tuple(str(c).strip() for c in data["cytokines"])
        cyto_edges = cls._load_lr_edges(omnipath_lr_path, cytokines, upper_to_indices)
        return cls._from_npz_core(
            gene_tuple,
            upper_to_indices,
            npz_path,
            cyto_edges,
            omnipath_lr_path=omnipath_lr_path,
            omnipath_sig_path=omnipath_sig_path,
            omnipath_grn_path=omnipath_grn_path,
            ligand_induction_npz_path=ligand_induction_npz_path,
        )

    def to_bundle(self, out_path: Path, *, extra: Mapping[str, Any] | None = None) -> Path:
        """Atomically serialize CytoSigPriors (including calibrated synapse_* fields) to a .npz bundle."""
        out_path = Path(out_path)
        payload: dict[str, Any] = {
            "genes": np.asarray([g.upper() for g in self.genes], dtype=str),
            "cytokines": np.asarray(self.cytokines, dtype=str),
            "response_matrix": np.asarray(self.response_matrix, dtype=np.float64),
        }
        # Embed L-R edges by gene symbol so single-file bundles load via CytoSigPriors.from_bundle()
        lr_c: list[int] = []
        lr_l: list[str] = []
        lr_r: list[str] = []
        for c_i, edges in enumerate(self.cytokine_lr_edges):
            for l_i, r_i in edges:
                lr_c.append(c_i)
                lr_l.append(str(self.genes[l_i]).upper())
                lr_r.append(str(self.genes[r_i]).upper())
        payload["lr_edge_cyto_idx"] = np.asarray(lr_c, dtype=np.int64)
        payload["lr_edge_ligands"] = np.asarray(lr_l, dtype=str)
        payload["lr_edge_receptors"] = np.asarray(lr_r, dtype=str)
        if self.gene_confidence is not None:
            payload["gene_confidence"] = np.asarray(self.gene_confidence, dtype=np.float64)
        if self.alpha_cal is not None:
            payload["alpha_cal"] = np.asarray(float(self.alpha_cal), dtype=np.float64)
        if self.gamma_cal_per_hour is not None:
            payload["gamma_cal_per_hour"] = np.asarray(float(self.gamma_cal_per_hour), dtype=np.float64)
        if self.is_juxtacrine is not None:
            payload["is_juxtacrine"] = np.asarray(self.is_juxtacrine, dtype=bool)
        if self.juxtacrine_scale is not None:
            payload["juxtacrine_scale"] = np.asarray(float(self.juxtacrine_scale), dtype=np.float64)
        if self.basal_attenuation is not None:
            payload["basal_attenuation"] = np.asarray(float(self.basal_attenuation), dtype=np.float64)
        if self.ligand_km is not None:
            payload["ligand_km"] = np.asarray(self.ligand_km, dtype=np.float64)
        if self.competition_power is not None:
            payload["competition_power"] = np.asarray(int(self.competition_power), dtype=np.int64)
        if self.pathway_competence_edges is not None:
            pw_c: list[int] = []
            pw_g: list[str] = []
            pw_w: list[float] = []
            for c_i, effs in enumerate(self.pathway_competence_edges):
                for g_i, w_val in effs:
                    pw_c.append(c_i)
                    pw_g.append(str(self.genes[g_i]).upper())
                    pw_w.append(float(w_val))
            payload["pathway_comp_cyto_idx"] = np.asarray(pw_c, dtype=np.int64)
            payload["pathway_comp_genes"] = np.asarray(pw_g, dtype=str)
            payload["pathway_comp_weights"] = np.asarray(pw_w, dtype=np.float64)
            payload["pathway_comp_km"] = np.asarray(float(self.pathway_competence_km), dtype=np.float64)
        if self.neural_weights is not None:
            nw = self.neural_weights
            st_idx = np.asarray(nw["state_gene_idx"], dtype=np.int64)
            st_syms = [str(self.genes[i]).upper() if 0 <= i < len(self.genes) else "" for i in st_idx.tolist()]
            payload["neural_state_genes"] = np.asarray(st_syms, dtype=str)
            payload["neural_state_mean"] = np.asarray(nw["state_mean"], dtype=np.float64)
            payload["neural_state_std"] = np.asarray(nw["state_std"], dtype=np.float64)
            payload["neural_W_enc1"] = np.asarray(nw["W_enc1"], dtype=np.float64)
            payload["neural_b_enc1"] = np.asarray(nw["b_enc1"], dtype=np.float64)
            payload["neural_W_enc2"] = np.asarray(nw["W_enc2"], dtype=np.float64)
            payload["neural_b_enc2"] = np.asarray(nw["b_enc2"], dtype=np.float64)
            payload["neural_W_a"] = np.asarray(nw["W_a"], dtype=np.float64)
            payload["neural_W_mix"] = np.asarray(nw["W_mix"], dtype=np.float64)
            payload["neural_b_mix"] = np.asarray(nw["b_mix"], dtype=np.float64)
            payload["neural_W_dec"] = np.asarray(nw["W_dec"], dtype=np.float64)
            payload["neural_scale"] = np.asarray(float(self.neural_scale), dtype=np.float64)
            payload["neural_ood_d0"] = np.asarray(float(self.neural_ood_d0), dtype=np.float64)
            payload["neural_ood_sigma"] = np.asarray(float(self.neural_ood_sigma), dtype=np.float64)
        if self.synapse_gene_idx is not None and self.synapse_weights is not None:
            s_idx = np.asarray(self.synapse_gene_idx, dtype=np.int64)
            payload["synapse_genes"] = np.asarray([str(self.genes[i]).upper() for i in s_idx.tolist()], dtype=str)
            payload["synapse_weights"] = np.asarray(self.synapse_weights, dtype=np.float64)
            payload["synapse_scale"] = np.asarray(float(self.synapse_scale), dtype=np.float64)
            payload["synapse_cognate_power"] = np.asarray(int(self.synapse_cognate_power), dtype=np.int64)
            payload["synapse_tgt_floor"] = np.asarray(float(self.synapse_tgt_floor), dtype=np.float64)
            payload["synapse_use_gene_confidence"] = np.asarray(bool(self.synapse_use_gene_confidence), dtype=bool)
            if self.synapse_tcr_gene_idx is not None:
                tcr_i = np.asarray(self.synapse_tcr_gene_idx, dtype=np.int64)
                payload["synapse_tcr_genes"] = np.asarray([str(self.genes[i]).upper() for i in tcr_i.tolist()], dtype=str)
            if self.synapse_tgt_gene_idx is not None:
                tgt_i = np.asarray(self.synapse_tgt_gene_idx, dtype=np.int64)
                payload["synapse_tgt_genes"] = np.asarray([str(self.genes[i]).upper() for i in tgt_i.tolist()], dtype=str)
        if self.autocrine_mode is not None:
            payload["autocrine_mode"] = np.asarray(str(self.autocrine_mode), dtype=str)
        if self.synapse_fast_gene_idx is not None and self.synapse_fast_weights is not None:
            f_idx = np.asarray(self.synapse_fast_gene_idx, dtype=np.int64)
            payload["synapse_fast_genes"] = np.asarray([str(self.genes[i]).upper() for i in f_idx.tolist()], dtype=str)
            payload["synapse_fast_weights"] = np.asarray(self.synapse_fast_weights, dtype=np.float64)
            payload["synapse_fast_scale"] = np.asarray(float(self.synapse_fast_scale), dtype=np.float64)
            payload["synapse_fast_rate_mult"] = np.asarray(float(self.synapse_fast_rate_mult), dtype=np.float64)
        if self.checkpoint_rec_gene_idx is not None and self.checkpoint_lig_gene_idx is not None:
            cr_i = np.asarray(self.checkpoint_rec_gene_idx, dtype=np.int64)
            cl_i = np.asarray(self.checkpoint_lig_gene_idx, dtype=np.int64)
            payload["checkpoint_rec_genes"] = np.asarray([str(self.genes[i]).upper() for i in cr_i.tolist()], dtype=str)
            payload["checkpoint_lig_genes"] = np.asarray([str(self.genes[i]).upper() for i in cl_i.tolist()], dtype=str)
            payload["checkpoint_scale"] = np.asarray(float(self.checkpoint_scale), dtype=np.float64)
            payload["checkpoint_km"] = np.asarray(float(self.checkpoint_km), dtype=np.float64)
            payload["checkpoint_floor"] = np.asarray(float(self.checkpoint_floor), dtype=np.float64)
        if self.synapse_adh_gene_idx is not None:
            adh_i = np.asarray(self.synapse_adh_gene_idx, dtype=np.int64)
            payload["synapse_adh_genes"] = np.asarray([str(self.genes[i]).upper() for i in adh_i.tolist()], dtype=str)
            payload["synapse_adh_scale"] = np.asarray(float(self.synapse_adh_scale), dtype=np.float64)
            payload["synapse_adh_floor"] = np.asarray(float(self.synapse_adh_floor), dtype=np.float64)
        if extra:
            for k, v in extra.items():
                payload[k] = v

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + f".tmp.{os.getpid()}.npz")
        try:
            np.savez_compressed(tmp_path, **payload)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return out_path

    @classmethod
    def from_files(
        cls,
        genes: Sequence[str],
        cytosig_path: Path,
        omnipath_lr_path: Path,
    ) -> "CytoSigPriors":
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)

        # 1. Load CytoSig centroid matrix (genes x C cytokines)
        with cytosig_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            header = [c.strip() for c in next(reader)]
            rows = [r for r in reader if r]
            if not rows:
                raise ValueError(f"CytoSig file {cytosig_path} contains no data rows")
            # Support both CytoSig's headerless col-0 format (len(row) == len(header) + 1)
            # and standard TSV with a gene-column header cell (len(row) == len(header)).
            if len(rows[0]) == len(header):
                cytokines = tuple(header[1:])
            else:
                cytokines = tuple(header)
            n_cyto = len(cytokines)
            resp = np.zeros((len(gene_tuple), n_cyto), dtype=np.float64)
            for row in rows:
                if len(row) != n_cyto + 1:
                    continue
                g_upper = row[0].strip().upper()
                targets = upper_to_indices.get(g_upper)
                if not targets:
                    continue
                vals = np.asarray([float(v) for v in row[1:]], dtype=np.float64)
                if not np.all(np.isfinite(vals)):
                    raise ValueError(f"Non-finite CytoSig values for gene {g_upper} in {cytosig_path}")
                for idx in targets:
                    resp[idx] = vals

        # 2. Load OmniPath L-R edges keyed by uppercased ligand symbol
        cyto_edges = cls._load_lr_edges(omnipath_lr_path, cytokines, upper_to_indices)

        return cls(
            genes=gene_tuple,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=cyto_edges,
        )


@dataclass
class EdgeContext:
    """First-class directed edge-context attributes over an N x N spatial/co-culture graph.

    All provided matrices have shape (N, N) matching `adjacency`. Omitted fields default to 1.0
    (full contact, full soluble access, full cognate engagement, unit dose) for 100%
    backward compatibility.
    """

    contact: np.ndarray | None = None  # [0, 1]: 1.0 = direct contact, 0.0 = transwell/soluble-only
    soluble: np.ndarray | None = None  # [0, 1]: scales paracrine/soluble cytokine channels
    cognate: np.ndarray | None = None  # [0, 1]: TCR-pMHC / antigen-recognition engagement
    dose: np.ndarray | None = None     # >= 0.0: edge-level signaling dose multiplier
    checkpoint_blockade: np.ndarray | None = None  # [0, 1]: 0.0 = active checkpoint brake, 1.0 = full anti-PD-1/PD-L1

    def __post_init__(self) -> None:
        if self.contact is not None:
            self.contact = np.asarray(self.contact, dtype=np.float64)
        if self.soluble is not None:
            self.soluble = np.asarray(self.soluble, dtype=np.float64)
        if self.cognate is not None:
            self.cognate = np.asarray(self.cognate, dtype=np.float64)
        if self.dose is not None:
            self.dose = np.asarray(self.dose, dtype=np.float64)
        if self.checkpoint_blockade is not None:
            self.checkpoint_blockade = np.asarray(self.checkpoint_blockade, dtype=np.float64)

    def validate(self, n_cells: int) -> None:
        shape = (n_cells, n_cells)
        for name, arr, hi in (
            ("contact", self.contact, 1.0),
            ("soluble", self.soluble, 1.0),
            ("cognate", self.cognate, 1.0),
            ("dose", self.dose, math.inf),
            ("checkpoint_blockade", self.checkpoint_blockade, 1.0),
        ):
            if arr is None:
                continue
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != shape:
                raise ValueError(f"EdgeContext.{name} expected shape {shape}, got {a.shape}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Non-finite values in EdgeContext.{name}")
            if np.any(a < 0.0) or (math.isfinite(hi) and np.any(a > hi)):
                raise ValueError(f"EdgeContext.{name} out of bounds [0, {hi}]")

    def factors(self, i: int, j: int) -> tuple[float, float, float, float]:
        c = 1.0 if self.contact is None else float(self.contact[i, j])
        s = 1.0 if self.soluble is None else float(self.soluble[i, j])
        g = 1.0 if self.cognate is None else float(self.cognate[i, j])
        d = 1.0 if self.dose is None else float(self.dose[i, j])
        return c, s, g, d

    def checkpoint_blockade_factor(self, i: int, j: int) -> float:
        return 0.0 if self.checkpoint_blockade is None else float(self.checkpoint_blockade[i, j])


@dataclass
class PairwiseCytoSigConfig:
    """Hyperparameters for the pairwise L-R -> CytoSig operator."""

    step_scale: float = 0.25
    hill_km: float = 1.0
    subtract_autocrine: bool = True
    response_threshold: float = 0.25
    threshold_mode: str = "soft"  # "soft" (Lipschitz continuous) or "hard" (legacy)
    expressed_only: bool = False
    edge_aggregation: str = "mean"  # "mean", "expressed_mean", or "max"
    normalize_scale: bool = False
    lr_smooth_eps: float = 1e-3  # smooths sqrt(l*r) derivative near 0
    dynamics_mode: str = "additive"  # "additive" or "equilibrium_etd"
    integrator: str = "etd2"  # "etd1" or "etd2" (used when dynamics_mode == "equilibrium_etd")
    max_expression: float = 20.0
    competition_power: int = 1  # C-infinity integer Hill exponent (>= 1; e.g. 2 for smooth sharpening)
    # Phase 22-23: Prior-driven canonical ligand-induction feedback mode (default "none" for 100% backward compatibility)
    ligand_induction_mode: str = "none"  # "none", "unthresh_cytosig_ligands", "omnipath_grn_ligands", "cytosig_plus_omnipath_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"
    # Phase 25: Cognate-synapse effector activation mode (default "none" for 100% backward compatibility)
    synapse_activation_mode: str = "none"  # "none" or "cognate_tcell_ligands"
    # Phase 27: Require all 4 TCR/CD3 complex subunits unless explicitly overridden
    allow_partial_tcr_subunits: bool = False
    # Phase 28: Autocrine subtraction order ("legacy_post_sat" or "excess_first")
    autocrine_mode: str = "legacy_post_sat"
    # Phase 28 (Decision 2AB): Optional target-viability decay for single-challenge >72h clearance
    target_replenished: bool = True
    viability_kill_rate: float = 0.5

    def __post_init__(self) -> None:
        if self.edge_aggregation not in ("mean", "expressed_mean", "max"):
            raise ValueError(f"Unknown edge_aggregation: {self.edge_aggregation!r}")
        if self.dynamics_mode not in ("additive", "equilibrium_etd"):
            raise ValueError(f"Unknown dynamics_mode: {self.dynamics_mode!r}")
        if self.integrator not in ("etd1", "etd2"):
            raise ValueError(f"Unknown integrator: {self.integrator!r}")
        if self.threshold_mode not in ("soft", "hard"):
            raise ValueError(f"Unknown threshold_mode: {self.threshold_mode!r}")
        if self.autocrine_mode not in ("legacy_post_sat", "excess_first", "delta_occ"):
            raise ValueError(f"Unknown autocrine_mode: {self.autocrine_mode!r}")
        if self.ligand_induction_mode not in (
            "none",
            "unthresh_cytosig_ligands",
            "omnipath_grn_ligands",
            "cytosig_plus_omnipath_ligands",
            "cytokine_dict_ligands",
            "nichenet_v2_ligands",
        ):
            raise ValueError(f"Unknown ligand_induction_mode: {self.ligand_induction_mode!r}")
        if self.synapse_activation_mode not in ("none", "cognate_tcell_ligands"):
            raise ValueError(f"Unknown synapse_activation_mode: {self.synapse_activation_mode!r}")
        if not np.isfinite(self.step_scale) or self.step_scale < 0.0:
            raise ValueError(f"step_scale must be finite and >= 0, got {self.step_scale}")
        if not np.isfinite(self.hill_km) or self.hill_km <= 0.0:
            raise ValueError(f"hill_km must be finite and > 0, got {self.hill_km}")
        if not np.isfinite(self.response_threshold) or self.response_threshold < 0.0:
            raise ValueError(f"response_threshold must be finite and >= 0, got {self.response_threshold}")
        if not np.isfinite(self.lr_smooth_eps) or self.lr_smooth_eps < 0.0:
            raise ValueError(f"lr_smooth_eps must be finite and >= 0, got {self.lr_smooth_eps}")
        if not np.isfinite(self.max_expression) or self.max_expression <= 0.0:
            raise ValueError(f"max_expression must be finite and > 0, got {self.max_expression}")
        if isinstance(self.competition_power, bool) or not isinstance(self.competition_power, int) or self.competition_power < 1:
            raise ValueError(
                f"competition_power must be an integer >= 1 (C-infinity), got {self.competition_power!r}"
            )
        if not isinstance(self.allow_partial_tcr_subunits, bool):
            raise ValueError(
                f"allow_partial_tcr_subunits must be bool, got {self.allow_partial_tcr_subunits!r}"
            )
        if not isinstance(self.target_replenished, bool):
            raise ValueError(f"target_replenished must be bool, got {self.target_replenished!r}")
        if not np.isfinite(self.viability_kill_rate) or self.viability_kill_rate < 0.0:
            raise ValueError(f"viability_kill_rate must be finite and >= 0, got {self.viability_kill_rate}")


class PairwiseCytoSigOperator:
    """Directed pairwise cell-to-cell cytokine-response operator with N-cell aggregation."""

    def __init__(self, priors: CytoSigPriors, config: PairwiseCytoSigConfig | None = None) -> None:
        self.priors = priors
        self.config = config or PairwiseCytoSigConfig()
        n_genes = len(priors.genes)
        n_cyto = len(priors.cytokines)
        self._resp_is_zero = not bool(np.any(priors.response_matrix))
        self._canonical_ligand_idx = np.asarray(
            sorted({l_i for edges in priors.cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
        # Precompute flattened L-R edge arrays for vectorized cytokine_activity
        e_c: list[int] = []
        e_l: list[int] = []
        e_r: list[int] = []
        e_counts = np.zeros(n_cyto, dtype=np.float64)
        for c_idx, edges in enumerate(priors.cytokine_lr_edges):
            e_counts[c_idx] = float(len(edges))
            for l_idx, r_idx in edges:
                e_c.append(c_idx)
                e_l.append(l_idx)
                e_r.append(r_idx)
        self._edge_c = np.asarray(e_c, dtype=np.int64)
        self._edge_l = np.asarray(e_l, dtype=np.int64)
        self._edge_r = np.asarray(e_r, dtype=np.int64)
        self._edge_counts_safe = np.where(e_counts > 0.0, e_counts, 1.0)
        self._edge_km_l = (
            np.asarray(priors.ligand_km, dtype=np.float64)[self._edge_c]
            if (priors.ligand_km is not None and self._edge_c.size > 0)
            else None
        )
        # Precompute flattened pathway competence arrays
        self._pw_c: np.ndarray | None = None
        self._pw_g: np.ndarray | None = None
        self._pw_w: np.ndarray | None = None
        self._pw_has_edges: np.ndarray | None = None
        if priors.pathway_competence_edges is not None:
            pw_c_list: list[int] = []
            pw_g_list: list[int] = []
            pw_w_list: list[float] = []
            pw_has = np.zeros(n_cyto, dtype=bool)
            for c_idx, effs in enumerate(priors.pathway_competence_edges):
                if effs:
                    pw_has[c_idx] = True
                    for g_i, w_val in effs:
                        pw_c_list.append(c_idx)
                        pw_g_list.append(g_i)
                        pw_w_list.append(float(w_val))
            self._pw_c = np.asarray(pw_c_list, dtype=np.int64)
            self._pw_g = np.asarray(pw_g_list, dtype=np.int64)
            self._pw_w = np.asarray(pw_w_list, dtype=np.float64)
            self._pw_has_edges = pw_has

        mode = self.config.ligand_induction_mode
        if mode in (
            "omnipath_grn_ligands",
            "cytosig_plus_omnipath_ligands",
            "cytokine_dict_ligands",
            "nichenet_v2_ligands",
        ):
            idx = priors.ligand_induction_gene_idx
            mat = priors.ligand_induction_matrix
            if idx is None or mat is None or idx.size == 0 or mat.size == 0:
                raise ValueError(
                    f"ligand_induction_mode={mode!r} requires non-empty priors.ligand_induction_gene_idx "
                    f"and priors.ligand_induction_matrix (fail closed)"
                )
            idx_arr = np.asarray(idx)
            if idx_arr.ndim != 1 or not np.issubdtype(idx_arr.dtype, np.integer):
                raise ValueError("ligand_induction_gene_idx must be a 1D integer array")
            if np.any(idx_arr < 0) or np.any(idx_arr >= n_genes):
                raise ValueError(f"ligand_induction_gene_idx out of bounds [0, {n_genes})")
            if mat.shape != (idx_arr.size, n_cyto) or not np.all(np.isfinite(mat)):
                raise ValueError(
                    f"Invalid ligand_induction_matrix shape {mat.shape} for {idx_arr.size} ligands x {n_cyto} cytokines"
                )
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_idx = priors.synapse_gene_idx
            s_w = priors.synapse_weights
            if s_idx is None or s_w is None:
                raise ValueError(
                    "synapse_activation_mode='cognate_tcell_ligands' requires non-empty "
                    "priors.synapse_gene_idx and matching priors.synapse_weights (fail closed)"
                )
            s_idx_arr = np.asarray(s_idx)
            s_w_arr = np.asarray(s_w, dtype=np.float64)
            if s_idx_arr.ndim != 1 or not np.issubdtype(s_idx_arr.dtype, np.integer) or s_idx_arr.size == 0:
                raise ValueError("synapse_gene_idx must be a non-empty 1D integer array")
            if np.any(s_idx_arr < 0) or np.any(s_idx_arr >= n_genes):
                raise ValueError(f"synapse_gene_idx out of bounds [0, {n_genes})")
            if s_w_arr.ndim != 1 or s_w_arr.size != s_idx_arr.size or not np.all(np.isfinite(s_w_arr)):
                raise ValueError("synapse_weights must be a finite 1D array matching synapse_gene_idx")
            if not np.isfinite(priors.synapse_scale) or float(priors.synapse_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_scale")
            s_pow = priors.synapse_cognate_power
            if isinstance(s_pow, bool) or not isinstance(s_pow, (int, np.integer)) or int(s_pow) < 1:
                raise ValueError(f"synapse_cognate_power must be an integer >= 1, got {s_pow!r}")
            tcr_idx = priors.synapse_tcr_gene_idx
            tgt_idx = priors.synapse_tgt_gene_idx
            if tcr_idx is None or tgt_idx is None:
                raise ValueError(
                    "synapse_activation_mode='cognate_tcell_ligands' requires non-None "
                    "synapse_tcr_gene_idx and synapse_tgt_gene_idx (fail closed)"
                )
            tcr_arr = np.asarray(tcr_idx)
            tgt_arr = np.asarray(tgt_idx)
            if tcr_arr.ndim != 1 or not np.issubdtype(tcr_arr.dtype, np.integer):
                raise ValueError("synapse_tcr_gene_idx must be a 1D integer array")
            if tgt_arr.ndim != 1 or not np.issubdtype(tgt_arr.dtype, np.integer):
                raise ValueError("synapse_tgt_gene_idx must be a 1D integer array")
            min_tcr = 2 if self.config.allow_partial_tcr_subunits else 4
            if tcr_arr.size < min_tcr:
                raise ValueError(
                    f"synapse_tcr_gene_idx requires >= {min_tcr} TCR/CD3 subunits "
                    f"(got {tcr_arr.size}; set allow_partial_tcr_subunits=True to override)"
                )
            if tgt_arr.size < 2:
                raise ValueError(f"synapse_tgt_gene_idx requires >= 2 target markers (got {tgt_arr.size})")
            if np.any(tcr_arr < 0) or np.any(tcr_arr >= n_genes):
                raise ValueError(f"synapse_tcr_gene_idx out of bounds [0, {n_genes})")
            if np.any(tgt_arr < 0) or np.any(tgt_arr >= n_genes):
                raise ValueError(f"synapse_tgt_gene_idx out of bounds [0, {n_genes})")
            if np.unique(tcr_arr).size != tcr_arr.size:
                raise ValueError("synapse_tcr_gene_idx contains duplicate gene indices")
            if np.unique(tgt_arr).size != tgt_arr.size:
                raise ValueError("synapse_tgt_gene_idx contains duplicate gene indices")
            # Phase 28 optional fast secreted effector channel validation
            if not np.isfinite(priors.synapse_fast_scale) or float(priors.synapse_fast_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_fast_scale")
            if not np.isfinite(priors.synapse_fast_rate_mult) or float(priors.synapse_fast_rate_mult) <= 0.0:
                raise ValueError("Invalid non-finite or non-positive synapse_fast_rate_mult")
            if priors.synapse_fast_gene_idx is not None or priors.synapse_fast_weights is not None:
                if priors.synapse_fast_gene_idx is None or priors.synapse_fast_weights is None:
                    raise ValueError("synapse_fast_gene_idx and synapse_fast_weights must be provided together")
                fi_arr = np.asarray(priors.synapse_fast_gene_idx)
                fw_arr = np.asarray(priors.synapse_fast_weights, dtype=np.float64)
                if fi_arr.ndim != 1 or not np.issubdtype(fi_arr.dtype, np.integer):
                    raise ValueError("synapse_fast_gene_idx must be a 1D integer array")
                if fi_arr.size > 0 and (np.any(fi_arr < 0) or np.any(fi_arr >= n_genes)):
                    raise ValueError(f"synapse_fast_gene_idx out of bounds [0, {n_genes})")
                if fw_arr.ndim != 1 or fw_arr.size != fi_arr.size or not np.all(np.isfinite(fw_arr)):
                    raise ValueError("synapse_fast_weights must be a finite 1D array matching synapse_fast_gene_idx")
            elif float(priors.synapse_fast_scale) > 0.0:
                raise ValueError("synapse_fast_scale > 0 requires synapse_fast_gene_idx and synapse_fast_weights")
            # Phase 28 optional checkpoint brake validation
            if not np.isfinite(priors.checkpoint_scale) or float(priors.checkpoint_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative checkpoint_scale")
            if not np.isfinite(priors.checkpoint_km) or float(priors.checkpoint_km) <= 0.0:
                raise ValueError("Invalid non-finite or non-positive checkpoint_km")
            if not np.isfinite(priors.checkpoint_floor) or float(priors.checkpoint_floor) < 0.0:
                raise ValueError("Invalid non-finite or negative checkpoint_floor")
            for cname, carr in (
                ("checkpoint_rec_gene_idx", priors.checkpoint_rec_gene_idx),
                ("checkpoint_lig_gene_idx", priors.checkpoint_lig_gene_idx),
            ):
                if carr is not None:
                    a = np.asarray(carr)
                    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
                        raise ValueError(f"{cname} must be a 1D integer array")
                    if a.size > 0 and (np.any(a < 0) or np.any(a >= n_genes)):
                        raise ValueError(f"{cname} out of bounds [0, {n_genes})")
            # Phase 28 optional adhesion reinforcement validation
            if not np.isfinite(priors.synapse_adh_scale) or float(priors.synapse_adh_scale) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_adh_scale")
            if not np.isfinite(priors.synapse_adh_floor) or float(priors.synapse_adh_floor) < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_adh_floor")
            if priors.synapse_adh_gene_idx is not None:
                a = np.asarray(priors.synapse_adh_gene_idx)
                if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
                    raise ValueError("synapse_adh_gene_idx must be a 1D integer array")
                if a.size > 0 and (np.any(a < 0) or np.any(a >= n_genes)):
                    raise ValueError(f"synapse_adh_gene_idx out of bounds [0, {n_genes})")

    @staticmethod
    def _smooth_geom_mean(a: float, b: float, eps: float) -> float:
        """C-infinity Lipschitz approximation of sqrt(a * b) vanishing at a=0 or b=0."""
        prod = max(a, 0.0) * max(b, 0.0)
        if eps <= 0.0:
            return float(np.sqrt(prod))
        return float(np.sqrt(prod + eps * eps) - eps)

    def _rms_scale(self, vec: np.ndarray) -> float:
        if not self.config.normalize_scale:
            return 1.0
        pos = np.maximum(vec, 0.0)
        return max(float(np.sqrt(np.mean(pos * pos))), 1e-6)

    def cytokine_activity(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        _s_rec: float | None = None,
        _s_snd: float | None = None,
    ) -> np.ndarray:
        """Compute heterotypic-minus-autocrine receptor engagement per CytoSig cytokine."""
        receiver = np.asarray(receiver, dtype=np.float64)
        sender = np.asarray(sender, dtype=np.float64)
        if _s_rec is None and (not np.all(np.isfinite(receiver)) or not np.all(np.isfinite(sender))):
            raise ValueError("Non-finite values in receiver or sender expression vectors")
        n_cyto = len(self.priors.cytokines)
        if self._edge_c.size == 0:
            return np.zeros(n_cyto, dtype=np.float64)

        s_rec = self._rms_scale(receiver) if _s_rec is None else float(_s_rec)
        s_snd = self._rms_scale(sender) if _s_snd is None else float(_s_snd)
        eps = float(self.config.lr_smooth_eps)
        ew_eps = max(eps, 1e-2)

        r_vals = receiver[self._edge_r] / s_rec
        pos_r = r_vals > 0.0
        if not np.any(pos_r):
            return np.zeros(n_cyto, dtype=np.float64)

        r_pos = np.where(pos_r, r_vals, 0.0)
        ew = np.where(pos_r, r_pos / (r_pos + ew_eps), 0.0)
        l_snd_raw = np.maximum(sender[self._edge_l] / s_snd, 0.0)

        if self.config.autocrine_mode == "excess_first":
            if self.config.subtract_autocrine:
                l_self_raw = np.maximum(receiver[self._edge_l] / s_rec, 0.0)
                dl = np.maximum(0.0, l_snd_raw - l_self_raw)
            else:
                dl = l_snd_raw
            if self._edge_km_l is not None:
                dl = np.where(self._edge_km_l > 0.0, dl / (self._edge_km_l + dl), dl)
            prod = dl * r_pos
            if eps > 0.0:
                eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0)
            else:
                eng = np.where(pos_r, np.sqrt(prod), 0.0)
        elif self.config.autocrine_mode == "delta_occ":
            # Michaelis-Menten excess receptor occupancy: max(0, theta(l_snd) - theta(l_self)) * r
            # Preserves autocrine saturation on high constitutive ligands (e.g. TGFB1) while
            # eliminating the sqrt(theta_self) trace-background compression near 0.
            l_snd = l_snd_raw
            if self._edge_km_l is not None:
                l_snd = np.where(self._edge_km_l > 0.0, l_snd / (self._edge_km_l + l_snd), l_snd)
            if self.config.subtract_autocrine:
                l_self = np.maximum(receiver[self._edge_l] / s_rec, 0.0)
                if self._edge_km_l is not None:
                    l_self = np.where(self._edge_km_l > 0.0, l_self / (self._edge_km_l + l_self), l_self)
                d_occ = np.maximum(0.0, l_snd - l_self)
            else:
                d_occ = l_snd
            prod = d_occ * r_pos
            if eps > 0.0:
                eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0)
            else:
                eng = np.where(pos_r, np.sqrt(prod), 0.0)
        else:
            l_snd = l_snd_raw
            if self._edge_km_l is not None:
                l_snd = np.where(self._edge_km_l > 0.0, l_snd / (self._edge_km_l + l_snd), l_snd)

            prod = l_snd * r_pos
            if eps > 0.0:
                eng = np.where(pos_r, np.sqrt(prod + eps * eps) - eps, 0.0)
            else:
                eng = np.where(pos_r, np.sqrt(prod), 0.0)

            if self.config.subtract_autocrine:
                l_self = np.maximum(receiver[self._edge_l] / s_rec, 0.0)
                if self._edge_km_l is not None:
                    l_self = np.where(self._edge_km_l > 0.0, l_self / (self._edge_km_l + l_self), l_self)
                prod_self = l_self * r_pos
                if eps > 0.0:
                    eng_self = np.where(pos_r, np.sqrt(prod_self + eps * eps) - eps, 0.0)
                else:
                    eng_self = np.where(pos_r, np.sqrt(prod_self), 0.0)
                eng = np.maximum(0.0, eng - eng_self)

        agg = self.config.edge_aggregation
        if agg == "max":
            act = np.zeros(n_cyto, dtype=np.float64)
            np.maximum.at(act, self._edge_c, eng)
        elif agg == "expressed_mean":
            tot = np.bincount(self._edge_c, weights=eng, minlength=n_cyto)
            ew_sum = np.bincount(self._edge_c, weights=ew, minlength=n_cyto)
            act = np.where(ew_sum > 0.0, tot / (ew_sum + ew_eps), 0.0)
        else:
            tot = np.bincount(self._edge_c, weights=eng, minlength=n_cyto)
            act = tot / self._edge_counts_safe

        if self._pw_has_edges is not None and self._pw_c is not None and self._pw_c.size > 0:
            pw_km = float(self.priors.pathway_competence_km)
            e_bar = np.bincount(
                self._pw_c,
                weights=self._pw_w * np.maximum(receiver[self._pw_g] / s_rec, 0.0),
                minlength=n_cyto,
            )
            act = np.where(self._pw_has_edges & (act > 0.0), act * (e_bar / (pw_km + e_bar)), act)
        return act

    def _eval_neural_residual(self, receiver: np.ndarray, w_act: np.ndarray) -> np.ndarray:
        """Pure-NumPy forward pass for receiver-state-conditioned neural response residual."""
        nw = self.priors.neural_weights
        assert nw is not None
        w_sum = float(np.sum(np.abs(w_act)))
        if w_sum <= 0.0:
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        st_idx = nw["state_gene_idx"]
        valid = st_idx >= 0
        if not np.any(valid):
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        z_raw = (receiver[st_idx[valid]] - nw["state_mean"][valid]) / nw["state_std"][valid]
        d_rms = float(np.sqrt(np.mean(z_raw * z_raw)))
        ood_sigma = float(self.priors.neural_ood_sigma)
        if math.isinf(ood_sigma):
            ood_gate = 1.0
        else:
            excess = max(0.0, d_rms - float(self.priors.neural_ood_d0))
            ood_gate = math.exp(-0.5 * (excess / ood_sigma) ** 2)
        if ood_gate <= 0.0:
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        x_s = np.zeros(len(st_idx), dtype=np.float64)
        x_s[valid] = np.clip(z_raw, -10.0, 10.0)
        h = np.maximum(0.0, x_s @ nw["W_enc1"] + nw["b_enc1"])
        h = np.maximum(0.0, h @ nw["W_enc2"] + nw["b_enc2"])
        a_emb = w_act @ nw["W_a"]
        fused = np.concatenate([h, a_emb, h * a_emb])
        z = np.maximum(0.0, fused @ nw["W_mix"] + nw["b_mix"])
        delta_raw = z @ nw["W_dec"]
        gate = w_sum / (0.1 + w_sum)
        return ood_gate * gate * 2.0 * np.tanh(delta_raw / 2.0)

    def _eval_neural_residual_subset(
        self, receiver: np.ndarray, w_act: np.ndarray, gene_idx: np.ndarray
    ) -> np.ndarray:
        """Exact neural residual restricted to a gene subset (avoids full-panel W_dec matmul)."""
        nw = self.priors.neural_weights
        assert nw is not None
        w_sum = float(np.sum(np.abs(w_act)))
        if w_sum <= 0.0:
            return np.zeros(gene_idx.size, dtype=np.float64)
        st_idx = nw["state_gene_idx"]
        valid = st_idx >= 0
        if not np.any(valid):
            return np.zeros(gene_idx.size, dtype=np.float64)
        z_raw = (receiver[st_idx[valid]] - nw["state_mean"][valid]) / nw["state_std"][valid]
        d_rms = float(np.sqrt(np.mean(z_raw * z_raw)))
        ood_sigma = float(self.priors.neural_ood_sigma)
        if math.isinf(ood_sigma):
            ood_gate = 1.0
        else:
            excess = max(0.0, d_rms - float(self.priors.neural_ood_d0))
            ood_gate = math.exp(-0.5 * (excess / ood_sigma) ** 2)
        if ood_gate <= 0.0:
            return np.zeros(gene_idx.size, dtype=np.float64)
        x_s = np.zeros(len(st_idx), dtype=np.float64)
        x_s[valid] = np.clip(z_raw, -10.0, 10.0)
        h = np.maximum(0.0, x_s @ nw["W_enc1"] + nw["b_enc1"])
        h = np.maximum(0.0, h @ nw["W_enc2"] + nw["b_enc2"])
        a_emb = w_act @ nw["W_a"]
        fused = np.concatenate([h, a_emb, h * a_emb])
        z = np.maximum(0.0, fused @ nw["W_mix"] + nw["b_mix"])
        delta_raw = z @ nw["W_dec"][:, gene_idx]
        gate = w_sum / (0.1 + w_sum)
        return ood_gate * gate * 2.0 * np.tanh(delta_raw / 2.0)

    def _use_two_timescale_fast(self) -> bool:
        return (
            self.config.synapse_activation_mode == "cognate_tcell_ligands"
            and float(self.priors.synapse_fast_scale) > 0.0
            and abs(float(self.priors.synapse_fast_rate_mult) - 1.0) > 1e-12
            and self.priors.synapse_fast_gene_idx is not None
            and self.priors.synapse_fast_gene_idx.size > 0
        )

    def _compute_synapse_gate(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        s_rec: float,
        s_snd: float,
        *,
        contact: float,
        cognate: float,
        dose: float,
        checkpoint_blockade: float = 0.0,
    ) -> float:
        """Compute dimensionless cognate synapse engagement gate (including adhesion & checkpoint brake)."""
        ctx_mult = float(contact) * (float(cognate) ** int(self.priors.synapse_cognate_power)) * float(dose)
        if ctx_mult <= 0.0:
            return 0.0
        tcr_idx = self.priors.synapse_tcr_gene_idx
        tgt_idx = self.priors.synapse_tgt_gene_idx
        if tcr_idx is None or tcr_idx.size < 2 or tgt_idx is None or tgt_idx.size < 2:
            return 0.0
        # Strict geometric mean across all TCR/CD3 complex subunits & target synapse markers.
        # Per-subunit floor (0.25 in RMS-normalized units) on TCR/CD3 prevents trace bulk RNA-seq
        # background reads (e.g. RPKM ~ 0.003-0.1 in liver HSCs/hepatocytes) from leaking while
        # preserving g_eff >= 0.96 on real T cells (all subunits >= 1.3x RMS).
        tcr_vals = np.maximum(np.maximum(receiver[tcr_idx], 0.0) / s_rec - 0.25, 0.0)
        tgt_floor = float(self.priors.synapse_tgt_floor)
        tgt_vals = np.maximum(np.maximum(sender[tgt_idx], 0.0) / s_snd - tgt_floor, 0.0)
        e_tcr = 0.0 if np.any(tcr_vals <= 0.0) else float(np.exp(np.mean(np.log(tcr_vals))))
        e_tgt = 0.0 if np.any(tgt_vals <= 0.0) else float(np.exp(np.mean(np.log(tgt_vals))))
        if e_tcr <= 0.0 or e_tgt <= 0.0:
            return 0.0
        g_eff = (e_tcr * e_tcr) / (0.25 + e_tcr * e_tcr)
        g_tgt = (e_tgt * e_tgt) / (0.25 + e_tgt * e_tgt)

        # Bounded adhesion reinforcement (e.g. ICAM1 sender)
        adh_mult = 1.0
        adh_scale = float(self.priors.synapse_adh_scale)
        adh_idx = self.priors.synapse_adh_gene_idx
        if adh_scale > 0.0 and adh_idx is not None and adh_idx.size > 0:
            adh_floor = float(self.priors.synapse_adh_floor)
            adh_vals = np.maximum(np.maximum(sender[adh_idx], 0.0) / s_snd - adh_floor, 0.0)
            e_adh = float(np.mean(adh_vals))
            if e_adh > 0.0:
                g_adh = (e_adh * e_adh) / (0.25 + e_adh * e_adh)
                adh_mult = 1.0 + adh_scale * g_adh

        # Adaptive inhibitory checkpoint brake (e.g. PDCD1 receiver <-> CD274/PDCD1LG2 sender)
        chk_mult = 1.0
        chk_scale = float(self.priors.checkpoint_scale)
        chk_rec = self.priors.checkpoint_rec_gene_idx
        chk_lig = self.priors.checkpoint_lig_gene_idx
        blk = float(checkpoint_blockade)
        if (
            chk_scale > 0.0
            and blk < 1.0
            and chk_rec is not None
            and chk_rec.size > 0
            and chk_lig is not None
            and chk_lig.size > 0
        ):
            chk_floor = float(self.priors.checkpoint_floor)
            rec_vals = np.maximum(np.maximum(receiver[chk_rec], 0.0) / s_rec - chk_floor, 0.0)
            lig_vals = np.maximum(np.maximum(sender[chk_lig], 0.0) / s_snd - chk_floor, 0.0)
            e_rec = float(np.mean(rec_vals))
            e_lig = float(np.sum(lig_vals))
            prod_chk = e_rec * e_lig
            if prod_chk > 0.0:
                km_sq = float(self.priors.checkpoint_km) ** 2
                g_chk = prod_chk / (km_sq + prod_chk)
                chk_mult = 1.0 / (1.0 + (1.0 - blk) * chk_scale * g_chk)

        return ctx_mult * g_eff * g_tgt * adh_mult * chk_mult

    def _pairwise_message_components(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
        split_fast: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, float, float]:
        """Compute directed drive (slow, optional fast), active signaling load, and synapse kill load."""
        for name, val, hi in (
            ("contact", contact, 1.0),
            ("soluble", soluble, 1.0),
            ("cognate", cognate, 1.0),
            ("dose", dose, math.inf),
            ("checkpoint_blockade", checkpoint_blockade, 1.0),
        ):
            v = float(val)
            if not math.isfinite(v) or v < 0.0 or (math.isfinite(hi) and v > hi):
                raise ValueError(f"Invalid EdgeContext scalar {name}={val!r}; expected [0, {hi}]")
        s_rec = self._rms_scale(receiver)
        s_snd = self._rms_scale(sender)
        act = self.cytokine_activity(receiver, sender, _s_rec=s_rec, _s_snd=s_snd)
        para_mult = float(soluble) * float(cognate) * float(dose)
        juxt_mult = float(contact) * float(cognate) * float(dose)
        juxt_mask = self.priors.is_juxtacrine
        w_all = np.zeros(len(self.priors.cytokines), dtype=np.float64)
        p = self.config.competition_power
        km_p = float(self.config.hill_km) ** p
        if juxt_mask is not None and np.any(juxt_mask):
            para_mask = ~juxt_mask
            act_para = act[para_mask]
            act_juxt = act[juxt_mask]
            total_para = float(act_para.sum())
            total_juxt = float(act_juxt.sum())
            # Fail-closed: juxtacrine channel requires explicit non-negative calibration (default 0.0)
            j_scale = 0.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
            # Keep active_load unscaled by EdgeContext so basal_attenuation has zero asymmetry vs PermutedSender
            active_load = total_para + (total_juxt if j_scale > 0.0 else 0.0)
            if total_para > 0.0 and para_mult > 0.0:
                act_para_p = act_para if p == 1 else (act_para ** p)
                w_all[para_mask] = para_mult * (act_para_p / (km_p + float(act_para_p.sum())))
            if total_juxt > 0.0 and j_scale > 0.0 and juxt_mult > 0.0:
                act_juxt_p = act_juxt if p == 1 else (act_juxt ** p)
                w_all[juxt_mask] = j_scale * juxt_mult * (act_juxt_p / (km_p + float(act_juxt_p.sum())))
            if self._resp_is_zero or not np.any(w_all):
                drive = np.zeros(len(self.priors.genes), dtype=np.float64)
            else:
                drive = self.priors.response_matrix @ w_all
        else:
            total_act = float(act.sum())
            active_load = total_act
            if total_act <= 0.0 or para_mult <= 0.0:
                drive = np.zeros(len(self.priors.genes), dtype=np.float64)
            else:
                # Smooth C-infinity Hill competition (p >= 1 integer) + linear post-Hill EdgeContext scaling
                act_p = act if p == 1 else (act ** p)
                w_all = para_mult * (act_p / (km_p + float(act_p.sum())))
                if self._resp_is_zero:
                    drive = np.zeros(len(self.priors.genes), dtype=np.float64)
                else:
                    drive = self.priors.response_matrix @ w_all

        if (
            self.priors.neural_weights is not None
            and self.priors.neural_scale > 0.0
            and active_load > 0.0
        ):
            drive = drive + float(self.priors.neural_scale) * self._eval_neural_residual(receiver, w_all)
        if self.priors.gene_confidence is not None:
            drive = drive * self.priors.gene_confidence
        thr = self.config.response_threshold
        if thr > 0.0:
            if self.config.threshold_mode == "soft":
                # Lipschitz-continuous soft-thresholding (eliminates jump discontinuities)
                drive = np.sign(drive) * np.maximum(np.abs(drive) - thr, 0.0)
            else:
                drive = np.where(np.abs(drive) >= thr, drive, 0.0)
        # Phase 22: Prior-driven canonical ligand induction (post-EdgeContext & post-juxtacrine_scale w_all;
        # flows strictly through pairwise_message so PermutedSender stays an exact negative control).
        lig_mode = self.config.ligand_induction_mode
        if lig_mode != "none" and active_load > 0.0 and self._canonical_ligand_idx.size > 0:
            conf = self.priors.gene_confidence
            if lig_mode == "unthresh_cytosig_ligands":
                li = self._canonical_ligand_idx
                lig_drive = self.priors.response_matrix[li] @ w_all
                if conf is not None:
                    lig_drive = lig_drive * conf[li]
                drive = drive.copy()
                drive[li] = lig_drive
            elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                omni_drive = mat @ w_all
                if conf is not None:
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                np.add.at(drive, li, omni_drive)
            elif lig_mode == "cytosig_plus_omnipath_ligands":
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                cs_drive = self.priors.response_matrix[li] @ w_all
                omni_drive = mat @ w_all
                if conf is not None:
                    cs_drive = cs_drive * conf[li]
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                drive[li] = 0.5 * cs_drive + 0.5 * omni_drive
        # Phase 25/28: Cognate-synapse effector activation (intracellular + optional fast secreted channel,
        # gated by contact * cognate^gamma * dose * g_eff * g_tgt * adh_mult * chk_mult).
        fast_drive: np.ndarray | None = np.zeros(len(self.priors.genes), dtype=np.float64) if split_fast else None
        kill_load = 0.0
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_scale = float(self.priors.synapse_scale)
            f_scale = float(self.priors.synapse_fast_scale)
            if s_scale > 0.0 or f_scale > 0.0:
                eff_gate = self._compute_synapse_gate(
                    receiver,
                    sender,
                    s_rec,
                    s_snd,
                    contact=contact,
                    cognate=cognate,
                    dose=dose,
                    checkpoint_blockade=checkpoint_blockade,
                )
                kill_load = eff_gate
                if eff_gate > 0.0:
                    if s_scale > 0.0:
                        s_idx = self.priors.synapse_gene_idx
                        s_w = self.priors.synapse_weights
                        assert s_idx is not None and s_w is not None
                        s_drive = (s_scale * eff_gate) * s_w
                        if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                            s_drive = s_drive * self.priors.gene_confidence[s_idx]
                        drive = drive.copy()
                        np.add.at(drive, s_idx, s_drive)
                    if f_scale > 0.0 and self.priors.synapse_fast_gene_idx is not None and self.priors.synapse_fast_weights is not None:
                        f_idx = self.priors.synapse_fast_gene_idx
                        f_w = self.priors.synapse_fast_weights
                        if f_idx.size > 0:
                            f_drv = (f_scale * eff_gate) * f_w
                            if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                                f_drv = f_drv * self.priors.gene_confidence[f_idx]
                            if split_fast and fast_drive is not None:
                                np.add.at(fast_drive, f_idx, f_drv)
                            else:
                                drive = drive.copy()
                                np.add.at(drive, f_idx, f_drv)
        if self.config.expressed_only:
            drive = np.where(receiver > 0.0, drive, 0.0)
            if fast_drive is not None:
                fast_drive = np.where(receiver > 0.0, fast_drive, 0.0)
        return drive, fast_drive, active_load, kill_load

    def _pairwise_message_and_activity(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Compute directed delta-expression drive m_{j->i} and total active signaling load."""
        drive, _, active_load, _ = self._pairwise_message_components(
            receiver,
            sender,
            contact=contact,
            soluble=soluble,
            cognate=cognate,
            dose=dose,
            checkpoint_blockade=checkpoint_blockade,
            split_fast=False,
        )
        return drive, active_load

    def _eval_pairwise_subset(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        out_idx: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
        _s_rec: float | None = None,
        _s_snd: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Exact pairwise message evaluated strictly on gene indices `out_idx` (zero approximation)."""
        s_rec = self._rms_scale(receiver) if _s_rec is None else float(_s_rec)
        s_snd = self._rms_scale(sender) if _s_snd is None else float(_s_snd)
        act = self.cytokine_activity(receiver, sender, _s_rec=s_rec, _s_snd=s_snd)
        para_mult = float(soluble) * float(cognate) * float(dose)
        juxt_mult = float(contact) * float(cognate) * float(dose)
        juxt_mask = self.priors.is_juxtacrine
        w_all = np.zeros(len(self.priors.cytokines), dtype=np.float64)
        p = self.config.competition_power
        km_p = float(self.config.hill_km) ** p
        resp_sub = self.priors.response_matrix[out_idx]
        if juxt_mask is not None and np.any(juxt_mask):
            para_mask = ~juxt_mask
            act_para = act[para_mask]
            act_juxt = act[juxt_mask]
            total_para = float(act_para.sum())
            total_juxt = float(act_juxt.sum())
            j_scale = 0.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
            active_load = total_para + (total_juxt if j_scale > 0.0 else 0.0)
            drive = np.zeros(out_idx.size, dtype=np.float64)
            if total_para > 0.0 and para_mult > 0.0:
                act_para_p = act_para if p == 1 else (act_para ** p)
                w_para = para_mult * (act_para_p / (km_p + float(act_para_p.sum())))
                w_all[para_mask] = w_para
                drive += resp_sub[:, para_mask] @ w_para
            if total_juxt > 0.0 and j_scale > 0.0 and juxt_mult > 0.0:
                act_juxt_p = act_juxt if p == 1 else (act_juxt ** p)
                w_juxt = juxt_mult * (act_juxt_p / (km_p + float(act_juxt_p.sum())))
                w_all[juxt_mask] = j_scale * w_juxt
                drive += j_scale * (resp_sub[:, juxt_mask] @ w_juxt)
        else:
            total_act = float(act.sum())
            active_load = total_act
            if total_act <= 0.0 or para_mult <= 0.0:
                drive = np.zeros(out_idx.size, dtype=np.float64)
            else:
                act_p = act if p == 1 else (act ** p)
                w_all = para_mult * (act_p / (km_p + float(act_p.sum())))
                drive = resp_sub @ w_all

        if (
            self.priors.neural_weights is not None
            and self.priors.neural_scale > 0.0
            and active_load > 0.0
        ):
            drive = drive + float(self.priors.neural_scale) * self._eval_neural_residual_subset(
                receiver, w_all, out_idx
            )
        conf_sub = self.priors.gene_confidence[out_idx] if self.priors.gene_confidence is not None else None
        if conf_sub is not None:
            drive = drive * conf_sub
        thr = self.config.response_threshold
        if thr > 0.0:
            if self.config.threshold_mode == "soft":
                drive = np.sign(drive) * np.maximum(np.abs(drive) - thr, 0.0)
            else:
                drive = np.where(np.abs(drive) >= thr, drive, 0.0)

        out_pos = {int(g): pos for pos, g in enumerate(out_idx.tolist())}
        lig_mode = self.config.ligand_induction_mode
        if lig_mode != "none" and active_load > 0.0 and self._canonical_ligand_idx.size > 0:
            conf = self.priors.gene_confidence
            if lig_mode == "unthresh_cytosig_ligands":
                li = self._canonical_ligand_idx
                lig_drive = self.priors.response_matrix[li] @ w_all
                if conf is not None:
                    lig_drive = lig_drive * conf[li]
                drive = drive.copy()
                for gi, dv in zip(li.tolist(), lig_drive.tolist()):
                    pos = out_pos.get(gi)
                    if pos is not None:
                        drive[pos] = dv
            elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                omni_drive = mat @ w_all
                if conf is not None:
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                for gi, dv in zip(li.tolist(), omni_drive.tolist()):
                    pos = out_pos.get(gi)
                    if pos is not None:
                        drive[pos] += dv
            elif lig_mode == "cytosig_plus_omnipath_ligands":
                li = self.priors.ligand_induction_gene_idx
                mat = self.priors.ligand_induction_matrix
                assert li is not None and mat is not None
                cs_drive = self.priors.response_matrix[li] @ w_all
                omni_drive = mat @ w_all
                if conf is not None:
                    cs_drive = cs_drive * conf[li]
                    omni_drive = omni_drive * conf[li]
                drive = drive.copy()
                for gi, dv in zip(li.tolist(), (0.5 * cs_drive + 0.5 * omni_drive).tolist()):
                    pos = out_pos.get(gi)
                    if pos is not None:
                        drive[pos] = dv

        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_scale = float(self.priors.synapse_scale)
            f_scale = float(self.priors.synapse_fast_scale)
            if s_scale > 0.0 or f_scale > 0.0:
                eff_gate = self._compute_synapse_gate(
                    receiver,
                    sender,
                    s_rec,
                    s_snd,
                    contact=contact,
                    cognate=cognate,
                    dose=dose,
                    checkpoint_blockade=checkpoint_blockade,
                )
                if eff_gate > 0.0:
                    if s_scale > 0.0:
                        s_idx = self.priors.synapse_gene_idx
                        s_w = self.priors.synapse_weights
                        assert s_idx is not None and s_w is not None
                        s_drive = (s_scale * eff_gate) * s_w
                        if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                            s_drive = s_drive * self.priors.gene_confidence[s_idx]
                        drive = drive.copy()
                        for gi, dv in zip(s_idx.tolist(), s_drive.tolist()):
                            pos = out_pos.get(gi)
                            if pos is not None:
                                drive[pos] += dv
                    if f_scale > 0.0 and self.priors.synapse_fast_gene_idx is not None and self.priors.synapse_fast_weights is not None:
                        f_idx = self.priors.synapse_fast_gene_idx
                        f_w = self.priors.synapse_fast_weights
                        if f_idx.size > 0:
                            f_drv = (f_scale * eff_gate) * f_w
                            if self.priors.synapse_use_gene_confidence and self.priors.gene_confidence is not None:
                                f_drv = f_drv * self.priors.gene_confidence[f_idx]
                            drive = drive.copy()
                            for gi, dv in zip(f_idx.tolist(), f_drv.tolist()):
                                pos = out_pos.get(gi)
                                if pos is not None:
                                    drive[pos] += dv

        if self.config.expressed_only:
            drive = np.where(receiver[out_idx] > 0.0, drive, 0.0)
        return drive, active_load

    def pairwise_message(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
        checkpoint_blockade: float = 0.0,
    ) -> np.ndarray:
        """Compute directed experimental delta-expression drive m_{j->i} on receiver from sender."""
        drive, active_load = self._pairwise_message_and_activity(
            receiver,
            sender,
            contact=contact,
            soluble=soluble,
            cognate=cognate,
            dose=dose,
            checkpoint_blockade=checkpoint_blockade,
        )
        _LEGACY_LOAD_TLS.last_active_load = active_load
        return drive

    def _aggregate_messages_components(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        edge_context: EdgeContext | None = None,
        *,
        split_fast: bool = False,
        sender_viability: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        """Compute aggregated (slow, optional fast) drive (N, G), saturated load (N,), and kill flux (N,)."""
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        if states.ndim != 2:
            raise ValueError(f"Expected 2D states array (N, G), got shape {states.shape}")
        n_cells, n_genes = states.shape
        if n_genes != len(self.priors.genes):
            raise ValueError(f"Expected {len(self.priors.genes)} genes, got {n_genes}")
        if adjacency.shape != (n_cells, n_cells):
            raise ValueError(f"Expected adjacency shape {(n_cells, n_cells)}, got {adjacency.shape}")
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(adjacency)):
            raise ValueError("Non-finite values in states or adjacency")
        if edge_context is not None:
            edge_context.validate(n_cells)

        direct_eval = type(self).pairwise_message is PairwiseCytoSigOperator.pairwise_message
        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        aggregated_fast = np.zeros((n_cells, n_genes), dtype=np.float64) if split_fast else None
        raw_loads = np.zeros(n_cells, dtype=np.float64)
        kill_flux = np.zeros(n_cells, dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                w = float(adjacency[i, j])
                if w != 0.0:
                    v_j = 1.0 if sender_viability is None else float(sender_viability[j])
                    w_eff = w * v_j
                    if direct_eval:
                        if edge_context is not None:
                            c, s, g, d = edge_context.factors(i, j)
                            blk = edge_context.checkpoint_blockade_factor(i, j)
                            msg, msg_fast, act_load, k_load = self._pairwise_message_components(
                                states[i],
                                states[j],
                                contact=c,
                                soluble=s,
                                cognate=g,
                                dose=d,
                                checkpoint_blockade=blk,
                                split_fast=split_fast,
                            )
                        else:
                            msg, msg_fast, act_load, k_load = self._pairwise_message_components(
                                states[i], states[j], split_fast=split_fast
                            )
                    else:
                        _LEGACY_LOAD_TLS.last_active_load = 0.0
                        msg_fast = None
                        k_load = 0.0
                        if edge_context is not None:
                            c, s, g, d = edge_context.factors(i, j)
                            if edge_context.checkpoint_blockade is not None:
                                blk = edge_context.checkpoint_blockade_factor(i, j)
                                msg = self.pairwise_message(
                                    states[i],
                                    states[j],
                                    contact=c,
                                    soluble=s,
                                    cognate=g,
                                    dose=d,
                                    checkpoint_blockade=blk,
                                )
                            else:
                                msg = self.pairwise_message(
                                    states[i], states[j], contact=c, soluble=s, cognate=g, dose=d
                                )
                        else:
                            msg = self.pairwise_message(states[i], states[j])
                        act_load = float(getattr(_LEGACY_LOAD_TLS, "last_active_load", 0.0))
                    aggregated[i] += w_eff * msg
                    if split_fast and aggregated_fast is not None and msg_fast is not None:
                        aggregated_fast[i] += w_eff * msg_fast
                    if w > 0.0 and act_load > 0.0:
                        raw_loads[i] += w_eff * act_load
                    if w > 0.0 and k_load > 0.0:
                        kill_flux[j] += w * k_load
        # Smooth active-signaling indicator (K_att = 1e-3): matches GSE129486 stimulated-vs-unstimulated
        # calibration parity (L -> 1 for any active co-culture, L = 0 when isolated/autocrine) and
        # prevents PermutedSender from gaining a spurious attenuation advantage over real senders.
        loads = raw_loads / (1e-3 + raw_loads)
        return aggregated, aggregated_fast, loads, kill_flux

    def _aggregate_messages_and_loads(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        edge_context: EdgeContext | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute aggregated incoming drive (N, G) and Hill-saturated signaling load (N,)."""
        aggregated, _, loads, _ = self._aggregate_messages_components(
            states, adjacency, edge_context=edge_context, split_fast=False
        )
        return aggregated, loads

    def aggregate_messages(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        edge_context: EdgeContext | None = None,
    ) -> np.ndarray:
        """Compute aggregated incoming paracrine drive (N, G) for all N cells."""
        aggregated, _ = self._aggregate_messages_and_loads(states, adjacency, edge_context=edge_context)
        return aggregated

    def equilibrium_target(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        homeostatic_targets: np.ndarray,
        edge_context: EdgeContext | None = None,
        *,
        basal_loads: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute moving coupled equilibrium x*(x) = clip((1 - beta*L) b + alpha * W m(x), 0, max_expr)."""
        states = np.asarray(states, dtype=np.float64)
        homeostatic_targets = np.asarray(homeostatic_targets, dtype=np.float64)
        if homeostatic_targets.shape != states.shape:
            raise ValueError(
                f"Expected homeostatic_targets shape {states.shape}, got {homeostatic_targets.shape}"
            )
        if not np.all(np.isfinite(homeostatic_targets)):
            raise ValueError("Non-finite values in homeostatic_targets")
        beta = 0.0 if self.priors.basal_attenuation is None else float(self.priors.basal_attenuation)
        if beta > 0.0:
            agg, dyn_loads = self._aggregate_messages_and_loads(states, adjacency, edge_context=edge_context)
            if basal_loads is not None:
                loads = np.asarray(basal_loads, dtype=np.float64)
                if loads.shape != (states.shape[0],) or not np.all(np.isfinite(loads)):
                    raise ValueError(f"Invalid basal_loads shape/values: expected ({states.shape[0]},)")
            else:
                loads = dyn_loads
            attenuated_base = (1.0 - beta * loads[:, None]) * homeostatic_targets
            return np.clip(attenuated_base + self.config.step_scale * agg, 0.0, self.config.max_expression)
        agg = self.aggregate_messages(states, adjacency, edge_context=edge_context)
        return np.clip(homeostatic_targets + self.config.step_scale * agg, 0.0, self.config.max_expression)

    def estimate_feedback_lipschitz(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        eps: float = 1e-3,
        n_iters: int = 12,
        n_restarts: int = 3,
        seed: int = 0,
    ) -> float:
        """Estimate local spectral feedback gain L_fb = ||d(alpha * W m)/dx||_2 at `states`.

        Uses multi-start finite-difference power iteration over the active gene subspace.
        Note: global boundedness of `equilibrium_etd` is guaranteed by convex ETD updates
        within [0, max_expression]; local L_fb < 1 additionally certifies local contractivity
        (damped feedback perturbations) around `states`.
        """
        states = np.asarray(states, dtype=np.float64)
        base_shift = self.config.step_scale * self.aggregate_messages(states, adjacency)
        rng = np.random.default_rng(seed)

        lr_genes = {idx for edges in self.priors.cytokine_lr_edges for pair in edges for idx in pair}
        if self.priors.pathway_competence_edges is not None:
            lr_genes.update(
                idx for effs in self.priors.pathway_competence_edges for idx, _ in effs
            )
        lr_genes_sorted = sorted(lr_genes)
        max_gain = 0.0
        for r in range(n_restarts):
            v = np.zeros_like(states)
            if r == 0 and lr_genes_sorted:
                v[:, lr_genes_sorted] = 1.0
            elif lr_genes_sorted:
                v[:, lr_genes_sorted] = rng.standard_normal((states.shape[0], len(lr_genes_sorted)))
            else:
                v = rng.standard_normal(states.shape)
            norm = float(np.linalg.norm(v))
            if norm <= 0.0:
                continue
            v /= norm
            for _ in range(n_iters):
                pert = np.clip(states + eps * v, 0.0, self.config.max_expression)
                actual_dx = float(np.linalg.norm(pert - states))
                if actual_dx <= 0.0:
                    break
                pert_shift = self.config.step_scale * self.aggregate_messages(pert, adjacency)
                jv = (pert_shift - base_shift) / actual_dx
                gain = float(np.linalg.norm(jv))
                if gain > max_gain:
                    max_gain = gain
                if gain <= 1e-12:
                    break
                v = jv / gain
        return max_gain

    def _coupled_subspace_indices(self) -> np.ndarray:
        """Sorted unique active coupled gene subspace S = L U R U T_tcr U T_tgt U supp(v_syn) U P_comp."""
        sub: set[int] = set()
        for edges in self.priors.cytokine_lr_edges:
            for l_i, r_i in edges:
                sub.add(int(l_i))
                sub.add(int(r_i))
        if self.priors.pathway_competence_edges is not None:
            for effs in self.priors.pathway_competence_edges:
                for g_i, _ in effs:
                    sub.add(int(g_i))
        if self.config.ligand_induction_mode != "none" and self.priors.ligand_induction_gene_idx is not None:
            sub.update(int(x) for x in self.priors.ligand_induction_gene_idx.tolist())
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            if self.priors.synapse_tcr_gene_idx is not None:
                sub.update(int(x) for x in self.priors.synapse_tcr_gene_idx.tolist())
            if self.priors.synapse_tgt_gene_idx is not None:
                sub.update(int(x) for x in self.priors.synapse_tgt_gene_idx.tolist())
            if self.priors.synapse_gene_idx is not None and self.priors.synapse_weights is not None:
                for gi, wv in zip(self.priors.synapse_gene_idx.tolist(), self.priors.synapse_weights.tolist()):
                    if wv != 0.0:
                        sub.add(int(gi))
            if self.priors.synapse_fast_gene_idx is not None and self.priors.synapse_fast_weights is not None:
                for gi, wv in zip(self.priors.synapse_fast_gene_idx.tolist(), self.priors.synapse_fast_weights.tolist()):
                    if wv != 0.0:
                        sub.add(int(gi))
            if float(self.priors.checkpoint_scale) > 0.0:
                if self.priors.checkpoint_rec_gene_idx is not None:
                    sub.update(int(x) for x in self.priors.checkpoint_rec_gene_idx.tolist())
                if self.priors.checkpoint_lig_gene_idx is not None:
                    sub.update(int(x) for x in self.priors.checkpoint_lig_gene_idx.tolist())
            if float(self.priors.synapse_adh_scale) > 0.0 and self.priors.synapse_adh_gene_idx is not None:
                sub.update(int(x) for x in self.priors.synapse_adh_gene_idx.tolist())
        if self.priors.neural_weights is not None and float(self.priors.neural_scale) > 0.0:
            st_idx = self.priors.neural_weights.get("state_gene_idx")
            if st_idx is not None:
                sub.update(int(x) for x in np.asarray(st_idx).tolist() if int(x) >= 0)
        return np.asarray(sorted(sub), dtype=np.int64)

    def analyze_coupled_stability(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        *,
        edge_context: EdgeContext | None = None,
        homeostatic_targets: np.ndarray | None = None,
        eps: float = 1e-4,
        freeze_basal_load: bool = True,
    ) -> dict[str, Any]:
        """Exact coupled Jacobian analysis over S = L U R U T_tcr U T_tgt U supp(v_syn) U P_comp.

        Differentiates the exact operator (including synapse_activation_mode, RMS scale s_rec/s_snd,
        and optional dynamic basal_attenuation) to compute:
          - rho_off: spectral radius rho(J_off) of off-diagonal intercellular coupling blocks (i != j)
          - rho_cycle2: spectral radius rho(J_off^2) of 2-hop cycles
          - max_real_eig_total: max Re(lambda(J_total)) for full ETD equilibrium Jacobian
            (ODE dx/dt = gamma*(x*(x) - x) is locally stable iff max Re(lambda(J_total)) < 1.0)
          - rho_total: spectral radius rho(J_total)
          - contractive: bool(rho_off < 1.0 and max_real_eig_total < 1.0)
        """
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        if states.ndim != 2:
            raise ValueError(f"Expected 2D states array (N, G), got shape {states.shape}")
        n_cells, n_genes = states.shape
        if n_genes != len(self.priors.genes) or adjacency.shape != (n_cells, n_cells):
            raise ValueError("Shape mismatch in analyze_coupled_stability")
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(adjacency)):
            raise ValueError("Non-finite values in states or adjacency")
        if edge_context is not None:
            edge_context.validate(n_cells)
        targets = None
        if homeostatic_targets is not None:
            targets = np.asarray(homeostatic_targets, dtype=np.float64)
            if targets.shape != states.shape or not np.all(np.isfinite(targets)):
                raise ValueError("Invalid homeostatic_targets in analyze_coupled_stability")

        sub_idx = self._coupled_subspace_indices()
        n_sub = int(sub_idx.size)
        if n_sub == 0 or n_cells < 1:
            return {
                "rho_off": 0.0,
                "rho_cycle2": 0.0,
                "max_real_eig_total": 0.0,
                "rho_total": 0.0,
                "n_subspace_genes": 0,
                "contractive": True,
            }

        norm_scale = self.config.normalize_scale
        sum_sq = np.array([float(np.sum(np.maximum(states[k], 0.0) ** 2)) for k in range(n_cells)], dtype=np.float64)
        inv_g = 1.0 / max(n_genes, 1)

        def _rms_for(cell_idx: int, gi: int | None = None, new_val: float | None = None) -> float:
            if not norm_scale:
                return 1.0
            ss = sum_sq[cell_idx]
            if gi is not None and new_val is not None:
                old_p = max(float(states[cell_idx, gi]), 0.0)
                new_p = max(float(new_val), 0.0)
                ss = max(0.0, ss - old_p * old_p + new_p * new_p)
            return max(math.sqrt(ss * inv_g), 1e-6)

        beta = 0.0 if self.priors.basal_attenuation is None else float(self.priors.basal_attenuation)
        dyn_beta = beta > 0.0 and targets is not None and not freeze_basal_load
        alpha = float(self.config.step_scale)
        max_expr = float(self.config.max_expression)

        base_msg: dict[tuple[int, int], np.ndarray] = {}
        base_load: dict[tuple[int, int], float] = {}
        base_agg = np.zeros((n_cells, n_sub), dtype=np.float64)
        base_raw_load = np.zeros(n_cells, dtype=np.float64)
        edge_kw: dict[tuple[int, int], dict[str, float]] = {}

        for i in range(n_cells):
            s_i = _rms_for(i)
            for j in range(n_cells):
                w = float(adjacency[i, j])
                if w == 0.0:
                    continue
                if edge_context is not None:
                    c, s, g, d = edge_context.factors(i, j)
                    blk = edge_context.checkpoint_blockade_factor(i, j)
                    kw = dict(contact=c, soluble=s, cognate=g, dose=d, checkpoint_blockade=blk)
                else:
                    kw = dict(contact=1.0, soluble=1.0, cognate=1.0, dose=1.0, checkpoint_blockade=0.0)
                edge_kw[(i, j)] = kw
                m_ij, l_ij = self._eval_pairwise_subset(
                    states[i], states[j], sub_idx, _s_rec=s_i, _s_snd=_rms_for(j), **kw
                )
                base_msg[(i, j)] = m_ij
                base_load[(i, j)] = l_ij
                base_agg[i] += w * m_ij
                if w > 0.0 and l_ij > 0.0:
                    base_raw_load[i] += w * l_ij

        base_L = base_raw_load / (1e-3 + base_raw_load)

        def _eq_from(i: int, agg_i: np.ndarray, raw_l_i: float) -> np.ndarray:
            if targets is None:
                return alpha * agg_i
            if dyn_beta:
                li = raw_l_i / (1e-3 + raw_l_i)
                val = (1.0 - beta * li) * targets[i, sub_idx] + alpha * agg_i
            elif beta > 0.0:
                val = (1.0 - beta * base_L[i]) * targets[i, sub_idx] + alpha * agg_i
            else:
                val = targets[i, sub_idx] + alpha * agg_i
            return np.clip(val, 0.0, max_expr)

        base_eq = np.stack([_eq_from(i, base_agg[i], float(base_raw_load[i])) for i in range(n_cells)])

        j_off = np.zeros((n_cells * n_sub, n_cells * n_sub), dtype=np.float64)
        j_diag = np.zeros((n_cells * n_sub, n_cells * n_sub), dtype=np.float64)

        for i in range(n_cells):
            s_i = _rms_for(i)
            row_slice = slice(i * n_sub, (i + 1) * n_sub)
            for j in range(n_cells):
                if i == j or adjacency[i, j] == 0.0:
                    continue
                w_ij = float(adjacency[i, j])
                kw = edge_kw[(i, j)]
                other_agg = base_agg[i] - w_ij * base_msg[(i, j)]
                other_rl = float(base_raw_load[i]) - (
                    w_ij * base_load[(i, j)] if (w_ij > 0.0 and base_load[(i, j)] > 0.0) else 0.0
                )
                col_offset = j * n_sub
                s_buf = states[j].copy()

                def _eval_off(gi_p: int, x_p: float) -> np.ndarray:
                    s_buf[gi_p] = x_p
                    mp, lp = self._eval_pairwise_subset(
                        states[i], s_buf, sub_idx, _s_rec=s_i, _s_snd=_rms_for(j, gi_p, x_p), **kw
                    )
                    rl = other_rl + (w_ij * lp if (w_ij > 0.0 and lp > 0.0) else 0.0)
                    return _eq_from(i, other_agg + w_ij * mp, rl)

                for k, gi in enumerate(sub_idx.tolist()):
                    x_val = float(states[j, gi])
                    if x_val > eps and x_val + eps <= max_expr:
                        fp = _eval_off(gi, x_val + eps)
                        fm = _eval_off(gi, x_val - eps)
                        s_buf[gi] = x_val
                        deriv = (fp - fm) / (2.0 * eps)
                    else:
                        step_h = eps if x_val + eps <= max_expr else -eps
                        xp = float(np.clip(x_val + step_h, 0.0, max_expr))
                        dh = xp - x_val
                        if dh == 0.0:
                            continue
                        fp = _eval_off(gi, xp)
                        s_buf[gi] = x_val
                        deriv = (fp - base_eq[i]) / dh
                    j_off[row_slice, col_offset + k] = deriv

        for i in range(n_cells):
            neighbors = [j for j in range(n_cells) if adjacency[i, j] != 0.0]
            if not neighbors:
                continue
            row_slice = slice(i * n_sub, (i + 1) * n_sub)
            col_offset = i * n_sub
            r_buf = states[i].copy()

            def _eval_diag(gi_p: int, x_p: float) -> np.ndarray:
                r_buf[gi_p] = x_p
                s_i_p = _rms_for(i, gi_p, x_p)
                agg_p = np.zeros(n_sub, dtype=np.float64)
                rl_p = 0.0
                for j in neighbors:
                    w_ij = float(adjacency[i, j])
                    snd_vec = r_buf if j == i else states[j]
                    s_j_p = s_i_p if j == i else _rms_for(j)
                    mp, lp = self._eval_pairwise_subset(
                        r_buf, snd_vec, sub_idx, _s_rec=s_i_p, _s_snd=s_j_p, **edge_kw[(i, j)]
                    )
                    agg_p += w_ij * mp
                    if w_ij > 0.0 and lp > 0.0:
                        rl_p += w_ij * lp
                return _eq_from(i, agg_p, rl_p)

            for k, gi in enumerate(sub_idx.tolist()):
                x_val = float(states[i, gi])
                if x_val > eps and x_val + eps <= max_expr:
                    fp = _eval_diag(gi, x_val + eps)
                    fm = _eval_diag(gi, x_val - eps)
                    r_buf[gi] = x_val
                    deriv = (fp - fm) / (2.0 * eps)
                else:
                    step_h = eps if x_val + eps <= max_expr else -eps
                    xp = float(np.clip(x_val + step_h, 0.0, max_expr))
                    dh = xp - x_val
                    if dh == 0.0:
                        continue
                    fp = _eval_diag(gi, xp)
                    r_buf[gi] = x_val
                    deriv = (fp - base_eq[i]) / dh
                j_diag[row_slice, col_offset + k] = deriv

        rho_off = float(np.max(np.abs(np.linalg.eigvals(j_off)))) if np.any(j_off) else 0.0
        cycle = j_off @ j_off
        rho_cycle2 = float(np.max(np.abs(np.linalg.eigvals(cycle)))) if np.any(cycle) else 0.0

        j_total = j_diag + j_off
        if np.any(j_total):
            eigs_tot = np.linalg.eigvals(j_total)
            max_real_total = float(np.max(np.real(eigs_tot)))
            rho_total = float(np.max(np.abs(eigs_tot)))
        else:
            max_real_total = 0.0
            rho_total = 0.0

        return {
            "rho_off": rho_off,
            "rho_cycle2": rho_cycle2,
            "max_real_eig_total": max_real_total,
            "rho_total": rho_total,
            "n_subspace_genes": n_sub,
            "contractive": bool(rho_off < 1.0 and max_real_total < 1.0),
        }

    def estimate_intercellular_loop_gain(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        *,
        edge_context: EdgeContext | None = None,
        homeostatic_targets: np.ndarray | None = None,
        eps: float = 1e-4,
    ) -> float:
        """Exact spectral radius rho(J_off) of the intercellular coupling Jacobian over active subspace S.

        Differentiates the exact operator (including synapse_activation_mode, B2M/ICAM1 target
        competence, TCR/CD3 gate, RMS scale s_rec/s_snd, neural residual, and ligand induction)
        over S = L U R U T_tcr U T_tgt U supp(v_syn) U P_comp.
        """
        res = self.analyze_coupled_stability(
            states,
            adjacency,
            edge_context=edge_context,
            homeostatic_targets=homeostatic_targets,
            eps=eps,
            freeze_basal_load=True,
        )
        return float(res["rho_off"])

    def check_rollout_stability(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        *,
        n_steps: int = 4,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
        edge_context: EdgeContext | None = None,
        eps: float = 1e-4,
        target_replenished: bool | None = None,
    ) -> dict[str, Any]:
        """Verify true coupled stability at BOTH t=0 and rollout endpoint x(T)."""
        targets = states if homeostatic_targets is None else homeostatic_targets
        end_states = self.rollout(
            states,
            adjacency,
            n_steps=n_steps,
            dt=dt,
            homeostatic_targets=targets,
            relaxation_rate=relaxation_rate,
            edge_context=edge_context,
            target_replenished=target_replenished,
        )
        st0 = self.analyze_coupled_stability(
            states, adjacency, edge_context=edge_context, homeostatic_targets=targets, eps=eps
        )
        st_end = self.analyze_coupled_stability(
            end_states, adjacency, edge_context=edge_context, homeostatic_targets=targets, eps=eps
        )
        max_rho_off = max(float(st0["rho_off"]), float(st_end["rho_off"]))
        max_real_total = max(float(st0["max_real_eig_total"]), float(st_end["max_real_eig_total"]))
        return {
            "t0": st0,
            "t_end": st_end,
            "max_rho_off": max_rho_off,
            "max_real_eig_total": max_real_total,
            "contractive": bool(st0["contractive"] and st_end["contractive"]),
        }

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
        edge_context: EdgeContext | None = None,
        *,
        basal_loads: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance N cell/population states (N, G) by one coupled step using adjacency (N, N)."""
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        if not np.isfinite(relaxation_rate) or relaxation_rate < 0.0:
            raise ValueError(f"relaxation_rate must be finite and >= 0, got {relaxation_rate}")
        states = np.asarray(states, dtype=np.float64)
        if self.config.dynamics_mode == "equilibrium_etd":
            targets = states if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
            decay = float(np.exp(-relaxation_rate * dt))
            eq0 = self.equilibrium_target(
                states, adjacency, targets, edge_context=edge_context, basal_loads=basal_loads
            )
            if self.config.integrator == "etd2":
                half_decay = float(np.exp(-0.5 * relaxation_rate * dt))
                mid = half_decay * states + (1.0 - half_decay) * eq0
                eq_mid = self.equilibrium_target(
                    mid, adjacency, targets, edge_context=edge_context, basal_loads=basal_loads
                )
                return np.clip(decay * states + (1.0 - decay) * eq_mid, 0.0, self.config.max_expression)
            return np.clip(decay * states + (1.0 - decay) * eq0, 0.0, self.config.max_expression)

        aggregated = self.aggregate_messages(states, adjacency, edge_context=edge_context)
        return np.clip(states + self.config.step_scale * dt * aggregated, 0.0, self.config.max_expression)

    def rollout(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        n_steps: int = 4,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
        return_trajectory: bool = False,
        edge_context: EdgeContext | None = None,
        target_replenished: bool | None = None,
    ) -> np.ndarray:
        """Integrate coupled N-cell reciprocal feedback over n_steps sub-steps."""
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be finite and >= 0, got {dt}")
        if not np.isfinite(relaxation_rate) or relaxation_rate < 0.0:
            raise ValueError(f"relaxation_rate must be finite and >= 0, got {relaxation_rate}")
        cur = np.asarray(states, dtype=np.float64).copy()
        targets = cur.copy() if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
        if targets.shape != cur.shape:
            raise ValueError(f"Expected homeostatic_targets shape {cur.shape}, got {targets.shape}")
        replenished = self.config.target_replenished if target_replenished is None else bool(target_replenished)
        use_two_ts = self._use_two_timescale_fast() and self.config.dynamics_mode == "equilibrium_etd"
        use_viability = (not replenished) and float(self.config.viability_kill_rate) > 0.0

        sub_dt = dt / n_steps
        traj = np.empty((n_steps + 1, *cur.shape), dtype=np.float64) if return_trajectory else None
        if traj is not None:
            traj[0] = cur
        # Freeze basal_attenuation active load at baseline x_0 so sig_d = pred - cb_only
        # has exact 0.0 on all silent genes (zero dynamic active_load phantom drift).
        beta = 0.0 if self.priors.basal_attenuation is None else float(self.priors.basal_attenuation)
        basal_loads: np.ndarray | None = None
        if self.config.dynamics_mode == "equilibrium_etd" and beta > 0.0:
            _, basal_loads = self._aggregate_messages_and_loads(cur, adjacency, edge_context=edge_context)

        # Fast-path: legacy single-timescale replenished rollout is 100% bit-identical to Phase 27
        if not use_two_ts and not use_viability:
            for k in range(n_steps):
                if self.config.dynamics_mode == "equilibrium_etd":
                    cur = self.step(
                        cur,
                        adjacency,
                        dt=sub_dt,
                        homeostatic_targets=targets,
                        relaxation_rate=relaxation_rate,
                        edge_context=edge_context,
                        basal_loads=basal_loads,
                    )
                else:
                    if homeostatic_targets is not None and relaxation_rate > 0.0:
                        decay = float(np.exp(-relaxation_rate * sub_dt))
                        cur = targets + decay * (cur - targets)
                    cur = self.step(cur, adjacency, dt=sub_dt, edge_context=edge_context)
                if traj is not None:
                    traj[k + 1] = cur
            return traj if traj is not None else cur

        # Coupled two-timescale ETD and/or single-challenge target-viability decay rollout
        max_expr = float(self.config.max_expression)
        alpha = float(self.config.step_scale)
        fast_mult = float(self.priors.synapse_fast_rate_mult) if use_two_ts else 1.0
        kill_rate = float(self.config.viability_kill_rate) if use_viability else 0.0
        viability = np.ones(cur.shape[0], dtype=np.float64)
        x_slow = cur.copy()
        z_fast = np.zeros_like(cur) if use_two_ts else None

        if self.config.dynamics_mode == "equilibrium_etd":
            decay_s = float(np.exp(-relaxation_rate * sub_dt))
            half_s = float(np.exp(-0.5 * relaxation_rate * sub_dt))
            decay_f = float(np.exp(-relaxation_rate * fast_mult * sub_dt)) if use_two_ts else decay_s
            half_f = float(np.exp(-0.5 * relaxation_rate * fast_mult * sub_dt)) if use_two_ts else half_s
            att_base = (
                (1.0 - beta * basal_loads[:, None]) * targets
                if (beta > 0.0 and basal_loads is not None)
                else targets
            )
            for k in range(n_steps):
                agg_s0, agg_f0, _, kf0 = self._aggregate_messages_components(
                    cur,
                    adjacency,
                    edge_context=edge_context,
                    split_fast=use_two_ts,
                    sender_viability=viability if use_viability else None,
                )
                eq_s0 = np.clip(att_base + alpha * agg_s0, 0.0, max_expr)
                eq_f0 = (
                    np.clip(alpha * agg_f0, -max_expr, max_expr)
                    if (use_two_ts and agg_f0 is not None)
                    else None
                )
                if self.config.integrator == "etd2":
                    xs_mid = half_s * x_slow + (1.0 - half_s) * eq_s0
                    if use_two_ts and z_fast is not None and eq_f0 is not None:
                        zf_mid = half_f * z_fast + (1.0 - half_f) * eq_f0
                        cur_mid = np.clip(xs_mid + zf_mid, 0.0, max_expr)
                    else:
                        cur_mid = np.clip(xs_mid, 0.0, max_expr)
                    v_mid = (
                        viability * np.exp(-0.5 * relaxation_rate * sub_dt * kill_rate * kf0)
                        if use_viability
                        else None
                    )
                    agg_sm, agg_fm, _, kfm = self._aggregate_messages_components(
                        cur_mid,
                        adjacency,
                        edge_context=edge_context,
                        split_fast=use_two_ts,
                        sender_viability=v_mid,
                    )
                    eq_sm = np.clip(att_base + alpha * agg_sm, 0.0, max_expr)
                    x_slow = np.clip(decay_s * x_slow + (1.0 - decay_s) * eq_sm, 0.0, max_expr)
                    if use_two_ts and z_fast is not None and agg_fm is not None:
                        eq_fm = np.clip(alpha * agg_fm, -max_expr, max_expr)
                        z_fast = decay_f * z_fast + (1.0 - decay_f) * eq_fm
                        cur = np.clip(x_slow + z_fast, 0.0, max_expr)
                    else:
                        cur = x_slow
                    if use_viability:
                        viability = viability * np.exp(-relaxation_rate * sub_dt * kill_rate * kfm)
                else:
                    x_slow = np.clip(decay_s * x_slow + (1.0 - decay_s) * eq_s0, 0.0, max_expr)
                    if use_two_ts and z_fast is not None and eq_f0 is not None:
                        z_fast = decay_f * z_fast + (1.0 - decay_f) * eq_f0
                        cur = np.clip(x_slow + z_fast, 0.0, max_expr)
                    else:
                        cur = x_slow
                    if use_viability:
                        viability = viability * np.exp(-relaxation_rate * sub_dt * kill_rate * kf0)
                if traj is not None:
                    traj[k + 1] = cur
        else:
            for k in range(n_steps):
                if homeostatic_targets is not None and relaxation_rate > 0.0:
                    decay = float(np.exp(-relaxation_rate * sub_dt))
                    cur = targets + decay * (cur - targets)
                agg0, _, _, kf0 = self._aggregate_messages_components(
                    cur,
                    adjacency,
                    edge_context=edge_context,
                    split_fast=False,
                    sender_viability=viability if use_viability else None,
                )
                cur = np.clip(cur + alpha * sub_dt * agg0, 0.0, max_expr)
                if use_viability:
                    viability = viability * np.exp(-relaxation_rate * sub_dt * kill_rate * kf0)
                if traj is not None:
                    traj[k + 1] = cur
        return traj if traj is not None else cur

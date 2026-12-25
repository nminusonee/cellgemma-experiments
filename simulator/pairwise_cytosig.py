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
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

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
                val = float(data["alpha_cal"])
                if not np.isfinite(val) or val <= 0.0:
                    raise ValueError(f"Invalid alpha_cal={val} in {npz_path}")
                alpha_cal = val

            gamma_cal = None
            if "gamma_cal_per_hour" in data:
                val = float(data["gamma_cal_per_hour"])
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
                val = float(data["juxtacrine_scale"])
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError(f"Invalid juxtacrine_scale={val} in {npz_path}")
                juxtacrine_scale = val

            basal_attenuation = None
            if "basal_attenuation" in data:
                val = float(data["basal_attenuation"])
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
                raw_p = float(data["competition_power"])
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
                pkm = float(data["pathway_comp_km"])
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
                    val = float(data["neural_scale"])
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
                    d0_val = float(data["neural_ood_d0"])
                    sig_val = float(data["neural_ood_sigma"])
                    if not math.isfinite(d0_val) or d0_val < 0.0:
                        raise ValueError(f"Invalid neural_ood_d0={d0_val} in {npz_path}")
                    if math.isnan(sig_val) or sig_val <= 0.0:
                        raise ValueError(f"Invalid neural_ood_sigma={sig_val} in {npz_path}")
                    neural_ood_d0 = d0_val
                    neural_ood_sigma = sig_val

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

        cyto_edges = cls._load_lr_edges(omnipath_lr_path, cytokines, upper_to_indices)
        if (omnipath_sig_path is None) != (omnipath_grn_path is None):
            raise ValueError("Supply both omnipath_sig_path and omnipath_grn_path together, or neither")
        if ligand_induction_npz_path is not None and omnipath_sig_path is not None:
            raise ValueError(
                "Supply either (omnipath_sig_path, omnipath_grn_path) or ligand_induction_npz_path, not both"
            )
        lig_ind_idx: np.ndarray | None = None
        lig_ind_mat: np.ndarray | None = None
        if omnipath_sig_path is not None and omnipath_grn_path is not None:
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
        )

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

    def __post_init__(self) -> None:
        if self.contact is not None:
            self.contact = np.asarray(self.contact, dtype=np.float64)
        if self.soluble is not None:
            self.soluble = np.asarray(self.soluble, dtype=np.float64)
        if self.cognate is not None:
            self.cognate = np.asarray(self.cognate, dtype=np.float64)
        if self.dose is not None:
            self.dose = np.asarray(self.dose, dtype=np.float64)

    def validate(self, n_cells: int) -> None:
        shape = (n_cells, n_cells)
        for name, arr, hi in (
            ("contact", self.contact, 1.0),
            ("soluble", self.soluble, 1.0),
            ("cognate", self.cognate, 1.0),
            ("dose", self.dose, math.inf),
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

    def __post_init__(self) -> None:
        if self.edge_aggregation not in ("mean", "expressed_mean", "max"):
            raise ValueError(f"Unknown edge_aggregation: {self.edge_aggregation!r}")
        if self.dynamics_mode not in ("additive", "equilibrium_etd"):
            raise ValueError(f"Unknown dynamics_mode: {self.dynamics_mode!r}")
        if self.integrator not in ("etd1", "etd2"):
            raise ValueError(f"Unknown integrator: {self.integrator!r}")
        if self.threshold_mode not in ("soft", "hard"):
            raise ValueError(f"Unknown threshold_mode: {self.threshold_mode!r}")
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


class PairwiseCytoSigOperator:
    """Directed pairwise cell-to-cell cytokine-response operator with N-cell aggregation."""

    def __init__(self, priors: CytoSigPriors, config: PairwiseCytoSigConfig | None = None) -> None:
        self.priors = priors
        self.config = config or PairwiseCytoSigConfig()
        self._canonical_ligand_idx = np.asarray(
            sorted({l_i for edges in priors.cytokine_lr_edges for l_i, _ in edges}),
            dtype=np.int64,
        )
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
            if mat.shape != (idx.size, len(priors.cytokines)) or not np.all(np.isfinite(mat)):
                raise ValueError(
                    f"Invalid ligand_induction_matrix shape {mat.shape} for {idx.size} ligands x {len(priors.cytokines)} cytokines"
                )
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_idx = priors.synapse_gene_idx
            s_w = priors.synapse_weights
            if s_idx is None or s_w is None or s_idx.size == 0 or s_w.size != s_idx.size:
                raise ValueError(
                    "synapse_activation_mode='cognate_tcell_ligands' requires non-empty "
                    "priors.synapse_gene_idx and matching priors.synapse_weights (fail closed)"
                )
            if not np.all(np.isfinite(s_w)) or not np.isfinite(priors.synapse_scale) or priors.synapse_scale < 0.0:
                raise ValueError("Invalid non-finite or negative synapse_weights / synapse_scale")

    @staticmethod
    def _smooth_geom_mean(a: float, b: float, eps: float) -> float:
        """C-infinity Lipschitz approximation of sqrt(a * b) vanishing at a=0 or b=0."""
        prod = max(a, 0.0) * max(b, 0.0)
        if eps <= 0.0:
            return float(np.sqrt(prod))
        return float(np.sqrt(prod + eps * eps) - eps)

    def cytokine_activity(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Compute heterotypic-minus-autocrine receptor engagement per CytoSig cytokine."""
        receiver = np.asarray(receiver, dtype=np.float64)
        sender = np.asarray(sender, dtype=np.float64)
        if not np.all(np.isfinite(receiver)) or not np.all(np.isfinite(sender)):
            raise ValueError("Non-finite values in receiver or sender expression vectors")
        n_cyto = len(self.priors.cytokines)
        act = np.zeros(n_cyto, dtype=np.float64)
        s_rec = 1.0
        s_snd = 1.0
        if self.config.normalize_scale:
            # Smooth, Lipschitz-continuous RMS scale normalization (exact homogeneity, no jump at 0)
            s_rec = max(float(np.sqrt(np.mean(np.maximum(receiver, 0.0) ** 2))), 1e-6)
            s_snd = max(float(np.sqrt(np.mean(np.maximum(sender, 0.0) ** 2))), 1e-6)
        eps = self.config.lr_smooth_eps
        ligand_km = self.priors.ligand_km
        pw_edges = self.priors.pathway_competence_edges
        pw_km = float(self.priors.pathway_competence_km)
        for c_idx, edges in enumerate(self.priors.cytokine_lr_edges):
            if not edges:
                continue
            km_l = float(ligand_km[c_idx]) if ligand_km is not None else 0.0
            total = 0.0
            expressed_weight = 0.0
            best = 0.0
            for l_idx, r_idx in edges:
                r_val = float(receiver[r_idx]) / s_rec
                if r_val <= 0.0:
                    continue
                expressed_weight += r_val / (r_val + max(eps, 1e-2))
                l_snd = max(float(sender[l_idx]) / s_snd, 0.0)
                if km_l > 0.0:
                    l_snd = l_snd / (km_l + l_snd)
                eng = self._smooth_geom_mean(l_snd, r_val, eps)
                if self.config.subtract_autocrine:
                    l_self = max(float(receiver[l_idx]) / s_rec, 0.0)
                    if km_l > 0.0:
                        l_self = l_self / (km_l + l_self)
                    eng = max(0.0, eng - self._smooth_geom_mean(l_self, r_val, eps))
                total += eng
                if eng > best:
                    best = eng
            agg = self.config.edge_aggregation
            if agg == "max":
                raw_act = best
            elif agg == "expressed_mean":
                raw_act = total / (expressed_weight + max(eps, 1e-2)) if expressed_weight > 0.0 else 0.0
            else:
                raw_act = total / len(edges)
            if raw_act > 0.0 and pw_edges is not None:
                effs = pw_edges[c_idx]
                if effs:
                    e_bar = sum(w * max(float(receiver[g_i]) / s_rec, 0.0) for g_i, w in effs)
                    raw_act *= e_bar / (pw_km + e_bar)
            act[c_idx] = raw_act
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

    def _pairwise_message_and_activity(
        self,
        receiver: np.ndarray,
        sender: np.ndarray,
        *,
        contact: float = 1.0,
        soluble: float = 1.0,
        cognate: float = 1.0,
        dose: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        """Compute directed delta-expression drive m_{j->i} and total active signaling load."""
        for name, val, hi in (
            ("contact", contact, 1.0),
            ("soluble", soluble, 1.0),
            ("cognate", cognate, 1.0),
            ("dose", dose, math.inf),
        ):
            v = float(val)
            if not math.isfinite(v) or v < 0.0 or (math.isfinite(hi) and v > hi):
                raise ValueError(f"Invalid EdgeContext scalar {name}={val!r}; expected [0, {hi}]")
        act = self.cytokine_activity(receiver, sender)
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
            j_scale = 1.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
            # Keep active_load unscaled by EdgeContext so basal_attenuation has zero asymmetry vs PermutedSender
            active_load = total_para + (total_juxt if j_scale > 0.0 else 0.0)
            if total_para <= 0.0 and (total_juxt <= 0.0 or j_scale <= 0.0):
                return np.zeros(len(self.priors.genes), dtype=np.float64), 0.0
            drive = np.zeros(len(self.priors.genes), dtype=np.float64)
            if total_para > 0.0 and para_mult > 0.0:
                act_para_p = act_para if p == 1 else (act_para ** p)
                w_para = para_mult * (act_para_p / (km_p + float(act_para_p.sum())))
                w_all[para_mask] = w_para
                drive += self.priors.response_matrix[:, para_mask] @ w_para
            if total_juxt > 0.0 and j_scale > 0.0 and juxt_mult > 0.0:
                act_juxt_p = act_juxt if p == 1 else (act_juxt ** p)
                w_juxt = juxt_mult * (act_juxt_p / (km_p + float(act_juxt_p.sum())))
                w_all[juxt_mask] = j_scale * w_juxt
                drive += j_scale * (self.priors.response_matrix[:, juxt_mask] @ w_juxt)
        else:
            total_act = float(act.sum())
            active_load = total_act
            if total_act <= 0.0 or para_mult <= 0.0:
                drive = np.zeros(len(self.priors.genes), dtype=np.float64)
            else:
                # Smooth C-infinity Hill competition (p >= 1 integer) + linear post-Hill EdgeContext scaling
                act_p = act if p == 1 else (act ** p)
                w_all = para_mult * (act_p / (km_p + float(act_p.sum())))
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
                drive[li] = drive[li] + omni_drive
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
        # Phase 25: Cognate-synapse effector activation channel (canonical ligands L only,
        # gated by contact * cognate^gamma * dose * g_eff(receiver) * g_tgt(sender)).
        if self.config.synapse_activation_mode == "cognate_tcell_ligands":
            s_scale = float(self.priors.synapse_scale)
            syn_mult = s_scale * float(contact) * (float(cognate) ** int(self.priors.synapse_cognate_power)) * float(dose)
            if syn_mult > 0.0:
                tcr_idx = self.priors.synapse_tcr_gene_idx
                tgt_idx = self.priors.synapse_tgt_gene_idx
                s_idx = self.priors.synapse_gene_idx
                s_w = self.priors.synapse_weights
                assert s_idx is not None and s_w is not None
                if tcr_idx is not None and tcr_idx.size >= 2 and tgt_idx is not None and tgt_idx.size >= 2:
                    s_rec = max(float(np.sqrt(np.mean(np.maximum(receiver, 0.0) ** 2))), 1e-6) if self.config.normalize_scale else 1.0
                    s_snd = max(float(np.sqrt(np.mean(np.maximum(sender, 0.0) ** 2))), 1e-6) if self.config.normalize_scale else 1.0
                    # Strict geometric mean across all TCR/CD3 complex subunits & target synapse markers.
                    # Per-subunit floor (0.25 in RMS-normalized units) on TCR/CD3 prevents trace bulk RNA-seq
                    # background reads (e.g. RPKM ~ 0.003-0.1 in liver HSCs/hepatocytes) from leaking while
                    # preserving g_eff >= 0.96 on real T cells (all subunits >= 1.3x RMS).
                    tcr_vals = np.maximum(np.maximum(receiver[tcr_idx], 0.0) / s_rec - 0.25, 0.0)
                    tgt_vals = np.maximum(sender[tgt_idx], 0.0) / s_snd
                    e_tcr = 0.0 if np.any(tcr_vals <= 0.0) else float(np.exp(np.mean(np.log(tcr_vals))))
                    e_tgt = 0.0 if np.any(tgt_vals <= 0.0) else float(np.exp(np.mean(np.log(tgt_vals))))
                    g_eff = (e_tcr * e_tcr) / (0.25 + e_tcr * e_tcr)
                    g_tgt = (e_tgt * e_tgt) / (0.25 + e_tgt * e_tgt)
                    eff_mult = syn_mult * g_eff * g_tgt
                    if eff_mult > 0.0:
                        s_drive = eff_mult * s_w
                        if self.priors.gene_confidence is not None:
                            s_drive = s_drive * self.priors.gene_confidence[s_idx]
                        drive = drive.copy()
                        drive[s_idx] = drive[s_idx] + s_drive
        if self.config.expressed_only:
            drive = np.where(receiver > 0.0, drive, 0.0)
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
    ) -> np.ndarray:
        """Compute directed experimental delta-expression drive m_{j->i} on receiver from sender."""
        drive, active_load = self._pairwise_message_and_activity(
            receiver, sender, contact=contact, soluble=soluble, cognate=cognate, dose=dose
        )
        self._last_active_load = active_load
        return drive

    def _aggregate_messages_and_loads(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        edge_context: EdgeContext | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute aggregated incoming drive (N, G) and Hill-saturated signaling load (N,)."""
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

        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        raw_loads = np.zeros(n_cells, dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                w = adjacency[i, j]
                if w != 0.0:
                    self._last_active_load = 0.0
                    if edge_context is not None:
                        c, s, g, d = edge_context.factors(i, j)
                        msg = self.pairwise_message(
                            states[i], states[j], contact=c, soluble=s, cognate=g, dose=d
                        )
                    else:
                        msg = self.pairwise_message(states[i], states[j])
                    act_load = float(self._last_active_load)
                    aggregated[i] += w * msg
                    if w > 0.0 and act_load > 0.0:
                        raw_loads[i] += w * act_load
        # Smooth active-signaling indicator (K_att = 1e-3): matches GSE129486 stimulated-vs-unstimulated
        # calibration parity (L -> 1 for any active co-culture, L = 0 when isolated/autocrine) and
        # prevents PermutedSender from gaining a spurious attenuation advantage over real senders.
        loads = raw_loads / (1e-3 + raw_loads)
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
    ) -> np.ndarray:
        """Compute moving coupled equilibrium x*(x) = clip((1 - beta*L(x)) b + alpha * W m(x), 0, max_expr)."""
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
            agg, loads = self._aggregate_messages_and_loads(states, adjacency, edge_context=edge_context)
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

    def estimate_intercellular_loop_gain(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        *,
        edge_context: EdgeContext | None = None,
        eps: float = 1e-4,
    ) -> float:
        """Exact spectral radius rho(J_01 J_10) of the 2-hop intercellular ligand feedback cycle.

        Unlike `estimate_feedback_lipschitz` (which mixes diagonal receiver-self receptor cusps),
        this evaluates the off-diagonal sender->receiver Jacobians strictly on the canonical ligand
        subspace L (|L| <= ~65) via central differences (one-sided when x_l <= eps) and computes
        exact eigenvalues of the 2-hop cycle matrix J_01 @ J_10 (handling signed/oscillatory loops).
        Supports N = 2 reciprocal pairs (generalizes to block off-diagonal ligand Jacobian for N >= 2).
        """
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        if states.ndim != 2:
            raise ValueError(f"Expected 2D states array (N, G), got shape {states.shape}")
        n_cells, n_genes = states.shape
        if n_genes != len(self.priors.genes) or adjacency.shape != (n_cells, n_cells):
            raise ValueError("Shape mismatch in estimate_intercellular_loop_gain")
        if edge_context is not None:
            edge_context.validate(n_cells)
        lig_idx = self._canonical_ligand_idx
        n_lig = int(lig_idx.size)
        if n_lig == 0 or n_cells < 2:
            return 0.0

        # Build (n_cells * n_lig, n_cells * n_lig) off-diagonal ligand Jacobian J_off
        # Block (i, j) for i != j with adjacency[i, j] != 0: d(alpha * W_{ij} m_{j->i})[L] / d(x_j[L])
        # Vectorize over only the canonical ligand indices in the inner loop by calling _pairwise_message_and_activity
        # only once per perturbed ligand (fast: skip full-panel matmul? No, pairwise_message is only ~2ms,
        # so restrict to active/non-zero sender ligands? No — keep exactness, just avoid copying full 52k array!)
        j_off = np.zeros((n_cells * n_lig, n_cells * n_lig), dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                if i == j or adjacency[i, j] == 0.0:
                    continue
                w_ij = float(adjacency[i, j])
                kw = {}
                if edge_context is not None:
                    c, s, g, d = edge_context.factors(i, j)
                    kw = dict(contact=c, soluble=s, cognate=g, dose=d)
                row_slice = slice(i * n_lig, (i + 1) * n_lig)
                col_offset = j * n_lig
                s_buf = states[j].copy()
                # Fast exact ligand-only message evaluator (avoids 52k-gene matmul & neural decode inside FD loop)
                c_f, s_f, g_f, d_f = (
                    kw.get("contact", 1.0), kw.get("soluble", 1.0),
                    kw.get("cognate", 1.0), kw.get("dose", 1.0),
                )
                para_mult = float(s_f) * float(g_f) * float(d_f)
                juxt_mult = float(c_f) * float(g_f) * float(d_f)
                juxt_mask = self.priors.is_juxtacrine
                has_juxt = juxt_mask is not None and bool(np.any(juxt_mask))
                j_scale = 1.0 if self.priors.juxtacrine_scale is None else float(self.priors.juxtacrine_scale)
                p = self.config.competition_power
                km_p = float(self.config.hill_km) ** p
                resp_lig = self.priors.response_matrix[lig_idx]
                conf_lig = self.priors.gene_confidence[lig_idx] if self.priors.gene_confidence is not None else None
                thr = self.config.response_threshold
                lig_mode = self.config.ligand_induction_mode
                omni_mat = self.priors.ligand_induction_matrix
                expr_mask_lig = states[i][lig_idx] > 0.0 if self.config.expressed_only else None

                def _eval_lig_only(snd_vec: np.ndarray) -> np.ndarray:
                    # Skip neural residual if neural_scale == 0; when neural_scale > 0 (Phase 16 bundles),
                    # evaluate only the compact ligand columns W_dec[:, lig_idx] instead of full 52k-gene decode!
                    act = self.cytokine_activity(states[i], snd_vec)
                    w_all = np.zeros(len(self.priors.cytokines), dtype=np.float64)
                    if has_juxt:
                        assert juxt_mask is not None
                        pm = ~juxt_mask
                        ap = act[pm]
                        aj = act[juxt_mask]
                        tp, tj = float(ap.sum()), float(aj.sum())
                        active_load = tp + (tj if j_scale > 0.0 else 0.0)
                        if active_load <= 0.0:
                            return np.zeros(n_lig, dtype=np.float64)
                        if tp > 0.0 and para_mult > 0.0:
                            app = ap if p == 1 else (ap ** p)
                            w_all[pm] = para_mult * (app / (km_p + float(app.sum())))
                        if tj > 0.0 and j_scale > 0.0 and juxt_mult > 0.0:
                            ajp = aj if p == 1 else (aj ** p)
                            w_all[juxt_mask] = j_scale * juxt_mult * (ajp / (km_p + float(ajp.sum())))
                    else:
                        active_load = float(act.sum())
                        if active_load <= 0.0 or para_mult <= 0.0:
                            return np.zeros(n_lig, dtype=np.float64)
                        ap = act if p == 1 else (act ** p)
                        w_all = para_mult * (ap / (km_p + float(ap.sum())))
                    drv = resp_lig @ w_all
                    if self.priors.neural_weights is not None and self.priors.neural_scale > 0.0 and active_load > 0.0:
                        drv = drv + float(self.priors.neural_scale) * self._eval_neural_residual_subset(states[i], w_all, lig_idx)
                    if conf_lig is not None:
                        drv = drv * conf_lig
                    if thr > 0.0:
                        if self.config.threshold_mode == "soft":
                            drv = np.sign(drv) * np.maximum(np.abs(drv) - thr, 0.0)
                        else:
                            drv = np.where(np.abs(drv) >= thr, drv, 0.0)
                    if lig_mode == "unthresh_cytosig_ligands":
                        drv = resp_lig @ w_all
                        if conf_lig is not None:
                            drv = drv * conf_lig
                    elif lig_mode in ("omnipath_grn_ligands", "cytokine_dict_ligands", "nichenet_v2_ligands"):
                        assert omni_mat is not None
                        od = omni_mat @ w_all
                        if conf_lig is not None:
                            od = od * conf_lig
                        drv = drv + od
                    elif lig_mode == "cytosig_plus_omnipath_ligands":
                        assert omni_mat is not None
                        cs = resp_lig @ w_all
                        od = omni_mat @ w_all
                        if conf_lig is not None:
                            cs = cs * conf_lig
                            od = od * conf_lig
                        drv = 0.5 * cs + 0.5 * od
                    if expr_mask_lig is not None:
                        drv = np.where(expr_mask_lig, drv, 0.0)
                    return drv

                base_msg = _eval_lig_only(states[j])
                for k, gi in enumerate(lig_idx.tolist()):
                    x_val = float(states[j, gi])
                    if x_val > eps and x_val + eps <= self.config.max_expression:
                        s_buf[gi] = x_val + eps
                        mp = _eval_lig_only(s_buf)
                        s_buf[gi] = x_val - eps
                        mm = _eval_lig_only(s_buf)
                        s_buf[gi] = x_val
                        deriv = (mp - mm) / (2.0 * eps)
                    else:
                        step_h = eps if x_val + eps <= self.config.max_expression else -eps
                        s_buf[gi] = np.clip(x_val + step_h, 0.0, self.config.max_expression)
                        dh = float(s_buf[gi] - x_val)
                        if dh == 0.0:
                            s_buf[gi] = x_val
                            continue
                        mp = _eval_lig_only(s_buf)
                        s_buf[gi] = x_val
                        deriv = (mp - base_msg) / dh
                    j_off[row_slice, col_offset + k] = self.config.step_scale * w_ij * deriv

        # 2-hop cycle matrix J_off @ J_off -> spectral radius rho(J_off^2)
        cycle = j_off @ j_off
        if not np.any(cycle):
            return 0.0
        eigvals = np.linalg.eigvals(cycle)
        return float(np.max(np.abs(eigvals)))

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
        edge_context: EdgeContext | None = None,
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
            eq0 = self.equilibrium_target(states, adjacency, targets, edge_context=edge_context)
            if self.config.integrator == "etd2":
                half_decay = float(np.exp(-0.5 * relaxation_rate * dt))
                mid = half_decay * states + (1.0 - half_decay) * eq0
                eq_mid = self.equilibrium_target(mid, adjacency, targets, edge_context=edge_context)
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
        sub_dt = dt / n_steps
        traj = np.empty((n_steps + 1, *cur.shape), dtype=np.float64) if return_trajectory else None
        if traj is not None:
            traj[0] = cur
        for k in range(n_steps):
            if self.config.dynamics_mode == "equilibrium_etd":
                cur = self.step(
                    cur,
                    adjacency,
                    dt=sub_dt,
                    homeostatic_targets=targets,
                    relaxation_rate=relaxation_rate,
                    edge_context=edge_context,
                )
            else:
                if homeostatic_targets is not None and relaxation_rate > 0.0:
                    decay = float(np.exp(-relaxation_rate * sub_dt))
                    cur = targets + decay * (cur - targets)
                cur = self.step(cur, adjacency, dt=sub_dt, edge_context=edge_context)
            if traj is not None:
                traj[k + 1] = cur
        return traj if traj is not None else cur

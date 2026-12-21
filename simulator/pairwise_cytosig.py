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

    @classmethod
    def from_npz(
        cls,
        genes: Sequence[str],
        npz_path: Path,
        omnipath_lr_path: Path,
    ) -> "CytoSigPriors":
        """Load a Modal-calibrated CytoSig+PROGENy+OmniPath bundle (.npz) with gene confidences."""
        gene_tuple = tuple(genes)
        upper_to_indices: dict[str, list[int]] = {}
        for idx, g in enumerate(gene_tuple):
            upper_to_indices.setdefault(g.upper(), []).append(idx)

        data = np.load(npz_path, allow_pickle=False)
        src_genes = [str(g).strip().upper() for g in data["genes"]]
        cytokines = tuple(str(c).strip() for c in data["cytokines"])
        src_resp = np.asarray(data["response_matrix"], dtype=np.float64)
        src_conf = np.asarray(data["gene_confidence"], dtype=np.float64) if "gene_confidence" in data else None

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

        lig_to_receptors: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row or None in row:
                    continue
                src = row.get("source_genesymbol", "").strip().upper()
                tgt = row.get("target_genesymbol", "").strip().upper()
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

        return cls(
            genes=gene_tuple,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=tuple(cyto_edges),
            gene_confidence=conf,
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

        # 1. Load CytoSig centroid matrix (genes x 43 cytokines)
        with cytosig_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            cytokines = tuple(c.strip() for c in next(reader))
            n_cyto = len(cytokines)
            resp = np.zeros((len(gene_tuple), n_cyto), dtype=np.float64)
            for row in reader:
                if not row or len(row) != n_cyto + 1:
                    continue
                g_upper = row[0].strip().upper()
                targets = upper_to_indices.get(g_upper)
                if not targets:
                    continue
                vals = np.asarray([float(v) for v in row[1:]], dtype=np.float64)
                for idx in targets:
                    resp[idx] = vals

        # 2. Load OmniPath L-R edges keyed by uppercased ligand symbol
        lig_to_receptors: dict[str, set[str]] = {}
        with omnipath_lr_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                if not row or None in row:
                    continue
                src = row.get("source_genesymbol", "").strip().upper()
                tgt = row.get("target_genesymbol", "").strip().upper()
                if src and tgt and src != tgt:
                    lig_to_receptors.setdefault(src, set()).add(tgt)

        # 3. Map each CytoSig cytokine to measured (ligand_idx, receptor_idx) pairs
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

        return cls(
            genes=gene_tuple,
            cytokines=cytokines,
            response_matrix=resp,
            cytokine_lr_edges=tuple(cyto_edges),
        )


@dataclass
class PairwiseCytoSigConfig:
    """Hyperparameters for the pairwise L-R -> CytoSig operator."""

    step_scale: float = 0.25
    hill_km: float = 1.0
    subtract_autocrine: bool = True
    response_threshold: float = 0.25
    expressed_only: bool = False
    edge_aggregation: str = "mean"  # "mean", "expressed_mean", or "max"
    normalize_scale: bool = False
    dynamics_mode: str = "additive"  # "additive" or "equilibrium_etd"
    integrator: str = "etd2"  # "etd1" or "etd2" (used when dynamics_mode == "equilibrium_etd")
    max_expression: float = 20.0


class PairwiseCytoSigOperator:
    """Directed pairwise cell-to-cell cytokine-response operator with N-cell aggregation."""

    def __init__(self, priors: CytoSigPriors, config: PairwiseCytoSigConfig | None = None) -> None:
        self.priors = priors
        self.config = config or PairwiseCytoSigConfig()

    def cytokine_activity(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Compute heterotypic-minus-autocrine receptor engagement per CytoSig cytokine."""
        n_cyto = len(self.priors.cytokines)
        act = np.zeros(n_cyto, dtype=np.float64)
        scale_denom = 1.0
        if self.config.normalize_scale:
            rec_pos = receiver[receiver > 0.0]
            snd_pos = sender[sender > 0.0]
            s_rec = float(np.median(rec_pos)) if rec_pos.size > 0 else 1.0
            s_snd = float(np.median(snd_pos)) if snd_pos.size > 0 else 1.0
            scale_denom = max(float(np.sqrt(s_rec * s_snd)), 1e-6)
        for c_idx, edges in enumerate(self.priors.cytokine_lr_edges):
            if not edges:
                continue
            total = 0.0
            expressed_count = 0
            best = 0.0
            for l_idx, r_idx in edges:
                r_val = max(float(receiver[r_idx]), 0.0)
                if r_val <= 0.0:
                    continue
                expressed_count += 1
                l_snd = max(float(sender[l_idx]), 0.0)
                eng = float(np.sqrt(l_snd * r_val)) / scale_denom
                if self.config.subtract_autocrine:
                    l_self = max(float(receiver[l_idx]), 0.0)
                    eng = max(0.0, eng - float(np.sqrt(l_self * r_val)) / scale_denom)
                total += eng
                if eng > best:
                    best = eng
            agg = self.config.edge_aggregation
            if agg == "max":
                act[c_idx] = best
            elif agg == "expressed_mean":
                act[c_idx] = total / expressed_count if expressed_count > 0 else 0.0
            else:
                act[c_idx] = total / len(edges)
        return act

    def pairwise_message(self, receiver: np.ndarray, sender: np.ndarray) -> np.ndarray:
        """Compute directed experimental delta-expression drive m_{j->i} on receiver from sender."""
        act = self.cytokine_activity(receiver, sender)
        total_act = float(act.sum())
        if total_act <= 0.0:
            return np.zeros(len(self.priors.genes), dtype=np.float64)
        # Michaelis-Menten / Hill saturation over total incoming cytokine load
        weights = act / (self.config.hill_km + total_act)
        drive = self.priors.response_matrix @ weights
        if self.priors.gene_confidence is not None:
            drive = drive * self.priors.gene_confidence
        thr = self.config.response_threshold
        if thr > 0.0:
            drive = np.where(np.abs(drive) >= thr, drive, 0.0)
        if self.config.expressed_only:
            drive = np.where(receiver > 0.0, drive, 0.0)
        return drive

    def aggregate_messages(self, states: np.ndarray, adjacency: np.ndarray) -> np.ndarray:
        """Compute aggregated incoming paracrine drive (N, G) for all N cells."""
        states = np.asarray(states, dtype=np.float64)
        adjacency = np.asarray(adjacency, dtype=np.float64)
        n_cells, n_genes = states.shape
        if adjacency.shape != (n_cells, n_cells):
            raise ValueError(f"Expected adjacency shape {(n_cells, n_cells)}, got {adjacency.shape}")

        aggregated = np.zeros((n_cells, n_genes), dtype=np.float64)
        for i in range(n_cells):
            for j in range(n_cells):
                w = adjacency[i, j]
                if w != 0.0:
                    aggregated[i] += w * self.pairwise_message(states[i], states[j])
        return aggregated

    def equilibrium_target(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        homeostatic_targets: np.ndarray,
    ) -> np.ndarray:
        """Compute moving coupled equilibrium x*(x) = clip(b + alpha * W m(x), 0, max_expr)."""
        agg = self.aggregate_messages(states, adjacency)
        return np.clip(homeostatic_targets + self.config.step_scale * agg, 0.0, self.config.max_expression)

    def estimate_feedback_lipschitz(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        eps: float = 1e-2,
        n_probes: int = 8,
        seed: int = 0,
    ) -> float:
        """Estimate closed-loop feedback Lipschitz constant L_fb = ||d(alpha * W m)/dx||_2.

        Values L_fb < 1 guarantee contractive stability (zero exponential blowup) under
        equilibrium_etd iterative rollout for arbitrarily many steps.
        """
        states = np.asarray(states, dtype=np.float64)
        base_shift = self.config.step_scale * self.aggregate_messages(states, adjacency)
        rng = np.random.default_rng(seed)

        # Probe active L-R gene indices directly plus random unit directions
        lr_genes = sorted({idx for edges in self.priors.cytokine_lr_edges for pair in edges for idx in pair})
        max_gain = 0.0
        for p in range(n_probes):
            v = np.zeros_like(states)
            if p == 0 and lr_genes:
                v[:, lr_genes] = 1.0
            else:
                if lr_genes:
                    v[:, lr_genes] = rng.standard_normal((states.shape[0], len(lr_genes)))
                else:
                    v = rng.standard_normal(states.shape)
            norm = float(np.linalg.norm(v))
            if norm <= 0.0:
                continue
            v /= norm
            pert = np.clip(states + eps * v, 0.0, self.config.max_expression)
            actual_dx = float(np.linalg.norm(pert - states))
            if actual_dx <= 0.0:
                continue
            pert_shift = self.config.step_scale * self.aggregate_messages(pert, adjacency)
            gain = float(np.linalg.norm(pert_shift - base_shift)) / actual_dx
            if gain > max_gain:
                max_gain = gain
        return max_gain

    def step(
        self,
        states: np.ndarray,
        adjacency: np.ndarray,
        dt: float = 1.0,
        homeostatic_targets: np.ndarray | None = None,
        relaxation_rate: float = 1.0,
    ) -> np.ndarray:
        """Advance N cell/population states (N, G) by one coupled step using adjacency (N, N)."""
        states = np.asarray(states, dtype=np.float64)
        if self.config.dynamics_mode == "equilibrium_etd":
            targets = states if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
            decay = float(np.exp(-relaxation_rate * dt))
            eq0 = self.equilibrium_target(states, adjacency, targets)
            if self.config.integrator == "etd2":
                half_decay = float(np.exp(-0.5 * relaxation_rate * dt))
                mid = half_decay * states + (1.0 - half_decay) * eq0
                eq_mid = self.equilibrium_target(mid, adjacency, targets)
                return np.clip(decay * states + (1.0 - decay) * eq_mid, 0.0, self.config.max_expression)
            return np.clip(decay * states + (1.0 - decay) * eq0, 0.0, self.config.max_expression)

        aggregated = self.aggregate_messages(states, adjacency)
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
    ) -> np.ndarray:
        """Integrate coupled N-cell reciprocal feedback over n_steps sub-steps."""
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        cur = np.asarray(states, dtype=np.float64).copy()
        targets = cur.copy() if homeostatic_targets is None else np.asarray(homeostatic_targets, dtype=np.float64)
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
                )
            else:
                if homeostatic_targets is not None and relaxation_rate > 0.0:
                    decay = float(np.exp(-relaxation_rate * sub_dt))
                    cur = targets + decay * (cur - targets)
                cur = self.step(cur, adjacency, dt=sub_dt)
            if traj is not None:
                traj[k + 1] = cur
        return traj if traj is not None else cur

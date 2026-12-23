"""Phase 21 option-2 diagnostic: why is two_way ~= one_way / why is the mouse forecast inert?
Uses ONLY frozen stage-A inputs (mono/baseline profiles stored as the `own` arrays). No outcomes. Zero-GPU."""
from __future__ import annotations
import json, sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from benchmarks.phase21_forecast_human import LR as LR_H, P16 as P_H
from benchmarks.phase21_forecast import LR as LR_M, P16 as P_M
from simulator.pairwise_cytosig import CytoSigPriors, PairwiseCytoSigConfig, PairwiseCytoSigOperator

FZ = ROOT / "phase21_frozen"
ones = np.ones((2, 2))
two, one = np.array([[0., 1.], [1., 0.]]), np.array([[0., 1.], [0., 0.]])


def report(tag, npz, pair_keys, tau, prior_npz, lr):
    z = np.load(FZ / npz)
    meta = json.loads(str(z["metadata"]))
    genes = meta["genes"]
    pr = CytoSigPriors.from_npz(genes, prior_npz, lr)
    cfg = replace(PairwiseCytoSigConfig(edge_aggregation="expressed_mean"), dynamics_mode="equilibrium_etd",
                  normalize_scale=True, step_scale=pr.alpha_cal if pr.alpha_cal is not None else 1.0,
                  competition_power=pr.competition_power if pr.competition_power is not None else 1.0)
    op = PairwiseCytoSigOperator(pr, cfg)
    lig = sorted({l for e in pr.cytokine_lr_edges for l, r in e})
    rec = sorted({r for e in pr.cytokine_lr_edges for l, r in e})
    resp = np.asarray(pr.response_matrix)
    print(f"\n=== {tag} ===  genes={len(genes)} cytokines={len(pr.cytokines)} with_edges={sum(bool(e) for e in pr.cytokine_lr_edges)}"
          f" LR_edges={sum(len(e) for e in pr.cytokine_lr_edges)} ligand_genes={len(lig)} receptor_genes={len(rec)}"
          f" alpha_cal={pr.alpha_cal} step_scale={cfg.step_scale:.4g} beta={pr.basal_attenuation} resp_shape={resp.shape}"
          f" resp_nonzero_genes={int((np.abs(resp).sum(axis=0 if resp.shape[0]==len(pr.cytokines) else 1)>0).sum())}")
    ligset = set(lig)
    resp_genes = set(np.where(np.abs(resp).sum(axis=0 if resp.shape[0] == len(pr.cytokines) else 1) > 0)[0])
    print(f"  response genes that are also ligand genes (feedback path): {len(resp_genes & ligset)}")
    for ka, kb, h in pair_keys:
        a, b = z[ka + "|own"], z[kb + "|own"]
        dt = h / tau
        x0 = np.stack([a, b])
        act_ab = op.cytokine_activity(a, b)   # receiver a, sender b
        act_ba = op.cytokine_activity(b, a)
        tr2 = op.rollout(x0, two, n_steps=4, dt=dt, homeostatic_targets=x0, return_trajectory=True, edge_context=None)
        tr1 = op.rollout(x0, one, n_steps=4, dt=dt, homeostatic_targets=x0, return_trajectory=True, edge_context=None)
        d2 = tr2[-1] - x0
        d1 = tr1[-1] - x0
        print(f"  {ka} <-> {kb}: act nz recv/send {int((act_ab>0).sum())}/{int((act_ba>0).sum())} max {act_ab.max():.3g}/{act_ba.max():.3g};"
              f" |dRecv|1 two/one={np.abs(d2[0]).sum():.3g}/{np.abs(d1[0]).sum():.3g} nz_genes={int((np.abs(d2[0])>1e-9).sum())};"
              f" |dPartner|1 two={np.abs(d2[1]).sum():.3g} in_ligand_genes={np.abs(d2[1][lig]).sum():.3g};"
              f" |two-one|recv={np.abs(tr2[-1][0]-tr1[-1][0]).sum():.3g}; Lfb={op.estimate_feedback_lipschitz(x0, two):.3g}")


report("MOUSE GSE135382", "GSE135382_forecasts.npz",
       [("DC|20h|1|coculture", "T|20h|1|coculture", 20), ("DC|20h|2|coculture", "T|20h|2|coculture", 20),
        ("DC|48h|1|coculture", "T|48h|1|coculture", 48)], 12.0, P_M, LR_M)
report("HUMAN GSE200084", "GSE200084_forecasts.npz",
       [("islet|BWH4|48h", "pbmc|BWH4|48h", 48), ("islet|BWH7|24h", "pbmc|BWH7|24h", 24)], 96.0, P_H, LR_H)

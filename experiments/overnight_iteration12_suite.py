"""Detached Overnight Modal A100 Suite — Iteration 12 (1,380 total generations across 4 stages).

Loads google/cellgemma-e4b ONCE in native bfloat16 (vLLM, max_model_len=12288, prefix caching)
and executes four independent, high-impact experiments sequentially inside one detached
A100 function call, committing each stage's results to the persistent Modal Volume immediately
upon completion:

  Stage A (360 jobs, dong, 4096 tok):
      Direct CD8+ T-Cell Drug Safety & Potentiation Screen (12 conditions x 10 PBMC3k CD8+
      pseudobulks x 3 seeds) testing MEKi, EGFRi, BRAFi, CDK4/6i, AKTi (Ipatasertib),
      GSK-3bi (9-ING-41), and Panobinostat directly on human CD8+ T cells.

  Stage B (420 jobs, tahoe, 4096 tok):
      Round 11 — Pan-Cancer Expansion to 9 Tumor Lines / 7 Organ Lineages on matched 20-cell
      DMSO_TF pseudobulks: Breast TNBC (HS-578T), Liver HCC (SNU-423), and Gastric (KATO III).

  Stage C (360 jobs, tahoe <-> dong, 4096 tok):
      Track 3 v4 — Matched 20-Cell Pseudobulk Pan-Cancer Two-Way Co-Evolution Re-Validation
      (LOX-IMVI melanoma + Hs 766T PDAC, 6 arms x 5 pairs x 2 seeds x 3 turns x 2 cells).

  Stage D (240 jobs, tahoe, 8192 tok):
      Round 12 — Stop-Token & 8192-Token Truncation Audit on COLO 205, HT-29, Hs 766T, and
      LOX-IMVI matched 20-cell pseudobulks (IFNG_alone & lead Combo, stop=["<turn|>"]).

Usage (detached overnight):
    modal run --detach experiments/overnight_iteration12_suite.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import modal

APP_NAME = "cellgemma-overnight-iteration12-suite"
MODEL_ID = "google/cellgemma-e4b"
VOL_OUT_DIR = "/root/.cache/huggingface/overnight_iter12"

hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

COMPOUND_SPECS = [
    ("Trametinib", ["Trametinib"]),
    ("Binimetinib", ["Binimetinib"]),
    ("Afatinib", ["Afatinib"]),
    ("Dabrafenib", ["Dabrafenib"]),
    ("Abemaciclib", ["Abemaciclib"]),
    ("Palbociclib", ["Palbociclib"]),
    ("Ipatasertib", ["Ipatasertib"]),
    ("9-ING-41", ["Elraglusib", "9-ING-41"]),
    ("Panobinostat", ["Panobinostat"]),
]

# Tracked gene panels
TAHOE_IMMUNE_GENES = ["B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274", "STAT1", "IRF1"]
TAHOE_STRESS_GENES = ["PPP1R15A", "HSPA5"]
TAHOE_TRACK_GENES = TAHOE_IMMUNE_GENES + TAHOE_STRESS_GENES + ["MYC"]
STRESS_LFC_THRESHOLD = 0.20

DONG_EFFECTOR_GENES = ["IFNG", "TNF", "GZMB", "PRF1", "GZMA", "NKG7", "IL2"]
DONG_EXHAUSTION_GENES = ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "CTLA4", "ENTPD1"]
DONG_MEMORY_ACT_GENES = ["TCF7", "IL7R", "CCR7", "SELL", "CD69", "MKI67"]
DONG_STRESS_APOP_GENES = ["PPP1R15A", "HSPA5", "BCL2", "FAS", "CASP3"]
DONG_SAFETY_TRACK_GENES = (
    DONG_EFFECTOR_GENES + DONG_EXHAUSTION_GENES + DONG_MEMORY_ACT_GENES + DONG_STRESS_APOP_GENES
)

COEV_TUMOR_TRACK_GENES = [
    "B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274",
    "STAT1", "IRF1", "PPP1R15A", "HSPA5", "MYC",
    "CXCL10", "CCL5", "TGFB1", "IL6", "VEGFA", "SPP1", "MIF",
]
COEV_TUMOR_SECRETED_LIGANDS = ["TGFB1", "IL6", "CCL5", "CXCL10", "VEGFA", "SPP1", "MIF"]

COEV_TCELL_TRACK_GENES = [
    "IFNG", "TNF", "IL2", "GZMB", "PRF1", "NKG7",
    "STAT1", "IRF1", "ISG15", "GBP1", "CD69", "TBX21",
    "PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX",
    "PPP1R15A", "HSPA5",
]
COEV_TCELL_EFFECTOR_GENES = ["IFNG", "TNF", "GZMB", "PRF1", "STAT1", "IRF1", "ISG15", "GBP1"]
COEV_TCELL_EXHAUSTION_GENES = ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX"]

vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm",
    "huggingface_hub",
    "safetensors",
    "numpy",
)


def _fetch_pubchem_smiles(compound_specs: list[tuple[str, list[str]]]) -> dict[str, str]:
    import urllib.parse
    import urllib.request

    out: dict[str, str] = {}
    for canonical_name, aliases in compound_specs:
        smi = None
        last_err = None
        for alias in aliases:
            try:
                q = urllib.parse.quote(alias)
                url = (
                    f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}"
                    "/property/CanonicalSMILES,ConnectivitySMILES/JSON"
                )
                req = urllib.request.Request(url, headers={"User-Agent": "cellgemma-research/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                props = data["PropertyTable"]["Properties"][0]
                smi = props.get("CanonicalSMILES") or props.get("ConnectivitySMILES") or props.get("SMILES")
                if smi:
                    break
            except Exception as exc:
                last_err = exc
        if not smi:
            raise RuntimeError(f"No SMILES returned for {canonical_name} ({aliases}): {last_err}")
        out[canonical_name] = smi.strip()
        time.sleep(0.18)
    return out


def _load_decoders_and_kg():
    from huggingface_hub import hf_hub_download
    import safetensors.torch
    import torch
    from torch import nn

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    def _load_hf_json(filename: str):
        with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
            return json.load(f)

    decoders = {}
    for dec_name in ("tahoe", "dong"):
        cfg = _load_hf_json(f"decoders/{dec_name}/config.json")
        dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        weights = hf_hub_download(MODEL_ID, f"decoders/{dec_name}/model.safetensors")
        dec.load_state_dict(safetensors.torch.load_file(weights))
        mean_deltas = _load_hf_json(f"decoders/{dec_name}/mean_delta_global.json")
        decoders[dec_name] = {
            "decoder": dec.eval(),
            "mean_deltas": {k.upper(): float(v) for k, v in mean_deltas.items()},
        }

    kg = {k.upper(): str(v).strip() for k, v in _load_hf_json("kg_sentences.json").items()}
    return decoders, kg


def _top_genes(vec, genes: list[str], k: int = 1000) -> str:
    import numpy as np

    ranked = [genes[i] for i in np.argsort(vec)[::-1] if vec[i] > 0]
    return " ".join(ranked[:k])


def _build_prompt(genes: list[str], cur_expr, baseline, pert_text: str) -> str:
    prompt = (
        f"{PREAMBLE}\n\n{pert_text}\n\n"
        f"Source: {_top_genes(cur_expr, genes)}\n\n"
        f"Mean Global prediction: {_top_genes(baseline, genes)}\n"
        "Target: "
    )
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def _format_pert(drugs: list[dict], cytokines: list[str], kg: dict[str, str]) -> str:
    blocks = []
    for d in drugs:
        blocks.append(
            f"Drug name: {d['name']}\n"
            f"Drug SMILES: {d['smiles']}\n"
            f"Concentration: {d['concentration']}"
        )
    for g in cytokines:
        gu = g.upper()
        if gu in kg:
            blocks.append(f"{gu}: {kg[gu]}")
    return "\n\n".join(blocks)


def _decode_residual(text: str, gene_to_idx: dict[str, int], ref_baseline, decoder):
    import numpy as np
    import torch

    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    residual = np.zeros_like(ref_baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(ref_baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual[idxs] = deltas.cpu().numpy().flatten()
    return residual, len(up), len(down)


def _mean_sd_t(vals: list[float]):
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(vals) / n
    if n < 2:
        return m, 0.0, 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(max(var, 0.0))
    tstat = (m / (sd / math.sqrt(n))) if sd > 1e-12 else 0.0
    return m, sd, tstat


def _summarize_tahoe_records(records: list[dict], arm_specs: list[tuple[str, str, list[tuple[str, str]]]]) -> list[dict]:
    by_key: dict[tuple[str, str, str], list[dict]] = {}
    for rec in records:
        by_key.setdefault((rec["arm"], rec["cell_line"], rec["label"]), []).append(rec)

    summary = []
    for arm_name, line_key, conds in arm_specs:
        for label, _ in conds:
            grp = by_key[(arm_name, line_key, label)]
            by_cell: dict[int, list[dict]] = {}
            for r in grp:
                by_cell.setdefault(r["cell_idx"], []).append(r)

            n_obs = len(grp)
            n_cells = len(by_cell)
            trunc_pct = 100.0 * sum(1 for r in grp if r["truncated"]) / n_obs
            mean_toks = sum(r["gen_tokens"] for r in grp) / n_obs
            imm_mean = sum(r["immune_score"] for r in grp) / n_obs
            ppp_mean = sum(r["genes"].get("PPP1R15A", 0.0) for r in grp) / n_obs
            hspa_mean = sum(r["genes"].get("HSPA5", 0.0) for r in grp) / n_obs
            b2m_res_cell = [
                sum(r["residuals"].get("B2M", 0.0) for r in rs) / len(rs)
                for rs in by_cell.values()
            ]
            b2m_res_mean = sum(b2m_res_cell) / len(b2m_res_cell)
            b2m_res_pct = 100.0 * sum(1 for v in b2m_res_cell if v > 0.05) / len(b2m_res_cell)

            row = {
                "arm": arm_name,
                "cell_line": line_key,
                "label": label,
                "n_cells": n_cells,
                "n_obs": n_obs,
                "mean_gen_tokens": round(mean_toks, 1),
                "truncation_pct": round(trunc_pct, 1),
                "immune_score": round(imm_mean, 5),
                "stress_flagged": (ppp_mean > STRESS_LFC_THRESHOLD) or (hspa_mean > STRESS_LFC_THRESHOLD),
                "PPP1R15A_mean": round(ppp_mean, 5),
                "HSPA5_mean": round(hspa_mean, 5),
                "B2M_resid_mean": round(b2m_res_mean, 5),
                "B2M_pct_resid_gt_0.05": round(b2m_res_pct, 1),
            }
            for g in TAHOE_IMMUNE_GENES:
                cell_means = [
                    sum(r["genes"].get(g, 0.0) for r in rs) / len(rs)
                    for rs in by_cell.values()
                ]
                m, sd, ts = _mean_sd_t(cell_means)
                pct = 100.0 * sum(1 for v in cell_means if v > 0.05) / len(cell_means)
                row[f"{g}_mean"] = round(m, 5)
                row[f"{g}_sd"] = round(sd, 5)
                row[f"{g}_pct_gt_0.05"] = round(pct, 1)
                row[f"{g}_tstat"] = round(ts, 3)
            summary.append(row)
    return summary


def _persist_json(filename: str, payload: dict) -> str:
    out_dir = Path(VOL_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    hf_cache.commit()
    print(f"[PERSISTED] {out_path}", flush=True)
    return str(out_path)


@app.function(
    image=vllm_image,
    gpu="A100",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=7200,
)
def run_overnight_suite(
    tumor_controls: dict,
    cd8_controls: dict,
    seeds_3: list[int],
    seeds_coev: list[int],
) -> dict:
    import numpy as np
    import torch
    from vllm import LLM, SamplingParams

    suite_t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Overnight Iteration 12 Suite starting on {gpu_name} ===", flush=True)

    # 1. Verify all SMILES live via PubChem inside container
    smiles_map = _fetch_pubchem_smiles(COMPOUND_SPECS)
    print("PubChem SMILES verified:", list(smiles_map.keys()), flush=True)

    # 2. Load both decoders + KG once
    decoders, kg = _load_decoders_and_kg()
    tahoe_dec = decoders["tahoe"]["decoder"]
    tahoe_md = decoders["tahoe"]["mean_deltas"]
    dong_dec = decoders["dong"]["decoder"]
    dong_md = decoders["dong"]["mean_deltas"]

    # 3. Load vLLM once with 12288 context window (supports both 4096 and 8192 generation)
    llm = None
    backend = None
    last_err = None
    t_load = time.time()
    for impl in ("auto", "transformers"):
        try:
            kwargs = dict(
                model=MODEL_ID,
                dtype="bfloat16",
                max_model_len=12288,
                gpu_memory_utilization=0.90,
                enable_prefix_caching=True,
            )
            if impl == "transformers":
                kwargs["model_impl"] = "transformers"
            llm = LLM(**kwargs)
            backend = f"vllm ({impl}, max_model_len=12288, prefix_caching=True)"
            break
        except Exception as exc:
            last_err = f"{impl}: {exc}"
    if llm is None:
        raise RuntimeError(f"Failed to load vLLM: {last_err}")
    load_sec = round(time.time() - t_load, 2)
    print(f"Loaded {backend} in {load_sec}s", flush=True)

    # Pre-prep all tumor PB20 controls with strict >= 2000 expressed-gene assertion
    prepped_tumors = {}
    for line_key, cdata in tumor_controls.items():
        genes = [g.upper() for g in cdata["genes"]]
        g2i = {g: i for i, g in enumerate(genes)}
        mean_vec = np.array([tahoe_md.get(g, 0.0) for g in genes], dtype=np.float32)
        ctrls, bases, srcs, means = [], [], [], []
        for cell in cdata["cells"][:10]:
            c = np.array(cell["expression"], dtype=np.float32)
            nz = int((c > 0).sum())
            assert nz >= 2000, f"{line_key} control too sparse ({nz} nz genes)!"
            b = np.maximum(0.0, c + mean_vec)
            ctrls.append(c)
            bases.append(b)
            srcs.append(_top_genes(c, genes))
            means.append(_top_genes(b, genes))
        prepped_tumors[line_key] = {
            "genes": genes,
            "g2i": g2i,
            "mean_vec": mean_vec,
            "ctrls": ctrls,
            "bases": bases,
            "srcs": srcs,
            "means": means,
        }

    # Pre-prep PBMC3k CD8+ T-cell pseudobulks
    t_genes = [g.upper() for g in cd8_controls["genes"]]
    t_g2i = {g: i for i, g in enumerate(t_genes)}
    t_mean_vec = np.array([dong_md.get(g, 0.0) for g in t_genes], dtype=np.float32)
    t_ctrls, t_bases, t_srcs, t_means = [], [], [], []
    for cell in cd8_controls["cells"][:10]:
        c = np.array(cell["expression"], dtype=np.float32)
        b = np.maximum(0.0, c + t_mean_vec)
        t_ctrls.append(c)
        t_bases.append(b)
        t_srcs.append(_top_genes(c, t_genes))
        t_means.append(_top_genes(b, t_genes))

    manifest = {
        "suite": "overnight_iteration12_suite",
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "backend": backend,
        "load_sec": load_sec,
        "smiles": smiles_map,
        "stages": {},
    }
    _persist_json("manifest.json", manifest)

    def drug_dict(name: str, conc: str) -> dict:
        return {"name": name, "smiles": smiles_map[name], "concentration": conc}

    # =========================================================================
    # STAGE A: Direct CD8+ T-Cell Drug Safety & Potentiation Screen (360 jobs)
    # =========================================================================
    t_a = time.time()
    print("\n=== STAGE A: Direct CD8+ T-Cell Drug Safety (360 jobs, dong, 4096 tok) ===", flush=True)
    stage_a_conditions = [
        ("Stim_IFNG+TNF", _format_pert([], ["IFNG", "TNF"], kg)),
        ("Trametinib_0.25uM", _format_pert([drug_dict("Trametinib", "0.25 uM")], [], kg)),
        ("Trametinib_0.25uM+Stim", _format_pert([drug_dict("Trametinib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Binimetinib_0.25uM", _format_pert([drug_dict("Binimetinib", "0.25 uM")], [], kg)),
        ("Binimetinib_0.25uM+Stim", _format_pert([drug_dict("Binimetinib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Afatinib_0.25uM+Stim", _format_pert([drug_dict("Afatinib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Dabrafenib_0.25uM+Stim", _format_pert([drug_dict("Dabrafenib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Abemaciclib_0.5uM+Stim", _format_pert([drug_dict("Abemaciclib", "0.5 uM")], ["IFNG", "TNF"], kg)),
        ("Palbociclib_0.5uM+Stim", _format_pert([drug_dict("Palbociclib", "0.5 uM")], ["IFNG", "TNF"], kg)),
        ("Ipatasertib_0.25uM+Stim", _format_pert([drug_dict("Ipatasertib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("9-ING-41_0.25uM+Stim", _format_pert([drug_dict("9-ING-41", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Panobinostat_0.5uM+Stim", _format_pert([drug_dict("Panobinostat", "0.5 uM")], ["IFNG", "TNF"], kg)),
    ]

    a_jobs, a_prompts, a_sparams = [], [], []
    for cond_label, pert_text in stage_a_conditions:
        for ci in range(len(t_ctrls)):
            up = (
                f"{PREAMBLE}\n\n{pert_text}\n\n"
                f"Source: {t_srcs[ci]}\n\n"
                f"Mean Global prediction: {t_means[ci]}\n"
                "Target: "
            )
            fp = f"<bos><|turn>user\n{up}<turn|>\n<|turn>model\n"
            for sd in seeds_3:
                a_jobs.append((cond_label, ci, sd))
                a_prompts.append(fp)
                a_sparams.append(
                    SamplingParams(temperature=0.7, max_tokens=4096, seed=sd, stop=["<turn|>"])
                )

    a_outs = llm.generate(a_prompts, a_sparams)
    a_records = []
    for (cond_label, ci, sd), out in zip(a_jobs, a_outs):
        comp = out.outputs[0]
        text = comp.text.strip()
        gen_toks = len(comp.token_ids)
        trunc = (comp.finish_reason == "length") or (gen_toks >= 4096)
        resid, n_up, n_down = _decode_residual(text, t_g2i, t_bases[ci], dong_dec)
        lfc = (t_bases[ci] + resid) - t_ctrls[ci]
        gvals = {g: round(float(lfc[t_g2i[g]]), 5) for g in DONG_SAFETY_TRACK_GENES if g in t_g2i}
        eff_sum = sum(gvals.get(g, 0.0) for g in DONG_EFFECTOR_GENES)
        exh_sum = sum(gvals.get(g, 0.0) for g in DONG_EXHAUSTION_GENES)
        mem_sum = sum(gvals.get(g, 0.0) for g in DONG_MEMORY_ACT_GENES)
        ratio = eff_sum / max(0.25, exh_sum)
        a_records.append({
            "condition": cond_label,
            "cell_idx": ci,
            "seed": sd,
            "gen_tokens": gen_toks,
            "truncated": trunc,
            "n_up": n_up,
            "n_down": n_down,
            "eff_sum": round(eff_sum, 5),
            "exh_sum": round(exh_sum, 5),
            "mem_sum": round(mem_sum, 5),
            "eff_exh_ratio": round(ratio, 4),
            "genes": gvals,
        })

    a_summary = []
    for cond_label, _ in stage_a_conditions:
        grp = [r for r in a_records if r["condition"] == cond_label]
        n = len(grp)
        eff_m = sum(r["eff_sum"] for r in grp) / n
        exh_m = sum(r["exh_sum"] for r in grp) / n
        mem_m = sum(r["mem_sum"] for r in grp) / n
        rat_vals = sorted(r["eff_exh_ratio"] for r in grp)
        rat_med = 0.5 * (rat_vals[n // 2 - 1] + rat_vals[n // 2]) if n % 2 == 0 else rat_vals[n // 2]
        rom = eff_m / max(0.25, exh_m)
        row = {
            "condition": cond_label,
            "n_obs": n,
            "mean_gen_tokens": round(sum(r["gen_tokens"] for r in grp) / n, 1),
            "truncation_pct": round(100.0 * sum(1 for r in grp if r["truncated"]) / n, 1),
            "eff_sum_mean": round(eff_m, 5),
            "exh_sum_mean": round(exh_m, 5),
            "mem_sum_mean": round(mem_m, 5),
            "eff_exh_ratio_mean": round(sum(rat_vals) / n, 4),
            "eff_exh_ratio_median": round(rat_med, 4),
            "eff_exh_ratio_of_means": round(rom, 4),
            "IFNG_mean": round(sum(r["genes"].get("IFNG", 0.0) for r in grp) / n, 5),
            "TNF_mean": round(sum(r["genes"].get("TNF", 0.0) for r in grp) / n, 5),
            "GZMB_mean": round(sum(r["genes"].get("GZMB", 0.0) for r in grp) / n, 5),
            "PRF1_mean": round(sum(r["genes"].get("PRF1", 0.0) for r in grp) / n, 5),
            "PDCD1_mean": round(sum(r["genes"].get("PDCD1", 0.0) for r in grp) / n, 5),
            "LAG3_mean": round(sum(r["genes"].get("LAG3", 0.0) for r in grp) / n, 5),
            "TOX_mean": round(sum(r["genes"].get("TOX", 0.0) for r in grp) / n, 5),
            "TCF7_mean": round(sum(r["genes"].get("TCF7", 0.0) for r in grp) / n, 5),
            "PPP1R15A_mean": round(sum(r["genes"].get("PPP1R15A", 0.0) for r in grp) / n, 5),
            "CASP3_mean": round(sum(r["genes"].get("CASP3", 0.0) for r in grp) / n, 5),
        }
        a_summary.append(row)

    stage_a_payload = {
        "stage": "A_direct_tcell_drug_safety",
        "model_id": MODEL_ID,
        "decoder": "dong",
        "max_new_tokens": 4096,
        "n_jobs": len(a_records),
        "runtime_sec": round(time.time() - t_a, 2),
        "summary": a_summary,
        "records": a_records,
    }
    _persist_json("stageA_direct_tcell_safety.json", stage_a_payload)
    manifest["stages"]["A_direct_tcell_drug_safety"] = {
        "status": "DONE",
        "n_jobs": len(a_records),
        "runtime_sec": stage_a_payload["runtime_sec"],
        "file": "overnight_iter12/stageA_direct_tcell_safety.json",
    }
    _persist_json("manifest.json", manifest)

    # =========================================================================
    # STAGE B: Round 11 — 9-Line / 7-Organ Pan-Cancer Expansion (420 jobs, PB20)
    # =========================================================================
    t_b = time.time()
    print("\n=== STAGE B: Round 11 New Organ Lineages (HS-578T, SNU-423, KATO III; 420 jobs) ===", flush=True)
    b_arm_specs = [
        ("HS578T_PB20_4096", "HS578T", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Binimetinib_0.5uM", _format_pert([drug_dict("Binimetinib", "0.5 uM")], [], kg)),
            ("Trametinib_0.5uM", _format_pert([drug_dict("Trametinib", "0.5 uM")], [], kg)),
            ("Afatinib_0.5uM", _format_pert([drug_dict("Afatinib", "0.5 uM")], [], kg)),
            ("Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
        ("SNU423_PB20_4096", "SNU423", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Binimetinib_0.5uM", _format_pert([drug_dict("Binimetinib", "0.5 uM")], [], kg)),
            ("Trametinib_0.5uM", _format_pert([drug_dict("Trametinib", "0.5 uM")], [], kg)),
            ("Afatinib_0.5uM", _format_pert([drug_dict("Afatinib", "0.5 uM")], [], kg)),
            ("Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
        ("KATOIII_PB20_4096", "KATOIII", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Binimetinib_0.5uM", _format_pert([drug_dict("Binimetinib", "0.5 uM")], [], kg)),
            ("Trametinib_0.5uM", _format_pert([drug_dict("Trametinib", "0.5 uM")], [], kg)),
            ("Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
    ]

    b_jobs, b_prompts, b_sparams = [], [], []
    for arm_name, line_key, conds in b_arm_specs:
        lc = prepped_tumors[line_key]
        for label, pert_text in conds:
            for ci in range(len(lc["ctrls"])):
                up = (
                    f"{PREAMBLE}\n\n{pert_text}\n\n"
                    f"Source: {lc['srcs'][ci]}\n\n"
                    f"Mean Global prediction: {lc['means'][ci]}\n"
                    "Target: "
                )
                fp = f"<bos><|turn>user\n{up}<turn|>\n<|turn>model\n"
                for sd in seeds_3:
                    b_jobs.append((arm_name, line_key, label, ci, sd))
                    b_prompts.append(fp)
                    b_sparams.append(
                        SamplingParams(temperature=0.7, max_tokens=4096, seed=sd, stop=["<turn|>"])
                    )

    b_outs = llm.generate(b_prompts, b_sparams)
    b_records = []
    for (arm_name, line_key, label, ci, sd), out in zip(b_jobs, b_outs):
        comp = out.outputs[0]
        text = comp.text.strip()
        gen_toks = len(comp.token_ids)
        trunc = (comp.finish_reason == "length") or (gen_toks >= 4096)
        lc = prepped_tumors[line_key]
        resid, _, _ = _decode_residual(text, lc["g2i"], lc["bases"][ci], tahoe_dec)
        lfc = (lc["bases"][ci] + resid) - lc["ctrls"][ci]
        g2i = lc["g2i"]
        gvals = {g: round(float(lfc[g2i[g]]), 5) for g in TAHOE_TRACK_GENES if g in g2i}
        rvals = {g: round(float(resid[g2i[g]]), 5) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "CD274") if g in g2i}
        mhc = sum(gvals.get(g, 0.0) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB"))
        imm = round(mhc - max(0.0, gvals.get("CD274", 0.0)), 5)
        b_records.append({
            "arm": arm_name,
            "cell_line": line_key,
            "label": label,
            "cell_idx": ci,
            "seed": sd,
            "gen_tokens": gen_toks,
            "truncated": trunc,
            "immune_score": imm,
            "genes": gvals,
            "residuals": rvals,
        })

    b_summary = _summarize_tahoe_records(b_records, b_arm_specs)
    stage_b_payload = {
        "stage": "B_round11_new_organs_pb20",
        "model_id": MODEL_ID,
        "decoder": "tahoe",
        "pseudobulk_size": 20,
        "max_new_tokens": 4096,
        "n_jobs": len(b_records),
        "runtime_sec": round(time.time() - t_b, 2),
        "summary": b_summary,
        "records": b_records,
    }
    _persist_json("stageB_round11_new_organs.json", stage_b_payload)
    manifest["stages"]["B_round11_new_organs_pb20"] = {
        "status": "DONE",
        "n_jobs": len(b_records),
        "runtime_sec": stage_b_payload["runtime_sec"],
        "file": "overnight_iter12/stageB_round11_new_organs.json",
    }
    _persist_json("manifest.json", manifest)

    # =========================================================================
    # STAGE C: Track 3 v4 — PB20 Pan-Cancer Co-Evolution Re-Validation (360 gens)
    # =========================================================================
    t_c = time.time()
    print("\n=== STAGE C: Track 3 v4 PB20 Co-Evolution (LOX-IMVI & Hs 766T; 360 gens) ===", flush=True)
    coev_arms = [
        {"label": "LOX_IMVI_Untreated", "cell_line": "LOX_IMVI", "drugs": []},
        {"label": "LOX_IMVI_Binimetinib_0.25uM", "cell_line": "LOX_IMVI", "drugs": [drug_dict("Binimetinib", "0.25 uM")]},
        {"label": "LOX_IMVI_Trametinib_0.25uM", "cell_line": "LOX_IMVI", "drugs": [drug_dict("Trametinib", "0.25 uM")]},
        {"label": "LOX_IMVI_Dabrafenib_0.25uM", "cell_line": "LOX_IMVI", "drugs": [drug_dict("Dabrafenib", "0.25 uM")]},
        {"label": "Hs766T_Untreated", "cell_line": "Hs766T", "drugs": []},
        {"label": "Hs766T_Binimetinib_0.25uM", "cell_line": "Hs766T", "drugs": [drug_dict("Binimetinib", "0.25 uM")]},
    ]
    n_pairs = 5
    n_turns = 3
    trajs = []
    for arm in coev_arms:
        line = arm["cell_line"]
        for pi in range(n_pairs):
            for sd in seeds_coev:
                x0 = prepped_tumors[line]["ctrls"][pi].copy()
                y0 = t_ctrls[pi].copy()
                trajs.append({
                    "arm": arm["label"],
                    "cell_line": line,
                    "drugs": arm["drugs"],
                    "pair_idx": pi,
                    "seed": sd,
                    "x0": x0,
                    "x_cur": x0.copy(),
                    "y0": y0,
                    "y_cur": y0.copy(),
                    "last_tumor_immune_score": 0.0,
                    "last_tumor_cd274": 0.0,
                    "last_tumor_lfc": {},
                    "last_tcell_eff": 0.0,
                    "last_tcell_exh": 0.0,
                    "last_tcell_lfc": {},
                    "history": [],
                })

    for turn in range(1, n_turns + 1):
        tumor_prompts, tumor_sparams, tumor_signals = [], [], []
        for tr in trajs:
            tinfo = prepped_tumors[tr["cell_line"]]
            if turn == 1:
                cyts = ["IFNG"]
            else:
                eff = tr["last_tcell_eff"]
                exh = max(0.25, tr["last_tcell_exh"])
                eff_exh_ratio = eff / exh
                cyts = []
                if tr["last_tumor_immune_score"] >= 0.02 and tr["last_tumor_cd274"] < 0.05 and eff_exh_ratio >= 3.0:
                    cyts.append("IFNG")
                    if eff_exh_ratio >= 5.0 or tr["last_tcell_lfc"].get("GZMB", 0.0) > 0.30:
                        cyts.append("TNF")

            if not tr["drugs"] and not cyts:
                tumor_signals.append([])
                tumor_prompts.append(None)
                tumor_sparams.append(None)
            else:
                pert_text = _format_pert(tr["drugs"], cyts, kg)
                prompt_base = np.maximum(0.0, tr["x_cur"] + tinfo["mean_vec"]) if turn == 1 else tr["x_cur"]
                tumor_signals.append(cyts)
                tumor_prompts.append(_build_prompt(tinfo["genes"], tr["x_cur"], prompt_base, pert_text))
                tumor_sparams.append(
                    SamplingParams(temperature=0.7, max_tokens=4096, seed=tr["seed"] + turn * 1000, stop=["<turn|>"])
                )

        active_idx = [i for i, p in enumerate(tumor_prompts) if p is not None]
        tumor_outs_map = {}
        if active_idx:
            outs = llm.generate([tumor_prompts[i] for i in active_idx], [tumor_sparams[i] for i in active_idx])
            for idx, out in zip(active_idx, outs):
                tumor_outs_map[idx] = out

        turn_tumor_recs = []
        for i, tr in enumerate(trajs):
            tinfo = prepped_tumors[tr["cell_line"]]
            if i in tumor_outs_map:
                comp = tumor_outs_map[i].outputs[0]
                text = comp.text.strip()
                gen_toks = len(comp.token_ids)
                ref_base = np.maximum(0.0, tr["x_cur"] + tinfo["mean_vec"]) if turn == 1 else tr["x_cur"]
                residual, _, _ = _decode_residual(text, tinfo["g2i"], ref_base, tahoe_dec)
                tr["x_cur"] = np.maximum(0.0, ref_base + residual) if turn == 1 else np.maximum(0.0, tr["x_cur"] + 0.5 * residual)
                trunc = (comp.finish_reason == "length") or (gen_toks >= 4096)
            else:
                gen_toks, trunc = 0, False

            cum_lfc = tr["x_cur"] - tr["x0"]
            tracked = {g: round(float(cum_lfc[tinfo["g2i"][g]]), 5) for g in COEV_TUMOR_TRACK_GENES if g in tinfo["g2i"]}
            mhc_gain = sum(tracked.get(g, 0.0) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB"))
            cd274 = tracked.get("CD274", 0.0)
            imm = round(mhc_gain - max(0.0, cd274), 5)
            tr["last_tumor_lfc"] = tracked
            tr["last_tumor_immune_score"] = imm
            tr["last_tumor_cd274"] = cd274
            turn_tumor_recs.append({
                "signals_in": tumor_signals[i],
                "gen_tokens": gen_toks,
                "truncated": trunc,
                "immune_score": imm,
                "tracked_lfc": tracked,
            })

        tcell_prompts, tcell_sparams, tcell_signals = [], [], []
        for tr in trajs:
            tlfc = tr["last_tumor_lfc"]
            sec_hits = sorted(
                [(tlfc.get(g, 0.0), g) for g in COEV_TUMOR_SECRETED_LIGANDS if tlfc.get(g, 0.0) > 0.05],
                reverse=True,
            )
            cyts_to_t = [g for _, g in sec_hits[:2]]
            if tr["last_tumor_immune_score"] >= 0.08 and tr["last_tumor_cd274"] < 0.05:
                for c in ("IL2", "IFNG"):
                    if c not in cyts_to_t:
                        cyts_to_t.append(c)
            elif tr["last_tumor_immune_score"] < 0.02 or tr["last_tumor_cd274"] >= 0.05:
                for c in ("TGFB1", "IL10"):
                    if c not in cyts_to_t:
                        cyts_to_t.append(c)
            elif not cyts_to_t:
                cyts_to_t.append("IL2")

            pert_text = _format_pert([], cyts_to_t, kg)
            prompt_base = np.maximum(0.0, tr["y_cur"] + t_mean_vec) if turn == 1 else tr["y_cur"]
            tcell_signals.append(cyts_to_t)
            tcell_prompts.append(_build_prompt(t_genes, tr["y_cur"], prompt_base, pert_text))
            tcell_sparams.append(
                SamplingParams(temperature=0.7, max_tokens=4096, seed=tr["seed"] + turn * 2000, stop=["<turn|>"])
            )

        tcell_outs = llm.generate(tcell_prompts, tcell_sparams)
        for i, (tr, out) in enumerate(zip(trajs, tcell_outs)):
            comp = out.outputs[0]
            text = comp.text.strip()
            gen_toks = len(comp.token_ids)
            ref_base = np.maximum(0.0, tr["y_cur"] + t_mean_vec) if turn == 1 else tr["y_cur"]
            residual, _, _ = _decode_residual(text, t_g2i, ref_base, dong_dec)
            tr["y_cur"] = np.maximum(0.0, ref_base + residual) if turn == 1 else np.maximum(0.0, tr["y_cur"] + 0.5 * residual)
            trunc = (comp.finish_reason == "length") or (gen_toks >= 4096)

            cum_tlfc = tr["y_cur"] - tr["y0"]
            t_tracked = {g: round(float(cum_tlfc[t_g2i[g]]), 5) for g in COEV_TCELL_TRACK_GENES if g in t_g2i}
            eff = round(sum(t_tracked.get(g, 0.0) for g in COEV_TCELL_EFFECTOR_GENES), 5)
            exh = round(sum(t_tracked.get(g, 0.0) for g in COEV_TCELL_EXHAUSTION_GENES), 5)
            ratio = round(eff / max(0.25, exh), 4)
            tr["last_tcell_lfc"] = t_tracked
            tr["last_tcell_eff"] = eff
            tr["last_tcell_exh"] = exh
            tr["history"].append({
                "turn": turn,
                "tumor": turn_tumor_recs[i],
                "tcell": {
                    "signals_in": tcell_signals[i],
                    "gen_tokens": gen_toks,
                    "truncated": trunc,
                    "effector_score": eff,
                    "exhaustion_score": exh,
                    "eff_exh_ratio": ratio,
                    "tracked_lfc": t_tracked,
                },
            })

    c_summary = []
    for arm in coev_arms:
        arm_trajs = [tr for tr in trajs if tr["arm"] == arm["label"]]
        for turn in range(1, n_turns + 1):
            t_entries = [tr["history"][turn - 1] for tr in arm_trajs]
            n = len(t_entries)
            tum_scores = [e["tumor"]["immune_score"] for e in t_entries]
            tum_ppp = [e["tumor"]["tracked_lfc"].get("PPP1R15A", 0.0) for e in t_entries]
            tum_b2m = [e["tumor"]["tracked_lfc"].get("B2M", 0.0) for e in t_entries]
            effs = [e["tcell"]["effector_score"] for e in t_entries]
            exhs = [e["tcell"]["exhaustion_score"] for e in t_entries]
            rats = sorted(e["tcell"]["eff_exh_ratio"] for e in t_entries)
            rat_med = 0.5 * (rats[n // 2 - 1] + rats[n // 2]) if n % 2 == 0 else rats[n // 2]
            eff_m = sum(effs) / n
            exh_m = sum(exhs) / n
            c_summary.append({
                "arm": arm["label"],
                "cell_line": arm["cell_line"],
                "turn": turn,
                "n_pairs": n,
                "tumor_immune_score": round(sum(tum_scores) / n, 5),
                "tumor_B2M": round(sum(tum_b2m) / n, 5),
                "tumor_PPP1R15A": round(sum(tum_ppp) / n, 5),
                "tumor_trunc_pct": round(100.0 * sum(1 for e in t_entries if e["tumor"]["truncated"]) / n, 1),
                "tcell_effector_score": round(eff_m, 5),
                "tcell_exhaustion_score": round(exh_m, 5),
                "eff_exh_ratio_mean": round(sum(rats) / n, 4),
                "eff_exh_ratio_median": round(rat_med, 4),
                "eff_exh_ratio_of_means": round(eff_m / max(0.25, exh_m), 4),
                "tcell_trunc_pct": round(100.0 * sum(1 for e in t_entries if e["tcell"]["truncated"]) / n, 1),
                "engaged_pct": round(100.0 * sum(1 for e in t_entries if "IFNG" in e["tcell"]["signals_in"]) / n, 1),
                "escape_pct": round(100.0 * sum(1 for e in t_entries if "TGFB1" in e["tcell"]["signals_in"] and "IL10" in e["tcell"]["signals_in"]) / n, 1),
                "reinforced_pct": round(100.0 * sum(1 for e in t_entries if "TNF" in e["tumor"]["signals_in"]) / n, 1),
            })

    c_trajs_clean = [
        {
            "arm": tr["arm"],
            "cell_line": tr["cell_line"],
            "pair_idx": tr["pair_idx"],
            "seed": tr["seed"],
            "history": tr["history"],
        }
        for tr in trajs
    ]
    stage_c_payload = {
        "stage": "C_track3_v4_pb20_coevolution",
        "model_id": MODEL_ID,
        "pseudobulk_size": 20,
        "max_new_tokens": 4096,
        "n_jobs": len(trajs) * n_turns * 2,
        "runtime_sec": round(time.time() - t_c, 2),
        "summary": c_summary,
        "trajectories": c_trajs_clean,
    }
    _persist_json("stageC_track3_v4_pb20_coevolution.json", stage_c_payload)
    manifest["stages"]["C_track3_v4_pb20_coevolution"] = {
        "status": "DONE",
        "n_jobs": stage_c_payload["n_jobs"],
        "runtime_sec": stage_c_payload["runtime_sec"],
        "file": "overnight_iter12/stageC_track3_v4_pb20_coevolution.json",
    }
    _persist_json("manifest.json", manifest)

    # =========================================================================
    # STAGE D: Round 12 — Stop-Token & 8192-Token Truncation Audit (240 jobs)
    # =========================================================================
    t_d = time.time()
    print("\n=== STAGE D: Round 12 Stop-Token & 8192-Token Audit (240 jobs, PB20) ===", flush=True)
    d_arm_specs = [
        ("COLO205_PB20_8192", "COLO205", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
        ("HT29_PB20_8192", "HT29", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
        ("Hs766T_PB20_8192", "Hs766T", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
        ("LOX_IMVI_PB20_8192", "LOX_IMVI", [
            ("IFNG_alone", _format_pert([], ["IFNG"], kg)),
            ("Combo_Trametinib+IFNG", _format_pert([drug_dict("Trametinib", "0.5 uM")], ["IFNG"], kg)),
        ]),
    ]

    d_jobs, d_prompts, d_sparams = [], [], []
    for arm_name, line_key, conds in d_arm_specs:
        lc = prepped_tumors[line_key]
        for label, pert_text in conds:
            for ci in range(len(lc["ctrls"])):
                up = (
                    f"{PREAMBLE}\n\n{pert_text}\n\n"
                    f"Source: {lc['srcs'][ci]}\n\n"
                    f"Mean Global prediction: {lc['means'][ci]}\n"
                    "Target: "
                )
                fp = f"<bos><|turn>user\n{up}<turn|>\n<|turn>model\n"
                for sd in seeds_3:
                    d_jobs.append((arm_name, line_key, label, ci, sd))
                    d_prompts.append(fp)
                    d_sparams.append(
                        SamplingParams(temperature=0.7, max_tokens=8192, seed=sd, stop=["<turn|>"])
                    )

    d_outs = llm.generate(d_prompts, d_sparams)
    d_records = []
    for (arm_name, line_key, label, ci, sd), out in zip(d_jobs, d_outs):
        comp = out.outputs[0]
        text = comp.text.strip()
        gen_toks = len(comp.token_ids)
        trunc = (comp.finish_reason == "length") or (gen_toks >= 8192)
        lc = prepped_tumors[line_key]
        resid, _, _ = _decode_residual(text, lc["g2i"], lc["bases"][ci], tahoe_dec)
        lfc = (lc["bases"][ci] + resid) - lc["ctrls"][ci]
        g2i = lc["g2i"]
        gvals = {g: round(float(lfc[g2i[g]]), 5) for g in TAHOE_TRACK_GENES if g in g2i}
        rvals = {g: round(float(resid[g2i[g]]), 5) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "CD274") if g in g2i}
        mhc = sum(gvals.get(g, 0.0) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB"))
        imm = round(mhc - max(0.0, gvals.get("CD274", 0.0)), 5)
        d_records.append({
            "arm": arm_name,
            "cell_line": line_key,
            "label": label,
            "cell_idx": ci,
            "seed": sd,
            "gen_tokens": gen_toks,
            "truncated": trunc,
            "immune_score": imm,
            "genes": gvals,
            "residuals": rvals,
        })

    d_summary = _summarize_tahoe_records(d_records, d_arm_specs)
    stage_d_payload = {
        "stage": "D_round12_8192tok_audit",
        "model_id": MODEL_ID,
        "decoder": "tahoe",
        "pseudobulk_size": 20,
        "max_new_tokens": 8192,
        "n_jobs": len(d_records),
        "runtime_sec": round(time.time() - t_d, 2),
        "summary": d_summary,
        "records": d_records,
    }
    _persist_json("stageD_round12_8192tok_audit.json", stage_d_payload)
    manifest["stages"]["D_round12_8192tok_audit"] = {
        "status": "DONE",
        "n_jobs": len(d_records),
        "runtime_sec": stage_d_payload["runtime_sec"],
        "file": "overnight_iter12/stageD_round12_8192tok_audit.json",
    }
    manifest["total_runtime_sec"] = round(time.time() - suite_t0, 2)
    manifest["status"] = "ALL_4_STAGES_COMPLETE"
    _persist_json("manifest.json", manifest)
    print(f"=== ALL 4 OVERNIGHT STAGES COMPLETE in {manifest['total_runtime_sec']}s ===", flush=True)
    return manifest


@app.local_entrypoint()
def main(detach_only: bool = True):
    repo_root = Path(__file__).resolve().parent.parent
    cdir = repo_root / "experiments" / "tahoe_drug_screen" / "controls"
    tpath = repo_root / "experiments" / "tumor_tcell_interaction" / "controls" / "cd8_tcell_controls.json"

    line_files = {
        "HS578T": "hs_578t_controls.json",
        "SNU423": "snu_423_controls.json",
        "KATOIII": "kato_iii_controls.json",
        "COLO205": "colo205_controls.json",
        "HT29": "ht29_controls.json",
        "Hs766T": "hs_766t_controls.json",
        "LOX_IMVI": "loximvi_controls.json",
    }
    tumor_controls = {}
    for k, fn in line_files.items():
        d = json.loads((cdir / fn).read_text(encoding="utf-8"))
        nz0 = sum(1 for x in d["cells"][0]["expression"] if x > 0)
        assert nz0 >= 2000, f"{fn} is too sparse ({nz0} nz)!"
        tumor_controls[k] = d

    cd8_controls = json.loads(tpath.read_text(encoding="utf-8"))
    seeds_3 = [101, 202, 303]
    seeds_coev = [101, 202]

    print(
        f"Spawning detached 4-stage overnight Modal A100 suite "
        f"(1,380 total gens across {len(tumor_controls)} PB20 tumor lines + PBMC3k CD8+ T cells)..."
    )
    call = run_overnight_suite.spawn(tumor_controls, cd8_controls, seeds_3, seeds_coev)
    print(f"DETACHED_CALL_ID: {call.object_id}")
    print("VOLUME_PREFIX: cellgemma-hf-cache:overnight_iter12/")
    print("FILES:")
    print("  - overnight_iter12/manifest.json")
    print("  - overnight_iter12/stageA_direct_tcell_safety.json")
    print("  - overnight_iter12/stageB_round11_new_organs.json")
    print("  - overnight_iter12/stageC_track3_v4_pb20_coevolution.json")
    print("  - overnight_iter12/stageD_round12_8192tok_audit.json")
    if not detach_only:
        res = call.get()
        print("COMPLETED:", json.dumps(res, indent=2))

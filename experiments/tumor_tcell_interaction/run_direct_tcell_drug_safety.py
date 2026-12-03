"""Track 3 — Direct CD8+ T-Cell Drug Safety & Potentiation Screen (dong decoder).

Tests whether lead tumor-sensitizing drugs directly preserve, potentiate, or impair
human CD8+ T-cell effector vs. exhaustion programs when applied directly to T cells
(testing Ebert et al. 2016 MEKi T-cell protection and Goel 2017 / Deng 2018 CDK4/6i
T-cell potentiation vs. Panobinostat HDACi negative control).

300 total generations (10 conditions x 10 CD8+ T-cell pseudobulks x 3 seeds)
at max_new_tokens=4096 in native bfloat16 (vLLM).
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import modal

APP_NAME = "cellgemma-research-direct-tcell-drug-safety"
MODEL_ID = "google/cellgemma-e4b"

hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

COMPOUNDS = [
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

EFFECTOR_GENES = ["IFNG", "TNF", "GZMB", "PRF1", "GZMA", "NKG7", "IL2"]
EXHAUSTION_GENES = ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "CTLA4", "ENTPD1"]
MEMORY_ACT_GENES = ["TCF7", "IL7R", "CCR7", "SELL", "CD69", "MKI67"]
STRESS_APOP_GENES = ["PPP1R15A", "HSPA5", "BCL2", "FAS", "CASP3"]
TRACK_GENES = EFFECTOR_GENES + EXHAUSTION_GENES + MEMORY_ACT_GENES + STRESS_APOP_GENES

vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm",
    "huggingface_hub",
    "safetensors",
    "numpy",
)

pubchem_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface_hub",
)


@app.function(image=pubchem_image, timeout=180)
def fetch_pubchem_smiles(compound_specs: list[tuple[str, list[str]]]) -> dict[str, str]:
    import urllib.parse
    import urllib.request

    out = {}
    for canonical_name, aliases in compound_specs:
        smi = None
        last_err = None
        for alias in aliases:
            try:
                q = urllib.parse.quote(alias)
                url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/CanonicalSMILES,ConnectivitySMILES/JSON"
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
    return out


def _load_dong_decoder_and_kg():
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

    cfg = _load_hf_json("decoders/dong/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, "decoders/dong/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    decoder = decoder.eval()
    mean_deltas = {k.upper(): float(v) for k, v in _load_hf_json("decoders/dong/mean_delta_global.json").items()}
    kg = {k.upper(): str(v).strip() for k, v in _load_hf_json("kg_sentences.json").items()}
    return decoder, mean_deltas, kg


def _top_genes(vec, genes: list[str], k: int = 1000) -> str:
    import numpy as np

    ranked = [genes[i] for i in np.argsort(vec)[::-1] if vec[i] > 0]
    return " ".join(ranked[:k])


def _reconstruct_lfc(text: str, genes: list[str], ctrl_expr, baseline, decoder):
    import numpy as np
    import torch

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    pred_expr = baseline + residual_vec
    return pred_expr - ctrl_expr, len(up), len(down)


@app.function(
    image=vllm_image,
    gpu="A100",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=1800,
)
def run_screen(cd8_controls: dict, smiles_map: dict[str, str], seeds: list[int]) -> dict:
    import numpy as np
    from vllm import LLM, SamplingParams

    t0 = time.time()
    decoder, mean_deltas, kg = _load_dong_decoder_and_kg()

    genes = [g.upper() for g in cd8_controls["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)

    cells = cd8_controls["cells"]
    n_cells = len(cells)
    stim_text = f"IFNG: {kg['IFNG']}\nTNF: {kg['TNF']}"

    def drug_block(name: str, conc: str) -> str:
        return f"Drug name: {name}\nDrug SMILES: {smiles_map[name]}\nConcentration: {conc}"

    conditions = [
        ("Stim_IFNG+TNF", stim_text),
        ("Trametinib_0.25uM", drug_block("Trametinib", "0.25 uM")),
        ("Trametinib_0.25uM+Stim", f"{drug_block('Trametinib', '0.25 uM')}\n{stim_text}"),
        ("Binimetinib_0.25uM", drug_block("Binimetinib", "0.25 uM")),
        ("Binimetinib_0.25uM+Stim", f"{drug_block('Binimetinib', '0.25 uM')}\n{stim_text}"),
        ("Afatinib_0.25uM+Stim", f"{drug_block('Afatinib', '0.25 uM')}\n{stim_text}"),
        ("Dabrafenib_0.25uM+Stim", f"{drug_block('Dabrafenib', '0.25 uM')}\n{stim_text}"),
        ("Abemaciclib_0.5uM+Stim", f"{drug_block('Abemaciclib', '0.5 uM')}\n{stim_text}"),
        ("Palbociclib_0.5uM+Stim", f"{drug_block('Palbociclib', '0.5 uM')}\n{stim_text}"),
        ("Ipatasertib_0.25uM+Stim", f"{drug_block('Ipatasertib', '0.25 uM')}\n{stim_text}"),
        ("9-ING-41_0.25uM+Stim", f"{drug_block('9-ING-41', '0.25 uM')}\n{stim_text}"),
        ("Panobinostat_0.5uM+Stim", f"{drug_block('Panobinostat', '0.5 uM')}\n{stim_text}"),
    ]

    ctrl_arrays = []
    baseline_arrays = []
    src_strs = []
    mean_strs = []
    for cell in cells:
        ctrl = np.array(cell["expression"], dtype=np.float32)
        base = np.maximum(0.0, ctrl + mean_vec)
        ctrl_arrays.append(ctrl)
        baseline_arrays.append(base)
        src_strs.append(_top_genes(ctrl, genes))
        mean_strs.append(_top_genes(base, genes))

    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        enable_prefix_caching=True,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )
    tokenizer = llm.get_tokenizer()
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    stop_ids = [i for i in (tokenizer.eos_token_id, eot_id) if i is not None]

    jobs = []
    prompts = []
    sampling_params = []
    for cond_label, pert_text in conditions:
        for ci in range(n_cells):
            user_prompt = (
                f"{PREAMBLE}\n\n{pert_text}\n\n"
                f"Source: {src_strs[ci]}\n\n"
                f"Mean Global prediction: {mean_strs[ci]}\n"
                "Target: "
            )
            full_prompt = f"<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"
            for sd in seeds:
                jobs.append((cond_label, ci, sd))
                prompts.append(full_prompt)
                sampling_params.append(
                    SamplingParams(
                        temperature=0.7,
                        max_tokens=4096,
                        seed=sd,
                        stop_token_ids=stop_ids,
                    )
                )

    print(f"Launching {len(prompts)} direct CD8+ T-cell drug safety generations...", flush=True)
    outputs = llm.generate(prompts, sampling_params)

    records = []
    for (cond_label, ci, sd), out in zip(jobs, outputs):
        comp = out.outputs[0]
        text = comp.text.strip()
        truncated = comp.finish_reason == "length"
        lfc, n_up, n_down = _reconstruct_lfc(
            text, genes, ctrl_arrays[ci], baseline_arrays[ci], decoder
        )
        gvals = {g: round(float(lfc[gene_to_idx[g]]), 5) for g in TRACK_GENES if g in gene_to_idx}
        eff_sum = sum(gvals.get(g, 0.0) for g in EFFECTOR_GENES)
        exh_sum = sum(gvals.get(g, 0.0) for g in EXHAUSTION_GENES)
        mem_sum = sum(gvals.get(g, 0.0) for g in MEMORY_ACT_GENES)
        ratio = eff_sum / max(0.05, exh_sum) if exh_sum > 0 else eff_sum / 0.05
        records.append({
            "condition": cond_label,
            "cell_idx": ci,
            "seed": sd,
            "truncated": truncated,
            "n_up": n_up,
            "n_down": n_down,
            "effector_sum": round(eff_sum, 5),
            "exhaustion_sum": round(exh_sum, 5),
            "eff_exh_ratio": round(ratio, 4),
            "memory_sum": round(mem_sum, 5),
            "genes": gvals,
        })

    # Aggregate by condition (cell-level means first, then across 10 cells for honest stats)
    summary = []
    for cond_label, _ in conditions:
        recs = [r for r in records if r["condition"] == cond_label]
        trunc_pct = round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1)
        by_cell = {}
        for r in recs:
            by_cell.setdefault(r["cell_idx"], []).append(r)

        cell_eff = [sum(x["effector_sum"] for x in v) / len(v) for v in by_cell.values()]
        cell_exh = [sum(x["exhaustion_sum"] for x in v) / len(v) for v in by_cell.values()]
        cell_rat = [sum(x["eff_exh_ratio"] for x in v) / len(v) for v in by_cell.values()]
        cell_mem = [sum(x["memory_sum"] for x in v) / len(v) for v in by_cell.values()]

        row = {
            "condition": cond_label,
            "n_cells": len(by_cell),
            "n_obs": len(recs),
            "truncation_pct": trunc_pct,
            "effector_mean": round(sum(cell_eff) / len(cell_eff), 4),
            "exhaustion_mean": round(sum(cell_exh) / len(cell_exh), 4),
            "eff_exh_ratio_mean": round(sum(cell_rat) / len(cell_rat), 3),
            "memory_mean": round(sum(cell_mem) / len(cell_mem), 4),
        }
        for g in TRACK_GENES:
            if g not in gene_to_idx:
                continue
            cvals = [sum(x["genes"][g] for x in v) / len(v) for v in by_cell.values()]
            mean_v = sum(cvals) / len(cvals)
            var_v = sum((x - mean_v) ** 2 for x in cvals) / max(1, len(cvals) - 1)
            sd_v = math.sqrt(var_v)
            row[f"{g}_mean"] = round(mean_v, 4)
            row[f"{g}_sd"] = round(sd_v, 4)
        summary.append(row)

    summary.sort(key=lambda r: r["eff_exh_ratio_mean"], reverse=True)
    payload = {
        "experiment": "direct_cd8_tcell_drug_safety",
        "model_id": MODEL_ID,
        "decoder": "dong",
        "max_new_tokens": 4096,
        "n_jobs": len(prompts),
        "runtime_sec": round(time.time() - t0, 2),
        "smiles": smiles_map,
        "summary": summary,
        "records": records,
    }
    # Persist backup to Modal volume
    vol_dir = Path("/root/.cache/huggingface/coevolution_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    (vol_dir / "direct_tcell_drug_safety_raw.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    hf_cache.commit()
    return payload


@app.local_entrypoint()
def main():
    exp_dir = Path(__file__).resolve().parent
    ctrl_path = exp_dir / "controls" / "cd8_tcell_controls.json"
    cd8_controls = json.loads(ctrl_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(cd8_controls['cells'])} CD8+ T-cell controls ({len(cd8_controls['genes'])} genes)")

    smiles_map = fetch_pubchem_smiles.remote(COMPOUNDS)
    print("PubChem SMILES verified:", list(smiles_map.keys()))

    res = run_screen.remote(cd8_controls, smiles_map, [101, 202, 303])

    out_dir = exp_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "direct_tcell_drug_safety_results.json"
    csv_path = out_dir / "direct_tcell_drug_safety_summary.csv"
    json_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    summary = res["summary"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\nCompleted {res['n_jobs']} direct T-cell jobs in {res['runtime_sec']}s -> {csv_path}")
    print("\nDIRECT CD8+ T-CELL DRUG SAFETY RANKING (Eff / Exh Ratio):")
    for r in summary:
        print(
            f"  {r['condition']:26s} | trunc={r['truncation_pct']:4.1f}% | "
            f"Eff={r['effector_mean']:+.3f} | Exh={r['exhaustion_mean']:+.3f} | "
            f"Ratio={r['eff_exh_ratio_mean']:6.2f}x | IFNG={r.get('IFNG_mean', 0):+.3f} | "
            f"GZMB={r.get('GZMB_mean', 0):+.3f} | PDCD1={r.get('PDCD1_mean', 0):+.3f} | "
            f"TOX={r.get('TOX_mean', 0):+.3f} | PPP1R15A={r.get('PPP1R15A_mean', 0):+.3f}"
        )

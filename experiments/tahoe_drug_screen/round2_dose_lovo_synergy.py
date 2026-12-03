import csv
import json
import math
from pathlib import Path
import time

import modal

APP_NAME = "cellgemma-research-v4"
MODEL_ID = "google/cellgemma-e4b"
OUT_DIR = Path(__file__).resolve().parent
A549_PATH = OUT_DIR / "controls" / "a549_controls.json"
LOVO_PATH = OUT_DIR / "controls" / "lovo_controls.json"

hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

COMPOUND_NAMES = [
    "Afatinib",
    "Erlotinib",
    "Binimetinib",
    "Trametinib",
    "Osimertinib",
    "Decitabine",
    "Ruxolitinib",
]

IMMUNE_GENES = ["B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274", "STAT1", "IRF1"]
STRESS_GENES = ["PPP1R15A", "HSPA5"]
TRACK_GENES = IMMUNE_GENES + STRESS_GENES + ["MYC"]
STRESS_LFC_THRESHOLD = 0.20

# Keep image clean (no add_local_file) so Modal caches the layer across runs
vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm",
    "huggingface_hub",
    "safetensors",
    "numpy",
)

tf_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "transformers>=5.0.0",
    "torch",
    "accelerate",
    "safetensors",
    "huggingface_hub",
    "numpy",
)


def _prep_controls_and_decoder(controls_by_line: dict):
    import json as _json
    from huggingface_hub import hf_hub_download
    import numpy as np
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
            return _json.load(f)

    cfg = _load_hf_json("decoders/tahoe/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    decoder = decoder.eval()

    mean_deltas = _load_hf_json("decoders/tahoe/mean_delta_global.json")
    mean_deltas_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    kg_sentences = _load_hf_json("kg_sentences.json")

    prepped_lines = {}
    for line_name, payload in controls_by_line.items():
        genes = [g.upper() for g in payload["genes"]]
        overlap = set(genes) & set(mean_deltas_upper.keys())
        overlap_pct = 100.0 * len(overlap) / len(mean_deltas_upper)
        assert overlap_pct >= 90.0, f"{line_name} overlap < 90%: {overlap_pct:.2f}%"
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        mean_vec = np.array([mean_deltas_upper[g] for g in genes], dtype=np.float32)

        cells = []
        for c in payload["cells"]:
            ctrl_expr = np.array(c["expression"], dtype=np.float32)
            baseline = np.maximum(0.0, ctrl_expr + mean_vec)
            cells.append((ctrl_expr, baseline))

        prepped_lines[line_name] = {
            "genes": genes,
            "gene_to_idx": gene_to_idx,
            "cells": cells,
            "overlap_pct": overlap_pct,
        }

    return decoder, kg_sentences, prepped_lines


def _build_prompt_text(genes, ctrl_expr, baseline, pert_text: str) -> str:
    import numpy as np

    def _top_genes(v, k=1000):
        ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
        return " ".join(ranked[:k])

    raw_prompt = (
        f"{PREAMBLE}\n\n{pert_text}\n\n"
        f"Source: {_top_genes(ctrl_expr)}\n\n"
        f"Mean Global prediction: {_top_genes(baseline)}\n"
        "Target: "
    )
    return f"<bos><|turn>user\n{raw_prompt}<turn|>\n<|turn>model\n"


def _decode_and_extract(text: str, genes, gene_to_idx, ctrl_expr, baseline, decoder):
    import numpy as np
    import torch

    tokens = text.split()
    up = [
        t[1:].upper()
        for t in tokens
        if t.startswith("+") and t[1:].upper() in gene_to_idx
    ]
    down = [
        t[1:].upper()
        for t in tokens
        if t.startswith("-") and t[1:].upper() in gene_to_idx
    ]

    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))]
                    + task_oh
                )
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()

    predicted_expr = baseline + residual_vec
    predicted_lfc = predicted_expr - ctrl_expr
    return {
        "num_up_tokens": len(up),
        "num_down_tokens": len(down),
        "tracked_lfc": {
            tg: round(float(predicted_lfc[gene_to_idx[tg]]), 5)
            for tg in TRACK_GENES
            if tg in gene_to_idx
        },
    }


@app.function(image=tf_image, timeout=120)
def verify_pubchem_names(names: list[str]) -> dict:
    import urllib.parse
    import urllib.request

    smiles_map = {}
    unresolved = []
    for name in names:
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{urllib.parse.quote(name)}/property/CanonicalSMILES/JSON"
        )
        try:
            resp = json.loads(urllib.request.urlopen(url, timeout=15).read())
            prop = resp["PropertyTable"]["Properties"][0]
            s = prop.get("CanonicalSMILES") or prop.get("ConnectivitySMILES")
            if s:
                smiles_map[name] = {"cid": prop.get("CID"), "smiles": s}
            else:
                unresolved.append(name)
        except Exception as e:
            unresolved.append(f"{name}: {e}")
        time.sleep(0.22)
    return {"smiles_map": smiles_map, "unresolved": unresolved}


@app.cls(
    gpu="A100",
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=1800,
)
class VllmV4Runner:
    @modal.enter()
    def setup(self):
        import torch

        self.llm = None
        self.vllm_error = None
        self.gpu_name = torch.cuda.get_device_name(0)
        t0 = time.time()
        try:
            from vllm import LLM

            for impl in ("auto", "transformers"):
                try:
                    kwargs = dict(
                        model=MODEL_ID,
                        dtype="bfloat16",
                        max_model_len=8192,
                        gpu_memory_utilization=0.90,
                        enable_prefix_caching=True,
                    )
                    if impl == "transformers":
                        kwargs["model_impl"] = "transformers"
                    self.llm = LLM(**kwargs)
                    self.backend = f"vllm ({impl}, prefix_caching=True)"
                    break
                except Exception as inner_e:
                    self.vllm_error = f"{impl}: {inner_e}"
        except Exception as e:
            self.vllm_error = f"import: {e}"
        self.load_sec = round(time.time() - t0, 2)

    @modal.method()
    def run_all_batches(
        self,
        controls_by_line: dict,
        batches: list[dict],
    ) -> dict:
        if self.llm is None:
            return {"ok": False, "error": self.vllm_error, "gpu": self.gpu_name}

        from vllm import SamplingParams

        decoder, kg_sentences, prepped_lines = _prep_controls_and_decoder(controls_by_line)
        hf_cache.commit()

        batch_outputs = []
        for batch in batches:
            t0 = time.time()
            tasks = batch["tasks"]
            max_toks = batch["max_new_tokens"]

            prompts = []
            sparams = []
            for t in tasks:
                line_info = prepped_lines[t["cell_line"]]
                ctrl_expr, baseline = line_info["cells"][t["cell_idx"]]
                pert_text = _format_pert(t, kg_sentences)
                prompts.append(
                    _build_prompt_text(line_info["genes"], ctrl_expr, baseline, pert_text)
                )
                sparams.append(
                    SamplingParams(
                        temperature=0.7,
                        max_tokens=max_toks,
                        seed=t["seed"],
                        stop=["<turn|>"],
                    )
                )

            outs = self.llm.generate(prompts, sparams)
            recs = []
            for t, out in zip(tasks, outs):
                text = out.outputs[0].text.strip()
                gen_toks = len(out.outputs[0].token_ids)
                line_info = prepped_lines[t["cell_line"]]
                ctrl_expr, baseline = line_info["cells"][t["cell_idx"]]
                decoded = _decode_and_extract(
                    text,
                    line_info["genes"],
                    line_info["gene_to_idx"],
                    ctrl_expr,
                    baseline,
                    decoder,
                )
                recs.append({
                    "arm": t["arm"],
                    "cell_line": t["cell_line"],
                    "label": t["label"],
                    "cell_idx": t["cell_idx"],
                    "seed": t["seed"],
                    "max_new_tokens": max_toks,
                    "gen_tokens": gen_toks,
                    "truncated": gen_toks >= max_toks,
                    **decoded,
                })

            batch_outputs.append({
                "name": batch["name"],
                "max_new_tokens": max_toks,
                "n_tasks": len(tasks),
                "elapsed_sec": round(time.time() - t0, 2),
                "records": recs,
            })

        return {
            "ok": True,
            "backend": self.backend,
            "gpu": self.gpu_name,
            "load_sec": self.load_sec,
            "batches": batch_outputs,
        }


def _format_pert(task: dict, kg_sentences: dict) -> str:
    blocks = []
    for d in task.get("drugs", []):
        blocks.append(
            f"Drug name: {d['name']}\n"
            f"Drug SMILES: {d['smiles']}\n"
            f"Concentration: {d['concentration']}"
        )
    for g in task.get("cytokines", []):
        blocks.append(f"{g.upper()}: {kg_sentences[g.upper()].strip()}")
    return "\n\n".join(blocks)


def _stats(vals: list[float]) -> dict:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "sd": 0.0, "pct_gt_0_05": 0.0, "t_stat": 0.0, "n": 0}
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / max(1, n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    pct_pos = 100.0 * sum(1 for x in vals if x > 0.05) / n
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_stat = mean / se if se > 1e-12 else 0.0
    return {
        "mean": round(mean, 5),
        "sd": round(sd, 5),
        "pct_gt_0_05": round(pct_pos, 1),
        "t_stat": round(t_stat, 3),
        "n": n,
    }


def summarize_records(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in records:
        groups.setdefault((r["arm"], r["cell_line"], r["label"]), []).append(r)

    rows = []
    for (arm, cell_line, label), recs in groups.items():
        by_cell: dict[int, list[dict]] = {}
        for r in recs:
            by_cell.setdefault(r["cell_idx"], []).append(r)

        gene_stats = {}
        for g in TRACK_GENES:
            cell_means = [
                sum(cr["tracked_lfc"].get(g, 0.0) for cr in crecs) / len(crecs)
                for crecs in by_cell.values()
            ]
            gene_stats[g] = _stats(cell_means)

        trunc_pct = round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1)
        ppp_mean = gene_stats["PPP1R15A"]["mean"]
        hspa5_mean = gene_stats["HSPA5"]["mean"]
        stress_flagged = (ppp_mean > STRESS_LFC_THRESHOLD) or (hspa5_mean > STRESS_LFC_THRESHOLD)

        immune_gain = sum(gene_stats[g]["mean"] for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB"))
        cd274_mean = gene_stats["CD274"]["mean"]
        immune_score = round(immune_gain - max(0.0, cd274_mean), 5)

        rows.append({
            "arm": arm,
            "cell_line": cell_line,
            "label": label,
            "n_cells": len(by_cell),
            "n_obs": len(recs),
            "truncation_pct": trunc_pct,
            "immune_score": immune_score,
            "stress_flagged": stress_flagged,
            "PPP1R15A_mean": ppp_mean,
            "HSPA5_mean": hspa5_mean,
            "gene_stats": gene_stats,
        })

    rows.sort(key=lambda x: (x["arm"], not x["stress_flagged"], x["immune_score"]), reverse=False)
    # Sort within each arm by clean first, then descending immune_score
    rows.sort(key=lambda x: (x["arm"], not x["stress_flagged"], x["immune_score"]), reverse=True)
    return rows


@app.local_entrypoint()
def main():
    t_all = time.time()
    a549 = json.loads(A549_PATH.read_text(encoding="utf-8"))
    lovo = json.loads(LOVO_PATH.read_text(encoding="utf-8"))
    controls_by_line = {"A549": a549, lovo["cell_line"]: lovo}
    second_line = lovo["cell_line"]

    print(f"Loaded A549 ({len(a549['cells'])} cells) & {second_line} ({len(lovo['cells'])} cells).")
    print("Verifying compound SMILES via PubChem REST API...")
    pub = verify_pubchem_names.remote(COMPOUND_NAMES)
    assert not pub["unresolved"], f"Unresolved PubChem compounds: {pub['unresolved']}"
    smap = pub["smiles_map"]
    print(f"PubChem verified {len(smap)}/{len(COMPOUND_NAMES)} compounds.")

    def _d(name, conc="0.5 uM"):
        return {"name": name, "smiles": smap[name]["smiles"], "concentration": conc}

    seeds = (101, 202, 303)

    # Batch 1 (2048 tokens): A549 Dose-Response + Second Tumor Line Generalization
    batch_2048 = []
    # A549 Dose-response (10 cells x 3 seeds)
    dose_specs = [
        ("Afatinib", "0.05 uM"), ("Afatinib", "0.5 uM"), ("Afatinib", "5.0 uM"),
        ("Erlotinib", "0.05 uM"), ("Erlotinib", "0.5 uM"), ("Erlotinib", "5.0 uM"),
        ("Binimetinib", "0.05 uM"), ("Binimetinib", "0.5 uM"), ("Binimetinib", "5.0 uM"),
        ("Osimertinib", "0.5 uM"), ("Osimertinib", "5.0 uM"),
        ("Decitabine", "0.5 uM"),
    ]
    for name, conc in dose_specs:
        for ci in range(10):
            for s in seeds:
                batch_2048.append({
                    "arm": "A549_dose_response",
                    "cell_line": "A549",
                    "label": f"{name}_{conc.replace(' ', '')}",
                    "cell_idx": ci,
                    "seed": s,
                    "drugs": [_d(name, conc)],
                    "cytokines": [],
                })

    # Second tumor line (LoVo, 10 cells x 3 seeds)
    for name in ("Afatinib", "Erlotinib", "Binimetinib", "Trametinib", "Ruxolitinib"):
        for ci in range(10):
            for s in seeds:
                batch_2048.append({
                    "arm": f"{second_line}_generalization",
                    "cell_line": second_line,
                    "label": f"{name}_0.5uM",
                    "cell_idx": ci,
                    "seed": s,
                    "drugs": [_d(name, "0.5 uM")],
                    "cytokines": [],
                })

    # Batch 2 (4096 tokens): A549 Synergy Combinations (10 cells x 3 seeds)
    batch_4096 = []
    combo_specs = [
        ("Combo_Afatinib+Binimetinib_0.5uM", [_d("Afatinib", "0.5 uM"), _d("Binimetinib", "0.5 uM")], []),
        ("Combo_Erlotinib+Binimetinib_0.5uM", [_d("Erlotinib", "0.5 uM"), _d("Binimetinib", "0.5 uM")], []),
        ("Combo_Erlotinib+Decitabine_0.5uM", [_d("Erlotinib", "0.5 uM"), _d("Decitabine", "0.5 uM")], []),
        ("Combo_Afatinib+IFNG", [_d("Afatinib", "0.5 uM")], ["IFNG"]),
        ("Combo_Trametinib+IFNG", [_d("Trametinib", "0.5 uM")], ["IFNG"]),
    ]
    for label, drugs, cyts in combo_specs:
        for ci in range(10):
            for s in seeds:
                batch_4096.append({
                    "arm": "A549_synergy",
                    "cell_line": "A549",
                    "label": label,
                    "cell_idx": ci,
                    "seed": s,
                    "drugs": drugs,
                    "cytokines": cyts,
                })

    print(
        f"Dispatching {len(batch_2048)} (2048-tok) + {len(batch_4096)} (4096-tok) "
        f"= {len(batch_2048) + len(batch_4096)} jobs to vLLM A100..."
    )
    runner = VllmV4Runner()
    out = runner.run_all_batches.remote(
        controls_by_line,
        [
            {"name": "batch_2048", "max_new_tokens": 2048, "tasks": batch_2048},
            {"name": "batch_4096", "max_new_tokens": 4096, "tasks": batch_4096},
        ],
    )
    assert out.get("ok"), f"vLLM failed: {out.get('error')}"

    all_records = []
    batch_timings = []
    for b in out["batches"]:
        all_records.extend(b["records"])
        batch_timings.append({
            "name": b["name"],
            "n_tasks": b["n_tasks"],
            "max_new_tokens": b["max_new_tokens"],
            "elapsed_sec": b["elapsed_sec"],
        })

    summaries = summarize_records(all_records)

    # Compute synergy deltas vs best 0.5 uM single agent in A549_dose_response
    lookup = {(r["arm"], r["cell_line"], r["label"]): r for r in summaries}
    synergy_table = []
    pair_map = {
        "Combo_Afatinib+Binimetinib_0.5uM": ("Afatinib_0.5uM", "Binimetinib_0.5uM"),
        "Combo_Erlotinib+Binimetinib_0.5uM": ("Erlotinib_0.5uM", "Binimetinib_0.5uM"),
        "Combo_Erlotinib+Decitabine_0.5uM": ("Erlotinib_0.5uM", "Decitabine_0.5uM"),
        "Combo_Afatinib+IFNG": ("Afatinib_0.5uM", None),
        "Combo_Trametinib+IFNG": (None, None),
    }
    for clabel, (s1, s2) in pair_map.items():
        crow = lookup.get(("A549_synergy", "A549", clabel))
        if not crow:
            continue
        deltas = {}
        for g in IMMUNE_GENES:
            c_mean = crow["gene_stats"][g]["mean"]
            ref_vals = []
            for s in (s1, s2):
                if s and ("A549_dose_response", "A549", s) in lookup:
                    ref_vals.append(lookup[("A549_dose_response", "A549", s)]["gene_stats"][g]["mean"])
            best_single = max(ref_vals) if ref_vals else None
            deltas[g] = {
                "combo_mean": c_mean,
                "best_single_mean": best_single,
                "synergy_delta": round(c_mean - best_single, 5) if best_single is not None else None,
            }
        synergy_table.append({"combo": clabel, "deltas": deltas})

    total_sec = round(time.time() - t_all, 2)
    payload = {
        "version": "v4",
        "backend": out["backend"],
        "gpu": out["gpu"],
        "load_sec": out["load_sec"],
        "batch_timings": batch_timings,
        "wall_clock_sec": total_sec,
        "pubchem": smap,
        "second_line": second_line,
        "summaries": summaries,
        "synergy_deltas": synergy_table,
        "records": all_records,
    }
    json_path = OUT_DIR / "results" / "round2_dose_lovo_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "results" / "round2_dose_lovo_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "arm",
            "cell_line",
            "label",
            "n_cells",
            "n_obs",
            "truncation_pct",
            "immune_score",
            "stress_flagged",
            "PPP1R15A_mean",
            "HSPA5_mean",
        ]
        for g in IMMUNE_GENES:
            header.extend([f"{g}_mean", f"{g}_sd", f"{g}_pct_gt_0.05", f"{g}_tstat"])
        writer.writerow(header)
        for row in summaries:
            vals = [
                row["arm"],
                row["cell_line"],
                row["label"],
                row["n_cells"],
                row["n_obs"],
                row["truncation_pct"],
                row["immune_score"],
                row["stress_flagged"],
                row["PPP1R15A_mean"],
                row["HSPA5_mean"],
            ]
            for g in IMMUNE_GENES:
                st = row["gene_stats"][g]
                vals.extend([st["mean"], st["sd"], st["pct_gt_0_05"], st["t_stat"]])
            writer.writerow(vals)

    print(f"Completed v4 in {total_sec}s! Saved {json_path} and {csv_path}")

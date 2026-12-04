import csv
import importlib.util
import json
import subprocess
import sys
import time

t0 = time.time()
to_install = []
try:
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        to_install.extend(["transformers", "accelerate", "huggingface_hub"])
except ImportError:
    to_install.extend(["transformers", "accelerate", "huggingface_hub"])

for pkg in ("safetensors", "bitsandbytes"):
    if importlib.util.find_spec(pkg) is None:
        to_install.append(pkg)

if to_install:
    print("Installing/upgrading:", to_install, flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-U", *to_install]
    )
else:
    print("All required packages already installed; skipping pip.", flush=True)

t_deps = round(time.time() - t0, 2)

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import safetensors.torch
import torch
import torch.multiprocessing as mp
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "google/cellgemma-e4b"
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Round 7 (Iteration 12): 1536-token truncation audit on top K562 hits & STAT1 epistasis Dual JAK-STAT (PTPN2+SOCS1), triple synergy (PTPN2+EGFR+ADAR), SOCS1+EGFR, SOCS1+STAT1
CONFIG = {
    "round": 7,
    "dataset": "k562",
    "max_new_tokens": 1536,
    "temperature": 0.7,
    "cell_indices": [0, 1, 2, 3, 4],
    "seeds": [42, 1337],
    "track_genes": [
        "WARS1",
        "TXNIP",
        "BTG1",
        "MDK",
        "MYC",
        "STAT1",
        "IRF1",
        "GPNMB",
        "CD274",
    ],
    "tasks": [
        {"label": "PTPN2_EGFR_DKD", "genes": ["PTPN2", "EGFR"]},
        {"label": "PTPN2_SOCS1_DKD", "genes": ["PTPN2", "SOCS1"]},
        {"label": "PTPN2_ADAR_DKD", "genes": ["PTPN2", "ADAR"]},
        {"label": "SOCS1_STAT1_DKD", "genes": ["SOCS1", "STAT1"]},
    ],
}


def load_hf_json(filename: str):
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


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


def load_decoder(name: str):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes, ctrl_expr, baseline) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: dict) -> tuple[list, list]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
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
    return predicted_expr, predicted_expr - ctrl_expr


def worker_run(gpu_id: int, jobs: list[dict], cfg: dict, result_queue):
    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map={"": gpu_id},
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
    ).eval()
    t_load = round(time.time() - t_start, 2)
    print(f"[GPU {gpu_id}] Model ready in {t_load}s for {len(jobs)} job(s)", flush=True)

    controls_all = load_hf_json("controls_sample.json")
    kg_sentences = load_hf_json("kg_sentences.json")
    decoder, mean_deltas = load_decoder(cfg["dataset"])

    controls = controls_all[cfg["dataset"]]
    genes = [g.upper() for g in controls["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_deltas_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas_upper[g] for g in genes], dtype=np.float32)

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    worker_results = []

    for idx_j, job in enumerate(jobs, 1):
        t_job = time.time()
        cell = controls["cells"][job["cell_idx"]]
        ctrl_expr = np.array(cell["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)

        pert_lines = [
            f"Gene knockdown: {kg_sentences[g.upper()].strip()}"
            for g in job["task"]["genes"]
        ]
        prompt = build_prompt("\n".join(pert_lines), genes, ctrl_expr, baseline)

        inputs = tokenizer(
            f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
            return_tensors="pt",
            add_special_tokens=False,
        ).to(f"cuda:{gpu_id}")

        torch.manual_seed(job["seed"])
        torch.cuda.manual_seed_all(job["seed"])

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=cfg["max_new_tokens"],
                do_sample=True,
                temperature=cfg["temperature"],
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=[tokenizer.eos_token_id, eot_id],
            )

        gen_ids = outputs[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        predicted_expr, predicted_lfc = reconstruct(
            text, genes, ctrl_expr, baseline, decoder
        )

        tracked = {}
        for tg in cfg["track_genes"]:
            idx = gene_to_idx.get(tg.upper())
            if idx is not None:
                tracked[tg.upper()] = {
                    "ctrl": round(float(ctrl_expr[idx]), 4),
                    "pred": round(float(predicted_expr[idx]), 4),
                    "lfc": round(float(predicted_lfc[idx]), 4),
                }

        top_pos_idx = np.argsort(predicted_lfc)[::-1][:5]
        top_neg_idx = np.argsort(predicted_lfc)[:5]

        elapsed = round(time.time() - t_job, 2)
        print(
            f"[GPU {gpu_id}] ({idx_j}/{len(jobs)}) {job['task']['label']} "
            f"cell={job['cell_idx']} seed={job['seed']} in {elapsed}s",
            flush=True,
        )

        worker_results.append({
            "gpu_id": gpu_id,
            "label": job["task"]["label"],
            "cell_idx": job["cell_idx"],
            "seed": job["seed"],
            "elapsed_sec": elapsed,
            "generated_tokens": int(gen_ids.shape[0]),
            "tracked_genes": tracked,
            "top_up": [
                {"gene": genes[i], "lfc": round(float(predicted_lfc[i]), 4)}
                for i in top_pos_idx
            ],
            "top_down": [
                {"gene": genes[i], "lfc": round(float(predicted_lfc[i]), 4)}
                for i in top_neg_idx
            ],
        })

    result_queue.put({"gpu_id": gpu_id, "load_sec": t_load, "results": worker_results})


def main():
    num_gpus = torch.cuda.device_count()
    print(f"Detected {num_gpus} GPU(s)", flush=True)

    t_dl = time.time()
    snapshot_download(MODEL_ID)
    t_download = round(time.time() - t_dl, 2)
    print(f"Model snapshot ready in {t_download}s", flush=True)

    jobs = [
        {"cell_idx": c_idx, "seed": seed, "task": task}
        for task in CONFIG["tasks"]
        for c_idx in CONFIG["cell_indices"]
        for seed in CONFIG["seeds"]
    ]

    workers = min(max(1, num_gpus), len(jobs))
    shards = [jobs[i::workers] for i in range(workers)]

    all_results = []
    worker_stats = []

    if workers == 1:
        q = mp.Queue()
        worker_run(0, shards[0], CONFIG, q)
        out = q.get()
        all_results.extend(out["results"])
        worker_stats.append({"gpu_id": 0, "load_sec": out["load_sec"]})
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [
            ctx.Process(target=worker_run, args=(gpu_id, shards[gpu_id], CONFIG, q))
            for gpu_id in range(workers)
        ]
        for p in procs:
            p.start()
        for _ in procs:
            out = q.get()
            all_results.extend(out["results"])
            worker_stats.append(
                {"gpu_id": out["gpu_id"], "load_sec": out["load_sec"]}
            )
        for p in procs:
            p.join()

    aggregated = []
    for task in CONFIG["tasks"]:
        lbl = task["label"]
        rows = [r for r in all_results if r["label"] == lbl]
        gene_stats = {}
        for tg in CONFIG["track_genes"]:
            vals = [
                r["tracked_genes"][tg]["lfc"]
                for r in rows
                if tg in r["tracked_genes"]
            ]
            if vals:
                arr = np.array(vals, dtype=np.float32)
                gene_stats[tg] = {
                    "n": len(vals),
                    "mean_lfc": round(float(arr.mean()), 4),
                    "std_lfc": round(float(arr.std()), 4),
                    "pct_pos_gt_0_05": round(float((arr > 0.05).mean() * 100.0), 1),
                    "pct_neg_lt_neg0_05": round(float((arr < -0.05).mean() * 100.0), 1),
                }
        aggregated.append({"label": lbl, "n_runs": len(rows), "genes": gene_stats})

    summary = {
        "config": CONFIG,
        "timings_sec": {
            "deps": t_deps,
            "snapshot_download": t_download,
            "workers": worker_stats,
            "total": round(time.time() - t0, 2),
        },
        "aggregated": aggregated,
        "runs": all_results,
    }

    with open("k562_round7_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open("k562_round7_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "label",
            "n_runs",
            "gene",
            "mean_lfc",
            "std_lfc",
            "pct_pos_gt_0.05",
            "pct_neg_lt_-0.05",
        ])
        for agg in aggregated:
            for tg, st in agg["genes"].items():
                writer.writerow([
                    agg["label"],
                    agg["n_runs"],
                    tg,
                    st["mean_lfc"],
                    st["std_lfc"],
                    st["pct_pos_gt_0_05"],
                    st["pct_neg_lt_neg0_05"],
                ])

    print("Saved k562_round7_results.json and k562_round7_summary.csv", flush=True)


if __name__ == "__main__":
    main()

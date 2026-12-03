import csv
import json
import math
from pathlib import Path
import time

import modal

APP_NAME = "cellgemma-research-v3"
MODEL_ID = "google/cellgemma-e4b"
OUT_DIR = Path(__file__).resolve().parent
A549_CONTROLS_PATH = OUT_DIR / "controls" / "a549_controls.json"

hf_cache = modal.Volume.from_name("cellgemma-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# 30-compound oncology / epigenetic / kinase library (SMILES fetched live from PubChem)
COMPOUND_LIBRARY = [
    # Positive & Negative controls
    {"name": "Panobinostat", "class": "HDAC_inhibitor_pos_ctrl", "concentration": "0.5 uM", "role": "pos_ctrl"},
    {"name": "Trametinib", "class": "MEK1_2_inhibitor_pos_ctrl", "concentration": "0.5 uM", "role": "pos_ctrl"},
    {"name": "Ruxolitinib", "class": "JAK1_2_inhibitor_neg_ctrl", "concentration": "0.5 uM", "role": "neg_ctrl"},
    # Epigenetic modulators
    {"name": "Vorinostat", "class": "HDAC_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Romidepsin", "class": "HDAC_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Entinostat", "class": "HDAC1_3_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Belinostat", "class": "HDAC_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Decitabine", "class": "DNMT_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Azacitidine", "class": "DNMT_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Tazemetostat", "class": "EZH2_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Pinometostat", "class": "DOT1L_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Birabresib", "class": "BET_inhibitor", "concentration": "0.5 uM", "role": "test"},
    # MAPK / KRAS / EGFR / PI3K / CDK / Proteasome / DNA-damage
    {"name": "Cobimetinib", "class": "MEK_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Binimetinib", "class": "MEK_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Selumetinib", "class": "MEK_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Sotorasib", "class": "KRAS_G12C_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Adagrasib", "class": "KRAS_G12C_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Osimertinib", "class": "EGFR_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Erlotinib", "class": "EGFR_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Afatinib", "class": "EGFR_HER2_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Alpelisib", "class": "PI3Ka_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Everolimus", "class": "mTOR_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Palbociclib", "class": "CDK4_6_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Ribociclib", "class": "CDK4_6_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Abemaciclib", "class": "CDK4_6_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Bortezomib", "class": "Proteasome_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Carfilzomib", "class": "Proteasome_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Olaparib", "class": "PARP_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Topotecan", "class": "TOP1_inhibitor", "concentration": "0.5 uM", "role": "test"},
    {"name": "Doxorubicin", "class": "TOP2_ICD_chemo", "concentration": "0.5 uM", "role": "test"},
]

IMMUNE_GENES = ["B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274"]
STRESS_GENES = ["PPP1R15A", "HSPA5"]
TRACK_GENES = IMMUNE_GENES + STRESS_GENES + ["STAT1", "IRF1", "MYC"]
STRESS_LFC_THRESHOLD = 0.20

# Image 1: vLLM (tried first for fast batched inference)
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm",
        "huggingface_hub",
        "safetensors",
        "numpy",
    )
    .add_local_file(str(A549_CONTROLS_PATH), "/root/a549_controls.json")
)

# Image 2: Proven transformers >= 5.0 image (automatic fallback if vLLM cannot load gemma4)
tf_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "transformers>=5.0.0",
        "torch",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "numpy",
    )
    .add_local_file(str(A549_CONTROLS_PATH), "/root/a549_controls.json")
)


# ---------------------------------------------------------------------------
# Shared helper functions (used inside remote containers)
# ---------------------------------------------------------------------------
def _make_decoder_and_controls():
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

    with open("/root/a549_controls.json", encoding="utf-8") as f:
        a549 = _json.load(f)

    genes = [g.upper() for g in a549["genes"]]
    overlap = set(genes) & set(mean_deltas_upper.keys())
    overlap_pct = 100.0 * len(overlap) / len(mean_deltas_upper)
    assert overlap_pct >= 90.0, f"Gene overlap < 90%: {overlap_pct:.2f}%"

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    mean_vec = np.array([mean_deltas_upper[g] for g in genes], dtype=np.float32)

    cells_prepped = []
    for c in a549["cells"]:
        ctrl_expr = np.array(c["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        cells_prepped.append((ctrl_expr, baseline))

    return decoder, genes, gene_to_idx, cells_prepped, overlap_pct


def _build_prompt_text(genes, ctrl_expr, baseline, compound: dict) -> str:
    import numpy as np

    def _top_genes(v, k=1000):
        ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
        return " ".join(ranked[:k])

    pert_text = (
        f"Drug name: {compound['name']}\n"
        f"Drug SMILES: {compound['smiles']}\n"
        f"Concentration: {compound['concentration']}"
    )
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

    tracked = {}
    for tg in TRACK_GENES:
        idx = gene_to_idx.get(tg)
        if idx is not None:
            tracked[tg] = round(float(predicted_lfc[idx]), 5)

    return {
        "num_up_tokens": len(up),
        "num_down_tokens": len(down),
        "tracked_lfc": tracked,
    }


# ---------------------------------------------------------------------------
# 1. PubChem Startup Verification (runs in Linux Modal container)
# ---------------------------------------------------------------------------
@app.function(image=tf_image, timeout=180)
def verify_pubchem_library(library: list[dict]) -> dict:
    import urllib.parse
    import urllib.request

    verified = []
    unresolved = []
    for entry in library:
        name = entry["name"]
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{urllib.parse.quote(name)}/property/CanonicalSMILES/JSON"
        )
        try:
            resp = json.loads(urllib.request.urlopen(url, timeout=15).read())
            prop = resp["PropertyTable"]["Properties"][0]
            smiles = prop.get("CanonicalSMILES") or prop.get("ConnectivitySMILES")
            if smiles:
                verified.append({
                    **entry,
                    "pubchem_cid": prop.get("CID"),
                    "smiles": smiles,
                })
            else:
                unresolved.append({"name": name, "reason": "Empty SMILES"})
        except Exception as e:
            unresolved.append({"name": name, "reason": str(e)})
        time.sleep(0.22)

    return {"verified": verified, "unresolved": unresolved}


# ---------------------------------------------------------------------------
# 2A. Primary vLLM Runner (A100 40GB, native bfloat16, batched)
# ---------------------------------------------------------------------------
@app.cls(
    gpu="A100",
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=1800,
)
class VllmRunner:
    @modal.enter()
    def setup(self):
        import torch

        self.llm = None
        self.backend_note = ""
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
                    )
                    if impl == "transformers":
                        kwargs["model_impl"] = "transformers"
                    self.llm = LLM(**kwargs)
                    self.backend_note = f"vllm ({impl})"
                    break
                except Exception as inner_e:
                    self.vllm_error = f"{impl}: {inner_e}"
        except Exception as e:
            self.vllm_error = f"import/init: {e}"

        self.load_sec = round(time.time() - t0, 2)
        if self.llm is not None:
            (
                self.decoder,
                self.genes,
                self.gene_to_idx,
                self.cells_prepped,
                self.overlap_pct,
            ) = _make_decoder_and_controls()
            hf_cache.commit()

    @modal.method()
    def run_batch(self, tasks: list[dict], max_new_tokens: int) -> dict:
        if self.llm is None:
            return {"ok": False, "error": self.vllm_error, "gpu": self.gpu_name}

        from vllm import SamplingParams

        t0 = time.time()
        prompts = []
        sampling_params = []
        for t in tasks:
            ctrl_expr, baseline = self.cells_prepped[t["cell_idx"]]
            prompts.append(_build_prompt_text(self.genes, ctrl_expr, baseline, t["compound"]))
            sampling_params.append(
                SamplingParams(
                    temperature=0.7,
                    max_tokens=max_new_tokens,
                    seed=t["seed"],
                    stop=["<turn|>"],
                )
            )

        outputs = self.llm.generate(prompts, sampling_params)
        results = []
        for t, out in zip(tasks, outputs):
            text = out.outputs[0].text.strip()
            gen_toks = len(out.outputs[0].token_ids)
            ctrl_expr, baseline = self.cells_prepped[t["cell_idx"]]
            decoded = _decode_and_extract(
                text, self.genes, self.gene_to_idx, ctrl_expr, baseline, self.decoder
            )
            results.append({
                "compound": t["compound"]["name"],
                "class": t["compound"]["class"],
                "role": t["compound"]["role"],
                "cell_idx": t["cell_idx"],
                "seed": t["seed"],
                "gen_tokens": gen_toks,
                **decoded,
            })

        return {
            "ok": True,
            "backend": self.backend_note,
            "gpu": self.gpu_name,
            "load_sec": self.load_sec,
            "elapsed_sec": round(time.time() - t0, 2),
            "overlap_pct": self.overlap_pct,
            "results": results,
        }


# ---------------------------------------------------------------------------
# 2B. Automatic Parallel Transformers Fallback (L4 x up to 20 containers)
# ---------------------------------------------------------------------------
@app.cls(
    gpu="L4",
    image=tf_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=1800,
    max_containers=20,
)
class TransformersFallbackRunner:
    @modal.enter()
    def setup(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        self.torch = torch
        self.gpu_name = torch.cuda.get_device_name(0)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, device_map="auto", dtype=torch.bfloat16
        ).eval()
        self.eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
        (
            self.decoder,
            self.genes,
            self.gene_to_idx,
            self.cells_prepped,
            self.overlap_pct,
        ) = _make_decoder_and_controls()
        self.load_sec = round(time.time() - t0, 2)
        hf_cache.commit()

    @modal.method()
    def run_chunk(self, tasks: list[dict], max_new_tokens: int) -> dict:
        torch = self.torch
        t0 = time.time()
        results = []
        for t in tasks:
            ctrl_expr, baseline = self.cells_prepped[t["cell_idx"]]
            prompt = _build_prompt_text(self.genes, ctrl_expr, baseline, t["compound"])
            inputs = self.tokenizer(
                prompt, return_tensors="pt", add_special_tokens=False
            ).to(self.model.device)

            torch.manual_seed(t["seed"])
            torch.cuda.manual_seed_all(t["seed"])
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=[self.tokenizer.eos_token_id, self.eot_id],
                )
            gen_ids = outputs[0, inputs["input_ids"].shape[1] :]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            decoded = _decode_and_extract(
                text, self.genes, self.gene_to_idx, ctrl_expr, baseline, self.decoder
            )
            results.append({
                "compound": t["compound"]["name"],
                "class": t["compound"]["class"],
                "role": t["compound"]["role"],
                "cell_idx": t["cell_idx"],
                "seed": t["seed"],
                "gen_tokens": int(gen_ids.shape[0]),
                **decoded,
            })

        return {
            "ok": True,
            "backend": "transformers_fallback",
            "gpu": self.gpu_name,
            "load_sec": self.load_sec,
            "elapsed_sec": round(time.time() - t0, 2),
            "overlap_pct": self.overlap_pct,
            "results": results,
        }


# ---------------------------------------------------------------------------
# 3. Statistical Aggregation & Ranking
# ---------------------------------------------------------------------------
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


def aggregate_compound_stats(records: list[dict], compound_meta: dict) -> list[dict]:
    by_comp: dict[str, list[dict]] = {}
    for r in records:
        by_comp.setdefault(r["compound"], []).append(r)

    summaries = []
    for name, recs in by_comp.items():
        # Group by cell_idx first so multi-seed Stage B cell-level t-stats are non-pseudoreplicated
        by_cell: dict[int, list[dict]] = {}
        for r in recs:
            by_cell.setdefault(r["cell_idx"], []).append(r)

        gene_stats = {}
        for g in TRACK_GENES:
            all_vals = [r["tracked_lfc"].get(g, 0.0) for r in recs]
            cell_means = [
                sum(cr["tracked_lfc"].get(g, 0.0) for cr in crecs) / len(crecs)
                for crecs in by_cell.values()
            ]
            gene_stats[g] = {
                "obs": _stats(all_vals),
                "cell_level": _stats(cell_means),
            }

        # Immune sensitization score: sum of positive gains on MHC-I/B2M/GPNMB minus CD274 gain
        immune_gain = sum(gene_stats[g]["cell_level"]["mean"] for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB"))
        cd274_mean = gene_stats["CD274"]["cell_level"]["mean"]
        ppp_mean = gene_stats["PPP1R15A"]["cell_level"]["mean"]
        hspa5_mean = gene_stats["HSPA5"]["cell_level"]["mean"]
        stress_flagged = (ppp_mean > STRESS_LFC_THRESHOLD) or (hspa5_mean > STRESS_LFC_THRESHOLD)

        # Clean immune score penalizes CD274 spike; toxic hits are explicitly flagged
        immune_score = round(immune_gain - max(0.0, cd274_mean), 5)

        meta = compound_meta.get(name, {})
        summaries.append({
            "compound": name,
            "class": meta.get("class", recs[0]["class"]),
            "role": meta.get("role", recs[0]["role"]),
            "pubchem_cid": meta.get("pubchem_cid"),
            "n_obs": len(recs),
            "n_cells": len(by_cell),
            "immune_score": immune_score,
            "stress_flagged": stress_flagged,
            "PPP1R15A_mean_lfc": ppp_mean,
            "HSPA5_mean_lfc": hspa5_mean,
            "gene_stats": gene_stats,
        })

    # Rank non-stressed hits first by immune_score, then stressed hits
    summaries.sort(key=lambda x: (not x["stress_flagged"], x["immune_score"]), reverse=True)
    return summaries


def run_stage_tasks(
    tasks: list[dict],
    max_new_tokens: int,
    use_vllm: bool,
    vllm_runner,
    tf_runner,
    chunk_size: int = 15,
) -> tuple[list[dict], dict]:
    if use_vllm:
        resp = vllm_runner.run_batch.remote(tasks, max_new_tokens)
        if resp.get("ok"):
            return resp["results"], {
                "backend": resp["backend"],
                "gpu": resp["gpu"],
                "load_sec": resp["load_sec"],
                "elapsed_sec": resp["elapsed_sec"],
            }
        print(f"vLLM failed ({resp.get('error')}); falling back to parallel transformers...")

    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    print(f"Dispatching {len(tasks)} tasks across {len(chunks)} transformers L4 chunk(s)...")
    t0 = time.time()
    chunk_outs = list(
        tf_runner.run_chunk.starmap([(c, max_new_tokens) for c in chunks])
    )
    all_res = []
    for co in chunk_outs:
        all_res.extend(co["results"])
    return all_res, {
        "backend": "transformers_fallback",
        "gpu": chunk_outs[0]["gpu"] if chunk_outs else "NVIDIA L4",
        "chunks": len(chunks),
        "elapsed_sec": round(time.time() - t0, 2),
    }


@app.local_entrypoint()
def main():
    t_all = time.time()

    # Load local A549 metadata for recording
    a549_meta = json.loads(A549_CONTROLS_PATH.read_text(encoding="utf-8"))
    print(
        f"Loaded A549 controls: {len(a549_meta['cells'])} pseudobulked cells "
        f"from {a549_meta['source_dataset']} ({a549_meta['cell_line_id']}, "
        f"overlap={a549_meta['overlap_pct']}%)"
    )

    # 1. Verify all 30 SMILES via PubChem REST API at startup
    print("Verifying 30 compounds via PubChem REST API...")
    pubchem = verify_pubchem_library.remote(COMPOUND_LIBRARY)
    verified = pubchem["verified"]
    unresolved = pubchem["unresolved"]
    print(f"PubChem verified {len(verified)}/{len(COMPOUND_LIBRARY)}; unresolved={len(unresolved)}")
    if unresolved:
        print("Unresolved compounds:", unresolved)
    assert len(verified) >= 25, "Too many PubChem lookup failures"
    comp_meta = {c["name"]: c for c in verified}

    vllm_runner = VllmRunner()
    tf_runner = TransformersFallbackRunner()

    # 2. 1-cell smoke test (proves vLLM vs transformers fallback before full Stage A)
    print("\n--- Running 1-cell smoke test (Panobinostat on A549 cell 0) ---")
    smoke_task = [{"compound": comp_meta["Panobinostat"], "cell_idx": 0, "seed": 42}]
    smoke_res, smoke_info = run_stage_tasks(
        smoke_task, max_new_tokens=512, use_vllm=True, vllm_runner=vllm_runner, tf_runner=tf_runner
    )
    use_vllm = smoke_info["backend"].startswith("vllm")
    print(f"Smoke test passed via {smoke_info['backend']} ({smoke_info['gpu']}): {smoke_res[0]['tracked_lfc']}")

    # 3. Stage A: Coarse Screen (all verified compounds x 10 annotated A549 cells x 1 seed, 512 tokens)
    print(f"\n--- Stage A: {len(verified)} compounds x 10 A549 cells x 1 seed (512 tokens) ---")
    stage_a_tasks = [
        {"compound": c, "cell_idx": ci, "seed": 42}
        for c in verified
        for ci in range(10)
    ]
    stage_a_res, stage_a_info = run_stage_tasks(
        stage_a_tasks,
        max_new_tokens=512,
        use_vllm=use_vllm,
        vllm_runner=vllm_runner,
        tf_runner=tf_runner,
        chunk_size=15,
    )
    stage_a_summary = aggregate_compound_stats(stage_a_res, comp_meta)
    print(f"Stage A done in {stage_a_info['elapsed_sec']}s. Top 7 Stage A:")
    for row in stage_a_summary[:7]:
        print(
            f"  {row['compound']:14s} role={row['role']:8s} score={row['immune_score']:+.4f} "
            f"stress={row['stress_flagged']} B2M={row['gene_stats']['B2M']['cell_level']['mean']:+.4f}"
        )

    # Select top 5 non-control (or top overall test) hits + 2 controls (1 pos, 1 neg) for Stage B
    test_ranked = [r["compound"] for r in stage_a_summary if r["role"] == "test"]
    top5 = test_ranked[:5]
    controls_pick = []
    # Pick top positive control (Panobinostat or Trametinib) + negative control (Ruxolitinib)
    pos_ranked = [r["compound"] for r in stage_a_summary if r["role"] == "pos_ctrl"]
    if pos_ranked:
        controls_pick.append(pos_ranked[0])
    if "Ruxolitinib" in comp_meta:
        controls_pick.append("Ruxolitinib")
    stage_b_compounds = [comp_meta[name] for name in (top5 + controls_pick)]

    # 4. Stage B: Deep Validation (7 compounds x 20 annotated A549 cells x 3 seeds, 1024 tokens)
    print(
        f"\n--- Stage B: {len(stage_b_compounds)} compounds "
        f"({[c['name'] for c in stage_b_compounds]}) x 20 A549 cells x 3 seeds (1024 tokens) ---"
    )
    stage_b_tasks = [
        {"compound": c, "cell_idx": ci, "seed": seed}
        for c in stage_b_compounds
        for ci in range(20)
        for seed in (101, 202, 303)
    ]
    stage_b_res, stage_b_info = run_stage_tasks(
        stage_b_tasks,
        max_new_tokens=1024,
        use_vllm=use_vllm,
        vllm_runner=vllm_runner,
        tf_runner=tf_runner,
        chunk_size=21,
    )
    stage_b_summary = aggregate_compound_stats(stage_b_res, comp_meta)

    total_sec = round(time.time() - t_all, 2)

    # 5. Save full JSON & ranked CSV
    payload = {
        "version": "v3",
        "model_id": MODEL_ID,
        "decoder": "tahoe",
        "a549_metadata": {
            "source_dataset": a549_meta["source_dataset"],
            "cell_line": a549_meta["cell_line"],
            "cell_line_id": a549_meta["cell_line_id"],
            "depmap_id": a549_meta["depmap_id"],
            "vehicle": a549_meta["vehicle"],
            "n_pseudobulk_cells": len(a549_meta["cells"]),
            "overlap_pct": a549_meta["overlap_pct"],
        },
        "pubchem": {"verified_count": len(verified), "unresolved": unresolved, "compounds": verified},
        "smoke_test": {"info": smoke_info, "result": smoke_res},
        "stage_a": {"info": stage_a_info, "summary": stage_a_summary, "records": stage_a_res},
        "stage_b": {
            "selected_compounds": [c["name"] for c in stage_b_compounds],
            "info": stage_b_info,
            "summary": stage_b_summary,
            "records": stage_b_res,
        },
        "wall_clock_sec": total_sec,
    }
    json_path = OUT_DIR / "results" / "round1_a549_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "results" / "round1_a549_ranked_hits.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "stage",
            "rank",
            "compound",
            "class",
            "role",
            "n_cells",
            "n_obs",
            "immune_score",
            "stress_flagged",
            "PPP1R15A_mean_lfc",
            "HSPA5_mean_lfc",
        ]
        for g in IMMUNE_GENES:
            header.extend([f"{g}_mean", f"{g}_sd", f"{g}_pct_gt_0.05", f"{g}_tstat"])
        writer.writerow(header)

        for stage_name, summary_list in (("Stage_B", stage_b_summary), ("Stage_A", stage_a_summary)):
            for rank_idx, row in enumerate(summary_list, start=1):
                vals = [
                    stage_name,
                    rank_idx,
                    row["compound"],
                    row["class"],
                    row["role"],
                    row["n_cells"],
                    row["n_obs"],
                    row["immune_score"],
                    row["stress_flagged"],
                    row["PPP1R15A_mean_lfc"],
                    row["HSPA5_mean_lfc"],
                ]
                for g in IMMUNE_GENES:
                    st = row["gene_stats"][g]["cell_level"]
                    vals.extend([st["mean"], st["sd"], st["pct_gt_0_05"], st["t_stat"]])
                writer.writerow(vals)

    print(f"\nCompleted v3 screen in {total_sec}s! Saved {json_path} and {csv_path}")

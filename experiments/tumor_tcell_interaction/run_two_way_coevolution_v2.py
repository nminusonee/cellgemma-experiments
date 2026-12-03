import csv
import json
import math
from pathlib import Path
import time

import modal

APP_NAME = "cellgemma-tumor-tcell-coevolution-v2"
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

COMPOUND_NAMES = ["Binimetinib", "Afatinib", "Trametinib", "Panobinostat"]

TUMOR_TRACK_GENES = [
    "B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274",
    "STAT1", "IRF1", "PPP1R15A", "HSPA5", "MYC",
    "CXCL10", "CCL5", "TGFB1", "IL6", "VEGFA", "SPP1", "MIF",
]

TUMOR_SECRETED_LIGANDS = ["TGFB1", "IL6", "CCL5", "CXCL10", "VEGFA", "SPP1", "MIF"]

TCELL_TRACK_GENES = [
    "IFNG", "TNF", "IL2", "GZMB", "PRF1", "NKG7",
    "STAT1", "IRF1", "ISG15", "GBP1", "CD69", "TBX21",
    "PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX",
    "PPP1R15A", "HSPA5",
]

TCELL_EFFECTOR_GENES = ["IFNG", "TNF", "GZMB", "PRF1", "STAT1", "IRF1", "ISG15", "GBP1"]
TCELL_EXHAUSTION_GENES = ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX"]

vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm",
    "huggingface_hub",
    "safetensors",
    "numpy",
)

tf_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface_hub",
)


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

    kg_raw = _load_hf_json("kg_sentences.json")
    kg_sentences = {k.upper(): v.strip() for k, v in kg_raw.items()}
    return decoders, kg_sentences


def _top_genes(v, genes: list[str], k: int = 1000) -> str:
    import numpy as np

    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def _build_prompt(genes, cur_expr, baseline, pert_text: str) -> str:
    prompt = (
        f"{PREAMBLE}\n\n{pert_text}\n\n"
        f"Source: {_top_genes(cur_expr, genes)}\n\n"
        f"Mean Global prediction: {_top_genes(baseline, genes)}\n"
        "Target: "
    )
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def _format_pert(drugs: list[dict], cytokines: list[str], kg_sentences: dict) -> str:
    blocks = []
    for d in drugs:
        blocks.append(
            f"Drug name: {d['name']}\n"
            f"Drug SMILES: {d['smiles']}\n"
            f"Concentration: {d['concentration']}"
        )
    for g in cytokines:
        gu = g.upper()
        if gu in kg_sentences:
            blocks.append(f"{gu}: {kg_sentences[gu]}")
    return "\n\n".join(blocks)


def _decode_residual(text: str, gene_to_idx: dict, ref_baseline, decoder):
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
                ctrl_vals.append(ref_baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual[idxs] = deltas.cpu().numpy().flatten()

    return residual, len(up), len(down)


@app.cls(
    gpu="A100",
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=1800,
)
class TwoWayCoevolutionV2Runner:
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
    def run_coevolution(
        self,
        tumor_controls_by_line: dict,
        tcell_controls: dict,
        arms: list[dict],
        n_pairs: int = 6,
        seeds: list[int] = [101, 202],
        n_turns: int = 3,
    ) -> dict:
        if self.llm is None:
            return {"ok": False, "error": self.vllm_error, "gpu": self.gpu_name}

        import numpy as np
        from vllm import SamplingParams

        decoders, kg_sentences = _load_decoders_and_kg()
        hf_cache.commit()

        tahoe_dec = decoders["tahoe"]["decoder"]
        tahoe_md = decoders["tahoe"]["mean_deltas"]
        prepped_tumors = {}
        for line_name, payload in tumor_controls_by_line.items():
            genes = [g.upper() for g in payload["genes"]]
            g2i = {g: i for i, g in enumerate(genes)}
            mean_vec = np.array([tahoe_md[g] for g in genes], dtype=np.float32)
            cells = [np.array(c["expression"], dtype=np.float32) for c in payload["cells"]]
            prepped_tumors[line_name] = {"genes": genes, "g2i": g2i, "mean_vec": mean_vec, "cells": cells}

        dong_dec = decoders["dong"]["decoder"]
        dong_md = decoders["dong"]["mean_deltas"]
        t_genes = [g.upper() for g in tcell_controls["genes"]]
        t_g2i = {g: i for i, g in enumerate(t_genes)}
        t_mean_vec = np.array([dong_md[g] for g in t_genes], dtype=np.float32)
        t_cells = [np.array(c["expression"], dtype=np.float32) for c in tcell_controls["cells"]]

        trajs = []
        for arm in arms:
            line = arm["cell_line"]
            for pi in range(n_pairs):
                for s in seeds:
                    x0 = prepped_tumors[line]["cells"][pi].copy()
                    y0 = t_cells[pi].copy()
                    trajs.append({
                        "arm": arm["label"],
                        "cell_line": line,
                        "drugs": arm["drugs"],
                        "pair_idx": pi,
                        "seed": s,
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

        t_start = time.time()

        for turn in range(1, n_turns + 1):
            # ------------------------------------------------------------------
            # HALF-STEP A: Immune (CD8+ T cell) -> Tumor (tahoe decoder, 4096 tok)
            # v2 Fix 1: Apply mean_delta_global on Turn 1 only; Turns 2-3 apply
            #           residual-only updates (eliminating linear global drift).
            # v2 Fix 2: Scale-calibrated Effector/Exhaustion ratio gate (>= 3.0).
            # ------------------------------------------------------------------
            tumor_prompts, tumor_sparams, tumor_signals = [], [], []
            for tr in trajs:
                tinfo = prepped_tumors[tr["cell_line"]]
                if turn == 1:
                    cyts = ["IFNG"]
                else:
                    eff = tr["last_tcell_eff"]
                    exh = max(0.25, tr["last_tcell_exh"])
                    eff_exh_ratio = eff / exh
                    tumor_vis = tr["last_tumor_immune_score"]
                    tumor_pdl1 = tr["last_tumor_cd274"]

                    cyts = []
                    if tumor_vis >= 0.02 and tumor_pdl1 < 0.05 and eff_exh_ratio >= 3.0:
                        cyts.append("IFNG")
                        if eff_exh_ratio >= 5.0 or tr["last_tcell_lfc"].get("GZMB", 0.0) > 0.30:
                            cyts.append("TNF")

                if not tr["drugs"] and not cyts:
                    tumor_signals.append([])
                    tumor_prompts.append(None)
                    tumor_sparams.append(None)
                else:
                    pert_text = _format_pert(tr["drugs"], cyts, kg_sentences)
                    prompt_baseline = (
                        np.maximum(0.0, tr["x_cur"] + tinfo["mean_vec"])
                        if turn == 1
                        else tr["x_cur"]
                    )
                    tumor_signals.append(cyts)
                    tumor_prompts.append(_build_prompt(tinfo["genes"], tr["x_cur"], prompt_baseline, pert_text))
                    tumor_sparams.append(
                        SamplingParams(
                            temperature=0.7,
                            max_tokens=4096,
                            seed=tr["seed"] + turn * 1000,
                            stop=["<turn|>"],
                        )
                    )

            active_idx = [i for i, p in enumerate(tumor_prompts) if p is not None]
            tumor_outs_map = {}
            if active_idx:
                outs = self.llm.generate(
                    [tumor_prompts[i] for i in active_idx],
                    [tumor_sparams[i] for i in active_idx],
                )
                for idx, out in zip(active_idx, outs):
                    tumor_outs_map[idx] = out

            turn_tumor_records = []
            for i, tr in enumerate(trajs):
                tinfo = prepped_tumors[tr["cell_line"]]
                if i in tumor_outs_map:
                    out = tumor_outs_map[i]
                    text = out.outputs[0].text.strip()
                    gen_toks = len(out.outputs[0].token_ids)
                    ref_base = (
                        np.maximum(0.0, tr["x_cur"] + tinfo["mean_vec"])
                        if turn == 1
                        else tr["x_cur"]
                    )
                    residual, n_up, n_dn = _decode_residual(text, tinfo["g2i"], ref_base, tahoe_dec)
                    # Turn 1: full baseline + residual; Turns 2-3: damped residual-only update (0.5x) to prevent runaway saturation
                    if turn == 1:
                        tr["x_cur"] = np.maximum(0.0, ref_base + residual)
                    else:
                        tr["x_cur"] = np.maximum(0.0, tr["x_cur"] + 0.5 * residual)
                    trunc = gen_toks >= 4096
                else:
                    gen_toks, trunc = 0, False

                cum_lfc_vec = tr["x_cur"] - tr["x0"]
                tracked = {
                    g: round(float(cum_lfc_vec[tinfo["g2i"][g]]), 5)
                    for g in TUMOR_TRACK_GENES
                    if g in tinfo["g2i"]
                }
                mhc_gain = sum(tracked.get(g, 0.0) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB"))
                cd274 = tracked.get("CD274", 0.0)
                immune_score = round(mhc_gain - max(0.0, cd274), 5)

                tr["last_tumor_lfc"] = tracked
                tr["last_tumor_immune_score"] = immune_score
                tr["last_tumor_cd274"] = cd274
                turn_tumor_records.append({
                    "signals_in": tumor_signals[i],
                    "gen_tokens": gen_toks,
                    "truncated": trunc,
                    "immune_score": immune_score,
                    "tracked_lfc": tracked,
                })

            # ------------------------------------------------------------------
            # HALF-STEP B: Tumor -> Immune (CD8+ T cell, dong decoder, 4096 tok)
            # ------------------------------------------------------------------
            tcell_prompts, tcell_sparams, tcell_signals = [], [], []
            for tr in trajs:
                tlfc = tr["last_tumor_lfc"]
                sec_hits = sorted(
                    [(tlfc.get(g, 0.0), g) for g in TUMOR_SECRETED_LIGANDS if tlfc.get(g, 0.0) > 0.05],
                    reverse=True,
                )
                cyts_to_t = [g for _, g in sec_hits[:2]]

                if tr["last_tumor_immune_score"] >= 0.08 and tr["last_tumor_cd274"] < 0.05:
                    if "IL2" not in cyts_to_t:
                        cyts_to_t.append("IL2")
                    if "IFNG" not in cyts_to_t:
                        cyts_to_t.append("IFNG")
                elif tr["last_tumor_immune_score"] < 0.02 or tr["last_tumor_cd274"] >= 0.05:
                    if "TGFB1" not in cyts_to_t:
                        cyts_to_t.append("TGFB1")
                    if "IL10" not in cyts_to_t:
                        cyts_to_t.append("IL10")
                else:
                    if not cyts_to_t:
                        cyts_to_t.append("IL2")

                pert_text = _format_pert([], cyts_to_t, kg_sentences)
                prompt_baseline = (
                    np.maximum(0.0, tr["y_cur"] + t_mean_vec)
                    if turn == 1
                    else tr["y_cur"]
                )
                tcell_signals.append(cyts_to_t)
                tcell_prompts.append(_build_prompt(t_genes, tr["y_cur"], prompt_baseline, pert_text))
                tcell_sparams.append(
                    SamplingParams(
                        temperature=0.7,
                        max_tokens=4096,
                        seed=tr["seed"] + turn * 2000,
                        stop=["<turn|>"],
                    )
                )

            tcell_outs = self.llm.generate(tcell_prompts, tcell_sparams)

            for i, (tr, out) in enumerate(zip(trajs, tcell_outs)):
                text = out.outputs[0].text.strip()
                gen_toks = len(out.outputs[0].token_ids)
                ref_base = (
                    np.maximum(0.0, tr["y_cur"] + t_mean_vec)
                    if turn == 1
                    else tr["y_cur"]
                )
                residual, n_up, n_dn = _decode_residual(text, t_g2i, ref_base, dong_dec)
                if turn == 1:
                    tr["y_cur"] = np.maximum(0.0, ref_base + residual)
                else:
                    tr["y_cur"] = np.maximum(0.0, tr["y_cur"] + 0.5 * residual)

                cum_lfc_vec = tr["y_cur"] - tr["y0"]
                tracked = {
                    g: round(float(cum_lfc_vec[t_g2i[g]]), 5)
                    for g in TCELL_TRACK_GENES
                    if g in t_g2i
                }
                eff_score = round(sum(tracked.get(g, 0.0) for g in TCELL_EFFECTOR_GENES), 5)
                exh_score = round(sum(tracked.get(g, 0.0) for g in TCELL_EXHAUSTION_GENES), 5)
                eff_exh_ratio = round(eff_score / max(0.25, exh_score), 3)

                tr["last_tcell_lfc"] = tracked
                tr["last_tcell_eff"] = eff_score
                tr["last_tcell_exh"] = exh_score

                tr["history"].append({
                    "turn": turn,
                    "tumor": turn_tumor_records[i],
                    "tcell": {
                        "signals_in": tcell_signals[i],
                        "gen_tokens": gen_toks,
                        "truncated": gen_toks >= 4096,
                        "effector_score": eff_score,
                        "exhaustion_score": exh_score,
                        "eff_exh_ratio": eff_exh_ratio,
                        "tracked_lfc": tracked,
                    },
                })

            print(f"Completed v2 drift-free Turn {turn}/{n_turns} ({len(trajs)} pairs)", flush=True)

        clean_trajs = [
            {
                "arm": tr["arm"],
                "cell_line": tr["cell_line"],
                "pair_idx": tr["pair_idx"],
                "seed": tr["seed"],
                "history": tr["history"],
            }
            for tr in trajs
        ]
        result = {
            "ok": True,
            "experiment": "two_way_tumor_tcell_coevolution_v2",
            "backend": self.backend,
            "gpu": self.gpu_name,
            "load_sec": self.load_sec,
            "elapsed_sec": round(time.time() - t_start, 2),
            "trajectories": clean_trajs,
        }
        vol_out = Path("/root/.cache/huggingface/coevolution_results")
        vol_out.mkdir(parents=True, exist_ok=True)
        (vol_out / "two_way_coevolution_v2_raw.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        hf_cache.commit()
        return result


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    var = sum((x - m) ** 2 for x in vals) / max(1, n - 1) if n > 1 else 0.0
    return round(m, 5), round(math.sqrt(var), 5)


@app.local_entrypoint()
def main():
    t_all = time.time()
    this_dir = Path(__file__).resolve().parent
    repo_root = this_dir.parents[1]
    a549_path = repo_root / "experiments" / "tahoe_drug_screen" / "controls" / "a549_controls.json"
    colo_path = repo_root / "experiments" / "tahoe_drug_screen" / "controls" / "colo205_controls.json"
    tcell_path = this_dir / "controls" / "cd8_tcell_controls.json"
    results_dir = this_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    a549 = json.loads(a549_path.read_text(encoding="utf-8"))
    colo = json.loads(colo_path.read_text(encoding="utf-8"))
    tcells = json.loads(tcell_path.read_text(encoding="utf-8"))

    pub = verify_pubchem_names.remote(COMPOUND_NAMES)
    assert not pub["unresolved"], f"Unresolved PubChem: {pub['unresolved']}"
    smap = pub["smiles_map"]

    def _d(name, conc):
        return {"name": name, "smiles": smap[name]["smiles"], "concentration": conc}

    arms = [
        {"label": "A549_Untreated", "cell_line": "A549", "drugs": []},
        {"label": "A549_Binimetinib_0.25uM", "cell_line": "A549", "drugs": [_d("Binimetinib", "0.25 uM")]},
        {"label": "A549_Afatinib_0.5uM", "cell_line": "A549", "drugs": [_d("Afatinib", "0.5 uM")]},
        {"label": "A549_Panobinostat_0.5uM", "cell_line": "A549", "drugs": [_d("Panobinostat", "0.5 uM")]},
        {"label": "COLO205_Binimetinib_0.25uM", "cell_line": "COLO205", "drugs": [_d("Binimetinib", "0.25 uM")]},
        {"label": "COLO205_Trametinib_0.25uM", "cell_line": "COLO205", "drugs": [_d("Trametinib", "0.25 uM")]},
    ]

    print(f"Launching v2 drift-free 4096-token two-way simulation (6 arms x 10 pairs x 3 turns x 2 cells = 360 gens)...")
    runner = TwoWayCoevolutionV2Runner()
    out = runner.run_coevolution.remote(
        {"A549": a549, "COLO205": colo},
        tcells,
        arms,
        n_pairs=5,
        seeds=[101, 202],
        n_turns=3,
    )
    assert out.get("ok"), f"vLLM failed: {out.get('error')}"

    summary_rows = []
    for arm in arms:
        lbl = arm["label"]
        arm_trajs = [t for t in out["trajectories"] if t["arm"] == lbl]
        for turn in (1, 2, 3):
            t_recs = [t["history"][turn - 1] for t in arm_trajs]
            t_imm_m, t_imm_sd = _mean_sd([r["tumor"]["immune_score"] for r in t_recs])
            t_b2m_m, _ = _mean_sd([r["tumor"]["tracked_lfc"]["B2M"] for r in t_recs])
            t_hlaa_m, _ = _mean_sd([r["tumor"]["tracked_lfc"]["HLA-A"] for r in t_recs])
            t_hlab_m, _ = _mean_sd([r["tumor"]["tracked_lfc"]["HLA-B"] for r in t_recs])
            t_pdl1_m, _ = _mean_sd([r["tumor"]["tracked_lfc"]["CD274"] for r in t_recs])
            t_ppp_m, _ = _mean_sd([r["tumor"]["tracked_lfc"]["PPP1R15A"] for r in t_recs])
            t_trunc = round(100.0 * sum(1 for r in t_recs if r["tumor"]["truncated"]) / len(t_recs), 1)

            tc_eff_m, tc_eff_sd = _mean_sd([r["tcell"]["effector_score"] for r in t_recs])
            tc_exh_m, tc_exh_sd = _mean_sd([r["tcell"]["exhaustion_score"] for r in t_recs])
            tc_ratio_m, _ = _mean_sd([r["tcell"]["eff_exh_ratio"] for r in t_recs])
            tc_stat1_m, _ = _mean_sd([r["tcell"]["tracked_lfc"]["STAT1"] for r in t_recs])
            tc_isg15_m, _ = _mean_sd([r["tcell"]["tracked_lfc"]["ISG15"] for r in t_recs])
            tc_gzmb_m, _ = _mean_sd([r["tcell"]["tracked_lfc"]["GZMB"] for r in t_recs])
            tc_trunc = round(100.0 * sum(1 for r in t_recs if r["tcell"]["truncated"]) / len(t_recs), 1)

            t_engaged_pct = round(100.0 * sum(1 for r in t_recs if "IFNG" in r["tumor"]["signals_in"]) / len(t_recs), 1)
            t_tnf_pct = round(100.0 * sum(1 for r in t_recs if "TNF" in r["tumor"]["signals_in"]) / len(t_recs), 1)
            t_reinf_pct = round(100.0 * sum(1 for r in t_recs if "IL2" in r["tcell"]["signals_in"] and "IFNG" in r["tcell"]["signals_in"]) / len(t_recs), 1)
            t_escape_pct = round(100.0 * sum(1 for r in t_recs if "TGFB1" in r["tcell"]["signals_in"] and "IL10" in r["tcell"]["signals_in"]) / len(t_recs), 1)

            summary_rows.append({
                "arm": lbl,
                "cell_line": arm["cell_line"],
                "turn": turn,
                "n_pairs": len(t_recs),
                "tumor_immune_score_mean": t_imm_m,
                "tumor_immune_score_sd": t_imm_sd,
                "tumor_B2M_mean": t_b2m_m,
                "tumor_HLA-A_mean": t_hlaa_m,
                "tumor_HLA-B_mean": t_hlab_m,
                "tumor_CD274_mean": t_pdl1_m,
                "tumor_PPP1R15A_mean": t_ppp_m,
                "tumor_truncation_pct": t_trunc,
                "tcell_engaged_pct": t_engaged_pct,
                "tcell_tnf_amplified_pct": t_tnf_pct,
                "tcell_reinforced_pct": t_reinf_pct,
                "tumor_escape_signal_pct": t_escape_pct,
                "tcell_effector_score_mean": tc_eff_m,
                "tcell_effector_score_sd": tc_eff_sd,
                "tcell_exhaustion_score_mean": tc_exh_m,
                "tcell_exhaustion_score_sd": tc_exh_sd,
                "tcell_eff_exh_ratio_mean": tc_ratio_m,
                "tcell_STAT1_mean": tc_stat1_m,
                "tcell_ISG15_mean": tc_isg15_m,
                "tcell_GZMB_mean": tc_gzmb_m,
                "tcell_truncation_pct": tc_trunc,
            })

    total_sec = round(time.time() - t_all, 2)
    payload = {
        "experiment": "two_way_tumor_tcell_coevolution_v2",
        "backend": out["backend"],
        "gpu": out["gpu"],
        "load_sec": out["load_sec"],
        "batch_elapsed_sec": out["elapsed_sec"],
        "wall_clock_sec": total_sec,
        "pubchem": smap,
        "summary": summary_rows,
        "trajectories": out["trajectories"],
    }

    json_path = results_dir / "two_way_coevolution_v2_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = results_dir / "two_way_coevolution_v2_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Completed v2 co-evolution in {total_sec}s! Saved {json_path} and {csv_path}")

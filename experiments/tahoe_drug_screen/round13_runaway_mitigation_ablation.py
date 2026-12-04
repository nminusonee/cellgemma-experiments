"""Round 13 — Bimodal Runaway Generation Diagnosis & Mitigation Ablation (460 jobs, A100).

Tests whether repetition_penalty, lower temperature, greedy decoding, and first-occurrence
token deduplication cure google/cellgemma-e4b's bimodal runaway non-terminating loops on
both tahoe PB20 tumor lines and dong PBMC3k CD8+ T cells, while preserving Tahoe-100M
experimental accuracy (anchored on COLO 205 + Afatinib 0.5 uM).

460 total generations (max_model_len=12288, max_tokens=4096, stop=["<turn|>"], native bfloat16):
  Part 1 (360 jobs, tahoe PB20):
      4 arms (COLO205 Combo, Hs766T Combo, SNU423 Combo, COLO205 Afatinib_0.5uM)
      x 5 sampling regimes (R0 baseline T=0.7/rp=1.0, R1 T=0.7/rp=1.05, R2 T=0.7/rp=1.10,
        R3 T=0.3/rp=1.05, R4 greedy T=0.0/rp=1.05).
  Part 2 (100 jobs, dong PBMC3k CD8+ T cells):
      5 conditions (Stim_IFNG+TNF, Binimetinib_0.25uM+Stim, Afatinib_0.25uM+Stim,
        Panobinostat_0.5uM+Stim, Ipatasertib_0.25uM+Stim)
      x 2 mitigated regimes (R1 T=0.7/rp=1.05, R3 T=0.3/rp=1.05) x 10 cells.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import modal

APP_NAME = "cellgemma-round13-runaway-mitigation"
MODEL_ID = "google/cellgemma-e4b"
VOL_OUT = "/root/.cache/huggingface/tahoe_results/round13_runaway_mitigation_raw.json"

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
    ("Binimetinib", ["Binimetinib"]),
    ("Afatinib", ["Afatinib"]),
    ("Panobinostat", ["Panobinostat"]),
    ("Ipatasertib", ["Ipatasertib"]),
]

TAHOE_TRACK_GENES = [
    "B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274",
    "STAT1", "IRF1", "PPP1R15A", "HSPA5", "MYC",
]
DONG_EFFECTOR_GENES = ["IFNG", "TNF", "GZMB", "PRF1", "GZMA", "NKG7", "IL2"]
DONG_EXHAUSTION_GENES = ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "CTLA4", "ENTPD1"]
DONG_MEMORY_GENES = ["TCF7", "IL7R", "CCR7", "SELL", "CD69", "MKI67"]
DONG_STRESS_GENES = ["PPP1R15A", "HSPA5", "BCL2", "FAS", "CASP3"]
DONG_TRACK_GENES = DONG_EFFECTOR_GENES + DONG_EXHAUSTION_GENES + DONG_MEMORY_GENES + DONG_STRESS_GENES

vllm_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "vllm",
    "huggingface_hub",
    "safetensors",
    "numpy",
)


def _fetch_smiles(specs: list[tuple[str, list[str]]]) -> dict[str, str]:
    import urllib.parse
    import urllib.request

    out: dict[str, str] = {}
    for canonical, aliases in specs:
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
            raise RuntimeError(f"PubChem lookup failed for {canonical}: {last_err}")
        out[canonical] = smi.strip()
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


def _decode_dual(text: str, gene_to_idx: dict[str, int], ref_baseline, decoder):
    """Return both raw residual (legacy overwrite behavior) and first-occurrence deduplicated residual,
    plus token-level repetition and sign-conflict diagnostics."""
    import numpy as np
    import torch

    tokens = text.split()
    raw_up, raw_down = [], []
    dedup_up, dedup_down = [], []
    seen = set()
    up_set, down_set = set(), set()

    for t in tokens:
        if len(t) < 2 or t[0] not in ("+", "-"):
            continue
        g = t[1:].upper()
        if g not in gene_to_idx:
            continue
        if t[0] == "+":
            raw_up.append(g)
            up_set.add(g)
            if g not in seen:
                seen.add(g)
                dedup_up.append(g)
        else:
            raw_down.append(g)
            down_set.add(g)
            if g not in seen:
                seen.add(g)
                dedup_down.append(g)

    def _run_dec(up_list, down_list):
        resid = np.zeros_like(ref_baseline)
        if up_list or down_list:
            task_oh = [0.0] * 7 + [1.0]
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up_list), (0.0, down_list)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up_list)), float(len(down_list))] + task_oh)
                    ctrl_vals.append(float(ref_baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            resid[idxs] = deltas.cpu().numpy().flatten()
        return resid

    raw_resid = _run_dec(raw_up, raw_down)
    dedup_resid = _run_dec(dedup_up, dedup_down)
    n_valid = len(raw_up) + len(raw_down)
    n_unique = len(seen)
    dup_pct = round(100.0 * (n_valid - n_unique) / n_valid, 2) if n_valid > 0 else 0.0
    sign_conflicts = len(up_set & down_set)
    diag = {
        "n_valid_gene_tokens": n_valid,
        "n_unique_genes": n_unique,
        "duplicate_token_pct": dup_pct,
        "sign_conflict_genes": sign_conflicts,
        "n_raw_up": len(raw_up),
        "n_raw_down": len(raw_down),
        "n_dedup_up": len(dedup_up),
        "n_dedup_down": len(dedup_down),
    }
    return raw_resid, dedup_resid, diag


@app.function(
    image=vllm_image,
    gpu="A100",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=2400,
)
def run_ablation(tumor_controls: dict, cd8_controls: dict) -> dict:
    import numpy as np
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    smiles_map = _fetch_smiles(COMPOUND_SPECS)
    decoders, kg = _load_decoders_and_kg()
    tahoe_dec = decoders["tahoe"]["decoder"]
    tahoe_md = decoders["tahoe"]["mean_deltas"]
    dong_dec = decoders["dong"]["decoder"]
    dong_md = decoders["dong"]["mean_deltas"]

    llm = None
    backend = None
    last_err = None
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
        raise RuntimeError(f"vLLM failed to load: {last_err}")

    def drug_dict(name: str, conc: str) -> dict:
        return {"name": name, "smiles": smiles_map[name], "concentration": conc}

    # Prep PB20 tumor lines
    prepped_tumors = {}
    for line_key, cdata in tumor_controls.items():
        genes = [g.upper() for g in cdata["genes"]]
        g2i = {g: i for i, g in enumerate(genes)}
        mean_vec = np.array([tahoe_md.get(g, 0.0) for g in genes], dtype=np.float32)
        ctrls, bases, srcs, means = [], [], [], []
        for cell in cdata["cells"][:10]:
            c = np.array(cell["expression"], dtype=np.float32)
            assert int((c > 0).sum()) >= 2000
            b = np.maximum(0.0, c + mean_vec)
            ctrls.append(c)
            bases.append(b)
            srcs.append(_top_genes(c, genes))
            means.append(_top_genes(b, genes))
        prepped_tumors[line_key] = {
            "genes": genes, "g2i": g2i, "ctrls": ctrls, "bases": bases, "srcs": srcs, "means": means
        }

    # Prep PBMC3k CD8+ T cells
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

    # =========================================================================
    # PART 1: Tahoe PB20 Sampling Mitigation Ablation (360 jobs)
    # =========================================================================
    tahoe_arms = [
        ("COLO205", "Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ("Hs766T", "Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ("SNU423", "Combo_Binimetinib+IFNG", _format_pert([drug_dict("Binimetinib", "0.5 uM")], ["IFNG"], kg)),
        ("COLO205", "Afatinib_0.5uM", _format_pert([drug_dict("Afatinib", "0.5 uM")], [], kg)),
    ]
    regimes = [
        ("R0_T0.7_rp1.00", 0.7, 1.00, [101, 202]),
        ("R1_T0.7_rp1.05", 0.7, 1.05, [101, 202]),
        ("R2_T0.7_rp1.10", 0.7, 1.10, [101, 202]),
        ("R3_T0.3_rp1.05", 0.3, 1.05, [101, 202]),
        ("R4_T0.0_rp1.05", 0.0, 1.05, [101]),
    ]

    p1_jobs, p1_prompts, p1_sparams = [], [], []
    for rname, temp, rp, seeds in regimes:
        for line_key, label, pert_text in tahoe_arms:
            lc = prepped_tumors[line_key]
            for ci in range(10):
                up = (
                    f"{PREAMBLE}\n\n{pert_text}\n\n"
                    f"Source: {lc['srcs'][ci]}\n\n"
                    f"Mean Global prediction: {lc['means'][ci]}\n"
                    "Target: "
                )
                fp = f"<bos><|turn>user\n{up}<turn|>\n<|turn>model\n"
                for sd in seeds:
                    p1_jobs.append((rname, temp, rp, line_key, label, ci, sd))
                    p1_prompts.append(fp)
                    p1_sparams.append(
                        SamplingParams(
                            temperature=temp,
                            repetition_penalty=rp,
                            max_tokens=4096,
                            seed=sd,
                            stop=["<turn|>"],
                        )
                    )

    print(f"Launching Part 1 ({len(p1_prompts)} tahoe ablation jobs)...", flush=True)
    t_p1 = time.time()
    p1_outs = llm.generate(p1_prompts, p1_sparams)
    p1_sec = round(time.time() - t_p1, 2)

    p1_records = []
    tail_samples = {}
    for (rname, temp, rp, line_key, label, ci, sd), out in zip(p1_jobs, p1_outs):
        comp = out.outputs[0]
        text = comp.text.strip()
        gen_toks = len(comp.token_ids)
        trunc = (comp.finish_reason == "length") or (gen_toks >= 4096)
        lc = prepped_tumors[line_key]
        raw_res, dedup_res, diag = _decode_dual(text, lc["g2i"], lc["bases"][ci], tahoe_dec)
        raw_lfc = (lc["bases"][ci] + raw_res) - lc["ctrls"][ci]
        dedup_lfc = (lc["bases"][ci] + dedup_res) - lc["ctrls"][ci]
        g2i = lc["g2i"]

        raw_genes = {g: round(float(raw_lfc[g2i[g]]), 5) for g in TAHOE_TRACK_GENES if g in g2i}
        dedup_genes = {g: round(float(dedup_lfc[g2i[g]]), 5) for g in TAHOE_TRACK_GENES if g in g2i}
        raw_imm = round(sum(raw_genes.get(g, 0.0) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB")) - max(0.0, raw_genes.get("CD274", 0.0)), 5)
        dedup_imm = round(sum(dedup_genes.get(g, 0.0) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB")) - max(0.0, dedup_genes.get("CD274", 0.0)), 5)

        tkey = f"{rname}|{line_key}|{label}"
        if tkey not in tail_samples:
            tail_samples[tkey] = {
                "truncated": trunc,
                "gen_tokens": gen_toks,
                "head_180": text[:180],
                "tail_220": text[-220:],
            }

        p1_records.append({
            "regime": rname,
            "temperature": temp,
            "repetition_penalty": rp,
            "cell_line": line_key,
            "label": label,
            "cell_idx": ci,
            "seed": sd,
            "gen_tokens": gen_toks,
            "finish_reason": comp.finish_reason,
            "truncated": trunc,
            "raw_immune_score": raw_imm,
            "dedup_immune_score": dedup_imm,
            "raw_B2M_resid": round(float(raw_res[g2i["B2M"]]), 5),
            "dedup_B2M_resid": round(float(dedup_res[g2i["B2M"]]), 5),
            "raw_genes": raw_genes,
            "dedup_genes": dedup_genes,
            "diag": diag,
        })

    # Summarize Part 1
    p1_summary = []
    for rname, temp, rp, _ in regimes:
        for line_key, label, _ in tahoe_arms:
            grp = [r for r in p1_records if r["regime"] == rname and r["cell_line"] == line_key and r["label"] == label]
            n = len(grp)
            p1_summary.append({
                "regime": rname,
                "temperature": temp,
                "repetition_penalty": rp,
                "cell_line": line_key,
                "label": label,
                "n_obs": n,
                "truncation_pct": round(100.0 * sum(1 for r in grp if r["truncated"]) / n, 1),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in grp) / n, 1),
                "mean_dup_tok_pct": round(sum(r["diag"]["duplicate_token_pct"] for r in grp) / n, 2),
                "mean_sign_conflicts": round(sum(r["diag"]["sign_conflict_genes"] for r in grp) / n, 2),
                "raw_immune_score": round(sum(r["raw_immune_score"] for r in grp) / n, 5),
                "dedup_immune_score": round(sum(r["dedup_immune_score"] for r in grp) / n, 5),
                "raw_B2M": round(sum(r["raw_genes"]["B2M"] for r in grp) / n, 5),
                "dedup_B2M": round(sum(r["dedup_genes"]["B2M"] for r in grp) / n, 5),
                "raw_PPP1R15A": round(sum(r["raw_genes"]["PPP1R15A"] for r in grp) / n, 5),
                "dedup_PPP1R15A": round(sum(r["dedup_genes"]["PPP1R15A"] for r in grp) / n, 5),
            })

    # =========================================================================
    # PART 2: Dong CD8+ T-Cell Safety Under Mitigated Sampling (100 jobs)
    # =========================================================================
    dong_conds = [
        ("Stim_IFNG+TNF", _format_pert([], ["IFNG", "TNF"], kg)),
        ("Binimetinib_0.25uM+Stim", _format_pert([drug_dict("Binimetinib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Afatinib_0.25uM+Stim", _format_pert([drug_dict("Afatinib", "0.25 uM")], ["IFNG", "TNF"], kg)),
        ("Panobinostat_0.5uM+Stim", _format_pert([drug_dict("Panobinostat", "0.5 uM")], ["IFNG", "TNF"], kg)),
        ("Ipatasertib_0.25uM+Stim", _format_pert([drug_dict("Ipatasertib", "0.25 uM")], ["IFNG", "TNF"], kg)),
    ]
    dong_regimes = [
        ("R1_T0.7_rp1.05", 0.7, 1.05),
        ("R3_T0.3_rp1.05", 0.3, 1.05),
    ]
    p2_jobs, p2_prompts, p2_sparams = [], [], []
    for rname, temp, rp in dong_regimes:
        for clabel, pert_text in dong_conds:
            for ci in range(10):
                up = (
                    f"{PREAMBLE}\n\n{pert_text}\n\n"
                    f"Source: {t_srcs[ci]}\n\n"
                    f"Mean Global prediction: {t_means[ci]}\n"
                    "Target: "
                )
                fp = f"<bos><|turn>user\n{up}<turn|>\n<|turn>model\n"
                p2_jobs.append((rname, temp, rp, clabel, ci))
                p2_prompts.append(fp)
                p2_sparams.append(
                    SamplingParams(
                        temperature=temp,
                        repetition_penalty=rp,
                        max_tokens=4096,
                        seed=101,
                        stop=["<turn|>"],
                    )
                )

    print(f"Launching Part 2 ({len(p2_prompts)} dong T-cell mitigation jobs)...", flush=True)
    t_p2 = time.time()
    p2_outs = llm.generate(p2_prompts, p2_sparams)
    p2_sec = round(time.time() - t_p2, 2)

    p2_records = []
    for (rname, temp, rp, clabel, ci), out in zip(p2_jobs, p2_outs):
        comp = out.outputs[0]
        text = comp.text.strip()
        gen_toks = len(comp.token_ids)
        trunc = (comp.finish_reason == "length") or (gen_toks >= 4096)
        raw_res, dedup_res, diag = _decode_dual(text, t_g2i, t_bases[ci], dong_dec)
        dedup_lfc = (t_bases[ci] + dedup_res) - t_ctrls[ci]
        gvals = {g: round(float(dedup_lfc[t_g2i[g]]), 5) for g in DONG_TRACK_GENES if g in t_g2i}
        eff = round(sum(gvals.get(g, 0.0) for g in DONG_EFFECTOR_GENES), 5)
        exh = round(sum(gvals.get(g, 0.0) for g in DONG_EXHAUSTION_GENES), 5)
        p2_records.append({
            "regime": rname,
            "condition": clabel,
            "cell_idx": ci,
            "gen_tokens": gen_toks,
            "finish_reason": comp.finish_reason,
            "truncated": trunc,
            "eff_sum": eff,
            "exh_sum": exh,
            "genes": gvals,
            "diag": diag,
        })

    p2_summary = []
    for rname, _, _ in dong_regimes:
        for clabel, _ in dong_conds:
            grp = [r for r in p2_records if r["regime"] == rname and r["condition"] == clabel]
            n = len(grp)
            eff_m = sum(r["eff_sum"] for r in grp) / n
            exh_m = sum(r["exh_sum"] for r in grp) / n
            p2_summary.append({
                "regime": rname,
                "condition": clabel,
                "n_obs": n,
                "truncation_pct": round(100.0 * sum(1 for r in grp if r["truncated"]) / n, 1),
                "mean_gen_tokens": round(sum(r["gen_tokens"] for r in grp) / n, 1),
                "mean_dup_tok_pct": round(sum(r["diag"]["duplicate_token_pct"] for r in grp) / n, 2),
                "eff_sum_mean": round(eff_m, 5),
                "exh_sum_mean": round(exh_m, 5),
                "rom": round(eff_m / max(0.25, exh_m), 4),
                "GZMB_mean": round(sum(r["genes"].get("GZMB", 0.0) for r in grp) / n, 5),
                "PDCD1_mean": round(sum(r["genes"].get("PDCD1", 0.0) for r in grp) / n, 5),
                "TOX_mean": round(sum(r["genes"].get("TOX", 0.0) for r in grp) / n, 5),
                "PPP1R15A_mean": round(sum(r["genes"].get("PPP1R15A", 0.0) for r in grp) / n, 5),
            })

    payload = {
        "experiment": "round13_runaway_mitigation_ablation",
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "backend": backend,
        "total_jobs": len(p1_records) + len(p2_records),
        "part1_sec": p1_sec,
        "part2_sec": p2_sec,
        "total_runtime_sec": round(time.time() - t0, 2),
        "part1_summary": p1_summary,
        "part2_summary": p2_summary,
        "tail_samples": tail_samples,
        "part1_records": p1_records,
        "part2_records": p2_records,
    }
    out_path = Path(VOL_OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    hf_cache.commit()
    print(f"Saved Round 13 ablation to {out_path} in {payload['total_runtime_sec']}s", flush=True)
    return payload


@app.local_entrypoint()
def main():
    repo_root = Path(__file__).resolve().parents[2]
    cdir = repo_root / "experiments" / "tahoe_drug_screen" / "controls"
    tpath = repo_root / "experiments" / "tumor_tcell_interaction" / "controls" / "cd8_tcell_controls.json"

    tumor_controls = {
        "COLO205": json.loads((cdir / "colo205_controls.json").read_text(encoding="utf-8")),
        "Hs766T": json.loads((cdir / "hs_766t_controls.json").read_text(encoding="utf-8")),
        "SNU423": json.loads((cdir / "snu_423_controls.json").read_text(encoding="utf-8")),
    }
    cd8_controls = json.loads(tpath.read_text(encoding="utf-8"))

    res = run_ablation.remote(tumor_controls, cd8_controls)

    res_dir = repo_root / "experiments" / "tahoe_drug_screen" / "results"
    out_json = res_dir / "round13_runaway_mitigation_results.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    for name, rows in [
        ("round13_tahoe_mitigation_summary.csv", res["part1_summary"]),
        ("round13_dong_mitigation_summary.csv", res["part2_summary"]),
    ]:
        with open(res_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"Wrote {out_json} and both summary CSVs ({res['total_jobs']} jobs, {res['total_runtime_sec']}s)")

"""Track 1 Round 10 — Pan-Cancer 20-Cell Pseudobulk Re-Validation (420 jobs, 4096 tokens).

Re-validates COLO 205, HT-29, Hs 766T (PDAC), and LOX-IMVI (BRAF melanoma) using
true 20-cell DMSO_TF pseudobulk controls (matching A549 and LoVo identically) to:
  1. Test whether single-drug truncation drops from 46%-90% (single-cell controls) to ~0%.
  2. Re-test the pan-cancer IFN-gamma Ceiling Rule free of input-sparsity confounding.
  3. Re-test whether COLO 205 + Tofacitinib JAKi sign-inversion persists on true pseudobulks.
  4. Report true residual-above-mean_delta_global consistency (B2M_pct_resid_gt_0.05).
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import modal

APP_NAME = "cellgemma-research-round10-pseudobulk-reval"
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

COMPOUND_SPECS = [
    ("Binimetinib", ["Binimetinib"]),
    ("Trametinib", ["Trametinib"]),
    ("Tofacitinib", ["Tofacitinib"]),
]

IMMUNE_GENES = ["B2M", "HLA-A", "HLA-B", "HLA-C", "GPNMB", "CD274", "STAT1", "IRF1"]
STRESS_GENES = ["PPP1R15A", "HSPA5"]
TRACK_GENES = IMMUNE_GENES + STRESS_GENES + ["MYC"]
STRESS_LFC_THRESHOLD = 0.20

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
            raise RuntimeError(f"No SMILES returned for {canonical_name}: {last_err}")
        out[canonical_name] = smi.strip()
    return out


def _load_tahoe_decoder_and_kg():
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

    cfg = _load_hf_json("decoders/tahoe/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    decoder = decoder.eval()
    mean_deltas = {k.upper(): float(v) for k, v in _load_hf_json("decoders/tahoe/mean_delta_global.json").items()}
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
    return pred_expr - ctrl_expr, residual_vec


@app.function(
    image=vllm_image,
    gpu="A100",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=2400,
)
def run_screen(
    controls_by_line: dict,
    compound_specs: list[tuple[str, list[str]]],
    seeds: list[int],
) -> dict:
    import urllib.parse
    import urllib.request
    import numpy as np
    from vllm import LLM, SamplingParams

    t0 = time.time()
    smiles_map: dict[str, str] = {}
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
            raise RuntimeError(f"No SMILES returned for {canonical_name}: {last_err}")
        smiles_map[canonical_name] = smi.strip()
    print("PubChem SMILES verified:", list(smiles_map.keys()), flush=True)

    decoder, mean_deltas, kg = _load_tahoe_decoder_and_kg()
    ifng_line = f"IFNG: {kg['IFNG']}"

    def drug_block(name: str, conc: str = "0.5 uM") -> str:
        return f"Drug name: {name}\nDrug SMILES: {smiles_map[name]}\nConcentration: {conc}"

    arm_specs = [
        ("COLO205_PB20_4096", "COLO205", [
            ("IFNG_alone", ifng_line),
            ("Binimetinib_0.5uM", drug_block("Binimetinib")),
            ("Combo_Binimetinib+IFNG", f"{drug_block('Binimetinib')}\n{ifng_line}"),
            ("Tofacitinib_0.5uM", drug_block("Tofacitinib")),
        ]),
        ("HT29_PB20_4096", "HT29", [
            ("IFNG_alone", ifng_line),
            ("Binimetinib_0.5uM", drug_block("Binimetinib")),
            ("Trametinib_0.5uM", drug_block("Trametinib")),
            ("Combo_Binimetinib+IFNG", f"{drug_block('Binimetinib')}\n{ifng_line}"),
        ]),
        ("Hs766T_PB20_4096", "Hs766T", [
            ("IFNG_alone", ifng_line),
            ("Binimetinib_0.5uM", drug_block("Binimetinib")),
            ("Combo_Binimetinib+IFNG", f"{drug_block('Binimetinib')}\n{ifng_line}"),
        ]),
        ("LOX_IMVI_PB20_4096", "LOX_IMVI", [
            ("IFNG_alone", ifng_line),
            ("Trametinib_0.5uM", drug_block("Trametinib")),
            ("Combo_Trametinib+IFNG", f"{drug_block('Trametinib')}\n{ifng_line}"),
        ]),
    ]

    line_cache = {}
    for line_key, cdata in controls_by_line.items():
        genes = [g.upper() for g in cdata["genes"]]
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
        ctrls, bases, srcs, means = [], [], [], []
        for cell in cdata["cells"][:10]:
            c = np.array(cell["expression"], dtype=np.float32)
            assert int((c > 0).sum()) >= 2000, f"{line_key} control is too sparse ({int((c > 0).sum())} nz genes)!"
            b = np.maximum(0.0, c + mean_vec)
            ctrls.append(c)
            bases.append(b)
            srcs.append(_top_genes(c, genes))
            means.append(_top_genes(b, genes))
        line_cache[line_key] = {
            "genes": genes,
            "gene_to_idx": gene_to_idx,
            "ctrls": ctrls,
            "bases": bases,
            "srcs": srcs,
            "means": means,
        }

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

    jobs, prompts, sparams = [], [], []
    for arm_name, line_key, conds in arm_specs:
        lc = line_cache[line_key]
        for label, pert_text in conds:
            for ci in range(len(lc["ctrls"])):
                uprompt = (
                    f"{PREAMBLE}\n\n{pert_text}\n\n"
                    f"Source: {lc['srcs'][ci]}\n\n"
                    f"Mean Global prediction: {lc['means'][ci]}\n"
                    "Target: "
                )
                full = f"<bos><|turn>user\n{uprompt}<turn|>\n<|turn>model\n"
                for sd in seeds:
                    jobs.append((arm_name, line_key, label, ci, sd))
                    prompts.append(full)
                    sparams.append(
                        SamplingParams(
                            temperature=0.7,
                            max_tokens=4096,
                            seed=sd,
                            stop_token_ids=stop_ids,
                        )
                    )

    print(f"Launching {len(prompts)} Round 10 20-cell pseudobulk re-validation jobs...", flush=True)
    outputs = llm.generate(prompts, sparams)

    records = []
    for (arm_name, line_key, label, ci, sd), out in zip(jobs, outputs):
        comp = out.outputs[0]
        text = comp.text.strip()
        truncated = comp.finish_reason == "length"
        lc = line_cache[line_key]
        lfc, resid = _reconstruct_lfc(text, lc["genes"], lc["ctrls"][ci], lc["bases"][ci], decoder)
        g2i = lc["gene_to_idx"]
        gvals = {g: round(float(lfc[g2i[g]]), 5) for g in TRACK_GENES if g in g2i}
        rvals = {g: round(float(resid[g2i[g]]), 5) for g in ("B2M", "HLA-A", "HLA-B", "HLA-C", "CD274") if g in g2i}
        immune_score = (
            gvals.get("B2M", 0.0)
            + gvals.get("HLA-A", 0.0)
            + gvals.get("HLA-B", 0.0)
            + gvals.get("HLA-C", 0.0)
            + 0.25 * gvals.get("GPNMB", 0.0)
            - 1.0 * max(0.0, gvals.get("CD274", 0.0))
        )
        records.append({
            "arm": arm_name,
            "cell_line": line_key,
            "label": label,
            "cell_idx": ci,
            "seed": sd,
            "truncated": truncated,
            "immune_score": round(immune_score, 5),
            "genes": gvals,
            "residuals": rvals,
        })

    summary = []
    for arm_name, line_key, conds in arm_specs:
        for label, _ in conds:
            recs = [r for r in records if r["arm"] == arm_name and r["label"] == label]
            trunc_pct = round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1)
            by_cell = {}
            for r in recs:
                by_cell.setdefault(r["cell_idx"], []).append(r)

            c_scores = [sum(x["immune_score"] for x in v) / len(v) for v in by_cell.values()]
            c_ppp = [sum(x["genes"]["PPP1R15A"] for x in v) / len(v) for v in by_cell.values()]
            c_hspa = [sum(x["genes"]["HSPA5"] for x in v) / len(v) for v in by_cell.values()]
            c_b2m_res = [sum(x["residuals"]["B2M"] for x in v) / len(v) for v in by_cell.values()]
            ppp_mean = sum(c_ppp) / len(c_ppp)
            hspa_mean = sum(c_hspa) / len(c_hspa)

            row = {
                "arm": arm_name,
                "cell_line": line_key,
                "label": label,
                "n_cells": len(by_cell),
                "n_obs": len(recs),
                "truncation_pct": trunc_pct,
                "immune_score": round(sum(c_scores) / len(c_scores), 5),
                "stress_flagged": (ppp_mean > STRESS_LFC_THRESHOLD) or (hspa_mean > STRESS_LFC_THRESHOLD),
                "PPP1R15A_mean": round(ppp_mean, 5),
                "HSPA5_mean": round(hspa_mean, 5),
                "B2M_resid_mean": round(sum(c_b2m_res) / len(c_b2m_res), 5),
                "B2M_pct_resid_gt_0.05": round(100.0 * sum(1 for x in c_b2m_res if x > 0.05) / len(c_b2m_res), 1),
            }
            for g in IMMUNE_GENES:
                cvals = [sum(x["genes"][g] for x in v) / len(v) for v in by_cell.values()]
                mean_v = sum(cvals) / len(cvals)
                var_v = sum((x - mean_v) ** 2 for x in cvals) / max(1, len(cvals) - 1)
                sd_v = math.sqrt(var_v)
                tstat = mean_v / (sd_v / math.sqrt(len(cvals))) if sd_v > 1e-9 else 0.0
                pct_gt = 100.0 * sum(1 for x in cvals if x > 0.05) / len(cvals)
                row[f"{g}_mean"] = round(mean_v, 5)
                row[f"{g}_sd"] = round(sd_v, 5)
                row[f"{g}_pct_gt_0.05"] = round(pct_gt, 1)
                row[f"{g}_tstat"] = round(tstat, 3)
            summary.append(row)

    payload = {
        "experiment": "round10_pseudobulk_revalidation",
        "model_id": MODEL_ID,
        "pseudobulk_size": 20,
        "max_new_tokens": 4096,
        "n_jobs": len(prompts),
        "runtime_sec": round(time.time() - t0, 2),
        "smiles": smiles_map,
        "summary": summary,
        "records": records,
    }
    vol_dir = Path("/root/.cache/huggingface/tahoe_results")
    vol_dir.mkdir(parents=True, exist_ok=True)
    (vol_dir / "round10_pseudobulk_revalidation_raw.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    hf_cache.commit()
    return payload


@app.local_entrypoint()
def main(detach_only: bool = False):
    exp_dir = Path(__file__).resolve().parent
    ctrl_dir = exp_dir / "controls"
    controls = {
        "COLO205": json.loads((ctrl_dir / "colo205_controls.json").read_text(encoding="utf-8")),
        "HT29": json.loads((ctrl_dir / "ht29_controls.json").read_text(encoding="utf-8")),
        "Hs766T": json.loads((ctrl_dir / "hs_766t_controls.json").read_text(encoding="utf-8")),
        "LOX_IMVI": json.loads((ctrl_dir / "loximvi_controls.json").read_text(encoding="utf-8")),
    }
    for k, c in controls.items():
        pb_sz = c.get("pseudobulk_size")
        nz = c.get("mean_nonzero_genes")
        print(f"Loaded {k:8s}: n_pb={len(c['cells'])}, pb_size={pb_sz}, mean_nz={nz}")
        assert pb_sz == 20 and (nz or 0) >= 3000, f"{k} is not a valid 20-cell pseudobulk!"

    if detach_only:
        call = run_screen.spawn(controls, COMPOUND_SPECS, [101, 202, 303])
        print(f"DETACHED_CALL_ID={call.object_id}")
        print("Result will persist to Modal volume cellgemma-hf-cache: tahoe_results/round10_pseudobulk_revalidation_raw.json")
        return

    res = run_screen.remote(controls, COMPOUND_SPECS, [101, 202, 303])

    out_dir = exp_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round10_pseudobulk_revalidation_results.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    csv_path = out_dir / "round10_pseudobulk_revalidation_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res["summary"][0].keys()))
        w.writeheader()
        w.writerows(res["summary"])

    print(f"\nCompleted {res['n_jobs']} Round 10 pseudobulk jobs in {res['runtime_sec']}s -> {csv_path}")
    for r in res["summary"]:
        print(
            f"  [{r['cell_line']:8s}] {r['label']:24s} | trunc={r['truncation_pct']:4.1f}% | "
            f"score={r['immune_score']:+.4f} | B2M={r['B2M_mean']:+.4f} (resid={r['B2M_resid_mean']:+.4f}, "
            f"{r['B2M_pct_resid_gt_0.05']:5.1f}%>0.05) | HLA-A={r['HLA-A_mean']:+.4f} | "
            f"HLA-B={r['HLA-B_mean']:+.4f} | PPP1R15A={r['PPP1R15A_mean']:+.4f} (flag={r['stress_flagged']})"
        )

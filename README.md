# CellGemma Tumor-Immune Sensitization Experiments

> **Read the full synthesis & figures:** [`FINAL_REPORT.md`](FINAL_REPORT.md)

Autonomous, statistically powered perturbation screening using **`google/cellgemma-e4b`** across **10 iterations** (`5,270` GPU perturbation generations across `tahoe`, `k562`, and `dong` decoders) to identify small-molecule combinations and genetic knockdowns that enhance tumor MHC-I antigen presentation (`B2M`, `HLA-A`, `HLA-B`, `HLA-C`, `GPNMB`) without inducing `CD274` (PD-L1) or `PPP1R15A`/`HSPA5` ER-stress artifacts, cross-referenced against all **379 `0.5 µM` drugs in `Tahoe-100M`** and **11 peer-reviewed studies**.

> **Current Work in Progress (Methodological Audit & Pseudobulk Remediation):**
> A full forensic audit of Iterations 1–10 uncovered a critical control-input mismatch: while `A549`, `LoVo`, and PBMC3k `CD8+` T-cell baselines were properly constructed as **15–20-cell pseudobulks** (`4,105–7,423` expressed genes, `0.0%` truncation), the 7 newer tumor lines (`COLO 205`, `HT-29`, `Hs 766T`, `LOX-IMVI`, `HS-578T`, `SNU-423`, `KATO III`) were inadvertently extracted as **raw single cells** (`690–1,167` expressed genes), causing `46%–90%` single-drug truncation and confounding cross-line comparisons. We are currently:
> 1. Fixing 3 bottom-row `HLA-B` transcription errors in `FINAL_REPORT.md`, disclosing Track 2 (`K562`) `512`-token truncation (`99.5%`) and the `mean_delta_global["B2M"] = +0.0577` threshold artifact, updating stale `docs/`, and replacing stale `verified_compounds.json`.
> 2. Re-extracting all 7 newer tumor control sets as **true 20-cell `DMSO_TF` pseudobulks** (`target_sum = 1543.0`, `100%` overlap) to match `A549`/`LoVo`.
> 3. Re-validating the core pan-cancer factorial (`COLO 205`, `HT-29`, `Hs 766T`, `LOX-IMVI`, `420` jobs at `4096` tokens) on the fixed 20-cell pseudobulks to verify whether truncation drops to `~0%` and whether the pan-cancer IFN-γ ceiling rule holds free of sparsity confounding.

---

## Agent Entry Points & Protocol Documents

1. **Shared Loop State (`iteration: 10`):** [`research_state.json`](research_state.json)
2. **Track 1 Protocol — Drug & Cross-Tumor Screening:** [`docs/drug_screen_protocol.txt`](docs/drug_screen_protocol.txt)
3. **Track 2 Protocol — CRISPR & Genetic-Mechanism Screening:** [`docs/crispr_screen_protocol.txt`](docs/crispr_screen_protocol.txt)
4. **Model & Decoder Reference:** [`docs/model_reference.md`](docs/model_reference.md) and [`docs/setup_notes.txt`](docs/setup_notes.txt)

---

## Repository Structure

### Track 1: Pan-Cancer Small-Molecule & Cytokine Sensitization (`Tahoe-100M`)
Directory: [`experiments/tahoe_drug_screen/`](experiments/tahoe_drug_screen/) *(A100 `bfloat16` vLLM inference, `4096` max tokens)*

| Round | Script | Scope & Cell Lines | Key Results |
| :--- | :--- | :--- | :--- |
| **Round 1** | [`round1_a549_screen.py`](experiments/tahoe_drug_screen/round1_a549_screen.py) | 2-stage `A549` (NSCLC) screen (`n=60` obs/compound in Stage B) | [`round1_a549_ranked_hits.csv`](experiments/tahoe_drug_screen/results/round1_a549_ranked_hits.csv) |
| **Round 2** | [`round2_dose_lovo_synergy.py`](experiments/tahoe_drug_screen/round2_dose_lovo_synergy.py) | `A549` dose-response (`0.05`/`0.5`/`5.0 µM`) & `LoVo` (`CVCL_0399`) generalization | [`round2_dose_lovo_summary.csv`](experiments/tahoe_drug_screen/results/round2_dose_lovo_summary.csv) |
| **Round 3** | [`round3_ifng_factorial.py`](experiments/tahoe_drug_screen/round3_ifng_factorial.py) | `A549` + `LoVo` `4096`-token Drug × IFN-γ factorial (`0.0%` trunc, `450` jobs) | [`round3_ifng_factorial_summary.csv`](experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv) |
| **Round 4** | [`round4_colo205_factorial.py`](experiments/tahoe_drug_screen/round4_colo205_factorial.py) | BRAF colon `COLO 205` (`CVCL_0218`, `300` jobs) + ground truth | [`round4_colo205_summary.csv`](experiments/tahoe_drug_screen/results/round4_colo205_summary.csv) |
| **Round 5** | [`round5_lowdose_titration.py`](experiments/tahoe_drug_screen/round5_lowdose_titration.py) | Low-dose titration (`0.1`/`0.25 µM` + IFN-γ) in `COLO 205` & `A549` (`360` jobs) | [`round5_lowdose_summary.csv`](experiments/tahoe_drug_screen/results/round5_lowdose_summary.csv) |
| **Round 6** | [`round6_ht29_factorial.py`](experiments/tahoe_drug_screen/round6_ht29_factorial.py) | Held-out BRAF colon `HT-29` (`CVCL_0320`, `300` jobs, `B2M r = 0.9374`) | [`round6_ht29_summary.csv`](experiments/tahoe_drug_screen/results/round6_ht29_summary.csv) |
| **Round 7** | [`round7_cdk46_braf_screen.py`](experiments/tahoe_drug_screen/round7_cdk46_braf_screen.py) | `CDK4/6i` + `BRAFi` ± IFN-γ in `A549` & `COLO 205` (`420` jobs) | [`round7_cdk46_braf_summary.csv`](experiments/tahoe_drug_screen/results/round7_cdk46_braf_summary.csv) |
| **Round 8** | [`round8_pancreas_melanoma_screen.py`](experiments/tahoe_drug_screen/round8_pancreas_melanoma_screen.py) | Pancreas `Hs 766T` + BRAF Melanoma `LOX-IMVI` (`+0.6951` peak, `360` jobs) | [`round8_pancreas_melanoma_summary.csv`](experiments/tahoe_drug_screen/results/round8_pancreas_melanoma_summary.csv) |
| **Round 9** | [`round9_tahoe_superstars_screen.py`](experiments/tahoe_drug_screen/round9_tahoe_superstars_screen.py) | Full dynamic-range audit (`XRK3F2`, `9-ING-41`, `Ipatasertib`, `ULK-101` vs `Tofacitinib`, `Erdafitinib`, `420` jobs) | [`round9_tahoe_superstars_summary.csv`](experiments/tahoe_drug_screen/results/round9_tahoe_superstars_summary.csv) |

- **Controls (`9` tumor lines across `7` organ lineages):** [`experiments/tahoe_drug_screen/controls/`](experiments/tahoe_drug_screen/controls/) (`a549`, `lovo`, `colo205`, `ht29`, `hs_766t`, `loximvi`, plus extracted `hs_578t` Breast TNBC, `snu_423` Liver HCC, `kato_iii` Gastric)
- **Experimental Ground-Truth & Full 379-Drug Mining:** [`experiments/tahoe_drug_screen/validation/`](experiments/tahoe_drug_screen/validation/) ([`mine_tahoe_top_mhci_drugs.py`](experiments/tahoe_drug_screen/validation/mine_tahoe_top_mhci_drugs.py) $\to$ [`tahoe_all_drugs_mhci_ranking.json`](experiments/tahoe_drug_screen/validation/tahoe_all_drugs_mhci_ranking.json))

### Track 2: CRISPR Knockdown & Genetic Epistasis Screen (`K562`)
Directory: [`experiments/k562_crispr_screen/`](experiments/k562_crispr_screen/) *(dual-T4 4-bit NF4 + `bfloat16` compute, `<= 40` runs/batch)*

| Round | Script | Targets Tested (`n=10` obs/target) | Key Results |
| :--- | :--- | :--- | :--- |
| **Round 1** | [`run_k562_round1.py`](experiments/k562_crispr_screen/round1_target_validation/run_k562_round1.py) | `PTPN2_KD`, `SETDB1_KD`, `HDAC1_KD`, `PTPN2_HDAC1_DKD` | [`k562_round1_summary.csv`](experiments/k562_crispr_screen/round1_target_validation/results/k562_round1_summary.csv) |
| **Round 2** | [`run_k562_round2.py`](experiments/k562_crispr_screen/round2_epigenetic_mapk/run_k562_round2.py) | `PTPN2_SETDB1_DKD`, `PTPN2_DNMT1_DKD`, `MAP2K1_KD`, `EGFR_KD` | [`k562_round2_summary.csv`](experiments/k562_crispr_screen/round2_epigenetic_mapk/results/k562_round2_summary.csv) |
| **Round 3** | [`run_k562_round3.py`](experiments/k562_crispr_screen/round3_synergy_controls/run_k562_round3.py) | `PTPN2_EGFR_DKD`, `PTPN2_MAP2K1_DKD` vs `STAT1_KD` & `MYC_KD` | [`k562_round3_summary.csv`](experiments/k562_crispr_screen/round3_synergy_controls/results/k562_round3_summary.csv) |
| **Round 4** | [`run_k562_round4.py`](experiments/k562_crispr_screen/round4_stat1_epistasis/run_k562_round4.py) | `PTPN2_EGFR_STAT1_TKD`, `PTPN2_STAT1_DKD` epistasis | [`k562_round4_summary.csv`](experiments/k562_crispr_screen/round4_stat1_epistasis/results/k562_round4_summary.csv) |
| **Round 5** | [`run_k562_round5.py`](experiments/k562_crispr_screen/round5_adar_kdm1a_socs1/run_k562_round5.py) | `ADAR_KD`, `PTPN2_ADAR_DKD` (`100%` `WARS1` + `-0.2335` `MYC`), `KDM1A_KD`, `SOCS1_KD` | [`k562_round5_summary.csv`](experiments/k562_crispr_screen/round5_adar_kdm1a_socs1/results/k562_round5_summary.csv) |

### Track 3: Two-Way Tumor $\leftrightarrow$ CD8⁺ T-Cell Co-Evolution (`Tahoe` $\leftrightarrow$ `Dong`)
Directory: [`experiments/tumor_tcell_interaction/`](experiments/tumor_tcell_interaction/) *(3-turn closed-loop coupling of `tahoe` tumor cells and calibrated 10x PBMC3k CD8⁺ T cells via `dong`, `1,080` total generations)*

| Experiment | Script | Scope & Arms | Key Results |
| :--- | :--- | :--- | :--- |
| **CD8⁺ T-Cell Calibration** | [`fetch_cd8_tcell_controls.py`](experiments/tumor_tcell_interaction/controls/fetch_cd8_tcell_controls.py) | 10 pure CD8⁺ T-cell pseudobulks from PBMC3k (`92.81%` overlap with `dong`) | [`cd8_tcell_controls.json`](experiments/tumor_tcell_interaction/controls/cd8_tcell_controls.json) |
| **Co-Evolution v1** | [`run_two_way_coevolution.py`](experiments/tumor_tcell_interaction/run_two_way_coevolution.py) | `A549` & `COLO 205` pilot (`360` gens) | [`two_way_coevolution_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_summary.csv) |
| **Co-Evolution v2** | [`run_two_way_coevolution_v2.py`](experiments/tumor_tcell_interaction/run_two_way_coevolution_v2.py) | Drift-free, dual-`4096`-token (`A549` + `COLO 205`, `13.55×` Eff/Exh, `360` gens) | [`two_way_coevolution_v2_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v2_summary.csv) |
| **Co-Evolution v3 Pan-Cancer** | [`run_two_way_coevolution_v3_pancancer.py`](experiments/tumor_tcell_interaction/run_two_way_coevolution_v3_pancancer.py) | Melanoma `LOX-IMVI` + PDAC `Hs 766T` (`0.0%` trunc on all `360` gens) | [`two_way_coevolution_v3_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v3_summary.csv) |
| **Direct T-Cell Drug Safety** *(ready)* | [`run_direct_tcell_drug_safety.py`](experiments/tumor_tcell_interaction/run_direct_tcell_drug_safety.py) | Direct `dong` CD8⁺ T-cell screen across 9 clinical/lead drugs (`360` gens) | *(ready to launch)* |

---

## Guardrails & Methodological Standards

- **Precision:** Native `bfloat16` on A100 (`vLLM`); 4-bit NF4 with `bfloat16` compute on `T4 x2` (FP16 can overflow on Gemma 4).
- **Prompts & Grounding:** Baseline cells require `>= 90%` gene overlap with `ExpressionDecoder`; drug SMILES are verified live via PubChem REST API; cytokine prompts use `GENE: <kg_sentence>`.
- **Quality Control:** Every condition reports truncation rate, `PPP1R15A`/`HSPA5` ER-stress (`> 0.20` LFC), and `CD274` (PD-L1) co-induction.
- **Compute Caps:** `<= 500` generations per Track 1/3 round; `<= 40` runs per Track 2 batch.

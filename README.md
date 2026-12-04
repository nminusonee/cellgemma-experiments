# CellGemma Tumor-Immune Sensitization: Empirical Stress Test & Audit

> **Read the full programmatically verified synthesis & figures:** [`FINAL_REPORT.md`](FINAL_REPORT.md)  
> **Reproducible verification script & canonical numbers:** [`scripts/verify_all_claims.py`](scripts/verify_all_claims.py) $\to$ [`scripts/verified_metrics.json`](scripts/verified_metrics.json)

An independent **7,561-execution *in silico* stress test and failure-mode audit** (`7,610` scheduled slots incl. `49` skipped 0-token turns) of Google DeepMind's **`google/cellgemma-e4b`** across 13 iterations (`5,430` `tahoe` tumor drug/cytokine runs, `280` `k562` CRISPR runs, `1,391` executed heuristic closed-loop `tahoe` $\leftrightarrow$ `dong` runs, and `460` direct `dong` CD8⁺ T-cell runs), cross-referenced against all **379 `0.5 µM` compounds in `tahoebio/Tahoe-100M`** (`4,455` differential-expression rows).

### Headline Verified Takeaways (Zero Hype, Audited From Raw JSONs)
- **Pan-Cancer `Drug + IFN-γ` Factorial (9 PB20 Lines, Pure MHC-I Excluding `GPNMB`, `df = 9`):** **`6 / 9` lines pass Highest Single Agent (`HSA`, `p < 0.05`, BH-FDR `q <= 0.026`)**, but **only `2 / 9` show nominal super-additive synergy (`C - D - I > 0, p < 0.05`)** and **only `1 / 9` survives BH-FDR `q < 0.05`** (`A549 Combo_Afatinib+IFNG`, `q = 0.029`). `COLO 205` is lower than `Binimetinib` alone and nominally sub-additive (`p = 0.044`), while `LOX-IMVI` (`p = 0.16`) and `HS-578T` (`p = 0.92`) fail HSA. All `Drug + IFN-γ` prompts are double-OOD.
- **Single-Drug `Tahoe-100M` Audit Exposes Severe Ranking & Calibration Failures:** Even with `Tahoe-100M` in CellGemma's fine-tuning corpus, across-drug MHC-I ranking is near zero or negative (pooled R3/4/7/9 `A549` `n = 16` PB20 `r = +0.237`, `ρ = +0.127`, `B2M r = -0.128`), `CD274` (PD-L1) is muted (`~+0.001` typical), extreme non-MAPK `Tahoe-100M` inducers (`XRK3F2`, `9-ING-41`, `GSK1059615`, `Ipatasertib`, `ULK-101`) revert to `mean_delta_global`, and `Tofacitinib` (free-base `#373`) sign-inverts positive despite `-2.51` / `-1.70` experimental collapse. Among the 5 Round 9 tested superstars, only `ULK-101` suppresses `CD274` in all 3 lines (the others spike `CD274` in `HT-29`).
- **Direct CD8⁺ T-Cell Screen (`dong`, Double-OOD, `70%–93%` Truncated):** `4 / 9` stimulated arms nominally suppressed acute effector output (`Trametinib p = 0.009`, `Ipatasertib p = 0.023`, `Dabrafenib p = 0.030`, `9-ING-41 p = 0.050`; `0 / 9` survive BH-FDR `q < 0.05`). Non-significant arms (`Binimetinib`, `Palbociclib`, `Panobinostat`) are inconclusive, not proven safe.
- **K562 CRISPR & Track 3 Toy-Loop Caveats:** Predicting `PTPN2 + EGFR` synergy in an **`EGFR`-negative, MHC-I-deficient** cell line (`K562`) strongly indicates KG prompt-prior hallucination (and `WARS1` is confounded with ATF4/ISR stress). Track 3 v1–v4 is a deterministic `if/else` heuristic toy loop with identical `Source`/`Mean` prompts on Turns 2–3.
- **Engineering & Decoder Findings (Round 13):** `repetition_penalty > 1.0` worsened truncation (`20%` $\to$ `80%` on `COLO 205 + Afatinib`) by trapping generation in alternating loops. **First-occurrence gene deduplication** improved full 11-gene `COLO 205 + Afatinib` Pearson `r` in **`4 / 5` regimes** (`R0: 0.7518` $\to$ `0.8639`, `R2` dropped `0.7400` $\to$ `0.7371`; 1 drug × 1 line only), while increasing `PPP1R15A` ER stress across all 3 `R0` combos (`COLO 205` `0.158→0.228`, `Hs 766T` `0.151→0.213`, `SNU-423` `0.139→0.197`).

---

## Agent Entry Points & Protocol Documents

1. **Canonical Verified Metrics:** [`scripts/verify_all_claims.py`](scripts/verify_all_claims.py) & [`scripts/verified_metrics.json`](scripts/verified_metrics.json)
2. **Shared Loop State (`iteration: 13`):** [`research_state.json`](research_state.json)
3. **Protocols & Reference:** [`docs/drug_screen_protocol.txt`](docs/drug_screen_protocol.txt), [`docs/crispr_screen_protocol.txt`](docs/crispr_screen_protocol.txt), [`docs/model_reference.md`](docs/model_reference.md), [`docs/setup_notes.txt`](docs/setup_notes.txt)

---

## Repository Structure

### Track 1: Pan-Cancer Small-Molecule & Cytokine Screen (`Tahoe-100M`)
Directory: [`experiments/tahoe_drug_screen/`](experiments/tahoe_drug_screen/) *(A100 `bfloat16` vLLM, `5,430` `tahoe` generations)*

| Round | Script | Scope & Cell Lines | Key Results |
| :--- | :--- | :--- | :--- |
| **Round 1** | [`round1_a549_screen.py`](experiments/tahoe_drug_screen/round1_a549_screen.py) | 2-stage `A549` (PB20) screen (`720` jobs) | [`round1_a549_ranked_hits.csv`](experiments/tahoe_drug_screen/results/round1_a549_ranked_hits.csv) |
| **Round 2** | [`round2_dose_lovo_synergy.py`](experiments/tahoe_drug_screen/round2_dose_lovo_synergy.py) | `A549` dose-response & `LoVo` (PB20, `660` jobs) | [`round2_dose_lovo_summary.csv`](experiments/tahoe_drug_screen/results/round2_dose_lovo_summary.csv) |
| **Round 3** | [`round3_ifng_factorial.py`](experiments/tahoe_drug_screen/round3_ifng_factorial.py) | `A549` + `LoVo` PB20 Drug × IFN-γ factorial (`450` jobs, `max_model_len=8192`) | [`round3_ifng_factorial_summary.csv`](experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv) |
| **Round 4** | [`round4_colo205_factorial.py`](experiments/tahoe_drug_screen/round4_colo205_factorial.py) | Legacy single-cell `COLO 205` (`300` jobs) | [`round4_colo205_summary.csv`](experiments/tahoe_drug_screen/results/round4_colo205_summary.csv) |
| **Round 5** | [`round5_lowdose_titration.py`](experiments/tahoe_drug_screen/round5_lowdose_titration.py) | Low-dose titration (`0.1`/`0.25 µM`) in `A549` (PB20) & `COLO 205` (legacy SC, `360` jobs) | [`round5_lowdose_summary.csv`](experiments/tahoe_drug_screen/results/round5_lowdose_summary.csv) |
| **Round 6** | [`round6_ht29_factorial.py`](experiments/tahoe_drug_screen/round6_ht29_factorial.py) | Legacy single-cell `HT-29` (`300` jobs) | [`round6_ht29_summary.csv`](experiments/tahoe_drug_screen/results/round6_ht29_summary.csv) |
| **Round 7** | [`round7_cdk46_braf_screen.py`](experiments/tahoe_drug_screen/round7_cdk46_braf_screen.py) | `CDK4/6i` + `BRAFi` in `A549` (PB20) & `COLO 205` (legacy SC, `420` jobs) | [`round7_cdk46_braf_summary.csv`](experiments/tahoe_drug_screen/results/round7_cdk46_braf_summary.csv) |
| **Round 8** | [`round8_pancreas_melanoma_screen.py`](experiments/tahoe_drug_screen/round8_pancreas_melanoma_screen.py) | Legacy single-cell `Hs 766T` + `LOX-IMVI` (`360` jobs) | [`round8_pancreas_melanoma_summary.csv`](experiments/tahoe_drug_screen/results/round8_pancreas_melanoma_summary.csv) |
| **Round 9** | [`round9_tahoe_superstars_screen.py`](experiments/tahoe_drug_screen/round9_tahoe_superstars_screen.py) | Full dynamic-range audit (`XRK3F2`, `9-ING-41`, `Ipatasertib`, `ULK-101` vs `Tofacitinib`, `Erdafitinib`, `420` jobs) | [`round9_tahoe_superstars_summary.csv`](experiments/tahoe_drug_screen/results/round9_tahoe_superstars_summary.csv) |
| **Round 10** | [`round10_pseudobulk_revalidation.py`](experiments/tahoe_drug_screen/round10_pseudobulk_revalidation.py) | Matched PB20 re-validation (`COLO 205`, `HT-29`, `Hs 766T`, `LOX-IMVI`, `420` jobs, `mlen=8192`) | [`round10_pseudobulk_revalidation_summary.csv`](experiments/tahoe_drug_screen/results/round10_pseudobulk_revalidation_summary.csv) |
| **Round 11** | [`overnight_iteration12_suite.py`](experiments/overnight_iteration12_suite.py) | Unbenchmarked PB20 expansion (`HS-578T`, `SNU-423`, `KATO III`, `420` jobs, `mlen=12288`) | [`round11_new_organs_pb20_summary.csv`](experiments/tahoe_drug_screen/results/round11_new_organs_pb20_summary.csv) |
| **Round 12** | [`overnight_iteration12_suite.py`](experiments/overnight_iteration12_suite.py) | `8192`-token truncation audit across 4 PB20 lines (`240` jobs — bimodal runaway diagnosis) | [`round12_8192tok_audit_summary.csv`](experiments/tahoe_drug_screen/results/round12_8192tok_audit_summary.csv) |
| **Round 13** | [`round13_runaway_mitigation_ablation.py`](experiments/tahoe_drug_screen/round13_runaway_mitigation_ablation.py) | Sampling & dedup ablation (`360` tahoe + `100` dong: falsifies `rp>1.0`; 11-gene dedup improves `4/5` regimes on 1 drug) | [`round13_tahoe_mitigation_summary.csv`](experiments/tahoe_drug_screen/results/round13_tahoe_mitigation_summary.csv) |

- **Controls (`9` PB20 tumor lines across `7` organ lineages):** [`experiments/tahoe_drug_screen/controls/`](experiments/tahoe_drug_screen/controls/)
- **Experimental Ground Truth & 379-Drug Mine:** [`experiments/tahoe_drug_screen/validation/`](experiments/tahoe_drug_screen/validation/) ([`mine_tahoe_top_mhci_drugs.py`](experiments/tahoe_drug_screen/validation/mine_tahoe_top_mhci_drugs.py) $\to$ [`tahoe_all_drugs_mhci_ranking.json`](experiments/tahoe_drug_screen/validation/tahoe_all_drugs_mhci_ranking.json))

### Track 2: `K562` CRISPR Knockdown Screen *(Unvalidated; `EGFR`-Null Caveat)*
Directory: [`experiments/k562_crispr_screen/`](experiments/k562_crispr_screen/) *(dual-T4 4-bit NF4 + `bfloat16`, `280` runs across Rounds 1–7)*

| Round | Script | Targets (`n=10` obs/target) | Key Results |
| :--- | :--- | :--- | :--- |
| **Round 1–5** | [`run_k562_round1.py`](experiments/k562_crispr_screen/round1_target_validation/run_k562_round1.py) – [`round5`](experiments/k562_crispr_screen/round5_adar_kdm1a_socs1/run_k562_round5.py) | `PTPN2`, `SETDB1`, `HDAC1`, `DNMT1`, `MAP2K1`, `EGFR`, `STAT1`, `MYC`, `ADAR`, `KDM1A`, `SOCS1` (`512` tok) | [`round1`](experiments/k562_crispr_screen/round1_target_validation/results/k562_round1_summary.csv) – [`round5`](experiments/k562_crispr_screen/round5_adar_kdm1a_socs1/results/k562_round5_summary.csv) |
| **Round 6** | [`cellgemma_round6.py`](experiments/k562_crispr_screen/round6_socs1_triple_synergy/cellgemma_round6.py) | `PTPN2_SOCS1`, `PTPN2_EGFR_ADAR`, `SOCS1_EGFR`, `SOCS1_STAT1` (`512` tok) | [`k562_round6_summary.csv`](experiments/k562_crispr_screen/round6_socs1_triple_synergy/k562_round6_summary.csv) |
| **Round 7** | [`cellgemma_round7.py`](experiments/k562_crispr_screen/round7_1536tok_audit/cellgemma_round7.py) | `1536`-token audit (`82.5%` trunc; reveals ISR confound & `len(up)/len(down)` scaling) | [`k562_round7_summary.csv`](experiments/k562_crispr_screen/round7_1536tok_audit/k562_round7_summary.csv) |

### Track 3: Direct CD8⁺ T-Cell Screen & Heuristic Closed-Loop Toy Simulation (`Tahoe` $\leftrightarrow$ `Dong`)
Directory: [`experiments/tumor_tcell_interaction/`](experiments/tumor_tcell_interaction/) *(`1,391` executed heuristic closed-loop gens [`1,440` slots] + `360` Stage A + `100` R13 Part 2 `dong` runs)*

| Experiment | Script | Scope & Caveats | Key Results |
| :--- | :--- | :--- | :--- |
| **CD8⁺ T-Cell Controls** | [`fetch_cd8_tcell_controls.py`](experiments/tumor_tcell_interaction/controls/fetch_cd8_tcell_controls.py) | 10 CD8⁺ pseudobulks from 1 PBMC3k donor (`92.81%` overlap with `dong`) | [`cd8_tcell_controls.json`](experiments/tumor_tcell_interaction/controls/cd8_tcell_controls.json) |
| **Toy Loop v1–v4** | [`v1`](experiments/tumor_tcell_interaction/run_two_way_coevolution.py) – [`v3`](experiments/tumor_tcell_interaction/run_two_way_coevolution_v3_pancancer.py), [`v4`](experiments/overnight_iteration12_suite.py) | Heuristic `if/else` loop (`v1`: `n=6` pairs `df=5`; `v2–v4`: `n=5` pairs `df=4`; identical `Source`/`Mean` on T2–3) | [`v2`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v2_summary.csv), [`v4_pb20`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v4_pb20_summary.csv) |
| **Direct T-Cell Screen** | [`overnight_iteration12_suite.py`](experiments/overnight_iteration12_suite.py) | Double-OOD `dong` screen (`4/9` nominal `dEff` drops, `0/9` BH-FDR `q < 0.05`) | [`direct_tcell_drug_safety_summary.csv`](experiments/tumor_tcell_interaction/results/direct_tcell_drug_safety_summary.csv) |

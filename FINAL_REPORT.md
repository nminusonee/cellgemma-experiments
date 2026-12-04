# Empirical Stress Test & Audit of `google/cellgemma-e4b` for Tumor MHC-I Immune Sensitization

**Research Synthesis — Iterations 1–13 (Programmatically Verified from Raw JSONs)**  
**Repository:** `nminusonee/cellgemma-experiments`  
**Model:** `google/cellgemma-e4b` (`tahoe`, `k562`, and `dong` `ExpressionDecoder`s)  
**Canonical Metrics Source:** [`scripts/verify_all_claims.py`](scripts/verify_all_claims.py) $\to$ [`scripts/verified_metrics.json`](scripts/verified_metrics.json)

> **Scope & Framing Disclosure:** All results below are **purely *in silico*** evaluations of `google/cellgemma-e4b` (**`7,561` executed GPU generations** across `7,610` scheduled slots — `5,430` `tahoe` drug/cytokine runs, `280` `k562` CRISPR runs, `1,391` executed + `49` skipped 0-token heuristic closed-loop `tahoe` $\leftrightarrow$ `dong` runs, and `460` direct `dong` CD8⁺ T-cell runs), cross-referenced against all `379` `0.5 µM` compounds in `tahoebio/Tahoe-100M` (`4,455` differential-expression rows). Because `google/cellgemma-e4b` was fine-tuned on `Tahoe-100M` (and `Drug + IFN-γ` tumor combos and `Drug + Cytokine` T-cell prompts are **double out-of-distribution**), this repository is best read as an **empirical benchmark and failure-mode field guide** rather than wet-lab therapeutic proof.

---

## Executive Summary

1. **Pan-Cancer `Drug + IFN-γ` Factorial on Matched 20-Cell Pseudobulks (Unified MHC-I Score Excluding `GPNMB`, `n = 10` PB20 Controls, `df = 9`):**
   - Testing only `Combo > IFNG_alone` is insufficient for synergy; testing **Highest Single Agent (`HSA`: `Combo > max(Drug, IFNG)`)** and the **log-additive / Bliss interaction (`C - D - I > 0`)** across all `9` tumor lines (`7` organ lineages) shows:
     - **`6 / 9` unique lines (`7 / 10` combos) pass HSA (`p < 0.05`, BH-FDR `q <= 0.026`):** `A549`, `LoVo`, `HT-29`, `Hs 766T`, `SNU-423`, and `KATO III`.
     - **Only `2 / 9` lines show nominal super-additive synergy (`C - D - I > 0, p < 0.05`), and only `1 / 9` survives BH-FDR `q < 0.05`:** **`A549 Combo_Afatinib+IFNG` (`t = +4.06, p = 0.0029, q = 0.029`)** and unbenchmarked `87%`-truncated **`KATO III Combo_Binimetinib+IFNG` (`t = +2.55, p = 0.031, q = 0.138`)**.
     - **`COLO 205 Combo_Binimetinib+IFNG` (`+0.423`) is lower than `Binimetinib` alone (`+0.453`, `t = -0.39`) and nominally sub-additive/antagonistic (`C - D - I = -0.197, t = -2.34, p = 0.044, q = 0.138`).**
     - **`LOX-IMVI Combo_Trametinib+IFNG` fails HSA vs. `Trametinib` alone (`t = +1.53, p = 0.160`), and `HS-578T` fails both `vs IFNG` (`t = +0.82`) and `HSA` (`t = +0.10`).**
   - *(Caveats: All `Drug + IFN-γ` prompts are OOD for `tahoe`; `SNU-423`, `KATO III`, and `HS-578T` are absent from `Tahoe-100M`'s 3-line DE split and ran under `87%–100%` truncation; `Hs 766T` collapsed from `+0.558` at `4096` tokens to `+0.055` at `8192` tokens; `10` PB20 controls come from `2–3` DMSO wells on one plate — pseudoreplicated.)*
2. **Experimental `Tahoe-100M` Ground-Truth Audit (`379` Drugs) Exposes Severe Single-Drug Ranking & Calibration Failures:**
   - Even though `Tahoe-100M` was in `cellgemma-e4b`'s fine-tuning corpus, **across-drug MHC-I ranking correlation is near zero or negative**: pooled Rounds 3/4/7/9 `A549` (`n = 16` drugs, PB20): `MHC r = +0.237`, `ρ = +0.127`, `B2M r = -0.128` (Round 9 alone `n = 7`: `MHC r = -0.022`, `B2M r = -0.309`); pooled `COLO 205` (`n = 11`, legacy single-cell): `MHC r = -0.118`, `ρ = -0.400` (Round 9 alone `n = 3`: `MHC r = -0.923`); `A549` Round 1 (`n = 8`): `B2M r = -0.017`. *(The `HT-29` across-drug `B2M r = 0.9374` is `n = 3, p = 0.23`, NS, and `HT-29` was only held out from Rounds 1–5, not proven held out from CellGemma's training data.)*
   - **Three concrete biological blind spots:** (a) muted `CD274` (`~+0.001` typical, max `+0.023` in Round 10) under-sensitivity across `tahoe`; (b) **regression-to-the-mean collapse onto `mean_delta_global`** for extreme `Tahoe-100M` MHC-I inducers (`XRK3F2`, `9-ING-41`, `GSK1059615`, `Ipatasertib`, `ULK-101`); and (c) **hard JAKi sign-inversion on `Tofacitinib`** (free-base `#373`: `-2.507` A549 / `-1.703` COLO 205 measured collapse; citrate `#374`: `-2.062` / `-2.251`, vs. positive predictions in both lines, persisting on PB20).
   - **Per-line `CD274` heterogeneity in `Tahoe-100M`:** Cross-line mean `CD274` masks strong `HT-29` (`CVCL_0320`) PD-L1 upregulation for `#1 XRK3F2` (`+0.933`), `#2 9-ING-41` (`+0.959`), `#3 GSK1059615` (`+1.843`), and `#6 Ipatasertib` (`+1.215`). Among the **5 Round 9 tested superstars** (top 7 globally), only `#7 ULK-101` suppresses `CD274` in all 3 lines (`-0.363` A549, `-0.397` COLO 205, `-1.460` HT-29; outside the top 10, `#11 TAK-901`, `#20 BAY1125976`, and `#35 RMC-6236` also do).
3. **Direct Human CD8⁺ T-Cell Drug Screen (`dong` Decoder, `360` Jobs — Double-OOD, `70%–93%` Truncated):**
   - Across all `9` stimulated drug arms (`df = 9`, single PBMC3k donor pseudobulks), **4 arms nominally suppressed acute T-cell effector output (`p < 0.05`) vs. `Stim_IFNG+TNF`**: **`Trametinib 0.25 µM + Stim` (`dEff = -0.985, t = -3.30, p = 0.0093`; also `dExh = -0.405, p = 0.035`)**, **`Ipatasertib 0.25 µM + Stim` (`dEff = -1.334, t = -2.74, p = 0.0228`)**, **`Dabrafenib 0.25 µM + Stim` (`dEff = -0.569, t = -2.58, p = 0.0295`)**, and **`9-ING-41 0.25 µM + Stim` (`dEff = -0.892, t = -2.26, p = 0.0499`)**; `Afatinib` was borderline (`t = -2.21, p = 0.054`).
   - **After Benjamini-Hochberg FDR across all 9 arms, `0 / 9` reach `q < 0.05`** (`Trametinib q = 0.083`, `Ipatasertib/Dabrafenib q = 0.088`, `9-ING-41 q = 0.098`). Because `n = 10` is noisy and heavily truncated, null `p`-values for `Binimetinib` (`dEff = -0.337, p = 0.49`), `Palbociclib` (`p = 0.54`), and `Panobinostat` (`dExh = +0.253, p = 0.15`) are **inconclusive** — **not** proof of non-inferiority or safety.
4. **K562 CRISPR Screen (`280` Runs, Rounds 1–7) — Major Biological Implausibility & Decoder-Length Confound:**
   - While `PTPN2_EGFR_DKD` (`+0.3992` `WARS1` at `1536` tok), `PTPN2_SOCS1_DKD` (`+0.3220`), and `PTPN2_ADAR_DKD` (`+0.2531`) all exceed the zero-variance `SOCS1_STAT1_DKD` constant (`+0.0408` exact `mean_delta_global`), **K562 is an MHC-I-deficient, `EGFR`-negative erythroleukemia line**. Predicting `PTPN2 + EGFR` as the #1 synergistic knockdown in an **`EGFR`-null** cell line strongly suggests **KG-sentence prompt-prior hallucination** rather than true cell-state biology.
   - Furthermore, `WARS1` is confounded with the **ATF4 / integrated stress response** (Round 7 `top_up` genes are dominated by `DDIT4`, `DDIT3`/CHOP, `CEBPB`, `ATF5`, `TXNIP`), `ExpressionDecoder` takes `[is_up, rank, len(up), len(down)]` so increasing `max_new_tokens` (`512` $\to$ `1536`, still `82.5%` truncated) mechanically shifts decoded amplitudes, and single knockdowns have **not** been validated against public Replogle/Nadig K562 Perturb-seq ground truth.
5. **Engineering & Decoding Audit (`Round 12` & `Round 13`, `700` Jobs):**
   - **False "`0.0%` truncation" bug (PB20 arms under `max_model_len = 8192`):** Earlier scripts checked `gen_tokens >= 4096` instead of `finish_reason == "length"`. Because `1,000`-gene `Source` + `Mean` prompts consume `~4,133–4,848` tokens, dense PB20 runs (Round 3 `A549`/`LoVo`, `A549` in R5/R7, Round 8 `IFNG`/Combos, and Track 3 v3) hit the `8192` wall at `3,344–4,059` tokens (`< 4,096`) and falsely logged `0.0%` truncation (single-cell R4–R8 arms had shorter prompts and reported `16%–45%`; Track 3 v2 reported `11/360`).
   - **`repetition_penalty > 1.0` falsified (Round 13):** Rather than reducing runaway generation, `rp = 1.05–1.10` trapped generation in persistent alternating `+GENE -GENE` loops (`up/dn = 1.03–1.04`, likely exacerbated by vLLM's `repetition_penalty` penalizing `<turn|>` from the user prompt), quadrupling truncation on `COLO 205 + Afatinib` (`20%` $\to$ `80%`) and destabilizing `dong` T-cell outputs (`Ipatasertib` RoM swung `0.42` $\to$ `1.41` $\to$ `0.39`).
   - **First-occurrence gene deduplication (Round 13):** Baseline `R0` outputs contain `11.2%–22.8%` duplicate gene tokens; preventing last-occurrence overwrite improved full **11-gene** plate-averaged `COLO 205 + Afatinib 0.5 µM` Pearson `r` vs. `Tahoe-100M` in **`4 / 5` regimes** (`R0: 0.7518` $\to$ `0.8639, p = 0.0006`; `R1: 0.7366` $\to$ `0.8238`; **`R2` dropped `0.7400` $\to$ `0.7371`**; `R3: 0.7027` $\to$ `0.7509`; `R4: 0.6103` $\to$ `0.6931`) — tested on **1 drug × 1 cell line only**. Crucially, deduplication **increased `PPP1R15A` ER stress across all 3 `R0` combos** (`COLO 205`: `0.158` $\to$ `0.228`; `Hs 766T`: `0.151` $\to$ `0.213`; `SNU-423`: `0.139` $\to$ `0.197`, breaching `> 0.20` in `R1`/`R2`).

---

## 1. Pan-Cancer `Drug + IFN-γ` Factorial (9 Lines / 7 Organs, Matched PB20, Pure MHC-I Score)

To eliminate the biological error of including immunosuppressive `GPNMB` positively inside an MHC-I score (and the `0.25×` vs `1.0×` weight mismatch between Round 10 and Rounds 3/11/13), all values in Table 1 are recomputed directly from raw JSONs via [`verify_all_claims.py`](scripts/verify_all_claims.py) using the unified pure MHC-I score **`B2M + HLA-A + HLA-B + HLA-C - max(0, CD274)`** across `10` PB20 controls (`df = 9`, two-sided paired `t`-tests with BH-FDR `q` across all `10` rows — note `A549` contributes 2 rows; HSA uses conservative cell-wise `C_k - max(D_k, I_k)`, with identical `7/10` pass/fail under formal IUT `max(p(C vs D), p(C vs I))`).

![Pan-Cancer PB20 Factorial and Direct CD8+ T-Cell Safety](figures/fig9_pancancer_9line_and_tcell_safety.png)

![Pan-Cancer 6-Line MHC-I Heatmap](figures/fig6_pancancer_6line_heatmap.png)

![Round 10 Pseudobulk Audit and K562 Round 6 Epistasis](figures/fig8_pseudobulk_revalidation_and_k562_r6.png)

| Tumor Line (Organ / Driver) | Combo (`0.5 µM`) | `C` / `D` / `I` | `C - I` (`t`, `p`) | `C - D` (`t`, `p`) | **HSA `C - max(D,I)`** (`t`, `p`, `q`) | **Bliss `C - D - I`** (`t`, `p`, `q`) | `PPP1R15A` (`mlen`, `Tr%`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A549** (Lung NSCLC) | `Afatinib+IFNG` (R3) | `+0.199` / `+0.076` / `+0.031` | `+0.167` (`+7.20`, `<0.001`) | `+0.122` (`+5.10`, `0.001`) | **`+0.110` (`+5.17`, `0.0006`, `q=0.006`)** | **`+0.091` (`+4.06`, `0.0029`, `q=0.029`)** | `0.155` (`8192`, `0%*`) | **Super-additive synergy** |
| **A549** (Lung NSCLC) | `Binimetinib+IFNG` (R3) | `+0.156` / `+0.063` / `+0.031` | `+0.125` (`+6.22`, `<0.001`) | `+0.093` (`+3.61`, `0.006`) | `+0.070` (`+3.26`, `0.0099`, `q=0.020`) | `+0.062` (`+2.14`, `0.061`, NS) | `0.245` (`8192`, `0%*`) | HSA-positive / additive |
| **KATO III** (Gastric) | `Binimetinib+IFNG` (R11) | `+0.850` / `+0.483` / `+0.115` | `+0.735` (`+10.99`, `<0.001`) | `+0.367` (`+4.34`, `0.002`) | `+0.347` (`+4.21`, `0.0023`, `q=0.007`) | `+0.252` (`+2.55`, `0.031`, `q=0.138`) | `0.140` (`12288`, `87%`) | Nominal synergy (unbenchmarked) |
| **SNU-423** (Liver HCC) | `Binimetinib+IFNG` (R11) | `+0.998` / `+0.654` / `+0.136` | `+0.862` (`+13.70`, `<0.001`) | `+0.344` (`+4.12`, `0.003`) | `+0.344` (`+4.12`, `0.0026`, `q=0.007`) | `+0.209` (`+2.06`, `0.069`, NS) | `0.135` (`12288`, `100%`) | HSA-positive (unbenchmarked) |
| **LoVo** (KRAS Colon) | `Binimetinib+IFNG` (R3) | `+0.428` / `+0.167` / `+0.220` | `+0.208` (`+4.77`, `0.001`) | `+0.261` (`+7.89`, `<0.001`) | `+0.190` (`+4.58`, `0.0013`, `q=0.007`) | `+0.041` (`+0.98`, `0.354`, NS) | `0.173` (`8192`, `0%*`) | HSA-positive / additive |
| **Hs 766T** (PDAC) | `Binimetinib+IFNG` (R10) | `+0.558` / `+0.235` / `+0.117` | `+0.441` (`+5.83`, `<0.001`) | `+0.324` (`+3.46`, `0.007`) | `+0.274` (`+3.04`, `0.0140`, `q=0.023`) | `+0.206` (`+1.73`, `0.117`, NS) | `0.237` (`8192`, `93%`) | HSA-positive (collapses at `8192` tok) |
| **HT-29** (BRAF Colon) | `Binimetinib+IFNG` (R10) | `+0.357` / `+0.183` / `+0.152` | `+0.205` (`+4.26`, `0.002`) | `+0.174` (`+5.49`, `<0.001`) | `+0.115` (`+2.87`, `0.0184`, `q=0.026`) | `+0.022` (`+0.64`, `0.539`, NS) | `0.204` (`8192`, `90%`) | HSA-positive / additive |
| **LOX-IMVI** (Melanoma) | `Trametinib+IFNG` (R10) | `+0.273` / `+0.210` / `+0.056` | `+0.217` (`+6.56`, `<0.001`) | `+0.063` (`+1.53`, `0.160`) | `+0.063` (`+1.53`, `0.160`, NS) | `+0.007` (`+0.18`, `0.864`, NS) | `0.226` (`8192`, `77%`) | **Fails HSA vs. Drug alone** |
| **COLO 205** (BRAF Colon) | `Binimetinib+IFNG` (R10) | `+0.423` / `+0.453` / `+0.166` | `+0.257` (`+4.56`, `0.001`) | **`-0.030` (`-0.39`, `0.705`)** | **`-0.030` (`-0.39`, `0.705`, NS)** | **`-0.197` (`-2.34`, `0.044`, `q=0.138`)** | `0.194` (`8192`, `77%`) | **Sub-additive / antagonistic** |
| **HS-578T** (Breast TNBC) | `Binimetinib+IFNG` (R11) | `+0.236` / `+0.027` / `+0.189` | `+0.048` (`+0.82`, `0.436`) | `+0.210` (`+2.44`, `0.038`) | `+0.007` (`+0.10`, `0.919`, NS) | `+0.021` (`+0.28`, `0.789`, NS) | `0.191` (`12288`, `90%`) | **Fails HSA (NS)** |

*\*Round 3 reported `0%` truncation only due to the `max_model_len = 8192` bug (`gen_tokens >= 4096` check missed `finish_reason = "length"` hits at `3,344–4,059` tokens; `99.3%` of `LoVo` and `53.3%` of `A549` exceeded `3,000` tokens). Round 10 also ran at `max_model_len = 8192` (with `finish_reason` checked), whereas Round 11 ran at `max_model_len = 12288`.*

*Round 12 (`8192`-Token Audit, `240` jobs):* Extending `max_tokens = 8192` (`max_model_len = 12288`) confirmed non-terminating runaway generation on `190/240` (`79.2%`) runs (hitting the context ceiling at **`7,288–7,375`** output tokens), while individual clean completions (`n = 50`) spanned **`643–6,607` tokens** (per-arm clean means `1,176–3,821` — several clean completions legitimately exceeded `4,096` tokens). At `8192` tokens, both `HT-29 Combo` (`+0.173` pure MHC-I) and `Hs 766T Combo` (`+0.055`, with clean `n = 4` subset scoring `-0.090`) dropped below `IFNG_alone` (`+0.181`, `+0.161`).

*Full tables:* [`round3_ifng_factorial_summary.csv`](experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv), [`round10_pseudobulk_revalidation_summary.csv`](experiments/tahoe_drug_screen/results/round10_pseudobulk_revalidation_summary.csv), [`round11_new_organs_pb20_summary.csv`](experiments/tahoe_drug_screen/results/round11_new_organs_pb20_summary.csv), [`round12_8192tok_audit_summary.csv`](experiments/tahoe_drug_screen/results/round12_8192tok_audit_summary.csv).

---

## 2. Low-Dose Titration (`Round 5`, `360` Jobs)

![Dose-Titration Trade-Off](figures/fig2_dose_stress_tradeoff.png)

- **A549 (matched PB20):** `Binimetinib 0.25 µM + IFN-γ` lowered `PPP1R15A` below `0.20` (`0.18352` vs `0.2446` at `0.5 µM`) while preserving pure MHC-I `0.16703` (reported `immune_score = 0.16769`, one-sample `t = 4.364`; `B2M = +0.15114`, one-sample `B2M t = 5.986`).
- **COLO 205 *(legacy single-cell controls — not yet re-run on PB20 at 0.25 µM)*:** `Afatinib 0.25 µM + IFN-γ` showed `PPP1R15A = 0.19401`, `B2M = +0.15259`. Note that in Round 13 (`R0`), first-occurrence deduplication pushed `PPP1R15A` back above `0.20` in `0.5 µM` `COLO 205 Combo` (`0.158` $\to$ `0.228`), so ER-stress clearance is sensitive to decoder aggregation. *Full table:* [`round5_lowdose_summary.csv`](experiments/tahoe_drug_screen/results/round5_lowdose_summary.csv).

---

## 3. Experimental Ground-Truth Validation & Full 379-Drug `Tahoe-100M` Mining

### 3.1 Single-Drug `CellGemma` vs. `Tahoe-100M` Benchmark (`0.5 µM`)

*(Note: `google/cellgemma-e4b` was fine-tuned on `Tahoe-100M`; `HT-29` was held out only from Rounds 1–5 of our screen, not proven held out from CellGemma's training set. Per-drug correlations below use small gene panels: `n = 8` for `A549`, `n = 11` for `COLO 205` and `HT-29`.)*

| Compound (`0.5 µM`) | A549 `r` (`B2M` / `CD274` meas) | COLO 205 `r` (`B2M` / `CD274` meas) | HT-29 `r` (`B2M` / `CD274` meas) | Benchmark Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Afatinib** | `0.7614` (`+0.214` / `+0.324`) | `0.8214` (`+0.186` / `-0.242`) | `0.6124` (`+0.329` / `+0.317`) | Positive within-drug per-gene concordance (`n = 8–11` genes) |
| **Trametinib** | `0.4990` (`+0.865` / `+0.283`) | `0.2490` (`+0.411` / `-0.582`) | `0.5565` (`+0.978` / `-0.238`) | Clean colon MHC-I / PD-L1 ratio (`#23 / 379` globally) |
| **Binimetinib** | `0.6489` (`+0.723` / `+0.785`) | `0.2458` (`+0.486` / `+0.948`) | `0.3351` (`+0.843` / `+0.566`) | Raises real `CD274` (`+0.57` to `+0.95`) — completely missed by CellGemma |
| **Panobinostat** *(neg)* | `0.0089` (`-0.694` / `+1.947`) | `0.1252` (`-1.850` / `+0.040`) | *(n/a)* | Crushes MHC-I, spikes `CD274` (`#377 / 379`) |
| **Encorafenib** *(blind spot)* | *(n/a)* (`-0.505` / `+2.017`) | *(pos bias)* (`-0.775` / `-0.290`) | *(n/a)* (`-4.041` / **`+3.857`**) | Severe MHC-I collapse & massive HT-29 PD-L1 spike missed (`#378 / 379`) |

*Across-drug ranking accuracy is poor:* `A549` Round 1 (`n = 8` drugs): `B2M r = -0.017`; pooled R3/4/7/9 `A549` (`n = 16` drugs, PB20): `MHC r = +0.237, ρ = +0.127, B2M r = -0.128` (Round 9 alone `n = 7`: `MHC r = -0.022, B2M r = -0.309`); pooled `COLO 205` (`n = 11`, legacy single-cell): `MHC r = -0.118, ρ = -0.400` (Round 9 alone `n = 3`: `MHC r = -0.923`). The `HT-29` across-drug `B2M r = 0.9374` has only `n = 3` drugs (`p = 0.23`, NS).

### 3.2 Full 379-Drug `Tahoe-100M` Experimental Ranking (`0.5 µM`, `4,455` Rows)

Mining all `379` `0.5 µM` compounds in `tahoebio/Tahoe-100M` `pseudobulk_differential_expression` ([`tahoe_all_drugs_mhci_ranking.json`](experiments/tahoe_drug_screen/validation/tahoe_all_drugs_mhci_ranking.json)) ranked drugs across `A549`, `COLO 205`, and `HT-29`. Crucially, reporting per-line `CD274` reveals strong **cell-line heterogeneity** hidden by the 3-line mean:

| Rank | Compound (`0.5 µM`) | Mechanism | Mean `MHC-I` Sum | Mean `CD274` | **Per-Line `CD274` (`A549` / `COLO 205` / `HT-29`)** | Mean `PPP1R15A` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `#1` | `XRK3F2` | p62/SQSTM1 autophagy | `+3.581` | `-0.160` | `-0.090` / `-1.324` / **`+0.933` (HT-29 spike!)** | `+0.192` |
| `#2` | `9-ING-41` (Elraglusib) | GSK-3β inhibitor | `+3.457` | `-0.287` | `-0.378` / `-1.442` / **`+0.959` (HT-29 spike!)** | `+0.326` |
| `#3` | `GSK1059615` | PI3K/mTOR inhibitor | `+3.407` | `-0.349` | `-0.144` / `-2.748` / **`+1.843` (HT-29 spike!)** | `+0.379` |
| `#6` | `Ipatasertib` | AKT inhibitor | `+2.405` | `-0.533` | `-1.544` / `-1.272` / **`+1.215` (HT-29 spike!)** | `-0.948` |
| **`#7`** | **`ULK-101`** | ULK1 autophagy | `+2.394` | **`-0.740`** | **`-0.363` / `-0.397` / `-1.460` (down in 3/3!)** | `+0.630` |
| `#23` | `Trametinib` | MEK1/2 inhibitor | `+1.544` | `-0.179` | `+0.283` / `-0.582` / `-0.238` | `+0.990` |
| `#373` | `Tofacitinib` (free base) | JAK1/3 inhibitor | `-2.105` | `-1.687` | *(free base matched in R9/R10)* | *(ctrl)* |
| `#374` | `Tofacitinib (citrate)` | JAK1/3 inhibitor | `-2.157` | `-2.619` | *(citrate salt in Tahoe-100M)* | *(ctrl)* |
| `#377` | `Panobinostat` | Pan-HDAC inhibitor | `-3.953` | `+0.994` | *(negative control)* | *(ctrl)* |
| `#378` | `Encorafenib` | BRAF inhibitor | `-4.268` | `+1.861` | *(HT-29 `CD274 = +3.857`)* | *(ctrl)* |
| `#379` | `Erdafitinib` | Pan-FGFR inhibitor | `-7.080` | `+1.571` | *(negative control)* | *(ctrl)* |

### 3.3 Full Dynamic-Range Calibration Audit (`Round 9`, `420` Jobs; Pooled Across R3/4/7/9)

![CellGemma Full Dynamic-Range Calibration Audit](figures/fig7_dynamic_range_audit.png)

Testing the top 5 `Tahoe-100M` inducers and 2 bottom-10 suppressors in `A549` (PB20) and `COLO 205` (legacy single-cell) revealed a **mean-shift regression-to-the-mean wall**: on all 5 extreme non-MAPK inducers, `CellGemma` reverted to `mean_delta_global` (`B2M = +0.051–0.058`, `CD274 = +0.0012`), while **`Tofacitinib`** sign-inverted positive in both lines (persisting on PB20 in Round 10: `+0.093`). *(Salt-form disclosure: Round 9 queried `XRK3F2` as the `.Cl` HCl salt SMILES; `Tofacitinib` was queried as free base matching `#373 Tofacitinib` in `Tahoe-100M`.)* *Full table:* [`round9_tahoe_superstars_summary.csv`](experiments/tahoe_drug_screen/results/round9_tahoe_superstars_summary.csv).

---

## 4. `K562` CRISPR Knockdown Screen (`Rounds 1–7`, `280` Runs) — Biological & Decoder Caveats

Across 7 dual-T4 rounds (`5` K562 cells × `2` seeds per target, 4-bit NF4 + `bfloat16`), we probed `WARS1`/`MYC`/`TXNIP` under genetic knockdowns (`B2M`/`HLA-A/B/C` are absent from the K562 control panel).

![K562 CRISPR Synergy and STAT1 Epistasis](figures/fig3_k562_stat1_epistasis.png)

| Target (Round / Token Cap) | `WARS1` Mean LFC (`% > 0.05`) | `MYC` Mean LFC | `TXNIP` Mean LFC | Critical Evaluation |
| :--- | :---: | :---: | :---: | :--- |
| `PTPN2_EGFR_DKD` (R7, `1536` tok) | `+0.3992` (`100%`) | `-0.2648` | `+0.3901` | **Likely KG prompt-prior hallucination: K562 is `EGFR`-negative!** (`t=7.43` vs constant) |
| `PTPN2_SOCS1_DKD` (R7, `1536` tok) | `+0.3220` (`80%`) | `-0.1172` | `+0.3185` | Dual JAK–STAT KD (`t=3.33, p=0.029` vs constant); unvalidated vs Replogle |
| `PTPN2_ADAR_DKD` (R7, `1536` tok) | `+0.2531` (`70%`) | `-0.4227` | `+0.3795` | `t=3.30, p=0.030` vs constant; strong ATF4/ISR gene co-enrichment |
| `SOCS1_STAT1_DKD` (R6/R7) | `+0.0408` (`0%`, `sd=0.0`) | `-0.2110` | `+0.3510` | Exact `k562` `mean_delta_global` constant (`[0.0408]*5`) — zero variance |
| `PTPN2_EGFR_STAT1_TKD` (R4, `512` tok) | `+0.0911` (`50%`) | `-0.1504` | `+0.3484` | Lower than `PTPN2_EGFR_DKD` (`+0.1850` at `512` tok) |

**Major caveats on Track 2 (K562):**
1. **Cell-line biological implausibility:** K562 is an **MHC-I-deficient, `EGFR`-negative** erythroleukemia line. Predicting `PTPN2_EGFR_DKD` as the strongest synergy (`2×` `PTPN2_KD`) in an `EGFR`-null cell strongly points to **KG-sentence prompt-prior hallucination** rather than cell-state biology.
2. **ATF4 / Integrated Stress Response confound:** Round 7 `top_up` lists are dominated by ISR genes (`DDIT4`, `DDIT3`/CHOP, `CEBPB`, `ATF5`, `TXNIP`), which are known transcriptional drivers of `WARS1` independent of IFN-γ signaling.
3. **Mechanical decoder-length confound & lack of Perturb-seq validation:** Because `ExpressionDecoder` receives `[is_up, rank, len(up), len(down)]` as MLP features, changing `max_new_tokens` (`512` $\to$ `1536`, still `82.5%` truncated) alters `len(up)/len(down)` and mechanically shifts amplitudes even at identical ranks. Single knockdowns have **not** been benchmarked against public Replogle/Nadig K562 Perturb-seq ground truth.

*Full tables:* [`k562_round1_summary.csv`](experiments/k562_crispr_screen/round1_target_validation/results/k562_round1_summary.csv) through [`k562_round7_summary.csv`](experiments/k562_crispr_screen/round7_1536tok_audit/k562_round7_summary.csv).

---

## 5. Track 3: Direct CD8⁺ T-Cell Drug Screen (`dong`) & Heuristic Closed-Loop Toy Simulation

### 5.1 Direct Human CD8⁺ T-Cell Drug Screen (`360` Jobs, `dong` Decoder, Double-OOD)

All `9` stimulated drug conditions (`10` PBMC3k CD8⁺ pseudobulks from **1 healthy donor**, `df = 9`, `70%–93%` truncated) vs. `Stim_IFNG+TNF` (`Eff = +1.558`, `Exh = +0.793`, **itself `93.3%` truncated** — plus two unstimulated single-agent arms: `Trametinib_0.25uM` `Eff = +0.403, Exh = +0.132, 26.7%` trunc; `Binimetinib_0.25uM` `Eff = +0.202, Exh = +0.647, 70.0%` trunc):

| Stimulated Arm (`n = 10` cells × 3 seeds) | `Trunc %` | `Eff` Mean | **`dEff` vs. Stim (`t(9)`, `p`, `q_FDR`)** | `Exh` Mean | **`dExh` vs. Stim (`t(9)`, `p`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Trametinib 0.25 µM + Stim`** | `83.3%` | `+0.573` | **`-0.985` (`t=-3.30`, `p=0.0093`, `q=0.083`)** | `+0.388` | **`-0.405` (`t=-2.49`, `p=0.0345`)** |
| **`Ipatasertib 0.25 µM + Stim`** | `86.7%` | `+0.224` | **`-1.334` (`t=-2.74`, `p=0.0228`, `q=0.088`)** | `+0.533` | `-0.260` (`t=-1.09`, `p=0.304`) |
| **`Dabrafenib 0.25 µM + Stim`** | `76.7%` | `+0.989` | **`-0.569` (`t=-2.58`, `p=0.0295`, `q=0.088`)** | `+0.700` | `-0.093` (`t=-0.42`, `p=0.685`) |
| **`9-ING-41 0.25 µM + Stim`** | `80.0%` | `+0.665` | **`-0.892` (`t=-2.26`, `p=0.0499`, `q=0.098`)** | `+0.439` | `-0.354` (`t=-1.51`, `p=0.165`) |
| `Afatinib 0.25 µM + Stim` | `70.0%` | `+0.811` | `-0.746` (`t=-2.21`, `p=0.0543`, `q=0.098`) | `+0.408` | `-0.384` (`t=-1.59`, `p=0.146`) |
| `Abemaciclib 0.5 µM + Stim` | `93.3%` | `+1.058` | `-0.500` (`t=-1.54`, `p=0.157`, `q=0.236`) | `+0.968` | `+0.175` (`t=+1.04`, `p=0.324`) |
| `Binimetinib 0.25 µM + Stim` | `90.0%` | `+1.221` | `-0.337` (`t=-0.71`, `p=0.493`, `q=0.587`) | `+0.578` | `-0.215` (`t=-0.88`, `p=0.403`) |
| `Palbociclib 0.5 µM + Stim` | `90.0%` | `+1.328` | `-0.229` (`t=-0.64`, `p=0.541`, `q=0.587`) | `+0.691` | `-0.102` (`t=-0.56`, `p=0.589`) |
| `Panobinostat 0.5 µM + Stim` | `80.0%` | `+1.317` | `-0.241` (`t=-0.56`, `p=0.587`, `q=0.587`) | `+1.046` | `+0.253` (`t=+1.58`, `p=0.148`) |

*Interpretation:* Every stimulated drug arm has a **negative** `dEff` point estimate; `4/9` (`Trametinib`, `Ipatasertib`, `Dabrafenib`, `9-ING-41`) reach nominal `p < 0.05` (`0/9` survive BH-FDR `q < 0.05`). Non-significant `p`-values for `Binimetinib`/`Palbociclib`/`Panobinostat` under `80%–93%` truncation are **inconclusive**, not proof of T-cell safety or non-inferiority. Moreover, `dong` contains **no small-molecule drugs** in training, making all Stage A arms double-OOD.

### 5.2 Heuristic Closed-Loop `tahoe` $\leftrightarrow$ `dong` Toy Simulation (v1–v4, `1,391` Executed GPU Gens / `1,440` Slots)

![Track 3 v2 Toy Loop and Experimental Cross-Tumor Benchmark](figures/fig5_v2_coevolution_and_benchmark.png)

![Track 3 v4 PB20 Toy Loop and K562 1536-Token Audit](figures/fig10_track3_v4_and_k562_1536tok.png)

**Critical architectural disclosure:** Track 3 v1–v4 is a **deterministic heuristic toy loop**, not emergent T-cell recognition or tumor immune escape:
- `"T-cell engaged"` (`IL2+IFNG`) and `"Tumor escape"` (`TGFB1+IL10`) are hard-coded Python `if/else` thresholds on `immune_score` (`>= 0.08` vs `< 0.02`), and the `CD274 < 0.05` checkpoint gate triggered rarely (`14 / 720` = `1.9%` of trajectory-turns across v1–v4).
- On Turns 2–3, setting `prompt_base = tr["x_cur"]` makes `Source:` and `Mean Global prediction:` **identical** in the prompt (violating CellGemma's trained residual template) and applies an arbitrary `0.5 * residual` damping factor.
- Track 3 **v1** (`338` executed gens, drifted `2048`-tok legacy pilot, see [`two_way_coevolution_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_summary.csv)) had `5` arms × `6` pairs × 2 seeds (`df = 5`), whereas **v2–v4** had `6` arms × **`5` cell pairs × 2 seeds = 10 trajectories (`df = 4`)**.

Under those caveats, paired cell-pair `t`-tests (`df = 4`) at Turn 3 (pure MHC-I excluding `GPNMB` for `dTum`; per-trajectory `eff_exh_ratio` clamped at `exh >= 0.25` for `dRatio`):
- **v2 (`A549` PB20):** `Binimetinib 0.25 µM` vs Untreated: `dTum = +0.202 (t=+4.01, p=0.016)`, `dRatio = +8.05 (t=+4.80, p=0.009)`; `Afatinib 0.5 µM`: `dTum = +0.109 (t=+6.60, p=0.003)`, `dRatio = +4.06 (t=+4.60, p=0.010)`; `Panobinostat 0.5 µM`: `dTum = -0.105 (t=-2.77, p=0.051)`.
- **v4 (`LOX-IMVI` & `Hs 766T` PB20):** All arms are **statistically non-significant at `df = 4`** (`LOX-IMVI Binimetinib`: `dTum = +0.091, t=+1.29, p=0.267`; `LOX-IMVI Trametinib`: `t=+0.41, p=0.704`; `Hs 766T Binimetinib 0.25 µM`: `dTum = -0.356, t=-2.55, p=0.063`).

*Full outputs:* [`direct_tcell_drug_safety_summary.csv`](experiments/tumor_tcell_interaction/results/direct_tcell_drug_safety_summary.csv), [`two_way_coevolution_v2_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v2_summary.csv), [`two_way_coevolution_v4_pb20_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v4_pb20_summary.csv).

---

## 6. Round 13 Sampling & Decoder Mitigation Ablation (`460` Jobs, `648.88s`)

![Round 13 Runaway Mitigation Ablation](figures/fig11_round13_runaway_mitigation.png)

Testing `repetition_penalty`, temperature, and **first-occurrence gene deduplication** across `COLO 205`, `Hs 766T`, `SNU-423` (`360` `tahoe` jobs) and `5` `dong` T-cell conditions (`100` jobs) established:
1. **`repetition_penalty > 1.0` FALSIFIED:** Rather than stopping runaway loops, `rp = 1.05–1.10` trapped generation in persistent alternating `+GENE -GENE` sequences (`up/dn = 1.03–1.04`, whereas normal clean `R0` completions finish with `+`-rich tails `up/dn = 1.55`; vLLM's `repetition_penalty` also penalizes `<turn|>` which already appears in the user prompt), quadrupling truncation on `COLO 205 + Afatinib 0.5 µM` (`20%` $\to$ `80%`) and doubling duplicates (`11.2%` $\to$ `23.8%`).
2. **First-occurrence deduplication on all `11` genes (`COLO 205 + Afatinib 0.5 µM`, plate-averaged `tahoe_colo205_ground_truth.json`):** Baseline `R0` outputs contained `11.2%–22.8%` duplicate gene tokens. Keeping only the first occurrence of each gene improved 11-gene Pearson `r` in **`4 / 5` regimes** (`R0: 0.7518` $\to$ `0.8639 [p=0.0006]`; `R1: 0.7366` $\to$ `0.8238`; **`R2` dropped `0.7400` $\to$ `0.7371`**; `R3: 0.7027` $\to$ `0.7509`; `R4: 0.6103` $\to$ `0.6931`) — validated on **1 drug × 1 cell line only**.
3. **Critical side effect on ER-stress claims:** In `R0`, deduplication **increased `PPP1R15A` across all three combos** — pushing `COLO 205 Combo` (`0.158` $\to$ `0.228`) and `Hs 766T Combo` (`0.151` $\to$ `0.213`) **above the `0.20` ER-stress flag**, and raising `SNU-423 Combo` `PPP1R15A` by `+41%` (`0.139` $\to$ `0.197`, breaching `> 0.20` in `R1` `0.224` & `R2` `0.232`), while slightly lowering `SNU-423 Combo` `immune_score` (`1.097` $\to$ `1.051`).
4. **Part 2 (`dong`) limitations:** Part 2 tested only `R1` (`rp=1.05, T=0.7`) and `R3` (`rp=1.05, T=0.3`) without an `R0` (`rp=1.0`) baseline or `raw_lfc`, and exhibited severe instability (`Ipatasertib` RoM swung from `0.42` in Stage A to `1.41` in `R1` and back to `0.39` in `R3`).

*Full tables:* [`round13_tahoe_mitigation_summary.csv`](experiments/tahoe_drug_screen/results/round13_tahoe_mitigation_summary.csv), [`round13_dong_mitigation_summary.csv`](experiments/tahoe_drug_screen/results/round13_dong_mitigation_summary.csv).

---

## 7. Complete Summary of Methodological Disclosures & Limitations

- **Pseudoreplication & Multiple Testing:** All `10` PB20 controls per tumor line come from only `2–3` DMSO wells on a single plate (`pairwise r = 0.770–0.925` across all 9 lines; e.g., `SNU-423` mean `0.901`), and all `10` CD8⁺ T-cell pseudobulks come from a single healthy donor (`PBMC3k`, `pairwise r = 0.89–0.92`). BH-FDR `q`-values are reported alongside nominal `p`-values in [`verified_metrics.json`](scripts/verified_metrics.json).
- **Control & Context-Length History:** Rounds 4–9 for `COLO 205`, `HT-29`, `Hs 766T`, and `LOX-IMVI` originally used sparse single cells (remediated in Round 10, though legacy `fig2`, `fig5` Panel A, and `fig7` Panel B still plot single-cell `COLO 205`). Dense PB20 arms in Rounds 3/5/7/8 and Track 3 v3 ran with `max_model_len = 8192` and checked `gen_tokens >= 4096` instead of `finish_reason == "length"`, producing false `0.0%` truncation reports (single-cell R4–R8 arms had shorter prompts and logged `16%–45%`; Track 3 v2 logged `11/360`). Round 10 also ran at `max_model_len = 8192` (with `finish_reason` checked), while Rounds 11–13 used `max_model_len = 12288`.
- **Units & OOD Scope:** `CellGemma` predicts natural-log (`log1p`) deltas whereas `Tahoe-100M` reports `log2FoldChange` (`1.44×` scale factor). All `Drug + IFN-γ` tumor combos and `Drug + Cytokine` `dong` T-cell runs are double-OOD and unvalidated experimentally.

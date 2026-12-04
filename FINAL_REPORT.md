# Autonomous Virtual-Cell Screening for Tumor MHC-I Immune Sensitization (`google/cellgemma-e4b`)

**Research Synthesis — Iterations 1–13**  
**Repository:** `nminusonee/cellgemma-experiments`  
**Model:** `google/cellgemma-e4b` (`tahoe`, `k562`, and `dong` `ExpressionDecoder`s)

---

## Executive Summary

Over **13 autonomous, hypothesis-driven iterations** (**7,610** total remote GPU perturbation simulations: `5,430` `Tahoe-100M` drug/cytokine screens across **9 tumor lines & 7 organ lineages**, `280` `K562` CRISPR knockdown & epistasis screens across 7 rounds, `460` direct `dong` human CD8⁺ T-cell drug safety & mitigation screens, and `1,440` coupled `tahoe` $\leftrightarrow$ `dong` two-way co-evolution generations across v1–v4), paired with a **complete experimental mine of all 379 `0.5 µM` compounds in `Tahoe-100M` (`4,455` differential-expression entries)**, we evaluated `google/cellgemma-e4b` for small-molecule combinations and genetic knockdowns that boost **MHC class I antigen presentation** (`B2M`, `HLA-A`, `HLA-B`, `HLA-C`, `GPNMB`) without inducing **`CD274` (PD-L1)**, **`PPP1R15A`/`HSPA5` ER-stress**, or **CD8⁺ T-cell exhaustion**.

### Headline Findings
1. **Matched 20-Cell Pseudobulk Pan-Cancer Synergy (`8/9` Statistically Significant at `p < 0.01` Across `7` Organ Lineages; Rounds 3, 10 & 11):** After proving in Round 10 that sparse single-cell controls had inflated `IFNG_alone` `2.1×–8.4×` (reversing the spurious `HT-29` ceiling `-0.157` $\to$ `+0.205`), Round 11 expanded matched 20-cell `DMSO_TF` pseudobulk screening to **Breast TNBC (`HS-578T`)**, **Liver HCC (`SNU-423`)**, and **Gastric (`KATO III`)**. Paired cell-level `t`-tests across the 10 disjoint PB20 pseudobulks (`df = 9`) confirm statistically significant `MEKi/EGFRi + IFN-γ` synergy over `IFNG_alone` in **`8/9` lines (`p <= 0.002`)** — **`SNU-423` (`+0.999`, `t = +13.70`)**, **`KATO III` (`+0.850`, `t = +10.99`)**, **`A549` (`+0.199`, `t = +7.20`)**, **`LOX-IMVI` (`+0.274`, `t = +6.60`)**, **`Hs 766T` (`+0.558`, `t = +5.83`)**, **`LoVo` (`+0.428`, `t = +4.77`)**, **`COLO 205` (`+0.423`, `t = +4.56`)**, and **`HT-29` (`+0.358`, `t = +4.27`)** — while **`HS-578T` (`+0.237` vs `+0.189`, `t = +0.82`, `p = 0.43`) is statistically non-significant**. *(Caveats: `SNU-423`/`KATO III`/`HS-578T` are absent from `Tahoe-100M`'s published 3-line DE split and represent unbenchmarked in-silico predictions under `86.7%–100%` truncation; `Hs 766T` showed strong token-budget instability in Round 12.)*
2. **Direct Human CD8⁺ T-Cell Drug Safety (`dong` Decoder, `360` Jobs):** Directly testing 9 clinical/superstar drugs on 10 PBMC3k CD8⁺ pseudobulks (`df = 9`, `70%–93%` truncation) showed **statistical non-inferiority (T-cell sparing)** for **`Binimetinib 0.25 µM + Stim` (`RoM = 2.11×` vs `Stim 1.96×`; `dEff t = -0.71`, `dExh t = -0.88`, `dPDCD1 t = -0.97`, `dGZMB t = +0.89`, all NS `p > 0.35`)**, **`Palbociclib 0.5 µM + Stim` (`1.92×`, NS)**, and **`Afatinib 0.25 µM + Stim` (`1.99×`, `dExh t = -1.59`, borderline `dEff t = -2.21`)**. Point estimates directionally favored `Binimetinib` (`PDCD1 -38%`, `GZMB +61%`, `PPP1R15A = -0.186`) and flagged `Panobinostat` (`Exh +1.046`, `t = +1.58`, NS), but **only `Ipatasertib` (`dEff = -1.334, t(9) = -2.74, p = 0.023`, preserving `TCF7 = +0.133`) and borderline `9-ING-41` (`dEff = -0.892, t(9) = -2.26, p = 0.050`) reached statistical significance vs. `Stim_IFNG+TNF`**.
3. **Experimental Ground-Truth Validation & Six Exposed `CellGemma` / Inference Limitations (`Tahoe-100M` & Audits):**
   - Strong concordance on EGFRi/MEKi across `A549`, `COLO 205`, and held-out `HT-29` (`Afatinib r = 0.612–0.821`, `HT-29` across-drug `B2M r = 0.9374`).
   - **Six concrete model & measurement limitations quantified:** (a) flat `CD274` (`~+0.001`) under-sensitivity; (b) **mean-shift regression-to-the-mean wall (Round 9):** `A549` 16-drug PB20 `r = +0.237` / `ρ = +0.127` as novel MoAs (`Autophagy`, `GSK-3β`, `PI3K/AKT`) revert to `mean_delta_global`; (c) **confirmed model-level JAKi sign-inversion (`Tofacitinib`):** even on PB20 (Round 10), `COLO 205 + Tofacitinib` stayed positive (`+0.093`) despite `-1.703` experimental collapse; (d) `COLO 205 + Trametinib 0.25 µM` `HLA-B` context miss; (e) **bimodal runaway non-terminating generation (Round 12 `8192`-token audit):** clean completions finish in `1,176–3,821` tokens with strong synergy (`COLO 205 +0.635`, `HT-29 +0.320`, `LOX-IMVI +0.296`), whereas runaway sequences never emit `<turn|>` and corrupt residuals past `4096` tokens (dropping `Hs 766T Combo` `+0.558` $\to$ `+0.055`); and (f) **`max_model_len = 8192` truncation-reporting bug in Rounds 3–8 & Track 3 v2/v3** (see Limitations).
4. **Full 379-Drug `Tahoe-100M` Experimental Mining Discovery:** Mining all `379` `0.5 µM` drugs (`4,455` rows) surfaced three MHC-I↑ / PD-L1↓ superstars outranking `Trametinib` (`#23 / 379`): **autophagy (`#1 XRK3F2` `+3.581`, `#7 ULK-101` `+2.394`)**, **GSK-3β (`#2 9-ING-41` `+3.457`)**, and **PI3K/AKT (`#3 GSK1059615` `+3.407`, `#6 Ipatasertib` `+2.405`, `PPP1R15A = -0.948`)**.
5. **Genetic Synergy, `STAT1` Epistasis & `1536`-Token Amplitude Recovery (`K562` CRISPR Rounds 1–7):** Tripling K562's token cap (`512` $\to$ `1536` tokens, Round 7) **more than doubled `WARS1` amplitude** with statistically significant paired gains (`df = 4`) over `SOCS1 + STAT1` (`+0.0408`, `0%`, exact baseline — 100% epistatic abolition): **`PTPN2 + EGFR` (`+0.3992`, `100%`, `t(4) = +7.43, p < 0.002`)** > **`PTPN2 + SOCS1` (`+0.3220`, `80%`, `t(4) = +3.33, p < 0.03`)** > **`PTPN2 + ADAR` (`+0.2531`, `MYC = -0.4227`, `t(4) = +3.30, p < 0.03`)**.
6. **Two-Way Tumor $\leftrightarrow$ CD8⁺ T-Cell Co-Evolution (Track 3 v1–v4):** Across **1,440** closed-loop generations:
   - **A549 (v2, PB20 — statistically significant, `n = 5` pairs, `df = 4`):** `Binimetinib 0.25 µM` beat Untreated (`dTum = +0.210, t = +4.01, p < 0.02`; `dRatio = +8.05, t = +4.80, p < 0.01`); `Afatinib 0.5 µM` beat Untreated (`dTum = +0.110, t = +6.60, p < 0.005`; `dRatio = +4.06, t = +4.60, p < 0.01`, `PPP1R15A = 0.182 < 0.20`, `0%` escape); `Panobinostat` collapsed (`dTum = -0.106, t = -2.76, p = 0.051`, `70%` escape).
   - **Pan-Cancer Melanoma & PDAC (v4, Matched PB20, `360` gens — directional trend, underpowered at `n = 5` pairs):** `LOX-IMVI + Binimetinib 0.25 µM` showed a positive trend over Untreated (`+0.266` vs `+0.163`, `0%` escape vs `30%`, `RoM 4.97×` vs `4.22×`, **`dTum t(4) = +1.41`, `dRatio t(4) = +1.12`, NS**), while `Hs 766T + Binimetinib 0.25 µM` trended downward (`+0.027` vs `+0.382`, `dTum t(4) = -2.55, p = 0.063`), suggesting a steep PDAC dose floor (`0.5 µM` required).

---

## 1. Pan-Cancer Small-Molecule × IFN-γ Factorial (9 Tumor Lines, 7 Organ Lineages — All Matched PB20)

All pan-cancer conditions below were evaluated across `10` disjoint **20-cell `DMSO_TF` pseudobulks** (`6,236–8,521` expressed genes, `target_sum = 1543.0`, `100%` decoder overlap) × `3` seeds (`n = 30` observations/condition) at `4096` max tokens in native `bfloat16` (`vLLM`), using PubChem-verified canonical SMILES and `IFNG: <kg_sentence>` prompts (`Round 3`: `A549`/`LoVo`; `Round 10`: `COLO 205`/`HT-29`/`Hs 766T`/`LOX-IMVI`; `Round 11`: `HS-578T`/`SNU-423`/`KATO III`).

![9-Line 7-Organ Pan-Cancer Synergy and Direct CD8+ T-Cell Safety](figures/fig9_pancancer_9line_and_tcell_safety.png)

![Pan-Cancer 6-Line MHC-I Heatmap](figures/fig6_pancancer_6line_heatmap.png)

![Round 10 Pseudobulk Audit and K562 Round 6 Epistasis](figures/fig8_pseudobulk_revalidation_and_k562_r6.png)

| Tumor Line (Organ / Driver) | `IFNG_alone` (PB20) | Lead Condition (`0.5 µM`, PB20) | Immune Score | `Combo − IFNG` (`paired t(9)`) | `B2M` Mean (`resid` / `% res > 0.05`) | `PPP1R15A` (`Stress Flag`) | Ground Truth / Caveat |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **SNU-423** (Liver HCC) | `0.13615` | **`Binimetinib + IFN-γ`** (R11) | **`0.99852`** | `+0.862` (`t=+13.70, p<0.001`) | `+0.347` (`+0.289` / `100%`) | **`0.135` (`False`)** | Unbenchmarked (`100%` trunc) |
| **KATO III** (Gastric) | `0.11533` | **`Binimetinib + IFN-γ`** (R11) | **`0.85000`** | `+0.735` (`t=+10.99, p<0.001`) | `+0.325` (`+0.267` / `90%`) | **`0.140` (`False`)** | Unbenchmarked (`87%` trunc) |
| **Hs 766T** (PDAC / KRAS) | `0.11728` | **`Binimetinib + IFN-γ`** (R10) | `0.55835` | `+0.441` (`t=+5.83, p<0.001`) | `+0.210` (`+0.152` / `80%`) | `0.237` (`True`) | Unstable at `8192` tok (`+0.055`) |
| **LoVo** (Colon / KRAS) | `0.22025` | **`Binimetinib + IFN-γ`** (R3) | `0.42790` | `+0.208` (`t=+4.77, p=0.001`) | `+0.139` (`+0.082` / —) | **`0.173` (`False`)** | Unbenchmarked (`max_len=8192`) |
| **COLO 205** (Colon / BRAF) | `0.16636` | **`Binimetinib + IFN-γ`** (R10) | `0.42328` | `+0.257` (`t=+4.56, p=0.001`) | `+0.134` (`+0.076` / `70%`) | **`0.194` (`False`)** | `Tahoe` DE (`+0.635` non-trunc) |
| **HT-29** (Colon / BRAF) | `0.15240` | **`Binimetinib + IFN-γ`** (R10) | `0.35755` | `+0.205` (`t=+4.27, p=0.002`) | `+0.248` (`+0.190` / `100%`) | `0.204` (`True`) | `Tahoe` DE (`+0.320` non-trunc) |
| **LOX-IMVI** (Melanoma / BRAF) | `0.05605` | **`Trametinib + IFN-γ`** (R10) | `0.27431` | `+0.218` (`t=+6.60, p<0.001`) | `+0.137` (`+0.079` / `70%`) | `0.226` (`True`) | Unbenchmarked (`+0.296` non-trunc) |
| **HS-578T** (Breast TNBC) | `0.18889` | `Binimetinib + IFN-γ` (R11) | `0.23683` | `+0.048` (`t=+0.82`, **NS**) | `+0.076` (`+0.018` / `50%`) | **`0.191` (`False`)** | Unbenchmarked (`90%` trunc; **NS**) |
| **A549** (Lung NSCLC / KRAS) | `0.03157` | **`Afatinib + IFN-γ`** (R3) | `0.19892` | `+0.167` (`t=+7.20, p<0.001`) | `+0.182` (`+0.124` / —) | **`0.155` (`False`)** | `Tahoe` DE (`Afatinib r=0.761`) |

*Round 12 Stop-Token & `8192`-Token Audit (`240` jobs, `506.28s`):* Testing `max_tokens = 8192` + `stop = ["<turn|>"]` across `COLO 205`, `HT-29`, `Hs 766T`, and `LOX-IMVI` revealed **bimodal runaway non-terminating generation**: clean completions terminated naturally in **`1,176–3,821` tokens** with dramatic synergy (`COLO 205 Combo +0.635` vs `IFNG +0.002`; `HT-29 +0.320` vs `+0.181`; `LOX-IMVI +0.296` vs `-0.063`), whereas runaway sequences never emitted `<turn|>`, hitting `max_model_len` (`7,312–7,375` gen tokens) and corrupting residuals via late negative-gene tails (`COLO 205 +0.260`, `HT-29 +0.144`, `Hs 766T +0.055`).

*Full tables:* [`round3_ifng_factorial_summary.csv`](experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv), [`round10_pseudobulk_revalidation_summary.csv`](experiments/tahoe_drug_screen/results/round10_pseudobulk_revalidation_summary.csv), [`round11_new_organs_pb20_summary.csv`](experiments/tahoe_drug_screen/results/round11_new_organs_pb20_summary.csv), [`round12_8192tok_audit_summary.csv`](experiments/tahoe_drug_screen/results/round12_8192tok_audit_summary.csv).

---

## 2. Low-Dose Titration: Clearing ER Stress (`Round 5`)

Titrating lead combinations from `0.5 µM` down to `0.1 µM` and `0.25 µM` (`360` jobs, `4096` tokens) cleanly separated MHC-I induction from `PPP1R15A` ER stress:

![Dose-Titration Trade-Off](figures/fig2_dose_stress_tradeoff.png)

- **A549 (matched PB20):** `Binimetinib 0.25 µM + IFN-γ` cleared ER stress (`PPP1R15A = 0.18352 < 0.20`, `stress_flagged = False`) while slightly *increasing* `immune_score` (`0.16769` vs `0.15656` at `0.5 µM`, `t = 5.986`).
- **COLO 205 *(legacy single-cell controls)*:** `Afatinib 0.25 µM + IFN-γ` cleared ER stress (`PPP1R15A = 0.19401`, `stress_flagged = False`, `B2M = +0.15259`, `t = 7.019`). *(Note: `fig2` plots PB20 `A549` alongside legacy single-cell `COLO 205`.)*

*Full table:* [`round5_lowdose_summary.csv`](experiments/tahoe_drug_screen/results/round5_lowdose_summary.csv).

---

## 3. Experimental Ground-Truth Validation & Full 379-Drug `Tahoe-100M` Mining

### 3.1 Single-Drug `CellGemma` vs. `Tahoe-100M` Benchmark (`0.5 µM`)

| Compound (`0.5 µM`) | A549 `r` (`B2M` meas / `CD274` meas) | COLO 205 `r` (`B2M` / `CD274`) | Held-Out HT-29 `r` (`B2M` / `CD274`) | Benchmark Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Afatinib** | **`0.7614`** (`+0.214` / `+0.324`) | **`0.8214`** (`+0.186` / `-0.242`) | **`0.6124`** (`+0.329` / `+0.317`) | High concordance across all 3 lines (`72.7–87.5%` sign) |
| **Trametinib** | *(n/a)* (`+0.865` / `+0.283`) | *(context miss)* (`+0.411` / **`-0.582`**) | **`0.5565`** (`+0.978` / **`-0.238`**) | **Cleanest colon MHC-I / PD-L1 ratio** (`#23 / 379` globally) |
| **Binimetinib** | **`0.6489`** (`+0.723` / `+0.785`) | `0.2458` (`+0.486` / `+0.948`) | `0.3351` (`+0.843` / `+0.566`) | Strong MHC-I, but raises `CD274` $\to$ pair with anti-PD-L1 |
| **Panobinostat** *(neg)* | `0.0089` (`-0.694` / **`+1.947`**) | `0.1252` (`-1.850` / `+0.040`) | *(n/a)* | Crushes MHC-I, spikes `CD274` (`#377 / 379` globally) |
| **Encorafenib** *(blind spot)* | *(n/a)* (`-0.505` / **`+2.017`**) | *(pos bias)* (`-0.775` / `-0.290`) | *(n/a)* (`-4.041` / *(n/a)*) | Severe MHC-I collapse missed under truncation (`#378 / 379`) |

*Held-out HT-29 across-drug `B2M` Pearson `r = 0.9374` (`n = 3`: `Trametinib > Binimetinib > Afatinib`, exact experimental rank order).*

### 3.2 Full 379-Drug `Tahoe-100M` Experimental Ranking (`0.5 µM`, `4,455` Rows)

Mining all `379` drugs in `tahoebio/Tahoe-100M` `pseudobulk_differential_expression` ([`tahoe_all_drugs_mhci_ranking.json`](experiments/tahoe_drug_screen/validation/tahoe_all_drugs_mhci_ranking.json)) ranked every compound across `A549`, `COLO 205`, and `HT-29` by `mean(B2M + HLA-A + HLA-B) - max(0, mean_CD274)`:

| Global Rank | Compound (`0.5 µM`) | Pathway / Mechanism | Mean `MHC-I` Sum | Mean `B2M` / `HLA-B` | Mean `CD274` | Mean `PPP1R15A` | Literature Support |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`#1`** | **`XRK3F2`** | p62/SQSTM1 autophagy inhibitor | **`+3.581`** | `+1.432` / `+1.221` | **`-0.160`** | **`+0.192`** | Yamamoto et al. (*Nature* 2020) |
| **`#2`** | **`9-ING-41` (Elraglusib)** | Clinical GSK-3β inhibitor | **`+3.457`** | `+1.307` / `+1.348` | **`-0.287`** | `+0.326` | Taylor et al. (*Immunity* 2016) |
| **`#3`** | **`GSK1059615`** | PI3K/mTOR inhibitor | **`+3.407`** | `+1.409` / `+1.073` | **`-0.349`** | `+0.379` | Peng et al. (*Cancer Discov.* 2016) |
| **`#6`** | **`Ipatasertib`** | Clinical AKT inhibitor | **`+2.405`** | `+0.687` / `+1.222` | **`-0.533`** | **`-0.948`** | Peng (2016); Crompton (2015) |
| **`#7`** | **`ULK-101`** | Selective ULK1 autophagy inhibitor | **`+2.394`** | `+1.095` / `+0.666` | **`-0.740`** | `+0.630` | Yamamoto et al. (*Nature* 2020) |
| **`#23`** | **`Trametinib`** | Clinical MEK1/2 inhibitor | `+1.544` | `+0.751` / `+0.496` | **`-0.179`** | `+0.990` | Brea (2016); Ebert (*Immunity* 2016) |
| `#374` | `Tofacitinib (citrate)` *(neg)* | JAK1/3 inhibitor | `-2.157` | `-0.780` / `-0.922` | `-2.619` | *(ctrl)* | Textbook JAK–STAT blockade |
| `#377` | `Panobinostat` *(neg)* | Pan-HDAC inhibitor | `-3.953` | `-1.272` / `-1.723` | **`+0.994`** | *(ctrl)* | Woods et al. (*CIR* 2015) |
| `#378` | `Encorafenib` *(neg)* | BRAF inhibitor | `-4.268` | `-1.774` / `-0.806` | **`+1.861`** | *(ctrl)* | Exposed `CellGemma` blind spot |
| `#379` | `Erdafitinib` *(neg)* | Pan-FGFR inhibitor | `-7.080` | `-1.587` / `-2.699` | **`+1.571`** | *(ctrl)* | Bottom compound globally |

*Validation artifacts:* [`tahoe_a549_validation.json`](experiments/tahoe_drug_screen/validation/tahoe_a549_validation.json), [`tahoe_colo205_ground_truth.json`](experiments/tahoe_drug_screen/validation/tahoe_colo205_ground_truth.json), [`tahoe_cross_tumor_benchmark.json`](experiments/tahoe_drug_screen/validation/tahoe_cross_tumor_benchmark.json), [`tahoe_multi_moa_benchmark.json`](experiments/tahoe_drug_screen/validation/tahoe_multi_moa_benchmark.json), [`tahoe_all_drugs_mhci_ranking.json`](experiments/tahoe_drug_screen/validation/tahoe_all_drugs_mhci_ranking.json), [`tahoe_round9_superstars_benchmark.json`](experiments/tahoe_drug_screen/validation/tahoe_round9_superstars_benchmark.json).

### 3.3 Full Dynamic-Range Calibration Audit (`Round 9`, `420` Jobs, `341.95s`)

Directly testing the **Top 5 experimental `Tahoe-100M` superstars** (`XRK3F2`, `9-ING-41`, `GSK1059615`, `Ipatasertib`, `ULK-101`) and **2 bottom-10 suppressors** (`Tofacitinib` JAKi, `Erdafitinib` FGFRi) in `A549` & `COLO 205` (`4096` tokens) and pooling across all single-drug rounds (`n = 16` in `A549`, `n = 11` in `COLO 205`) revealed a fundamental **regression-to-the-mean calibration wall**:

![CellGemma Full Dynamic-Range Calibration Audit](figures/fig7_dynamic_range_audit.png)

- **Flat `mean_delta_global` floor on novel MoAs:** Across all 5 extreme `Tahoe-100M` MHC-I inducers (`+2.15` to `+4.08` measured MHC-I sum in `A549`), `CellGemma` emitted almost zero MHC-I residual tokens, collapsing onto the dataset mean shift (`B2M = +0.051–0.058`, `HLA-A = +0.0086`, `HLA-B = -0.016`).
- **Biological sign-inversion on JAK inhibition (`Tofacitinib`):** Despite `Tofacitinib` suppressing MHC-I experimentally (`-2.507` in `A549`, `-1.703` in `COLO 205`), `CellGemma` ranked it **#1 positive** in both lines (`+0.081` in `A549`, `+0.218` in `COLO 205`, `B2M = +0.166`, `90% > 0.05`). `Erdafitinib` (`#379`, `-6.740`) did drop to lowest among `A549` single drugs (`+0.031`), yet remained positive due to the `mean_delta_global` prior.
- **What `CellGemma` still got right:** `Ipatasertib 0.5 µM` correctly registered the **lowest `PPP1R15A` ER-stress** in `COLO 205` (`+0.160`, `stress_flagged = False`) and 2nd lowest in `A549` (`+0.174`, `False`), directionally reflecting its experimental `PPP1R15A = -0.948` ER-stress suppression. *Full table:* [`round9_tahoe_superstars_summary.csv`](experiments/tahoe_drug_screen/results/round9_tahoe_superstars_summary.csv).

---

## 4. Genetic Synergy, `STAT1` Epistasis & JAK–STAT / dsRNA Axis (`K562` CRISPR Rounds 1–6)

Across 6 completed rounds (`240` runs, `5` K562 cells × `2` seeds per target, 4-bit NF4 + `bfloat16` compute, `max_new_tokens = 512`), we mapped genetic regulators of the IFN-response axis (`WARS1`, as `B2M`/`HLA-A/B/C` are absent from the K562 control panel). *(Audit disclosure: `239 / 240` runs [`99.6%`] hit the `512`-token cap; top-ranked genes `WARS1`/`TXNIP`/`BTG1`/`MYC` appeared early, while lower-ranked genes `STAT1`/`IRF1`/`GPNMB`/`CD274` sat at zero-variance baseline.)*

![K562 CRISPR Synergy and STAT1 Epistasis](figures/fig3_k562_stat1_epistasis.png)

| Target (Round) | `WARS1` Mean LFC (`% > 0.05`) | `MYC` Mean LFC | `TXNIP` Mean LFC | Mechanistic Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`PTPN2_EGFR_DKD`** (R3/R4) | **`+0.1850` (`90%`)** | `-0.1482` | `+0.3051` | Peak genetic synergy (exceeds `PTPN2_KD` `+0.1381` & `EGFR_KD` `+0.0784`) |
| **`PTPN2_SOCS1_DKD`** (R6 NEW) | **`+0.1774` (`90%`)** | `-0.1134` | `+0.2959` | **#2 genetic hit:** dual JAK–STAT brake release (`+69%` over `SOCS1_KD` alone) |
| **`PTPN2_ADAR_DKD`** (R5) | **`+0.1487` (`100%`)** | **`-0.2335` (`100%`)** | `+0.2961` | Best dual-axis hit: `100%` `WARS1` + deep `MYC` repression (Ishizuka *Nature* 2019) |
| **`PTPN2_KD`** (R1/R4) | `+0.1381` (`100%`) | `-0.1646` | `+0.3034` | Core JAK–STAT phosphatase anchor (Manguso *Nature* 2017) |
| **`PTPN2_SETDB1_DKD`** (R2) | `+0.1224` (`70%`) | `-0.1286` | `+0.3068` | Preserves `WARS1` (unlike `PTPN2_HDAC1_DKD` dead end at `10%`) |
| **`PTPN2_EGFR_ADAR_TKD`** (R6 NEW) | `+0.1101` (`90%`) | `-0.1681` | `+0.3234` | Triple KD attenuates `WARS1` vs double KDs (diminishing returns) |
| **`SOCS1_KD`** (R5) | **`+0.1052` (`70%`)** | `-0.1391` | `+0.3379` | #2 single-gene `WARS1` inducer (validates JAK–STAT negative-regulator axis) |
| **`PTPN2_EGFR_STAT1_TKD`** (R4) | **`+0.0911` (`50%`)** | `-0.1504` | `+0.3484` | **~51% `WARS1` drop** proves `STAT1` dependence; `TXNIP`/`MYC` stay `STAT1`-independent |
| **`SOCS1_EGFR_DKD`** (R6 NEW) | `+0.0820` (`60%`) | `-0.1380` | `+0.3236` | No synergy between `SOCS1_KD` and `EGFR_KD` (unlike `PTPN2_EGFR_DKD`) |
| **`KDM1A_KD`** (R5) | `+0.0686` (`20%`) | `-0.1604` | **`+0.3683`** | Strongest `TXNIP` induction (Sheng *Cell* 2018) |
| **`SOCS1_STAT1_DKD`** (R6 NEW) | **`+0.0408` (`0%`)** | `-0.1199` | `+0.3298` | **100% epistatic abolition** (`std = 0.0`, exact baseline) proves `SOCS1_KD` requires `STAT1` |
| **`STAT1_KD` / `MYC_KD`** (R3) | `+0.0408` (`0%`) | `-0.1325` (`MYC_KD`) | *(ctrl)* | Negative controls rule out `WARS1` as a generic `MYC`-repression artifact |

*Round 7 `1536`-Token Audit (`40` runs, `4,542s`, `82.5%` trunc vs `99.6%` at `512` tokens):* Tripling `max_new_tokens` from `512` $\to$ `1536` **more than doubled `WARS1` amplitude** while preserving **100% invariant rank ordering & `STAT1` epistasis** (`PTPN2_EGFR_DKD`: **`+0.3992` [`100%`]**, `MYC = -0.2648`; `PTPN2_SOCS1_DKD`: **`+0.3220` [`80%`]**; `PTPN2_ADAR_DKD`: **`+0.2531` [`70%`]**, **`MYC = -0.4227`**; **`SOCS1_STAT1_DKD`: `+0.0408` [`0%`, exact baseline]**).

*Full tables:* [`k562_round1_summary.csv`](experiments/k562_crispr_screen/round1_target_validation/results/k562_round1_summary.csv) through [`k562_round7_summary.csv`](experiments/k562_crispr_screen/round7_1536tok_audit/k562_round7_summary.csv).

---

## 5. Two-Way Tumor $\leftrightarrow$ CD8⁺ T-Cell Co-Evolution (Track 3 v1, v2 & v3 Pan-Cancer)

We built a **3-turn closed-loop multi-cell simulation** coupling real tumor cells (`tahoe` decoder) with **10 calibrated human CD8⁺ T-cell pseudobulks** from 10x PBMC3k ([`fetch_cd8_tcell_controls.py`](experiments/tumor_tcell_interaction/controls/fetch_cd8_tcell_controls.py), `92.81%` overlap with `dong`, `target_sum = 5000.0` calibrated to `dong`'s `bn0` training mean `0.4701`). Across **v1 (`360` gens)**, **v2 (`360` gens, `A549` PB20 & legacy single-cell `COLO 205`)**, **v3 (`360` gens, legacy single-cell `LOX-IMVI`/`Hs 766T`)**, and **v4 (`360` gens, matched PB20 `LOX-IMVI`/`Hs 766T`)**, each cell's predicted secretome (`TGFB1`, `IL6`, `CCL5`, `CXCL10`, `VEGFA`, `SPP1`, `MIF`, `IFNG`, `TNF`) and MHC-I/`CD274` visibility dynamically drove the partner cell's next-turn perturbation.

![Two-Way Tumor and CD8+ T-Cell Co-Evolution](figures/fig4_two_way_coevolution.png)

![Track 3 v2 Co-Evolution and Experimental Cross-Tumor Benchmark](figures/fig5_v2_coevolution_and_benchmark.png)

### Track 3 v2 (`A549` PB20 — Statistically Significant, `n = 5` Pairs) & Legacy v3 (`LOX-IMVI`/`Hs 766T`, Pre-PB20 Single Cells)

| Version & Arm (`n = 10` pairs) | Tumor Score (T1 $\to$ T3) | Turn-3 `PPP1R15A` | T-Cell Engaged / Reinforced | Turn-3 Escape (`TGFB1+IL10`) | Turn-3 T-Cell Eff / Exh (**Ratio**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v2: `A549 + Binimetinib 0.25 µM`** | **`+0.203 -> +0.256`** | `0.253` | **`80%`** / **`90%`** | `10%` | `+5.29` / **`+0.84`** (`13.55×` mean / `11.85×` med / `6.29×` RoM) |
| **v2: `A549 + Afatinib 0.5 µM`** | `+0.119 -> +0.156` | **`0.182` (`<0.20`)** | **`80%`** / **`90%`** | **`0%`** | **`+6.88`** / `+1.00` (`9.56×` mean / `8.13×` med / **`6.85×` RoM**) |
| **v2: `A549 Untreated`** | `+0.040 -> +0.046` | `0.416` | `40%` / `20%` | `30%` | `+6.49` / `+1.52` (`5.50×` mean / `4.62×` med / `4.27×` RoM) |
| **v2: `A549 + Panobinostat 0.5 µM`** *(neg)* | `+0.012 ->` **`-0.060`** | `0.227` | `40%` / **`0%`** | **`70%`** | **`+4.58`** / `+1.20` (`5.53×`) |
| **v3: `LOX-IMVI Untreated`** *(IFN-hot)* | `+0.523 -> +0.747` | `0.505` *(high stress)* | `100%` / `100%` | `0%` | `+5.93` / `+0.95` (`8.24×`) |
| **v3: `LOX-IMVI + Binimetinib 0.25 µM`** | `+0.176 -> +0.371` | `0.220` *(2.3× lower)* | **`100%`** / **`100%`** | **`0%`** | **`+8.68`** *(+46%)* / `+1.29` (**`8.26×`**) |
| **v3: `LOX-IMVI + Trametinib 0.25 µM`** | `+0.203 -> +0.296` | **`0.180` (`<0.20`)** | `90%` / `80%` | `10%` | **`+8.12`** *(+37%)* / `+1.61` (`8.04×`) |
| **v3: `LOX-IMVI + Dabrafenib 0.25 µM`** | `+0.104 -> +0.126` | `0.216` | `90%` / `70%` | `0%` | `+8.49` / `+1.66` (`7.08×`) |
| **v3: `Hs 766T Untreated`** *(PDAC)* | `+0.149 -> +0.329` | `0.376` | `70%` / `70%` | **`20%`** | `+6.36` / `+1.33` (`6.53×`) |
| **v3: `Hs 766T + Binimetinib 0.25 µM`** | `+0.122 -> +0.172` | `0.412` | `60%` / `60%` | **`0%`** *(abolished)* | **`+7.04`** / `+1.73` (`5.48×`) |

![Track 3 v4 PB20 Co-Evolution and K562 1536-Token Audit](figures/fig10_track3_v4_and_k562_1536tok.png)

### Track 3 v4 PB20 Co-Evolution (`LOX-IMVI` & `Hs 766T`, `360` gens) & Direct CD8⁺ T-Cell Drug Safety (`360` jobs)
- **Track 3 v4 PB20 Co-Evolution (`572.92s`, `n = 5` pairs, `df = 4`):** On matched 20-cell pseudobulks, `LOX-IMVI + Binimetinib 0.25 µM` showed a positive directional trend over Untreated (`+0.2663` vs `+0.1634` Turn-3 MHC-I; `0%` escape vs `30%`; `90%` engaged; Turn-3 T-cell `Eff = +9.22`, `RoM = 4.97×` vs `4.22×`), **but was statistically underpowered (`dTum t(4) = +1.41`, `dRatio t(4) = +1.12`, NS)** under `60%–100%` truncation. In `Hs 766T` PDAC, `0.25 µM` Binimetinib trended sharply downward (`+0.0267` vs `+0.3824`, `PPP1R15A = 0.642`, `dTum t(4) = -2.55, p = 0.063`), suggesting a steep PDAC dose floor (`0.5 µM` required).
- **Direct CD8⁺ T-Cell Safety Screen (`356.52s`, `dong` decoder, `n = 10` CD8⁺ pseudobulks, `df = 9`):** Under `70%–93%` truncation, `Binimetinib 0.25 µM + Stim` (`RoM = 2.11×` vs `Stim 1.96×`; `dEff t = -0.71`, `dExh t = -0.88`, `dPDCD1 t = -0.97`, `dGZMB t = +0.89`, all NS `p > 0.35`), `Palbociclib 0.5 µM + Stim` (`1.92×`, NS), `Afatinib 0.25 µM + Stim` (`1.99×`, `dExh t = -1.59`, borderline `dEff t = -2.21`), and `Panobinostat 0.5 µM + Stim` (`Exh +1.046`, `t = +1.58`, NS) did **not** differ significantly from `Stim_IFNG+TNF` (supporting statistical **non-inferiority / T-cell sparing** for MEKi/Palbociclib rather than proven potentiation). Only **`Ipatasertib 0.25 µM + Stim` (`dEff = -1.334, t(9) = -2.74, p = 0.023`)** and borderline **`9-ING-41 0.25 µM + Stim` (`dEff = -0.892, t(9) = -2.26, p = 0.050`)** significantly reduced acute effector output.

*Full trajectory & safety outputs:* [`two_way_coevolution_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_summary.csv), [`two_way_coevolution_v2_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v2_summary.csv), [`two_way_coevolution_v3_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v3_summary.csv), [`two_way_coevolution_v4_pb20_summary.csv`](experiments/tumor_tcell_interaction/results/two_way_coevolution_v4_pb20_summary.csv), [`direct_tcell_drug_safety_summary.csv`](experiments/tumor_tcell_interaction/results/direct_tcell_drug_safety_summary.csv).

---

## 6. Published Literature Concordance & Honest Limitations

| Published Study | Experimental Finding | Relation to Our Results |
| :--- | :--- | :--- |
| **Pollack et al. (2011)**, *Clin. Cancer Res.* (`10.1158/1078-0432.CCR-10-3283`) | EGFR inhibition augments MHC-I alone and **with IFN-γ**. | **Concordant:** `Afatinib + IFN-γ` led A549 unflagged and stayed `< 0.20` ER stress across all 3 v2 turns. |
| **Woods et al. (2015)**, *Cancer Immunol. Res.* 3(12):1375–1385 | `Panobinostat` robustly induces `PD-L1` (`CD274`). | **Exposes Blind Spot:** Matches `Tahoe-100M` `CD274 = +1.947`; `CellGemma` missed `CD274` spike while catching `HLA-B` drop. |
| **Brea et al. (2016)**, *Cancer Immunol. Res.* 4(11):936–947 | MEK (`trametinib`) and EGFR (`afatinib`/`erlotinib`) inhibitors upregulate human tumor MHC-I. | **Concordant:** Independent virtual screen converged on both kinase classes. |
| **Ebert et al. (2016)**, *Immunity* | MEK inhibition upregulates MHC-I and **protects CD8⁺ TILs from exhaustion** (+ anti-PD-L1). | **Concordant:** `Binimetinib 0.25 µM` yielded `13.55×` Eff/Exh in A549 (v2) and peak `+8.68` effector output in LOX-IMVI (v3). |
| **Taylor et al. (2016)**, *Immunity*; **Peng et al. (2016)**, *Cancer Discov.* | GSK-3β and PI3K/AKT inhibition downregulate PD-1/PD-L1 and restore anti-tumor immunity. | **Convergent:** Full 379-drug `Tahoe-100M` mine ranked `9-ING-41` (`#2`), `GSK1059615` (`#3`), and `Ipatasertib` (`#6`, `PPP1R15A = -0.948`). |
| **Goel et al. (2017)**, *Nature* (`10.1038/nature23465`) | CDK4/6 inhibitors (`Palbociclib`/`Abemaciclib`) induce ERV/IFN & MHC-I. | **Concordant:** `Abemaciclib + IFN-γ` passed unflagged in A549 (Round 7). |
| **Manguso et al. (2017)**, *Nature*; **Lizotte et al. (2018)**, *CIR* | `PTPN2` loss and EGFRi amplify IFN-γ/STAT1 antigen presentation. | **Concordant:** `PTPN2_EGFR_DKD` peak `WARS1 = +0.1850`; `STAT1` epistasis cut `WARS1` by ~51%. |
| **Sheng et al. (2018)**, *Cell*; **Ishizuka et al. (2019)**, *Nature* | `KDM1A` and `ADAR1` ablation trigger dsRNA/IFN tumor sensitization. | **Concordant:** Round 5 `PTPN2_ADAR_DKD` hit `100%` `WARS1` + `-0.2335` `MYC`; `KDM1A_KD` peaked `TXNIP = +0.3683`. |
| **Yamamoto et al. (2020)**, *Nature* 581:100–105 | Autophagy (`SQSTM1/p62`, `ULK1`) degrades MHC-I in PDAC and solid tumors. | **Convergent:** Full 379-drug `Tahoe-100M` mine independently surfaced **`#1 XRK3F2`** (p62) and **`#7 ULK-101`** (ULK1). |

### Honest Limitations, Forensic Audit Disclosures & Next Engineering Frontiers
- **Critical Measurement Bug Disclosed — False "`0.0%` Truncation" in Rounds 3–8 & Track 3 v2/v3:** Earlier scripts ran with `max_model_len = 8192` and defined `truncated = (gen_tokens >= 4096)` instead of `finish_reason == "length"`. Because `1,000` `Source` genes + `1,000` `Mean` genes take `~4,133–4,848` input tokens, `vLLM` stopped at the `8192` context wall (`3,344–4,059` output tokens `< 4,096`) and falsely logged `0.0%` truncation even when `50.7%–99.3%` of runs exceeded `3,000` tokens (`LoVo` R3: `99.3% >= 3000`; Track 3 v3 T-cells: `max = 3344`). Switching to `finish_reason == "length"` (R9–R12, Stage A–D) revealed the true truncation rates (`50%–100%`).
- **Bimodal Runaway Generation & Round 13 Mitigation Ablation (`460` jobs, `648.88s`):** Even with `stop = ["<turn|>"]` and `max_model_len = 12288` / `max_tokens = 8192`, `google/cellgemma-e4b` enters non-terminating loops on `50%–100%` of generations in several lines/prompts, running into `max_model_len` and degrading decoded residuals past `4096` tokens (whereas clean completions finish in `1,176–3,821` tokens). Directly testing mitigations in **Round 13** ([`round13_tahoe_mitigation_summary.csv`](experiments/tahoe_drug_screen/results/round13_tahoe_mitigation_summary.csv), [`round13_dong_mitigation_summary.csv`](experiments/tahoe_drug_screen/results/round13_dong_mitigation_summary.csv)) yielded two sharp engineering findings:
  1. **`repetition_penalty > 1.0` FALSIFIED:** Because `CellGemma`'s `tahoe` output alternates `+GENE -GENE`, applying `repetition_penalty = 1.05–1.10` penalized the `+` and `-` sign tokens themselves, breaking the alternating grammar (collapsing into `+`-only sequences), **quadrupling truncation** on `COLO 205 + Afatinib` (`20%` $\to$ `80%`), increasing `COLO 205 Combo` truncation (`50%` $\to$ `85%–95%`), and distorting `dong` T-cell outputs. **Never use generic `repetition_penalty > 1.0` on signed-gene tokenizers.**
  2. **First-Occurrence Gene Deduplication VALIDATED (`5/5` regimes):** Unmodified `R0` (`T = 0.7, rp = 1.0`) outputs contain `11.2%–22.8%` duplicate gene tokens; legacy last-occurrence overwriting (`residual[idxs] = deltas`) let weak late-rank duplicates overwrite strong early-rank predictions. Switching to **first-occurrence gene deduplication** improved `COLO 205 + Afatinib 0.5 µM` correlation against real `Tahoe-100M` in **all 5 regimes (`R0`: `r = 0.8527` $\to$ `0.9079`; `R1`: `0.863` $\to$ `0.909`; `R2`: `0.926` $\to$ `0.929`; `R3`: `0.896` $\to$ `0.926`; `R4`: `0.709` $\to$ `0.822`)** at zero extra GPU cost, and amplified `R0` `COLO 205 Combo` (`+0.453` $\to$ `+1.115`) and `Hs 766T Combo` (`+0.467` $\to$ `+0.611`).

![Round 13 Runaway Mitigation Ablation](figures/fig11_round13_runaway_mitigation.png)
- **Statistical Power & Unbenchmarked Lineages:** Paired cell-level `t`-tests confirm `8/9` matched-PB20 tumor lines show significant synergy (`p <= 0.002`; `HS-578T` NS `t = +0.82`), Track 3 v2 `A549` is significant (`p < 0.02`), and K562 R7 `1536`-token synergy is significant (`p < 0.03`). However, Stage A Direct T-cell safety (`Binimetinib`/`Afatinib`/`Palbociclib`/`Panobinostat` vs `Stim`, `|t| < 1.6`, NS; only `Ipatasertib` `t = -2.74` & `9-ING-41` `t = -2.26` reached `p <= 0.05`) and Track 3 v4 PB20 (`LOX-IMVI` `t = +1.41`, NS) are underpowered under heavy truncation. Additionally, `SNU-423`, `KATO III`, and `HS-578T` are absent from `Tahoe-100M`'s 3-line DE split (unbenchmarked in-silico predictions), and `fig2` / `fig7` Panel B retain legacy single-cell `COLO 205` panels (now explicitly labeled).
- **Persistent Model Blind Spots & Scale Caveats:** `tahoe` `CD274` under-sensitivity (`~+0.001`), `mean_delta_global` regression-to-the-mean wall on novel MoAs (`XRK3F2`, `9-ING-41`, `Ipatasertib`, `ULK-101`), confirmed model-level JAKi sign-inversion (`Tofacitinib`), `ln` (`CellGemma`) vs `log2` (`Tahoe-100M`) scale factor (`1.44×`), and OOD nature of `Drug + IFN-γ` combinations.

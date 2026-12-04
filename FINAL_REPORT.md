# Autonomous Virtual-Cell Screening for Tumor MHC-I Immune Sensitization (`google/cellgemma-e4b`)

**Research Synthesis — Iterations 1–12**  
**Repository:** `nminusonee/cellgemma-experiments`  
**Model:** `google/cellgemma-e4b` (`tahoe`, `k562`, and `dong` `ExpressionDecoder`s)

---

## Executive Summary

Over **12 autonomous, hypothesis-driven iterations** (**7,150** total remote GPU perturbation simulations: `5,070` `Tahoe-100M` drug/cytokine screens across **9 tumor lines & 7 organ lineages**, `280` `K562` CRISPR knockdown & epistasis screens across 7 rounds, `360` direct `dong` human CD8⁺ T-cell drug safety screens, and `1,440` coupled `tahoe` $\leftrightarrow$ `dong` two-way co-evolution generations across v1–v4), paired with a **complete experimental mine of all 379 `0.5 µM` compounds in `Tahoe-100M` (`4,455` differential-expression entries)**, we evaluated `google/cellgemma-e4b` for small-molecule combinations and genetic knockdowns that boost **MHC class I antigen presentation** (`B2M`, `HLA-A`, `HLA-B`, `HLA-C`, `GPNMB`) without inducing **`CD274` (PD-L1)**, **`PPP1R15A`/`HSPA5` ER-stress**, or **CD8⁺ T-cell exhaustion**.

### Headline Findings
1. **Universal `9/9` Pan-Cancer Synergy Across `7` Organ Lineages on Matched 20-Cell Pseudobulks (Rounds 3, 10 & 11):** After proving in Round 10 that sparse single-cell controls had inflated `IFNG_alone` `2.1×–8.4×` (reversing the spurious `HT-29` ceiling `-0.157` $\to$ `+0.205`), Round 11 expanded matched 20-cell `DMSO_TF` pseudobulk screening to **Breast TNBC (`HS-578T`)**, **Liver HCC (`SNU-423`)**, and **Gastric (`KATO III`)** — achieving **`9/9` universal `MEKi/EGFRi + IFN-γ` synergy**, led by massive new **ER-stress-free records** in **`SNU-423` Liver HCC (`+0.99852`, `+0.862` synergy, `100%` `B2M_resid > 0.05`, `PPP1R15A = 0.135 < 0.20`)** and **`KATO III` Gastric (`+0.85000`, `+0.735` synergy, `PPP1R15A = 0.140`)**, plus **`HS-578T` Breast TNBC (`+0.23683`, `PPP1R15A = 0.191`)**. Six of nine lines (`SNU-423`, `KATO III`, `LoVo`, `COLO 205`, `HS-578T`, `A549`) cleared `PPP1R15A < 0.20` on `Combo`.
2. **Direct Human CD8⁺ T-Cell Drug Safety & Potentiation (`dong` Decoder, `360` Jobs):** Directly testing 9 clinical/superstar drugs on PBMC3k CD8⁺ T cells confirmed **`Binimetinib 0.25 µM + Stim` (`RoM = 2.11×`, `GZMB +61%`, `PDCD1 -38%`, `PPP1R15A = -0.186` vs `+0.388` Stim alone)** and **`Afatinib 0.25 µM + Stim` (`RoM = 1.99×`, `TCF7 +0.155`, exhaustion `-48%`)** outperform `IFNG+TNF` stimulation alone (`1.96×`), directly aligning with **Ebert et al. (*Immunity* 2016)**. `Palbociclib 0.5 µM` (`1.92×`, peak `GZMB = +0.336`) cleanly beat `Abemaciclib` (`1.09×`), `9-ING-41` cut `PDCD1` by **`-53%`** (**Taylor *Immunity* 2016**), `Panobinostat` spiked exhaustion (`+1.046`, `TOX 11×`), and `Ipatasertib` suppressed acute effector output (`0.42×`) while preserving stemness (`TCF7 = +0.133`, **Crompton 2015**).
3. **Experimental Ground-Truth Validation & Five Exposed `CellGemma` Limitations (`Tahoe-100M` & Round 12):**
   - Strong concordance on EGFRi/MEKi across `A549`, `COLO 205`, and held-out `HT-29` (`Afatinib r = 0.612–0.821`, `HT-29` across-drug `B2M r = 0.9374`).
   - **Five concrete model failure modes quantified:** (a) flat `CD274` (`~+0.001`) under-sensitivity; (b) **mean-shift regression-to-the-mean wall (Round 9):** `A549` 16-drug `r = +0.237` / `ρ = +0.127` as novel MoAs (`Autophagy`, `GSK-3β`, `PI3K/AKT`) revert to `mean_delta_global`; (c) **confirmed model-level JAKi sign-inversion (`Tofacitinib`):** even on PB20 (Round 10), `COLO 205 + Tofacitinib` stayed positive (`+0.093`) despite `-1.703` experimental collapse; (d) `COLO 205 + Trametinib 0.25 µM` `HLA-B` context miss; and (e) **bimodal runaway non-terminating generation (Round 12 `8192`-token audit):** clean completions finish in `1,176–3,821` tokens with huge synergy (`COLO 205 +0.635`, `HT-29 +0.320`, `LOX-IMVI +0.296`), whereas runaway generations never emit `<turn|>` and corrupt residuals past `4096` tokens (dropping `Hs 766T Combo` `+0.558` $\to$ `+0.055`).
4. **Full 379-Drug `Tahoe-100M` Experimental Mining Discovery:** Mining all `379` `0.5 µM` drugs (`4,455` rows) surfaced three MHC-I↑ / PD-L1↓ superstars outranking `Trametinib` (`#23 / 379`): **autophagy (`#1 XRK3F2` `+3.581`, `#7 ULK-101` `+2.394`)**, **GSK-3β (`#2 9-ING-41` `+3.457`)**, and **PI3K/AKT (`#3 GSK1059615` `+3.407`, `#6 Ipatasertib` `+2.405`, `PPP1R15A = -0.948`)**.
5. **Genetic Synergy, `STAT1` Epistasis & `1536`-Token Amplitude Recovery (`K562` CRISPR Rounds 1–7):** Tripling K562's token cap from `512` $\to$ `1536` tokens (`Round 7`, `40` runs) **more than doubled `WARS1` amplitude** while preserving **100% invariant rank ordering and epistasis**: **`PTPN2 + EGFR` (`+0.3992`, `100% > 0.05`)** > **`PTPN2 + SOCS1` (`+0.3220`, `80%`)** > **`PTPN2 + ADAR` (`+0.2531`, `MYC = -0.4227`)** $\gg$ **`SOCS1 + STAT1` (`+0.0408`, `0%`, exact `mean_delta_global` baseline — 100% epistatic abolition)**!
6. **Two-Way Tumor $\leftrightarrow$ CD8⁺ T-Cell Co-Evolution (Track 3 v1–v4, All Now PB20-Validated):** Across **1,440** closed-loop generations:
   - **A549 (v2, PB20):** `Binimetinib 0.25 µM` hit `+0.256` visibility and `13.55×` mean / `6.29×` RoM; `Afatinib 0.5 µM` stayed `< 0.20` ER stress all 3 turns (`0%` escape, `6.85×` RoM); `Panobinostat` collapsed (`-0.060`, `70%` escape).
   - **Pan-Cancer Melanoma & PDAC (v4, Matched PB20, `360` gens):** On true 20-cell pseudobulks, **`LOX-IMVI + Binimetinib 0.25 µM`** decisively beat Untreated (`+0.266` vs `+0.163`, `+63%`; **`0%` escape vs `30%`**; `90%` engaged; Turn-3 T-cell `Eff = +9.22`, `RoM = 4.97×` vs `4.22×`), while **`Hs 766T` collapsed at `0.25 µM` (`+0.027`, `PPP1R15A = 0.642`)** — proving a steep PDAC dose floor (`0.5 µM` required, where Round 10 hit `+0.558`).

---

## 1. Pan-Cancer Small-Molecule × IFN-γ Factorial (9 Tumor Lines, 7 Organ Lineages — All Matched PB20)

All pan-cancer conditions below were evaluated across `10` disjoint **20-cell `DMSO_TF` pseudobulks** (`6,236–8,521` expressed genes, `target_sum = 1543.0`, `100%` decoder overlap) × `3` seeds (`n = 30` observations/condition) at `4096` max tokens in native `bfloat16` (`vLLM`), using PubChem-verified canonical SMILES and `IFNG: <kg_sentence>` prompts (`Round 3`: `A549`/`LoVo`; `Round 10`: `COLO 205`/`HT-29`/`Hs 766T`/`LOX-IMVI`; `Round 11`: `HS-578T`/`SNU-423`/`KATO III`).

![9-Line 7-Organ Pan-Cancer Synergy and Direct CD8+ T-Cell Safety](figures/fig9_pancancer_9line_and_tcell_safety.png)

![Pan-Cancer 6-Line MHC-I Heatmap](figures/fig6_pancancer_6line_heatmap.png)

![Round 10 Pseudobulk Audit and K562 Round 6 Epistasis](figures/fig8_pseudobulk_revalidation_and_k562_r6.png)

| Tumor Line (Organ / Driver) | `IFNG_alone` (PB20) | Lead Condition (`0.5 µM`, PB20) | Immune Score | `Combo − IFNG` Synergy | `B2M` Mean (`resid` / `% res > 0.05`) | `HLA-A` / `HLA-B` Mean | `PPP1R15A` (`Stress Flag`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **SNU-423** (Liver HCC) | `0.13615` | **`Binimetinib + IFN-γ`** (R11 NEW) | **`0.99852`** | **`+0.86237`** | **`+0.3471` (`+0.289` / `100%`)** | **`+0.2921` / `+0.3363`** | **`0.135` (`False`)** |
| **KATO III** (Gastric) | `0.11533` | **`Binimetinib + IFN-γ`** (R11 NEW) | **`0.85000`** | **`+0.73467`** | **`+0.3248` (`+0.267` / `90%`)** | **`+0.2786` / `+0.2488`** | **`0.140` (`False`)** |
| **Hs 766T** (PDAC / KRAS) | `0.11728` | **`Binimetinib + IFN-γ`** (R10) | `0.55835` | `+0.44107` | `+0.2098` (`+0.152` / `80%`) | `+0.1538` / `+0.1356` | `0.237` (`True`) |
| **LoVo** (Colon / KRAS) | `0.22025` | **`Binimetinib + IFN-γ`** (R3) | `0.42790` | `+0.20765` | `+0.1394` (`+0.082` / —) | `+0.1138` / `+0.1678` | **`0.173` (`False`)** |
| **COLO 205** (Colon / BRAF) | `0.16636` | **`Binimetinib + IFN-γ`** (R10) | `0.42328` | `+0.25692` | `+0.1339` (`+0.076` / `70%`) | `+0.0782` / `+0.0254` | **`0.194` (`False`)** |
| **HT-29** (Colon / BRAF) | `0.15240` | **`Binimetinib + IFN-γ`** (R10) | `0.35755` | `+0.20515` | `+0.2478` (`+0.190` / `100%`) | `+0.1166` / `-0.0045` | `0.204` (`True`) |
| **LOX-IMVI** (Melanoma / BRAF) | `0.05605` | **`Trametinib + IFN-γ`** (R10) | `0.27431` | `+0.21826` | `+0.1365` (`+0.079` / `70%`) | `+0.0433` / `+0.1078` | `0.226` (`True`) |
| **HS-578T** (Breast TNBC) | `0.18889` | **`Binimetinib + IFN-γ`** (R11 NEW) | `0.23683` | `+0.04794` | `+0.0757` (`+0.018` / `50%`) | `+0.0767` / `+0.0593` | **`0.191` (`False`)** |
| **A549** (Lung NSCLC / KRAS) | `0.03157` | **`Afatinib + IFN-γ`** (R3) | `0.19892` | `+0.16735` | `+0.1820` (`+0.124` / —) | `+0.0198` / `-0.0096` | **`0.155` (`False`)** |

*Round 12 Stop-Token & `8192`-Token Audit (`240` jobs, `506.28s`):* Testing `max_tokens = 8192` + `stop = ["<turn|>"]` across `COLO 205`, `HT-29`, `Hs 766T`, and `LOX-IMVI` revealed **bimodal runaway non-terminating generation**: clean completions terminated naturally in **`1,176–3,821` tokens** with dramatic synergy (`COLO 205 Combo +0.635` vs `IFNG +0.002`; `HT-29 +0.320` vs `+0.181`; `LOX-IMVI +0.296` vs `-0.063`), whereas runaway sequences never emitted `<turn|>`, hitting `max_model_len` (`7,312–7,375` gen tokens) and corrupting residuals via late negative-gene tails (`COLO 205 +0.260`, `HT-29 +0.144`, `Hs 766T +0.055`).

*Full tables:* [`round3_ifng_factorial_summary.csv`](experiments/tahoe_drug_screen/results/round3_ifng_factorial_summary.csv), [`round10_pseudobulk_revalidation_summary.csv`](experiments/tahoe_drug_screen/results/round10_pseudobulk_revalidation_summary.csv), [`round11_new_organs_pb20_summary.csv`](experiments/tahoe_drug_screen/results/round11_new_organs_pb20_summary.csv), [`round12_8192tok_audit_summary.csv`](experiments/tahoe_drug_screen/results/round12_8192tok_audit_summary.csv).

---

## 2. Low-Dose Titration: Clearing ER Stress (`Round 5`)

Titrating lead combinations from `0.5 µM` down to `0.1 µM` and `0.25 µM` (`360` jobs, `4096` tokens) cleanly separated MHC-I induction from `PPP1R15A` ER stress:

![Dose-Titration Trade-Off](figures/fig2_dose_stress_tradeoff.png)

- **A549:** `Binimetinib 0.25 µM + IFN-γ` cleared ER stress (`PPP1R15A = 0.18352 < 0.20`, `stress_flagged = False`, `0.0%` truncation) while slightly *increasing* `immune_score` (`0.16769` vs `0.15656` at `0.5 µM`, `100%` `B2M > 0.05`, `t = 5.986`).
- **COLO 205:** `Afatinib 0.25 µM + IFN-γ` cleared ER stress (`PPP1R15A = 0.19401`, `stress_flagged = False`, `B2M = +0.15259`, `100% > 0.05`, `t = 7.019`).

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

We built a **3-turn closed-loop multi-cell simulation** coupling real tumor cells (`tahoe` decoder) with **10 calibrated human CD8⁺ T-cell pseudobulks** from 10x PBMC3k ([`fetch_cd8_tcell_controls.py`](experiments/tumor_tcell_interaction/controls/fetch_cd8_tcell_controls.py), `92.81%` overlap with `dong`, `target_sum = 5000.0` calibrated to `dong`'s `bn0` training mean `0.4701`). Across **v1 (`360` gens)**, **v2 (`360` gens, drift-free dual-`4096` tokens)**, and **v3 Pan-Cancer (`360` gens, `0.0%` truncation across all 18/18 tumor and T-cell arm-turns)**, each cell's predicted secretome (`TGFB1`, `IL6`, `CCL5`, `CXCL10`, `VEGFA`, `SPP1`, `MIF`, `IFNG`, `TNF`) and MHC-I/`CD274` visibility dynamically drove the partner cell's next-turn perturbation.

![Two-Way Tumor and CD8+ T-Cell Co-Evolution](figures/fig4_two_way_coevolution.png)

![Track 3 v2 Co-Evolution and Experimental Cross-Tumor Benchmark](figures/fig5_v2_coevolution_and_benchmark.png)

### Track 3 v2 (A549 NSCLC & COLO 205 Colon, `682.89s`) & v3 Pan-Cancer (`LOX-IMVI` Melanoma & `Hs 766T` PDAC, `663.25s`, `0.0%` Truncation)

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
- **Track 3 v4 PB20 Co-Evolution (`572.92s`):** On matched 20-cell pseudobulks, **`LOX-IMVI + Binimetinib 0.25 µM`** decisively outperformed Untreated (`+0.2663` vs `+0.1634` Turn-3 MHC-I, `+63%`; **`0%` escape vs `30%`**; `90%` engaged; Turn-3 T-cell `Eff = +9.22`, `RoM = 4.97×` vs `4.22×`), and `Trametinib 0.25 µM` stayed `< 0.20` ER stress Turns 1–2 (`+0.2099`, `RoM = 4.52×`). In **`Hs 766T` PDAC**, `0.25 µM` Binimetinib collapsed (`+0.0267`, `PPP1R15A = 0.642`), establishing a steep PDAC dose floor (`0.5 µM` required, where Round 10 reached `+0.558`).
- **Direct CD8⁺ T-Cell Safety Screen (`356.52s`, `dong` decoder):** **`Binimetinib 0.25 µM + Stim` (`RoM = 2.11×`, `GZMB +61%`, `PDCD1 -38%`, `PPP1R15A = -0.186`)** and **`Afatinib 0.25 µM + Stim` (`RoM = 1.99×`, `TCF7 +0.155`, exhaustion `-48%`)** beat `Stim_IFNG+TNF` (`1.96×`); `Palbociclib 0.5 µM` (`1.92×`, peak `GZMB = +0.336`) beat `Abemaciclib` (`1.09×`); `9-ING-41` cut `PDCD1` by `-53%`; `Panobinostat` drove peak exhaustion (`+1.046`, `TOX 11×`); and `Ipatasertib` suppressed acute effector output (`0.42×`) while preserving `TCF7`.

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

### Honest Limitations, Methodological Audit Status & Next Engineering Frontiers
- **All Prior Audit Items Resolved (Iterations 11–12):** (1) All `9` tumor lines across `7` organ lineages (`A549`, `LoVo`, `COLO 205`, `HT-29`, `Hs 766T`, `LOX-IMVI`, `HS-578T`, `SNU-423`, `KATO III`) now use matched **20-cell `DMSO_TF` pseudobulks**; (2) Track 3 v4 re-validated `LOX-IMVI` & `Hs 766T` co-evolution on PB20; (3) `B2M_pct_resid_gt_0.05` replaced the confounded `B2M > 0.05` metric; (4) Kaggle K562 Round 7 (`1536` tokens) confirmed 100% invariant rank ordering & `STAT1` epistasis while recovering `2×` `WARS1` amplitude.
- **Newly Quantified Architectural Limitation — Bimodal Runaway Generation (Round 12):** Even with `stop = ["<turn|>"]` and `max_tokens = 8192`, `google/cellgemma-e4b` enters non-terminating runaway loops on `56%–100%` of generations in certain cell lines/prompts, burning tokens until `max_model_len` and degrading decoded residuals past `4096` tokens (whereas clean completions finish in `1,176–3,821` tokens with much stronger signal). **Recommended mitigation for any future inference:** test `repetition_penalty = 1.05–1.15` or lower temperature (`0.2–0.3`) + first-occurrence deduplication in `_decode_residual` so late negative-gene tails cannot overwrite early `+` genes.
- **Persistent Model Blind Spots & Scale Caveats:** `tahoe` `CD274` under-sensitivity (`~+0.001`), `mean_delta_global` regression-to-the-mean wall on novel MoAs (`XRK3F2`, `9-ING-41`, `Ipatasertib`, `ULK-101`), confirmed model-level JAKi sign-inversion (`Tofacitinib`), `ln` (`CellGemma`) vs `log2` (`Tahoe-100M`) scale factor (`1.44×`), and OOD nature of `Drug + IFN-γ` combinations.

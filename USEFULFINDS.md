# Useful Finds (`cellgemma-experiments`)

> **Regularly pruned log of durable, high-signal empirical insights.**
> Keep this file short and actionable. Prune or merge superseded entries whenever a new diagnostic refines or invalidates an older finding.

---

## Core Modeling & Benchmark Insights

### 1. Global Shrinkage vs. Gene-Specific Direction & $t=0$ Observability Limits (Phase 17–19.1)
- **Shrinkage vs. Direction:** >99% of Phase 17/18's full-panel MAE gain over `independent` came from uniform compositional shrinkage (`basal_attenuation = 0.017`, `10/12` vs `independent`, `7/12` vs `scale99`, `0/12` specificity). Adding ungated Phase 16 `CytoSig` (`cb_cs`) preserves `10/12` vs `independent` and `7/12` vs `scale99` while achieving **`10/12` top-500 changing genes specificity** and `6/12` vs `sender_permutation` (`5/12` vs `constant_beta` on full-panel MAE).
- **Falsified Background-Noise Hypothesis (Phase 19.0):** `PairwiseCytoSigOperator` (`response_threshold = 0.25`) is **already naturally sparse (~50–100 non-zero genes per pair)**; sweeping prior-side top-$K$ from $K = 10$ to `all` gives identical `5/12` wins vs `constant_beta`. Even keeping only top-10 genes still hurts weak/non-responding arms (`melanoma/WT`, `pdac/transwell`, `ICO/direct`) while strongly helping activated arms (`melanoma/OVA`, `pdac/direct`).
- **Falsified $t=0$ Scalar `SpatialFormer` Gate (Phase 19.1):**
  - On external 6-study nested LOSO, the 4-feature `SpatialFormer` scalar `g_int` gate **failed closed** on untouched `GSE228094` (`0.163684` vs `0.163602` ungated).
  - Cross-study/cross-species feature shift (`14.6k` human external vs `20.7k–36k` mouse/human benchmarks) caused Ridge gate saturation (`g_pred = 1.000`, `b_pred = 0.002–0.006`, collapsing calibration vs `scale99` from `7/12` to `1/12`).
  - **Information-theoretic $t=0$ limit:** `pdac/direct` vs `pdac/transwell` have **identical** $t=0$ expression (only physical contact assay geometry differs), and `melanoma/OVA` vs `melanoma/WT` differ by an **exogenous ovalbumin transgene** absent from native transcriptomes (`coloc = 0.452` vs `0.419`, `||dh|| = 0.13` vs `0.13`). No $t=0$-only transcriptome gate can cleanly separate these pairs without explicit assay-geometry / antigen-recognition inputs.
- **Architectural & Evaluation Rules:**
  1. **Low-dimensional latent targets only:** Never decode high-dimensional per-gene deltas from 512-d embeddings on ~74 pairs.
  2. **Split evaluation reporting:** Always report **Global Calibration** (full-panel MAE vs `independent`, `scale99`, `constant_beta`) and **Interaction Specificity** (`sender_permutation` / `partner_swap` and top-500 changing genes MAE) separately, with no merged "full-gate" count.

### 2. Two-Way Feedback Is Currently Negligible in 4-Step `CytoSig` Rollout (Phase 20.0)
- **Finding:** Comparing 4-step `equilibrium_etd` (`etd2`) `two_way` (`adj = [[0,1],[1,0]]`) vs `one_way` (`adj = [[0,1],[0,0]]`) across all 12 primary groups (`benchmarks/check_phase20_feedback.py`):
  - `max|x_two - x_one|` is near-zero on 10/12 groups (`0.000000–0.000298`; literally `0.000000` on `melanoma/OVA` and `melanoma/WT`). Only `CD8/OVA` (`0.0270`) and `CD8/WT` (`0.0111`) show non-trivial feedback, where it slightly hurts responder MAE (`+0.0050`, `+0.0016`).
  - `two_way` vs `one_way`: `5/12` top-500 MAE (all `<= 2e-5`), `2/12` responder-set MAE, `2/12` responder Pearson $r$ $\to$ **current 4-step `CytoSig` is effectively one-way**.
  - **Continuous External Edge-Context Calibration (Phase 20.3):** Across 2 independent human `direct` vs `transwell` studies (`GSE314128` EC±SMC `0.375` & `GSE186650` CD14+±HEK across 6 constructs median `0.450`, range `0.425–0.525`), transwell soluble signaling consistently attenuates to **`soluble_transwell_cal = 0.4125`**. On `GSE223987` (MRC-5 + Flu T cells, `noPeptide` vs `1/10/100 ng/mL`), non-cognate co-culture retains **`cognate_noncognate_cal = 0.300`** of cognate responder amplitude (explaining why hard-zeroing `cognate=0.0` hurt `WT`). Plugging these strictly external constants into `frozen_replay.py` preserved `10/12` Calibration Floor & `11/12` `ind_t500`, raised `GSE264477` `perm_full` from `1/4 -> 3/4` (`7/12` total; post-hardening re-run: `perm_t500` `5/12`, PDAC contrast `-0.000165`), and delivered the first substantial **`GSE359667` PDAC `direct - transwell` contrast win (`-0.000166` vs `+0.000002` baseline)**.

### 3. Cross-Lineage OOD Transfer Requires Unclipped RBF Gating (Phase 14b–15)
- **Finding:** Neural response residuals trained on blood/PBMC cytokine dictionaries (`Zenodo 23896882`) transfer well to immune-rich arms (`melanoma/OVA`) but severely overshoot solid-tissue non-immune assembloids (`GSE168405`) unless gated by an unclipped receiver-state RBF OOD gate (`neural_ood_d0`, `neural_ood_sigma`) + nested cross-lineage confirmation.
- **Implication:** Any learned response head must fail closed (`scale = 0.0`) on an untouched external study/lineage before touching benchmark replays.

### 3. Static Graph Propagation Fails Juxtacrine Contact Signaling (Phase 8–10)
- **Finding:** Static 2-hop OmniPath/CollecTRI graph propagation failed held-out `JAG1` 24h L1 calibration (`juxtacrine_scale_accepted = 0.0`) and caused severe overshoot when mixed into the paracrine Michaelis–Menten denominator. Separating the juxtacrine channel (`is_juxtacrine`) and using experimental immobilized-ligand RNA-seq (`JuxtaSig`) was required to pass cross-study `DLL4` (`GSE318807`) validation.

### 4. Benchmark Caveats
- **`GSE264276` (`HSC`):** The uncoupled `direct` `(own + partner) / 2` mixture control beats `independent` by `-0.0548` on FACS-sorted `tdTomato-` `HSC`, confirming the pre-registered FACS separation caveat.
- **`GSE359667` (`PDAC`):** No co-culture duration is recorded in public GEO/SRA/BioProject metadata; `direct - transwell` contrast requires explicit contact-channel separation.

### 5. Why `CytoSig` Feedback Was One-Way & `L_fb` Discrepancy (Phase 21–22)
- **`L_fb` diagonal cusp vs. true intercellular loop gain:** `estimate_feedback_lipschitz` returned `48–236` on Stage-A co-culture inputs because perturbing unexpressed receptors (`r = 0`) under `edge_aggregation="expressed_mean"` creates a $1/\varepsilon$ diagonal receiver-self cusp (`TRAIL` jump `0 -> 0.229` at $\varepsilon=10^{-3}$). The actual 2-hop intercellular cycle spectral radius `estimate_intercellular_loop_gain` ($\rho(J_{01} J_{10})$) is `0.0000` on baseline.
- **Root cause of one-way behavior (not ligand saturation):** Ligand saturation $l/(K_m+l)$ is healthy ($d\text{sat}/dl \in [0.07, 1.46]$), and Phase 16 `response_matrix` has `241–251` cytokine $\to$ ligand entries $> 0.25$. However, multi-cytokine Hill competition (`max(w_para) ~ 0.15–0.30`) pushes pre-threshold canonical ligand drives (`0.08–0.22`) just below `response_threshold = 0.25`, so background soft-thresholding zeros out 100% of ligand induction.
- **Zero-fit prior-driven ligand induction (Phase 22):** Exempting canonical ligand genes (`53–63` genes) from the `0.25` background threshold (`22a`), adding scale-matched OmniPath `Receptor -> Sig(1–2 hop) -> GRN -> Ligand` (`22b`), or averaging both (`22c`) restores `100%` Stage-A feedback identifiability (`4/4` mouse 20h, `8/8` human) with strictly contractive loop gains ($\rho_{\text{loop}} \in [0.022, 0.484] < 1.0$) while holding the full Phase 20 Calibration Floor (`10/12` vs `independent`, `7/12` vs `scale99`, `archive_ok=True`) and beating `null_mae` on both `macrophage` and `pdac` in `GSE359667` `direct - transwell`.
- **Stage-B single-shot outcome reveal (Phase 22.4):**
  - `GSE135382` (mouse BMDC+CD4 T, `20h` primary, `|G|=12,785`): **`NO-GO` on all 3 arms** (`baseline = INCONCLUSIVE-NONIDENTIFIABLE`). Strongest arm is **`22b_omnipath_grn`**, which passed every DC gate (`2>1=2/2`, `2>swap=2/2`, `adv_co=+0.00083 > adv_tw=0.00000`) and beat `one_way` + transwell on T (`2>1=2/2`, `co>tw=True`), failing only T `partner_swap` (`0/2`, `0.3318/0.2291` vs swap `0.3331/0.2296`). Across all arms, `two_way - one_way` Spearman margins over `12.8k` genes are tiny (`<= 8.3e-4`), because `basal_attenuation` (`-0.017 * own`) dominates global rank order over `G`.
  - `GSE200084` (human SC-islet+PBMC, exploratory, `|G|=17,393`): **`INCONCLUSIVE` on all 3 arms**. Strict `imm > 0 & isl == 0` marker filtering dropped all 4 PBMC outcome units (`5–36` cells `< 50`, likely ambient islet RNA `INS/GCG/SST` in droplets). On islets (`1,799–2,872` cells), `22b_omnipath_grn` had the highest absolute Spearman (`0.1800 / 0.1979`, `2>1=2/2`, `2>swap=1/2`).

# Useful Finds (`cellgemma-experiments`)

> **Regularly pruned log of durable, high-signal empirical insights.**
> Keep this file short and actionable. Prune or merge superseded entries whenever a new diagnostic refines or invalidates an older finding.

---

## Core Modeling & Benchmark Insights

### 1. Global Shrinkage vs. Gene-Specific Direction (Phase 17/18 Decomposition)
- **Finding:** >99% of Phase 17/18's full-panel MAE gain over `independent` came from uniform compositional shrinkage (`basal_attenuation = 0.017`, yielding `~1.074%` shrinkage at $t=1$, slightly stronger than `scale99`'s `1.00%`), not from gene-specific direction (`shr_only` and `p17_full` match to 5–6 decimal places across all 12 primary groups).
- **Why `SpatialFormer` beat `sender_permutation` (7–8/12):** Higher `coloc_prob` / active `load` on real partners vs. permuted senders modulated the global shrinkage factor, while pure `SpatialFormer` MLM direction ($\beta = 0, \alpha = 0.002$) had consistent sign (`8/12` full-panel, `9/12` top-500) but microscopic amplitude (`~1e-6` full-panel, `~1e-5` top-500).
- **Why `CytoSig` loses full-panel MAE despite `9/12` top-500 wins (Falsified background-noise hypothesis in Phase 19.0):** `PairwiseCytoSigOperator` (`response_threshold = 0.25`) is **already naturally sparse (~50–100 non-zero genes per pair)**; sweeping prior-side top-$K$ from $K = 10$ to `all` yields identical **`5/12`** wins vs `constant_beta` (`β = 0.017`) across all 12 groups (`K=100..all` identical to 6 decimals). Even keeping only the top-10 prior genes **still hurts full-panel MAE** on weak/non-responding arms (`melanoma/WT +0.000066..+0.000155`, `pdac/transwell +0.000196..+0.000362`, `ICO/direct +0.000031..+0.000074`), while winning strongly on truly activated arms (`melanoma/OVA -0.000326`, `pdac/direct -0.000164`). **The true bottleneck is pair-level activation gating / amplitude over-prediction on weakly-interacting arms (WT vs OVA, transwell vs direct), NOT 25,000 noisy background genes.**
- **Implication & Architectural Rule:**
  1. **Role separation (no 50/50 blending):** `CytoSig` is already sparse (~50–100 genes) and loses on weak arms due to **pair-level false activation** (firing cytokines when the pair is not strongly interacting). A gate must modulate **pair-level interaction strength** (suppressing weak/homeostatic arms like `melanoma/WT` and `pdac/transwell` while preserving `melanoma/OVA` and `pdac/direct`), NOT just drop background genes.
  2. **Low-dimensional latent targets only:** Stop predicting high-dimensional per-gene deltas directly from 512-d embeddings on ~74 pairs (pure variance). Predict only a low-dimensional latent (`<= 3` outputs, e.g., pair interaction gate + global `basal_attenuation`, failing closed to `constant_beta`).
  3. **Split evaluation reporting:** Always report **global calibration** (full-panel MAE vs `independent`, `scale99`, and `constant_beta`) and **interaction specificity** (`sender_permutation` / `partner_swap` and top-500 changing genes MAE) separately, with no merged "full-gate" count.

### 2. Cross-Lineage OOD Transfer Requires Unclipped RBF Gating (Phase 14b–15)
- **Finding:** Neural response residuals trained on blood/PBMC cytokine dictionaries (`Zenodo 23896882`) transfer well to immune-rich arms (`melanoma/OVA`) but severely overshoot solid-tissue non-immune assembloids (`GSE168405`) unless gated by an unclipped receiver-state RBF OOD gate (`neural_ood_d0`, `neural_ood_sigma`) + nested cross-lineage confirmation.
- **Implication:** Any learned response head must fail closed (`scale = 0.0`) on an untouched external study/lineage before touching benchmark replays.

### 3. Static Graph Propagation Fails Juxtacrine Contact Signaling (Phase 8–10)
- **Finding:** Static 2-hop OmniPath/CollecTRI graph propagation failed held-out `JAG1` 24h L1 calibration (`juxtacrine_scale_accepted = 0.0`) and caused severe overshoot when mixed into the paracrine Michaelis–Menten denominator. Separating the juxtacrine channel (`is_juxtacrine`) and using experimental immobilized-ligand RNA-seq (`JuxtaSig`) was required to pass cross-study `DLL4` (`GSE318807`) validation.

### 4. Benchmark Caveats
- **`GSE264276` (`HSC`):** The uncoupled `direct` `(own + partner) / 2` mixture control beats `independent` by `-0.0548` on FACS-sorted `tdTomato-` `HSC`, confirming the pre-registered FACS separation caveat.
- **`GSE359667` (`PDAC`):** No co-culture duration is recorded in public GEO/SRA/BioProject metadata; `direct - transwell` contrast requires explicit contact-channel separation.

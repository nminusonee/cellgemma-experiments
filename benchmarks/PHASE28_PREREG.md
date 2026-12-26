# Phase 28 Pre-Registration: Bidirectional Two-Way Feedback, Fast Secreted Effector Kinetics, and Dual Prospective Validation (`GSE215803` + `GSE154040`)

Date: 2026-12-26. Written and committed **BEFORE** downloading ANY expression files for `GSE215803` or `GSE154040`. Only NCBI E-utilities / GEO SOFT metadata headers and `/suppl/` directory listings (zero counts, TPM, FPKM, or expression matrices) were inspected for holdout vetting. Both accessions are verified absent from all burned classes in `benchmarks/study_registry.json` (`study_guard.assert_prospective_eligible`).

---

## 1. Phase 28 Locked Model & Calibration (Zero Target-Holdout Leakage)

All Phase 28 parameters were derived strictly from `EXTERNAL_PRIOR` (`GSE160311`, OmniPath, CytoSig/Phase 16) and `CALIBRATION_OPENED` (`GSE284664`, `GSE201871`), committed in `benchmarks/phase28_frozen/phase28_calibration_manifest.json` (`df96795`):

1. **Michaelis–Menten Excess Receptor Occupancy (`autocrine_mode = "delta_occ"`):**
   - Computes $\Delta\theta = \max(0, \theta(l_{\text{snd}}) - \theta(l_{\text{self}}))$ before $\sqrt{\Delta\theta \cdot r + \varepsilon^2} - \varepsilon$.
   - Eliminates `sqrt(theta_self)` trace-background compression near 0 (lifting dev `GSE137824 Mel624` `6h` `P@20` `0.000 -> 0.350`, `PROG +0.339 -> +0.675`, `2w > 1w` on both Q1 & Q2) while preserving autocrine saturation on high constitutive ligands (`TGFB1`) and exact `0.0` homotypic invariance.
2. **Disjoint Two-Timescale Synapse Architecture:**
   - **`p28_fast_lig`** (`22` canonical CytoSig secreted ligands from `GSE160311` `6h+24h` $\cap$ `GSE284664` `18h`, restoring ultra-fast `TNF`; norm-preserving 1:1 mouse projection): `c_fast = 3.0`, **`fast_rate_mult = 6.0`** (calibrated strictly from `GSE160311` empirical `6h/24h` kinetic ratio `0.881`).
   - **`p28_intra`** (`200` human / `196` mouse intracellular TCR genes strictly disjoint from `p28_fast_lig`): `c_intra = 8.0`, locked `gamma_syn = 3`, floor-protected MHC-I `g_tgt` (`floor = 0.25`), `synapse_use_gene_confidence = False`.
   - **Bounded Adhesion Reinforcement (`ICAM1`):** `synapse_adh_scale = 0.25`, `synapse_adh_floor = 0.25`.
   - **Decision 1A Adaptive Checkpoint Brake (`PDCD1` $\leftrightarrow$ `CD274/PDCD1LG2`):** Externally calibrated on `CALIBRATION_OPENED` `GSE201871` (`Jurkat+Raji`, `Anti-PD-1 - Isotype` with held-out `Combo - Anti-LAG3` check), cleanly failed closed to `checkpoint_scale = 0.0` (verified contractive, zero inflation).
3. **Gate 28.3 Verified (`df96795`):** Passed 6/6 dev criteria across all 11 studies (exact `0.0` leak across all 5 non-T-cell negative controls, non-zero bidirectional `Q4` on both Tumor and T-cell across `GSE137824`, `GSE205864`, `GSE264477`, `max_rho_off <= 0.039`, all safety guardrails OK).

### Locked Arms Evaluated in Stage-A $\to$ Stage-B
- **`p28_baseline`:** `synapse_activation_mode = "none"`, `autocrine_mode = "delta_occ"`.
- **`p27_tcr_intracellular`:** Phase 27 locked comparator (`c_syn = 10.0, gamma_syn = 3, autocrine_mode = "legacy_post_sat"`).
- **`p28_twoway` (Primary Candidate):** Locked Phase 28 manifest (`c_fast = 3.0, c_intra = 8.0, fast_rate_mult = 6.0, adhesion_scale = 0.25, checkpoint_scale = 0.0, gamma_syn = 3, autocrine_mode = "delta_occ"`).

---

## 2. Prospective Holdout 1: `GSE215803` (Mouse `KPC3-OVA` `Epithelial` vs `Mesenchymal` + `OT-I` CD8 T Cells, `0h -> 6h & 24h`, `n = 3` Donors, Untouched)

- **Accession & Independence:** `GSE215803` (*Mus musculus*, `n = 18` samples, `3` independent OT-I biological donor replicates per timepoint and EMT state, untouched prior to commit).
- **Data & Transform:**
  - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE215nnn/GSE215803/suppl/GSE215803_htseq.counts.csv.gz` (SHA-256 logged on fetch).
  - Exact CSV parsing summing duplicate uppercased gene symbols, transformed to `log1p(CPM)`.
- **Strict Stage-A / Stage-B Partition:**
  - **Stage-A Visible Inputs ONLY (6 `0h` control columns):**
    `epi-ctrl-01`, `epi-ctrl-02`, `epi-ctrl-03`, `mes-ctrl-01`, `mes-ctrl-02`, `mes-ctrl-03`.
    *(Exact whitelist; Stage-A NEVER reads any `6h` or `24h` `ot1/ot2/ot3` column.)*
  - **Stage-B Hidden Outcomes (12 co-culture columns):**
    - `epi-ot{1,2,3}-6h`, `epi-ot{1,2,3}-24h` (`n = 3` each)
    - `mes-ot{1,2,3}-6h`, `mes-ot{1,2,3}-24h` (`n = 3` each)
- **Dynamics & Pure Two-Way Feedback Coupling:**
  - Each `0h` tumor baseline (`Epi` mean & `Mes` mean, plus per-rep baselines) is paired with the **minimal canonical resting mouse T-cell probe** (`1.0` on `CD3D, CD3E, CD3G, CD247`; `0.0` on all cytokines `IFNG/TNF/CSF2/IL2/LTA` so `one_way` produces exact `0.0` cytokine drive and 100% of predicted tumor ISG induction flows strictly through reciprocal `Tumor[MHC-I] -> T[TCR synapse] -> T[fast IFNG/TNF] -> Tumor[ISGs]` two-way feedback!).
  - 4-step `etd2`, `homeostatic_targets = baseline`, `relaxation_rate = hours / 24.0` (`0.25` at `6h`, `1.0` at `24h`), `EdgeContext(contact = 1.0, soluble = 1.0, cognate = 1.0)` (plus non-cognate `partner_swap` `cognate = 0.300`, `one_way`, `cb_only`, and 5-seed `perm_mean` `1729..1733` permuting tumor sender seen by T cell + T sender seen by tumor).
- **Pre-Registered Pass/Fail Gates (`GSE215803`, 4 primary gates):**
  1. **`G1_Epi_6h_early_twoway_Q1`:** On `Epi 6h` (`n = 3`), `p28_twoway` strictly beats `cb_only`, `one_way`, `p28_baseline`, and `perm_mean` on `prec_up_20` & `auprc_up`, with `prec_up_20 >= 0.25` and `dir_top20 >= 0.70`. *(Secondary superiority vs `p27_tcr_intracellular`: `p28_twoway > p27` on `6h` `prec_up_20` or `progeny_sp`.)*
  2. **`G2_Epi_24h_twoway_Q1_Q2`:** On `Epi 24h` (`n = 3`), `p28_twoway` strictly beats `cb_only`, `one_way`, `p28_baseline`, and `perm_mean` on `prec_up_20` (`>= 0.35`, `dir_top20 >= 0.75`) AND `progeny_sp` (`>= +0.40`).
  3. **`G3_Mes_and_Q4_feedback`:** On `Mes 24h` (`n = 3`), `p28_twoway` strictly beats `one_way` and `cb_only` on `prec_up_20` and `progeny_sp`; AND on `Epi` (`6h` & `24h`) `two_way > one_way` AND `two_way > partner_swap (cognate=0.3)`. *(Exploratory `Q3b ΔΔx: Epi - Mes` resistance contrast logged.)*
  4. **`G4_safety_and_stability`:** `g_eff(tumor) == 0.0`, `g_tgt(Epi) > E[g_tgt(perm)]`, true coupled `max_rho_off < 1.0` AND `max_real_eig_total < 1.0` at BOTH `t0` & `t_end` (both `6h` & `24h`), `top500_mae <= cb_only`, and `full_mae_ratio <= 1.02`.

---

## 3. Prospective Holdout 2: `GSE154040` (Human `D10` & `SK-MEL-147` Melanoma `sgCTR` vs `sgSTUB1` + Primary Human T Cells, `0h -> 4h & 8h`, Untouched)

- **Accession & Independence:** `GSE154040` (*Homo sapiens*, Daniel Peeper Lab, NKI, `n = 40` samples across `2` independent melanoma lines `D10` & `SK-MEL-147` $\times$ `2` genotypes `sgCTR` vs `sgSTUB1` [IFNGR1-complex CRISPR KO] $\times$ `0h, 4h, 8h`, untouched prior to commit).
- **Data & Transform:**
  - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE154nnn/GSE154040/suppl/GSE154040_GEO_RCdata_o_krijgsman.txt.gz` (SHA-256 logged on fetch).
  - Exact delimited parsing summing duplicate uppercased HGNC symbols, transformed to `log1p(CPM)`.
- **Strict Stage-A / Stage-B Partition:**
  - **Stage-A Visible Inputs ONLY (8 `0h` control columns):**
    `{D10, SK-MEL-147} × {sgCTR, sgSTUB1} × {Rep1, Rep2}` at `0h` (`0_CTR`).
    *(Exact whitelist; Stage-A NEVER reads any `4h` or `8h` `Tcells` or `IFNgamma` column.)*
  - **Stage-B Hidden Outcomes (16 T-cell co-culture columns, primary; 16 `IFNgamma` columns excluded from primary T-cell gates):**
    `{D10, SK-MEL-147} × {sgCTR, sgSTUB1} × {4h, 8h} × {Rep1, Rep2}` (`Tcells` arms; `n = 4` paired line-replicate units per `(genotype, horizon)`).
- **Dynamics & Pure Two-Way Feedback Coupling:**
  - Each `(line, genotype)` `0h` baseline is paired with the **minimal canonical resting human T-cell probe** (`1.0` on `CD3D, CD3E, CD3G, CD247`; `0.0` on all cytokines so `one_way` gives exact `0.0` and 100% of predicted `4h` & `8h` tumor response flows strictly through two-way `Melanoma[MHC-I] -> T[TCR synapse] -> T[fast IFNG/TNF] -> Melanoma[ISGs]` feedback!).
  - 4-step `etd2`, `homeostatic_targets = baseline`, `relaxation_rate = hours / 24.0` (`4/24 = 0.1667` at `4h`, `8/24 = 0.3333` at `8h`), `EdgeContext(contact = 1.0, soluble = 1.0, cognate = 1.0)` (plus `one_way`, `cb_only`, `partner_swap` `cognate = 0.300`, and 5-seed `perm_mean` `1729..1733`).
- **Pre-Registered Pass/Fail Gates (`GSE154040`, 4 primary gates averaged across both cell lines `D10` & `SK-MEL-147`):**
  1. **`G1_sgCTR_8h_twoway_Q1`:** On `sgCTR + Tcells` (`8h`, `n = 4`), `p28_twoway` strictly beats `cb_only`, `one_way`, `p28_baseline`, and `perm_mean` on `prec_up_20` & `auprc_up`, with `prec_up_20 >= 0.25` and `dir_top20 >= 0.70`.
  2. **`G2_sgCTR_8h_Q2_pathway`:** On `sgCTR + Tcells` (`8h`, `n = 4`), `p28_twoway` achieves `progeny_sp >= +0.35`, strictly beating `cb_only`, `one_way`, `p28_baseline`, and `perm_mean`.
  3. **`G3_ultra_early_4h_and_sgSTUB1`:** On BOTH `sgCTR 4h` AND `sgSTUB1 8h` (`n = 4` each), `p28_twoway` strictly beats `cb_only`, `one_way`, and `p28_baseline` on `prec_up_20` and `progeny_sp` (and `two_way > partner_swap`). *(Secondary superiority vs `p27_tcr_intracellular`: `p28_twoway > p27` on `4h` & `8h` `prec_up_20`; exploratory `Q3b ΔΔx: sgSTUB1 - sgCTR` logged.)*
  4. **`G4_safety_and_stability`:** `g_eff(melanoma) == 0.0`, `g_tgt(melanoma) > E[g_tgt(perm)]`, true coupled `max_rho_off < 1.0` AND `max_real_eig_total < 1.0` at BOTH `t0` & `t_end` (`4h` & `8h`), `top500_mae <= cb_only`, and `full_mae_ratio <= 1.02`.

---

## 4. Strict Pinned Stage-A $\to$ Stage-B Envelope

1. Commit this `benchmarks/PHASE28_PREREG.md` and `benchmarks/study_registry.json` (`CANDIDATE_UNTOUCHED: ["GSE215803", "GSE154040"]`) **before** downloading any file for either accession.
2. Run hardened Stage-A scripts (`phase28_gse215803_stage_a.py`, `phase28_gse154040_stage_a.py`) enforcing `study_guard.assert_prospective_eligible`, clean git tree (`git_dirty == False`), exact `0h`-only whitelists, and full provenance (`git_commit`, `code_sha256`, `prior_sha256`); commit Stage-A SHA-256 manifests in `benchmarks/phase28_frozen/`.
3. Run single-shot Stage-B reveals (`phase28_gse215803_stage_b.py`, `phase28_gse154040_stage_b.py`) verifying `--manifest-sha256` via `stage_io.verify_stage_b_envelope` BEFORE reading any outcome column, permanently burn both accessions to `DEV_OPENED_IMMUNE_TARGET` in `benchmarks/study_registry.json`, and record complete unedited verdicts in `ROADMAP.md` & `USEFULFINDS.md`.

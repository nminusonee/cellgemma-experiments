# Phase 26 Pre-Registration: Lab-Utility Benchmark, External `GSE284664` Calibration, and Prospective Validation (`GSE205864` + `GSE272885`)

Date: 2026-12-25. Written and committed **BEFORE** downloading ANY expression files for `GSE284664`, `GSE205864`, or `GSE272885`. Only GEO `series_matrix.txt.gz` metadata headers (stopping strictly before `!series_matrix_table_begin`) and `/suppl/` directory listings were inspected for study vetting.

---

## 1. Scientific Scope & Evaluation Framework (`benchmarks/lab_utility.py`)

### 1.1 Strategic Scope (v1: Immune–Target Co-Cultures)
Forensic audits through Phase 25 (`55a3165`) established two core findings:
1. **Zero Off-Lineage Leakage Restored (`55a3165`):** Adding the smooth `0.25` RMS-normalized per-subunit TCR/CD3 floor (`np.maximum(np.maximum(receiver[tcr_idx], 0.0) / s_rec - 0.25, 0.0)`) while keeping the target adhesion floor at `0.0` (`B2M`/`ICAM1`) eliminated all trace bulk RNA-seq leakage across every non-T-cell benchmark (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`: `max_abs_diff_vs_nosyn = 0.000e+00`).
2. **External Calibration Invalidated & Domain Separation Exposed:** The same geometric-mean TCR/CD3 gate revealed that `GSE223987` (unsorted bulk `MRC-5 + Flu T`) had `g_eff_geom = 0.0` (so `c_syn = 4.0` had never been validly calibrated). Prototyping **Lab-Utility Decision Metrics (Q1–Q4)** across all 5 opened development studies showed that the `CytoSig + TCR-Synapse` operator already achieves high-enrichment lab triage on **immune–target** co-cultures (`GSE264477` melanoma/OVA: `P@20_up = 0.550 / 98.9x`, `PROGENy Sp = +0.569`, `Top-3 = 3/3`; `GSE185214` human GBM+CAR-T: `P@20_up = 0.575 / 133.4x`, `Dir@20 = 0.930`, `Top-3 = 83.3%`), whereas non-immune developmental/structural co-cultures (`GSE168405`, `GSE264276`, `GSE359667` contact) lack cytokine-driven mechanisms.

Accordingly, **v1 of the Cell-Interaction Decision Benchmark is explicitly scoped to Immune–Target Co-Cultures** (T-cell / CAR-T / TCR-T + tumor/target cells). Non-immune co-cultures (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`, and `GSE205864:DRG+B16`) are retained strictly as **zero-leak negative controls** (`< 1e-12` diff vs non-synapse baseline).

### 1.2 Locked Metrics (`benchmarks/lab_utility.py`, tested by `benchmarks/test_lab_utility.py`)
- **Q1 — Target-Gene Triage** on pure signaling delta `sig_d = x_pred - x_cb_only` (so `cb_only` scores exact `0.0`):
  - `prec_up_20`, `prec_up_50`, `enr_up_20`, `enr_up_50`, `dir_top20`, and tie-safe positive `auprc_up` against the true induced set (`obs_d >= 0.25`, top-200 by `obs_d`).
  - Anti-gaming requirement: strictly beat `cb_only`, `sender_perm` (permuted sender genes, seed `1729`), and `partner_swap` (non-cognate partner where available).
- **Q2 — Actionable Pathway Attribution** (strictly external, non-CytoSig gene sets):
  - **14-pathway PROGENy** (`omnipath_progeny.tsv`, top-100 genes/pathway by `(p_value, -|weight|)`): `progeny_sp`, `progeny_top3_hit`.
  - **Canonical 12-gene TCR/CAR Effector Program** (`IFNG, GZMB, PRF1, TNF, CSF2, IL2, CCL3, CCL4, FASLG/FASL, TNFSF10, CD69, IL2RA`): `effector_sign_match`, `effector_gene_dir`, and 15-pathway `combined_sp` / `combined_top3_hit`.
- **Q3 — Experimental Arm & Contrast Triage:**
  - **Q3a (Equal-Context Ranking):** Within identical `EdgeContext`, rank donors/patients/constructs (`spearman`, `kendall_tau`, strict `pairwise_acc`).
  - **Q3b (`ΔΔx` Contrast Triage):** `pred_ddx = pred_hi - pred_lo` vs `obs_ddx = obs_hi - obs_lo` (where homeostatic shrinkage cancels identically -> `cb_only` scores exact `0.0`), evaluated by Q1 + Q2.
- **Q4 — Two-Way Feedback Lift:** Paired `two_way - one_way` deltas on Q1 (`prec_up_20`, `prec_up_50`, `auprc_up`), Q2 (`progeny_sp`, `combined_sp`), and Q3b.
- **Mandatory Safety Guardrails (Retained from `PROTOCOL.md`):**
  1. `top500_mae(two_way) <= top500_mae(cb_only)`
  2. `full_mae(two_way) <= 1.02 * full_mae(cb_only)` (non-blowup)
  3. Intercellular loop spectral radius `max_rho < 1.0`
  4. Non-T-cell off-lineage leak `max_abs_diff(synapse vs baseline) < 1e-12`

---

## 2. Strictly External Calibration Protocol (`GSE284664`, Untouched at Pre-Reg Time)

Replaces invalidated `GSE223987` with sorted primary human T cells from an independent study:

- **Accession:** `GSE284664` (*Homo sapiens*, Regeneron Pharmaceuticals, `n=62` samples, `N=4` healthy donors `D180, D315, D320, D920`, 18h co-culture with antigen-engineered `A549`, MACS-sorted pure T cells tested for purity).
- **Data & Transform:** `GSE284664_RESET_tpm_file.csv.gz` (SHA-256 logged on fetch), `log1p(TPM)` per sample, uppercase HGNC gene symbols (mean duplicates if any).
- **Locked Donor-Paired Arms (`nostim -> stim`, 18h):**
  - Cognate (`contact=1.0, soluble=1.0, cognate=1.0`):
    - `CAR`: `CAR_nostim_rapa -> CAR_stim_rapa` (`N=4` donors)
    - `TCR`: `TCR_nostim_norapa -> TCR_stim_norapa` (`N=4` donors)
    - `RESET`: `RESET_nostim_rapa -> RESET_stim_rapa` (`N=4` donors)
    - `DARIC`: `DARIC_nostim_rapa -> DARIC_stim_rapa` (`N=4` donors)
  - Non-cognate negative control (`contact=1.0, soluble=1.0, cognate=0.300`):
    - `UTD`: `UTD_nostim_rapa -> UTD_stim_rapa` (`N=4` donors)
- **Minimal Canonical Target Probe (T-Cell-Only Studies):** Because `A549` cells are not profiled in `GSE284664` (nor the cancer line in `GSE272885`), pair the T cell with a fixed minimal probe vector $x_{\text{probe}}$ set to `0.0` on all genes except `B2M = 1.0` and `ICAM1 = 1.0` (`g_tgt(x_probe) = 0.999975`, zero fabricated paracrine ligands; `PermutedSender` drops `g_tgt` to `0.0`).
- **Dynamics:** 4-step `etd2`, `relaxation_rate = 18.0 / 24.0 = 0.75` (locked Phase 24 `TAU_HOURS = 24.0`), `homeostatic_targets = own` (donor's matched `nostim` profile).
- **Fail-Closed Gate:** Require `min_donor g_eff_geom(x_Tcell) >= 0.50` across all 4 donors before any calibration is accepted.
- **Two Locked Candidate `v_syn` Priors (BOTH extracted strictly from external `GSE160311`, ZERO gene weights fitted on `GSE284664` or any holdout):**
  1. **`p26_canon`:** Canonical CytoSig ligands only (`synapse_effector_{human,mouse}.npz`, from Phase 25).
  2. **`p26_ext_eff`:** Canonical CytoSig ligands $\cup$ canonical non-CytoSig TCR effector genes (`GZMB, PRF1, CCL3, CCL4, CD69, IL2RA`; MGI orthologs `Gzmb, Prf1, Ccl3, Ccl4, Cd69, Il2ra`), with positive `GSE160311` cross-architecture median deltas $L_2$-normalized (`synapse_effector_ext_{human,mouse}.npz`).
- **Locked Grid & Objective (separately for `p26_canon` and `p26_ext_eff`):**
  - Grid: `c_syn in {0.5, 1.0, 2.0, 4.0, 6.0, 8.0}`, `gamma_syn in {1, 2, 3}` (with $s_{\text{syn}} = c_{\text{syn}} \cdot s_R$).
  - Objective: minimize `0.5 * mean_MAE_cognate(v_syn > 0) + 0.5 * mean_MAE_UTD(v_syn > 0)` across the 4 donors, subject to:
    1. Strictly lower support MAE than `c_syn = 0` on all 4 cognate constructs (`CAR, TCR, RESET, DARIC`).
    2. `top500_mae <= cb_only` on cognate `GSE284664` arms.
    3. `max_rho < 1.0` and `< 1e-12` non-T-cell diff on `GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`.
- **Frozen Arms Carried Into Prospective Stage-A:**
  1. `p26_baseline` (`synapse_activation_mode="none"`, `ligand_induction_mode="none"`)
  2. `p26_canon` (calibrated `(c_syn, gamma_syn)` from `GSE284664`)
  3. `p26_ext_eff` (calibrated `(c_syn, gamma_syn)` from `GSE284664`)

---

## 3. Prospective Holdout 1: `GSE205864` (Two-Sided + 3-Way Tri-Culture, *Mus musculus*, Untouched)

- **Accession & Independence:** `GSE205864` (*Mus musculus*, University of Montreal, `n=36`, completely independent lab, untouched prior to commit).
- **Data & Transform:** `GSE205864_Analyzed._2a.csv.gz` (SHA-256 logged on fetch), `log1p(TPM)`, uppercase symbol normalization (mean duplicates if any), full gene panel intersected with Phase 16 mouse priors. Stage-A importer reads **ONLY** the 10 monoculture (`alone`) columns and rejects any attempt to read co-culture outcome columns.
- **Locked Design (`48h` FACS-purified, `relaxation_rate = 48.0 / 24.0 = 2.0`, 4-step `etd2`, `homeostatic_targets = monoculture population mean`):**
  - **Monoculture Inputs (Stage-A visible):**
    - `B16`: `B16_rep1, B16_rep2` (`n=2`)
    - `CD8`: `CD8_rep1, CD8_rep2, CD8_rep3, CD8_rep4` (`n=4`)
    - `DRG`: `DRG_rep1, DRG_rep2, DRG_rep3, DRG_rep4` (`n=4`)
  - **Outcome Arms (Stage-B hidden until SHA-256 commit):**
    1. **2-way Cognate Immune–Target (`B16 + CD8`, `contact=1, soluble=1, cognate=1.0`):**
       - `B16_CD8--B16` (`n=2`: `rep1, rep4`)
       - `B16_CD8--CD8` (`n=4`: `rep1..4`)
    2. **2-way Non-Cognate Neuro–Immune (`DRG + CD8`, `contact=1, soluble=1, cognate=0.300`):**
       - `DRG_CD8--CD8` (`n=4`: `rep1..4`)
       - `DRG_CD8--DRG` (`n=3`: `rep1, rep3, rep4`)
    3. **2-way Non-Immune Zero-Leak Control (`DRG + B16`, `contact=1, soluble=1, cognate=1.0`):**
       - `DRG_B16--B16` (`n=3`: `rep1, rep3, rep4`)
    4. **3-way Tri-Culture ($N=3$ complete graph `{B16, CD8, DRG}`, `contact=1, soluble=1`; `cognate=1.0` on `B16 <-> CD8` and `B16 <-> DRG`, `cognate=0.300` on `DRG <-> CD8`):**
       - `DRG_B16_CD8--B16` (`n=3`: `rep1, rep2, rep4`; note GEO characteristics metadata typo on `GSM6234669` `DRG_B16_CD8--B16_rep4` — classified by sample title with sensitivity excluding `rep4` logged)
       - `DRG_B16_CD8--CD8` (`n=3`: `rep2, rep3, rep4`)
       - `DRG_B16_CD8--DRG` (`n=4`: `rep1..4`)
- **Pre-Registered Pass/Fail Criteria (`GSE205864`, evaluated per replicate then equal-weight arm mean):**
  1. **Q1 Target-Gene Triage:**
     - `B16_CD8--B16`: `two_way` strictly beats `cb_only`, `sender_perm`, and `partner_swap` (`DRG` swapped for `CD8`) on `prec_up_20` and `auprc_up`, with `prec_up_20 >= 0.25` and `dir_top20 >= 0.70`.
     - `B16_CD8--CD8`: calibrated synapse arm strictly beats `cb_only`, `sender_perm`, and `p26_baseline` on `prec_up_20` or `auprc_up`, with `dir_top20 >= 0.60`.
  2. **Q2 Actionable Pathway Attribution:**
     - `B16_CD8--B16`: `progeny_sp >= +0.30` and strictly > `cb_only` & `sender_perm`.
     - `B16_CD8--CD8`: `effector_sign_match == 1.0` and `combined_sp > p26_baseline` & `sender_perm`.
  3. **Q3b Contrast Triage (`ΔΔx`):**
     - `CD8: (B16_CD8) - (DRG_CD8)`: calibrated synapse arm beats `cb_only` & `p26_baseline` on `ddx_prec_up_20` and achieves `ddx_effector_sign_match == 1.0`.
     - `B16: (B16_CD8) - (DRG_B16)`: `two_way` beats `cb_only` and `one_way` on `ddx_prec_up_20` or `ddx_progeny_sp`.
  4. **Q4 Two-Way Feedback Lift:**
     - `B16_CD8--B16`: paired `two_way - one_way > 0` on `prec_up_20`, `auprc_up`, or `progeny_sp`.
     - `DRG_B16_CD8` (3-way $N=3$): `two_way/N=3` stays contractive (`max_rho < 1.0`) and preserves `B16` and `CD8` triage utility (`top500_mae <= cb_only`).
  5. **Safety Guardrails:**
     - `DRG_B16--B16` non-T-cell leak `max_abs_diff(p26_canon/p26_ext_eff vs p26_baseline) < 1e-12`.
     - `top500_mae <= cb_only` and `full_mae <= 1.02 * cb_only` on primary immune–target arms (`B16_CD8--B16`, `B16_CD8--CD8`).

---

## 4. Prospective Holdout 2: `GSE272885` (Human CAR-T Co-Culture Timecourse, *Homo sapiens*, Untouched)

- **Accession & Independence:** `GSE272885` (*Homo sapiens*, Yale University, `n=48`, completely independent lab, untouched prior to commit).
- **Data & Transform:** `GSE272885_02a_dkotrna_txcounts.txt.gz` (SHA-256 logged on fetch; kallisto transcript/gene counts aggregated to HGNC gene symbols by summing transcripts per gene, normalized to CPM, `log1p(CPM)`). Stage-A importer reads **ONLY** `0h` columns (`*_0_*`).
- **Locked Arms:**
  - **Primary WT CAR-T arm:** `GTC_Control` (`G_0_1..3` $\to$ `G_6_1..3` [6h], `G_24_1..3` [24h, **primary horizon**], `G_72_1..3` [72h]; `n=3` per timepoint).
  - **Secondary KO sensitivity arms (descriptive only):** `NR4A1_SKO`, `SOCS3_SKO`, `NR4A1_SOCS3_DKO`.
- **Dynamics:** 4-step `etd2`, `relaxation_rate = hours / 24.0` (`0.25` at 6h, `1.0` at 24h, `3.0` at 72h), `homeostatic_targets = 0h genotype mean`, paired with minimal canonical target probe (`B2M=1, ICAM1=1`).
- **Pre-Registered Pass/Fail Criteria (`GSE272885`, `GTC_Control` at 24h primary):**
  1. **Q1 Target-Gene Triage:** Calibrated synapse arm strictly beats `cb_only`, `sender_perm`, and `p26_baseline` on `prec_up_20` & `auprc_up`, with `dir_top20 >= 0.65`.
  2. **Q2 Effector / Pathway Attribution:** `effector_sign_match == 1.0`, `effector_gene_dir >= 0.70`, and `combined_sp > cb_only` & `sender_perm`.
  3. **Safety Guardrails:** `g_eff_geom(G_0) >= 0.50`, `top500_mae <= cb_only`, `full_mae <= 1.02 * cb_only`, `max_rho < 1.0`.

---

## 5. Strict Zero-Leakage Execution Sequence

1. Commit `benchmarks/lab_utility.py`, `benchmarks/test_lab_utility.py`, and this `benchmarks/PHASE26_PREREG.md` **before** downloading `GSE284664`, `GSE205864`, or `GSE272885`.
2. Download `GSE284664` ONLY; build `p26_ext_eff` from `GSE160311`; run external calibration on `GSE284664`; verify Gate 25A-1 (`< 1e-12` non-T-cell leak) and contractivity (`max_rho < 1.0`); commit calibration manifest.
3. Run Stage-A prediction scripts for `GSE205864` and `GSE272885` (masking all outcome columns), write frozen float64 forecast bundles outside git + SHA-256 manifests inside `benchmarks/phase26_frozen/`, and commit the frozen SHA-256 manifests.
4. Run single-shot Stage-B reveal scripts verifying exact SHA-256 digests before opening outcome columns, and update `ROADMAP.md` & `USEFULFINDS.md` with complete unedited verdicts.

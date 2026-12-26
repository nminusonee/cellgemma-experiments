# Phase 27 Pre-Registration: Floor-Protected MHC-I Target Gate, External Intracellular TCR Program, and Dual Prospective Validation (`GSE255002` + `GSE137824`)

Date: 2026-12-26. Written and committed **BEFORE** downloading ANY expression files for `GSE255002` or `GSE137824`. Only NCBI E-utilities / GEO SOFT metadata headers (zero expression matrices, counts, TPM, or RPKM files) were inspected for holdout vetting. Both accessions are verified absent from all burned classes in `benchmarks/study_registry.json` (`study_guard.assert_prospective_eligible`).

---

## 1. Phase 27 Modeling Upgrades (Strictly External Priors & Calibration)

All Phase 27 parameters were derived strictly from `EXTERNAL_PRIOR` (`GSE160311`, OmniPath, CytoSig/Phase 16) and `CALIBRATION_OPENED` (`GSE284664`) with **zero** target-holdout data and zero dev-study tuning:

1. **Step 27.1 Hardening (`15f558a`):**
   - Exact coupled Jacobian contractivity (`analyze_coupled_stability` / `check_rollout_stability`) over $S = L \cup R \cup T_{\text{tcr}} \cup T_{\text{tgt}} \cup \operatorname{supp}(v_{\text{syn}}) \cup P_{\text{comp}}$ verified at **both $t = 0$ and rollout endpoint $x(T)$** ($\rho(J_{\text{off}}) < 1.0$ and $\max \operatorname{Re}\lambda(J_{\text{total}}) < 1.0$).
   - Frozen baseline `basal_attenuation` load $L_{\text{base}}(x_0)$ during `rollout()` eliminating the `+1.84e-6 * own` silent-gene phantom drift across 11,081 genes, plus zero-snapping `|pv[k]| <= 1e-6` in `_rank_pathway_dict`, fixed-denominator tie-averaged `prec_up_20/50` and `dir_top20`, deduplicated 12-gene `TCELL_EFFECTOR_GENES`, and `cb_hi`/`cb_lo` stripping in `score_q3b_ddx`.
   - Fail-closed 4-TCR-subunit validation (`CD3D, CD3E, CD3G, CD247`), thread safety (zero mutable `self._last_active_load`), NumPy 2.x `.item()` casts, `juxtacrine_scale = 0.0` default, and native `to_bundle()` / `from_npz()` synapse serialization.
2. **Floor-Protected MHC-I Target Competence Gate (`g_tgt`):**
   - Replaces floorless 2-gene `(B2M, ICAM1)` with core MHC-I antigen-presentation machinery plus a `0.25` RMS-normalized per-gene floor (`synapse_tgt_floor = 0.25`):
     - Human: `("B2M", "HLA-A", "HLA-B", "HLA-C", "TAPBP")`
     - Mouse: `("B2M", "H2-K1", "H2-D1", "TAPBP")`
   - Eliminates both the low-`Icam1` `sender_perm` inversion (`g_tgt(B16_real) = 0.8387` vs `E[g_tgt(perm)] = 0.0000` on 5/5 seeds) and the $t=0$ $1/\sqrt{\text{ICAM1}}$ derivative cusp (`B16_CD8` $t=0$ `rho_off` drops `1.1686 -> 0.0011`, strictly contractive on 2-way and 3-way $N=3$) while keeping `0.00e+00` non-T-cell leak.
3. **Ortholog & Confidence Decoupling:**
   - `synapse_use_gene_confidence = False` (decoupling `v_syn` from CytoSig's `gene_confidence`).
   - Human-to-mouse 1:1 ortholog projection preserves the human reference $L_2$ norm (`||v_human||_2 = 1.0`) without re-normalizing after dropping human-only genes (eliminating the `+11.7%` mouse weight inflation).
4. **Locked External Calibrated Arms (`benchmarks/phase27_frozen/phase27_calibration_manifest.json`, calibrated strictly on `GSE284664` with locked `gamma_syn = 3` and minimax worst-case donor-arm `full_mae_ratio` objective):**
   - **`p27_baseline`:** `synapse_activation_mode = "none"`, `ligand_induction_mode = "none"`.
   - **`p27_ext_eff`:** 44-gene canonical ligand + effector vector from `GSE160311`, `c_syn = 4.0`, `gamma_syn = 3` (`max_full_mae_ratio = 0.9981`, `max_rho = 0.0000`).
   - **`p27_tcr_intracellular`:** 208-gene (158 UP, 50 DOWN) cross-study sign-concordant TCR activation program from `GSE160311 ∩ GSE284664` (all 3 `GSE160311` architectures + all 4 `GSE284664` cognate architectures concordant, `|net_over_UTD| > 0.50`, plus core concordant effectors), `c_syn = 10.0`, `gamma_syn = 3` (`max_full_mae_ratio = 0.9824`, `max_rho = 0.0000`).

---

## 2. Prospective Holdout 1: `GSE255002` (Human Sorted `CD4+/CD8+` `DARIC33` ON/OFF/UTD + AML Targets, Untouched)

- **Accession & Independence:** `GSE255002` (*Homo sapiens*, GPL18573, PubMed `38502193`, `n = 70` GSMs, `N = 4` independent healthy donors `D732, D932, D1173, D2172`, untouched prior to commit).
- **Data & Transform:**
  - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE255nnn/GSE255002/suppl/GSE255002_Appelbaum_DARIC33_JCI_TPM.csv.gz` (SHA-256 logged on fetch).
  - Exact CSV parsing via `stage_io.parse_delimited_sum_duplicates` (exact column whitelist, summing any duplicate rows per uppercased HGNC symbol), transformed with `log1p(TPM)`.
- **Strict Stage-A / Stage-B Partition:**
  - **Stage-A Visible Inputs ONLY (32 `Unstimulated` `24h` columns):**
    `Donor.{D732,D932,D1173,D2172}_{Untransduced,DARIC33}_{CD4,CD8}_{1nM rapamycin,media alone}_Unstimulated_24h`
    *(Exact-match whitelist; Stage-A NEVER reads any `CD33+ MV4-11 AML target cells` column.)*
  - **Stage-B Hidden Outcomes (38 co-culture columns):**
    - Primary `24h` (32 columns): `4 donors × {Untransduced, DARIC33} × {CD4, CD8} × {1nM rapamycin [ON], media alone [OFF]} × CD33+ MV4-11 AML target cells`.
    - Exploratory `168h` (6 columns): `3 donors (D932, D1173, D2172) × DARIC33 × {CD4, CD8} × 1nM rapamycin × CD33+ MV4-11 AML target cells`.
- **Dynamics & Locked `EdgeContext`:**
  - Minimal canonical human MHC-I target probe (`1.0` on `B2M, HLA-A, HLA-B, HLA-C, TAPBP`; `0.0` elsewhere).
  - 4-step `etd2`, `homeostatic_targets = donor-matched Unstimulated 24h profile`, `relaxation_rate = 24.0 / 24.0 = 1.0` (`168.0 / 24.0 = 7.0` exploratory).
  - `DARIC33 + 1nM rapamycin` (ON): `contact = 1.0, soluble = 1.0, cognate = 1.0`.
  - `DARIC33 + media alone` (OFF) and `Untransduced` (UTD, both rapa & media): `contact = 1.0, soluble = 1.0, cognate = 0.300`.
  - 5-seed `sender_perm` (`seeds = 1729..1733`) under identical `EdgeContext`.
- **Pre-Registered Pass/Fail Gates (`GSE255002`, 4 primary gates on `24h` `N = 4` donors):**
  1. **`G1_CD8_Q1_triage`:** On `DARIC33_CD8_ON` (`24h`), calibrated arm strictly beats `cb_only`, `perm_mean`, and `p27_baseline` on `prec_up_20` & `auprc_up`, with `prec_up_20 >= 0.30` and `dir_top20 >= 0.70`.
  2. **`G2_CD8_Q2_pathway`:** On `DARIC33_CD8_ON` (`24h`), `effector_sign_match == 1.0`, `effector_gene_dir >= 0.70`, and `combined_sp > cb_only`, `perm_mean`, and `p27_baseline`. *(Secondary superiority test for `p27_tcr_intracellular`: `progeny_sp >= +0.30` and `progeny_sp > p27_ext_eff`.)*
  3. **`G3_CD8_Q3b_ON_vs_OFF_and_UTD`:** On BOTH `ΔΔx` contrasts (`DARIC33_CD8_ON - DARIC33_CD8_OFF` and `DARIC33_CD8_ON - UTD_CD8_rapa`, stripping `cb_only`), calibrated arm strictly beats `cb_only` (`0.000`) and `p27_baseline` on `ddx_prec_up_20` and achieves `ddx_effector_sign_match == 1.0`.
  4. **`G4_CD4_generalization_and_safety`:** On `DARIC33_CD4_ON` (`24h`), calibrated arm strictly beats `cb_only`, `perm_mean`, and `p27_baseline` on `prec_up_20` with `dir_top20 >= 0.65`; AND all safety guardrails pass on `CD8_ON`, `CD4_ON`, and `UTD` (`min g_eff >= 0.50`, `max_rho_off < 1.0` & `max_real_eig_total < 1.0` at both `t0` & `t_end`, `top500_mae <= cb_only`, `full_mae_ratio <= 1.02`).
  *(Exploratory Q3a equal-context donor ranking across the 4 donors and `168h` chronic co-culture metrics are also logged.)*

---

## 3. Prospective Holdout 2: `GSE137824` (True 2-Sided Sorted Human `Mel624` Melanoma + `NY-ESO-1` TCR T Cells, Untouched)

- **Accession & Independence:** `GSE137824` (*Homo sapiens*, GPL20301, PubMed `35926468`, Nicholas Restifo Lab, Surgery Branch, NCI — completely independent lab and natural physiological TCR modality, untouched prior to commit).
- **Data & Transform:**
  - `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE137nnn/GSE137824/suppl/GSE137824_RNAseq_Mel624_NYESOTcell_RPKMvalues.txt.gz` (SHA-256 logged on fetch).
  - Exact delimited parsing summing duplicate HGNC symbols, transformed with `log1p(RPKM)`.
- **Strict Stage-A / Stage-B Partition:**
  - **Stage-A Visible Inputs ONLY (6 `0hr` baseline columns):**
    `Exp1_Mel624_0hr`, `Exp2_Mel624_0hr`, `Exp3_Mel624_0hr`, `Exp1_Tcell_0hr`, `Exp2_Tcell_0hr`, `Exp3_Tcell_0hr`.
    *(Stage-A NEVER reads any `6hr` / `6_hr` column.)*
  - **Stage-B Hidden Outcomes (6 `6hr` co-culture columns):**
    `Exp1_Mel624_6_hr`, `Exp2_Mel624_6hr`, `Exp3_Mel624_6hr`, `Exp1_Tcell_6_hr`, `Exp2_Tcell_6hr`, `Exp3_Tcell_6hr`.
- **Dynamics & Equal-Context Controls:**
  - Paired per biological replicate `Exp1, Exp2, Exp3` (`n = 3`), 4-step `etd2`, `relaxation_rate = 6.0 / 24.0 = 0.25`, `homeostatic_targets = experiment-matched 0hr profile`, `EdgeContext(contact = 1.0, soluble = 1.0, cognate = 1.0)`.
  - Equal-context negative controls: `cb_only`, `one_way` (receiver-only coupling), and 5-seed `sender_perm` (`seeds = 1729..1733`) under identical `EdgeContext`.
- **Pre-Registered Pass/Fail Gates (`GSE137824`, 5 primary gates averaged across `Exp1..3` at `6hr`):**
  1. **`G1_Mel624_Q1_triage`:** On `Mel624` (`6hr`), `two_way` strictly beats `cb_only` and `perm_mean` on `prec_up_20` & `auprc_up`, with `prec_up_20 >= 0.20` and `dir_top20 >= 0.65`.
  2. **`G2_Mel624_Q2_pathway`:** On `Mel624` (`6hr`), `two_way` achieves `progeny_sp >= +0.30` and strictly > `cb_only` & `perm_mean`.
  3. **`G3_Tcell_Q1_triage`:** On `NY-ESO-1 Tcell` (`6hr`), calibrated arm strictly beats `cb_only`, `perm_mean`, and `p27_baseline` on `prec_up_20` & `auprc_up`, with `prec_up_20 >= 0.25` and `dir_top20 >= 0.65`.
  4. **`G4_Tcell_Q2_pathway`:** On `NY-ESO-1 Tcell` (`6hr`), calibrated arm achieves `effector_sign_match == 1.0`, `effector_gene_dir >= 0.65`, and `combined_sp > cb_only`, `perm_mean`, & `p27_baseline`. *(Secondary superiority test for `p27_tcr_intracellular`: `progeny_sp > p27_ext_eff`.)*
  5. **`G5_feedback_and_safety`:**
     - `Mel624` paired `two_way - one_way > 0` on at least one of `prec_up_20`, `auprc_up`, `progeny_sp`, or `top500` MAE improvement (`top500_2w < top500_1w`).
     - All safety guardrails pass on BOTH `Mel624` and `Tcell`: `g_eff(Tcell) >= 0.50`, `g_eff(Mel624) == 0.0`, `g_tgt(Mel624) > E[g_tgt(perm)]`, true coupled `max_rho_off < 1.0` AND `max_real_eig_total < 1.0` at BOTH `t0` & `t_end`, `top500_mae <= cb_only`, and `full_mae_ratio <= 1.02`.

---

## 4. Strict Pinned Stage-A -> Stage-B Envelope

1. Commit Step 27.2 code, `benchmarks/phase27_frozen/phase27_calibration_manifest.json`, `benchmarks/study_registry.json`, and this `benchmarks/PHASE27_PREREG.md` **before** downloading `GSE255002` or `GSE137824`.
2. Run Stage-A scripts (`phase27_gse255002_stage_a.py`, `phase27_gse137824_stage_a.py`) enforcing `study_guard.assert_prospective_eligible`, clean git tree (`git_dirty == False`), exact baseline-only column whitelists, and full `git_commit` + `code_sha256` + `prior_sha256` provenance; commit Stage-A SHA-256 manifests in `benchmarks/phase27_frozen/`.
3. Run single-shot Stage-B scripts (`phase27_gse255002_stage_b.py`, `phase27_gse137824_stage_b.py`) requiring `--manifest-sha256` verification via `stage_io.verify_stage_b_envelope` before reading any outcome column, permanently burn both accessions to `DEV_OPENED_IMMUNE_TARGET` in `benchmarks/study_registry.json`, and log complete unedited verdicts in `ROADMAP.md` & `USEFULFINDS.md`.

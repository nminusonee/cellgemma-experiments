# Phase 25.4 Prospective Pre-Registration: Untouched `GSE307755` (Human Hepatocyte + iPSC-Macrophage, `d0 -> d3 -> d7`)

Date: 2026-12-25. Written and committed **BEFORE** downloading `GSE307755_rna_seq_data_log2rpkm_wide_data.xlsx` (`27M`) or reading any expression values. Only GEO `series_matrix.txt.gz` sample titles (`!Sample_title`, zero expression) and `/suppl/` directory listings were inspected.

---

## 1. Zero-Leakage & Prospective Status

- **Dataset:** `GSE307755` (*Homo sapiens*, `n = 53` bulk RNA-seq samples, `2025/09/30`): direct contact between iPSC-derived macrophages (`imac`) and hepatocytes driving reciprocal acquisition of Kupffer-cell identity and hepatocyte maturation.
- **Disjointness:** Completely disjoint from all 4 benchmarks (`GSE264477`, `GSE168405`, `GSE359667`, `GSE264276`), Phase 18 external co-culture studies, Phase 20 context calibration (`GSE223987`, `GSE314128`, `GSE186650`), `GSE160311`, `GSE135382`, `GSE200084`, and `GSE185214`.
- **Two-Sided Time-Course Design (`6` biological replicates):**
  - `hepatocyte_only_d0` (`n=6`), `imac_only_d0` (`n=6`) $\to$ **Stage-A baselines only**.
  - `hepatocyte_co-culture_d3` (`n=6`), `imac_co-culture_d3` (`n=6`) $\to$ **Stage-B primary `d3` outcomes** (`dt = 72h / 96h = 0.75`).
  - `hepatocyte_co-culture_d7` (`n=6`), `imac_co-culture_d7` (`n=6`) $\to$ **Stage-B secondary `d7` outcomes** (`dt = 168h / 96h = 1.75`).
  - `hepatocyte_only_d7` (`n=6`), `imac_non-conditioned_media_d7` (`n=6`), `imac_conditioned_media_d7` (`n=6`) $\to$ **soluble-only vs direct-contact contrast (`EdgeContext.contact = 0.0` vs `1.0`)**.
- **Stage-A / Stage-B Separation:**
  - **Stage A:** Reads **strictly `d0` baseline columns** (`hepatocyte_only_d0`, `imac_only_d0`), freezes forecasts for all 4 locked arms to `benchmarks/phase25_frozen/GSE307755_{arm}.npz` + `.sha256` (exclusive `"xb"` writes, clean git commit check), and verifies `max_rho < 1.0` and active-responder identifiability **before** any `d3`/`d7` outcome columns are read.
  - **Stage B:** Single-shot reveal verifying frozen SHA-256 digests before scoring against `d3` (primary) and `d7` (secondary) outcomes.

---

## 2. Locked Arms (Zero Fitted Parameters)

All 4 arms use **human species-native** Phase 16 priors, `dynamics_mode="equilibrium_etd"`, `integrator="etd2"`, `normalize_scale=True`, `edge_aggregation="expressed_mean"`, `steps = 4`, `tau = 96.0h`, and Phase 20.3 externally calibrated `EdgeContext` (`soluble_transwell = 0.4125`, `cognate_noncognate = 0.300`):

1. **`p25_baseline`:** `ligand_induction_mode="none"`, `synapse_activation_mode="none"`.
2. **`p25a_synapse_only`:** `ligand_induction_mode="none"`, `synapse_activation_mode="cognate_tcell_ligands"` (negative-control check: `g_eff` on hepatocytes & macrophages should be near zero!).
3. **`p25b_synapse_plus_fix2`:** `ligand_induction_mode="cytokine_dict_ligands"` (`fix2_23a_22b_sign_agree`) + `synapse_activation_mode="cognate_tcell_ligands"`.
4. **`p25c_synapse_plus_fix1b`:** `ligand_induction_mode="nichenet_v2_ligands"` (`fix1b_nn_purified_top5`) + `synapse_activation_mode="cognate_tcell_ligands"`.

---

## 3. Forecasts & Primary Prospective Gate

- **Per-partner & per-timepoint forecasts (`n = 6` biological replicates, both `hepatocyte` and `imac`):**
  - `two_way`: `adj = [[0, 1], [1, 0]]`, `EdgeContext(contact=1.0, soluble=1.0, cognate=1.0)`.
  - `one_way`: `adj = [[0, 1], [0, 0]]` (receiver responds, partner static).
  - `soluble_only` (`imac d7`): `EdgeContext(contact=0.0, soluble=0.4125, cognate=1.0)`.
  - `uncoupled`: `adj = [[0, 0], [0, 0]]`.
- **Exact Active-Responder Mask:** $A_{\text{union}} = \{g \in G : |\text{agg}_{\text{two}, g}| > 0 \lor |\text{agg}_{\text{one}, g}| > 0\}$ evaluated directly from `PairwiseCytoSigOperator.aggregate_messages(...)` (no approximation).
- **Per-arm `GO (prospective)` criteria on primary `d3` co-culture (`6` replicates × `2` partners = `12` units):**
  1. **Stage-A Contractivity & Identifiability:** `max_rho < 1.0` and `>= 10/12` units identifiable.
  2. **Reciprocal Feedback (`two_way > one_way`):** `two_way` beats `one_way` on exact `A_union` Spearman in `>= 8/12` units AND median `(two_way - one_way)` Spearman margin $> 0$.
  3. **Coupled vs Uncoupled Specificity:** `two_way` beats `uncoupled` on `top500` MAE in `>= 10/12` units.
  4. **Direct vs Conditioned-Media Contrast (`imac d7`):** `contact=1.0` beats `contact=0.0, soluble=0.4125` on direct `imac_co-culture_d7` MAE in `>= 4/6` replicates.
- **Three-Way Verdict:** `GO (prospective)` if criteria 1–4 all pass; `INCONCLUSIVE` if Stage-A identifiability fails (`< 10/12`); `NO-GO` otherwise.

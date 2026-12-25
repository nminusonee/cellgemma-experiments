# Phase 25.5 Prospective Pre-Registration: Untouched `GSE255888` (DIISCO — Human `MEC1` Tumor + `CAR-T`, `T0 -> T1..T5`)

Date: 2026-12-25. Written and committed **BEFORE** downloading `GSE255888_counts_car_t.csv.gz` (`84M`) or reading any expression values. Only GEO `series_matrix.txt.gz` metadata and the `15K` `GSE255888_readme.xlsx` sample table (zero expression) were inspected.

---

## 1. Zero-Leakage & Prospective Status

- **Dataset:** `GSE255888` (*Homo sapiens*, `2024/09/02`, DIISCO): simultaneous scRNA-seq time-series of human `MEC1` (B-CLL tumor) co-cultured with 4–5 `CAR-T` constructs (`CARA`, `CARB`, `CARB2`, `CARC`, `CARD`) across sequential timepoints (`T0` through `T5`/`T9`).
- **Disjointness:** Completely untouched and disjoint from all 4 benchmarks (`GSE264477`, `GSE168405`, `GSE359667`, `GSE264276`), Phase 18 external co-culture studies, Phase 20 context calibration (`GSE223987`, `GSE314128`, `GSE186650`), `GSE160311`, `GSE135382`, `GSE200084`, `GSE185214`, and `GSE307755`.
- **Stage-A / Stage-B Separation:**
  - **Stage A:** Parses **strictly the earliest baseline timepoint (`T0` for `CARA`, and earliest available `T1` baseline only if `T0` is absent for other constructs, per construct)**, partitions `MEC1` tumor vs `CAR-T` cells using canonical lineage markers (`CD3D/E/G/247` + `CD19/MS4A1/CD79A` or dataset cell-type metadata column if present in the CSV), freezes forecasts for all 4 locked arms to `benchmarks/phase25_frozen/GSE255888_{arm}.npz` + `.sha256` (exclusive `"xb"` writes, clean git commit check), and runs **mandatory fail-closed anti-leak & contractivity assertions** before any post-baseline outcome timepoints are read.
  - **Stage B:** Single-shot outcome reveal verifying frozen SHA-256 digests before scoring against post-baseline co-culture outcomes (`MEC1` tumor primary, `CAR-T` secondary).

---

## 2. Mandatory Anti-Leak Gate (Hard Fail-Closed Pre-Check in Stage A)

Per the Phase 25.4 `GSE307755` `CD3D`-leak post-mortem (`USEFULFINDS.md` §10):
1. `simulator/pairwise_cytosig.py` enforces **strict geometric mean** on both `g_eff(receiver)` (`CD3D, CD3E, CD3G, CD247`) and `g_tgt(sender)` (`B2M, ICAM1`), requiring `>= 2` markers present and returning `0.0` identically if *any* subunit is `<= 0.0`.
2. **Stage-A Fail-Closed Assertions (must pass before writing frozen bundles):**
   - `g_eff(MEC1_baseline) < 1e-3` on every construct (tumor cells must NEVER fire T-cell synapse activation).
   - `g_eff(CART_baseline) >= 0.50` on every construct (CAR-T cells must actively engage the synapse channel).
   - `max_rho < 1.0` on every construct for any arm eligible for `GO (prospective)`.

---

## 3. Locked Arms (Zero Fitted Parameters)

All 4 arms use **human species-native** Phase 16 priors, `dynamics_mode="equilibrium_etd"`, `integrator="etd2"`, `normalize_scale=True`, `edge_aggregation="expressed_mean"`, `steps = 4`, `tau = 96.0h`, and Phase 25.1 externally calibrated synapse parameters (`c_syn = 4.0`, `gamma_syn = 1`, `GSE160311` + `GSE223987`):

1. **`p25_baseline`:** `ligand_induction_mode="none"`, `synapse_activation_mode="none"`.
2. **`p25a_synapse_only`:** `ligand_induction_mode="none"`, `synapse_activation_mode="cognate_tcell_ligands"`.
3. **`p25b_synapse_plus_fix2`:** `ligand_induction_mode="cytokine_dict_ligands"` (`fix2_23a_22b_sign_agree`) + `synapse_activation_mode="cognate_tcell_ligands"`.
4. **`p25c_synapse_plus_fix1b`:** `ligand_induction_mode="nichenet_v2_ligands"` (`fix1b_nn_purified_top5`) + `synapse_activation_mode="cognate_tcell_ligands"`.

---

## 4. Primary Prospective Gate & Three-Way Verdict

- **Primary units:** All `(construct, post-baseline timepoint)` `MEC1` tumor units with `>= 50` cells at both baseline and outcome timepoints (plus secondary descriptive scoring of `CAR-T` `IFNG`/`TNF`/`CSF2`/`IL2` effector directionality on `CAR-T` units with `>= 50` cells).
- **Exact Active-Responder Mask:** $A_{\text{union}} = \{g \in G : |\text{agg}_{\text{two}, g}| > 0 \lor |\text{agg}_{\text{one}, g}| > 0\}$ evaluated directly from `PairwiseCytoSigOperator.aggregate_messages(...)`.
- **Per-arm `GO (prospective)` criteria on primary `MEC1` units:**
  1. **Stage-A Anti-Leak, Contractivity & Identifiability:** Anti-leak assertions pass (`g_eff(MEC1) < 1e-3`, `g_eff(CART) >= 0.50`), `max_rho < 1.0`, and `>= 80%` of primary units identifiable (`n_act >= 10` and `rel_med_act >= 1e-3` or `max|2-1| >= 1e-2`).
  2. **Reciprocal Feedback (`two_way > one_way`):** `two_way` beats `one_way` on exact `A_union` Spearman in `>= 70%` of primary `MEC1` units AND median `(two_way - one_way)` Spearman margin $> 0$.
  3. **Coupled vs Uncoupled Specificity:** `two_way` beats `uncoupled` on `top500` MAE in `>= 80%` of primary `MEC1` units.
  4. **Effector Directionality (`CAR-T` secondary check):** Positive predicted `two_way` `IFNG` delta on `100%` of eligible `CAR-T` units matching positive observed `IFNG` direction (reported alongside primary gate).
- **Three-Way Verdict:** `GO (prospective)` if criteria 1–3 all pass; `INCONCLUSIVE` if Stage-A identifiability fails (`< 80%`) or `< 4` primary `MEC1` units have `>= 50` cells; `NO-GO` otherwise. All 4 arms reported side-by-side without cherry-picking.

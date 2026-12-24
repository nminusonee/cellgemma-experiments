# Phase 24 Prospective Pre-Registration: Untouched `GSE185214` (Human GBO + CAR-T, `0d -> 3d`)

Date: 2026-12-24. Written and committed **BEFORE** `GSE185214_scRNAseq_counts.txt.gz` is downloaded or any expression data is read. Only `GSE185214_metadata.txt.gz` (`sha256: 583c9d2adac243ffc43669754a2a1e4a14c798eb5b71068a1ea9a3a2260c71f3`, zero expression) was inspected to verify patient IDs, cell types, and cell counts.

---

## 1. Zero-Leakage & Prospective Status

- **Dataset:** `GSE185214` (*Homo sapiens* glioblastoma organoids [GBO] + CAR-T co-culture, `n = 5` patients: `8167`, `8539`, `8673`, `8977`, `9057`; 3 CAR-T constructs: cognate `2173` & `806`, non-cognate `CD19`).
- **Allowlist:** Strictly allowlisted in `benchmarks/fetch_phase21.py` (`ALLOW = {"GSE185214", "GSE135382", "GSE200084"}`); completely disjoint from all 4 benchmarks (`GSE264477`, `GSE168405`, `GSE359667`, `GSE264276`) and all Phase 14–23 external calibration/diagnostic studies.
- **Stage-A / Stage-B Separation:**
  - **Stage A (`benchmarks/phase24_gse185214_stage_a.py`):** Accumulates **strictly `Timepoint == "0d"`** monoculture columns (`Neoplastic` for `Untreated` GBOs and `T cell` for `Tcells` CAR-T constructs), freezes forecasts to `benchmarks/phase24_frozen/GSE185214_{arm}.npz` + `.sha256` (exclusive `"xb"` writes, clean git commit check), and verifies Stage-A contractivity (`max_rho < 1.0`) and active-responder identifiability **before** any `3d` outcome columns are ever parsed.
  - **Stage B (`benchmarks/phase24_gse185214_stage_b.py`):** Single-shot outcome reveal verifying SHA-256 of every frozen Stage-A bundle before scoring against `3d` `Neoplastic` outcomes (and secondary `3d` `T cell` outcomes where `>= 50` cells exist).

---

## 2. Locked Arms & Pinned Human Priors (Zero Fitted Parameters)

All 3 arms use **human species-native** priors, `dynamics_mode="equilibrium_etd"`, `integrator="etd2"`, `normalize_scale=True`, `edge_aggregation="expressed_mean"`, `steps = 4`, `tau = 96.0h` (human standard from `GSE168405`/`GSE200084`), and `dt = 72.0 / 96.0 = 0.75` for `0d -> 3d`:

1. **`baseline`** (`ligand_induction_mode="none"`): Phase 20 `EdgeContext` baseline.
2. **`fix1b_nn_purified_top5`** (`ligand_induction_mode="nichenet_v2_ligands"`): Zero-fit sign-purified NicheNet v2 (all unsigned `+1.0` fallbacks dropped, top-5 per cytokine, `51/59` cols, `242` nz, column-$L_2$ matched to $s_R$).
3. **`fix2_23a_22b_sign_agree`** (`ligand_induction_mode="cytokine_dict_ligands"`): Zero-fit `23a ∩ 22b` sign-agreement intersection (`19/59` cols, `46` nz, column-$L_2$ matched to $s_R$).

**Pinned SHA-256 digests (verified fail-closed before Stage-A freeze):**
- `neural_response_phase16_human.npz`: `9b1ed42b9ddc2a1597a43e228996318a69b11ecca40dd6f612bed76a5af99d30`
- `omnipath_lr_human.tsv`: `2cb27253570178f7d90e61dd5eb424cf755d21f93e61f1f0513cc98307732eaa`
- `ligand_induction_fix1b_nn_purified_top5_human.npz`: `4aa1d9703259493e28279f2e8defd0fb84ae29c6892661262e00582ca60dcf26`
- `ligand_induction_fix2_23a_22b_sign_agree_human.npz`: `87d4e7c9f9611b7ef70e1fc5a6e7a80b23c55b69de6a4b4ab1722e1ae3428383`
- `GSE185214_metadata.txt.gz`: `583c9d2adac243ffc43669754a2a1e4a14c798eb5b71068a1ea9a3a2260c71f3`

---

## 3. Units, Pseudo-Bulk & `EdgeContext`

- **Primary target population:** `CellType == "Neoplastic"` (`Macrophage/Microglia`, `Oligodendrocyte`, `Stromal` excluded).
- **Primary effector population:** `CellType == "T cell"`.
- **Primary units (`n = 15`, zero dropout):** 5 patients (`8167`, `8539`, `8673`, `8977`, `9057`) × 3 constructs (`2173`, `806` cognate; `CD19` non-cognate). All 15 units have `817–3,751` `Neoplastic` cells at `0d` and `3d` (`>= 50` cell threshold); `0d` CAR-T baselines have `8,607` (`2173`), `6,053` (`806`), and `3,967` (`CD19`) `T cell` cells.
- **Secondary descriptive units (`T cell`, `3d`):** `8167|2173` (`515`), `8673|2173` (`533`), `9057|2173` (`68`), `8167|806` (`84`); never contribute to the primary `GO` verdict.
- **Pseudo-bulk:** Stream-parse `GSE185214_scRNAseq_counts.txt.gz` row-by-row, sum raw counts per unit, merge duplicate case-insensitive `.upper()` gene symbols, and transform via `CPM -> log1p(CPM)` (`benchmarks.diagnostics.transform_log1p(..., "counts")`).
- **`EdgeContext`:**
  - Cognate (`2173`, `806`): `contact=1.0, soluble=1.0, cognate=1.0`.
  - Non-cognate (`CD19`): `contact=1.0, soluble=1.0, cognate=0.300` (Phase 20.3 externally calibrated constant).
- **Forecasts per unit:**
  - `two_way`: `adj = [[0, 1], [1, 0]]` with matched CAR-T sender and construct `EdgeContext`.
  - `one_way`: `adj = [[0, 1], [0, 0]]` (tumor receives, CAR-T static) with matched CAR-T sender and construct `EdgeContext`.
  - `uncoupled`: `adj = [[0, 0], [0, 0]]`.
  - `partner_swap`: for cognate (`2173`, `806`), swap sender to non-cognate `CD19` `0d` T cell under cognate `EdgeContext(1,1,1)` to isolate sender-transcriptome specificity; for `CD19`, swap sender to `2173` under `CD19` `EdgeContext`.

---

## 4. Primary Prospective Gate & Three-Way Verdict

- **Gene sets:**
  - **Full-$G$:** CytoSig/LR-reachable genes expressed `> 0` in `>= 10%` of `0d`/`3d` units.
  - **Active-Responder (`A_union`, primary for feedback):** $\{g \in G : |\text{agg}_{\text{two}, g}| > 0 \lor |\text{agg}_{\text{one}, g}| > 0\}$ (removes `basal_attenuation` rank dominance over ~15k background genes).
  - **Top-500:** 500 largest observed $|\Delta x|$ genes within $G$.
- **Per-arm `GO (prospective)` criteria on the `10` cognate `Neoplastic` `0d -> 3d` units (`5` patients × `{2173, 806}`):**
  1. **Stage-A Contractivity & Identifiability:** `max_rho < 1.0` and `>= 8/10` cognate units identifiable (`n_act >= 10` and `rel_med_act >= 1e-3` or `max_diff >= 1e-2` with `l1_diff_all >= 0.1`).
  2. **Reciprocal Feedback (`two_way > one_way`):** `two_way` beats `one_way` on `A_union` Spearman in `>= 8/10` cognate units (or `>= 4/5` patient-averaged cognate units) AND median `(two_way - one_way)` Spearman margin $> 0$.
  3. **Cognate vs Non-Cognate Difference-in-Differences (DiD):** Patient-mean `(two_way - one_way)` `A_union` Spearman advantage on cognate (`2173`/`806`) exceeds non-cognate (`CD19`) in `>= 4/5` patients.
  4. **Specificity:** `two_way` beats `partner_swap` in `>= 7/10` cognate units (or `>= 4/5` patients) on `A_union` or `full_G` Spearman, AND beats `uncoupled` on `top500` MAE in `>= 8/10` cognate units.
- **Three-Way Verdict:**
  - `GO (prospective)` if criteria 1–4 all pass.
  - `INCONCLUSIVE` if Stage-A identifiability fails (`< 8/10` cognate units) or `> 20%` of primary units drop `< 50` cells.
  - `NO-GO` otherwise. All 3 arms are reported side-by-side without cherry-picking.

# Phase 23 Pre-Registration: Expanded Zero-Fit Ligand-Induction Priors (Cytokine Dictionaries + NicheNet v2)

Date: 2026-12-24. Written and committed **BEFORE** extracting Phase 23 priors, running the Phase 20 post-lock benchmark audit (`phase23_eval.json`), or running exploratory `GSE135382` diagnostics.

> **Zero-Leakage & Exploratory Scope Notice:** `GSE135382` and `GSE200084` Stage-B outcomes were opened in Phase 22.4 (`4c5403a`), so re-scoring them in Phase 23 is **strictly exploratory / diagnostic**. The 4 Phase 20 benchmark studies (`GSE264477`, `GSE168405`, `GSE359667`, `GSE264276`) are evaluated strictly as a **post-lock non-regression audit** (`archive_ok=True`) — no parameter or arm is tuned on benchmark outcomes. Any prospective gate requires an **untouched** dataset (e.g. `GSE185214` tumor-side `0d -> 3d`, still unopened).

---

## 1. Motivation from Phase 22.4

- Phase 22 proved that restoring canonical ligand induction (`|L| ~ 53–63`) restores `100%` Stage-A reciprocal-feedback identifiability with strictly contractive 2-hop loop gains ($\rho_{\text{loop}} \in [0.022, 0.484] < 1.0$) while holding the full Phase 20 Calibration Floor (`10/12` vs `independent`, `7/12` vs `scale99`, `archive_ok=True`).
- On `GSE135382` (`20h` primary, `|G|=12,785`), `22b_omnipath_grn` was the strongest arm (passing all DC gates `2>1=2/2`, `2>swap=2/2`, `co>tw=True` and T `2>1=2/2`, `co>tw=True`, failing only T `2>swap=0/2`). However:
  1. Static OmniPath `Sig -> GRN` coverage of cytokine-to-ligand induction is sparse and literature-biased.
  2. Full-`G` Spearman over `12.8k` genes is heavily dominated by global `basal_attenuation` (`-0.017 * own`), shrinking `two_way - one_way` Spearman margins to `<= 8.3e-4`.

Phase 23 tests two **zero-fit** expanded ligand-induction priors alongside `baseline` (`none`) and `22b_omnipath_grn` (`omnipath_grn_ligands`) as references, and upgrades diagnostics to report **active-responder** and **top-500** metrics alongside full-`G`.

---

## 2. Locked Prior-Driven Mechanisms (Zero Fitted Parameters)

All arms operate strictly inside `PairwiseCytoSigOperator._pairwise_message_and_activity` **after** `w_all` incorporates `EdgeContext` (`contact`, `soluble`, `cognate`, `dose`) and `juxtacrine_scale`, and flow exclusively through `pairwise_message(...)` so `PermutedSender` remains an exact negative control. Non-ligand genes remain completely unchanged (`response_threshold = 0.25`).

Let $L$ be the set of canonical cytokine ligand gene indices present in `priors.cytokine_lr_edges`, $R \in \mathbb{R}^{G \times C}$ be `priors.response_matrix`, $c \in [0, 1]^G$ be `priors.gene_confidence` (or $1$ if absent), and
$$s_R = \operatorname{median}_{k:\, \|(c \odot R)_{L, k}\|_2 > 10^{-12}} \|(c \odot R)_{L, k}\|_2$$
be the species-native prior median $L_2$ norm of `(gene_confidence * response_matrix)` on canonical ligand rows (identical to Phase 22 `22b`, zero fitted parameters).

- **Reference Arm `baseline` (`ligand_induction_mode="none"`):** Phase 20 `EdgeContext` baseline (no ligand induction override).
- **Reference Arm `22b_omnipath_grn` (`ligand_induction_mode="omnipath_grn_ligands"`):** Phase 22 programmatic OmniPath `Receptor -> Sig(1–2 hop) -> GRN -> Ligand` matrix $B_{\text{omni}} \in \mathbb{R}^{|L| \times C}$ scaled per non-zero column to $L_2$ norm $s_R$.

- **New Arm `23a_cytokine_dict` (`ligand_induction_mode="cytokine_dict_ligands"`):**
  - **Source (zero-leakage, species-native):** Zenodo `10.5281/zenodo.23896882` cached on Modal Volume `cell-replay-phase14-data`:
    - Mouse: `/corpora_14b/paired_mouse_14b.npz` (Mouse Immune Dictionary, 13 immune cell types, native `log1p(CPM)`).
    - Human: `/corpora_14b/paired_human_14b.npz` (Human Parse 10M PBMC Cytokine Dictionary, 18 immune cell types, native `log1p(CPM)`).
  - **Construction (zero-fit, Modal CPU):**
    1. Align base corpus genes to canonical ligand symbols $g \in L$ (case-insensitive `.upper()` match) and corpus `cyto_idx` to the Phase 16 `cytokines` list.
    2. For each cytokine $k$ with $\ge 1$ measured pair in the corpus, compute the **median** experimental $\Delta x_g$ across all cell-type pairs for cytokine $k$:
       $$B_{\text{dict}}^{\text{raw}}[g, k] = \operatorname{median}_{m:\, \text{cyto}(m) = k} \Delta x^{(m)}_g.$$
       Cytokines with zero pairs in the dictionary (e.g., juxtacrine ligands or unmeasured cytokines) have zero columns.
    3. **Column $L_2$ scale-matching (locked):** For each column $k$ with $\|B_{\text{dict}}^{\text{raw}}[:, k]\|_2 > 10^{-12}$, scale to $L_2$ norm $s_R$ (zero columns remain zero), ensuring exact amplitude parity with `22b` under `alpha_cal` without fitting any scalar.
  - **Injection on $g \in L$:**
    $$\text{drive}[g] \leftarrow \text{drive}[g] + c_g \cdot (B_{\text{dict}}[g, :] \cdot w_{\text{all}}).$$

- **New Arm `23b_nichenet_v2` (`ligand_induction_mode="nichenet_v2_ligands"`):**
  - **Source (zero-leakage, species-native):** NicheNet v2 (Zenodo `10.5281/zenodo.7074291`):
    - Mouse: `ligand_target_matrix_nsga2r_final_mouse.rds` (`md5:ac80d846fe0bfc4879a5b52ca85ffeb9`).
    - Human: `ligand_target_matrix_nsga2r_final.rds` (`md5:b09606b04b2d4490418d9028c0e58b9f`).
  - **Construction (zero-fit, Modal CPU):**
    1. Verify Zenodo MD5 checksum on download and record SHA-256 of both `.rds` and extracted compact `.npz`.
    2. Map each CytoSig cytokine $k$ to its canonical ligand symbol(s) (`CYTOSIG_LIGAND_ALIASES` or `c_name.upper()`), matching case-insensitively to NicheNet column names; if multiple subunit/isoform columns match (e.g., `IL12A`/`IL12B`, `IFNA1`/`IFNA2`/`IFNB1`), average them.
    3. Restrict target rows to canonical ligand genes $g \in L$ (case-insensitive symbol match).
    4. **Pre-registered zero-fit sign-gating (for unsigned NicheNet PageRank potentials $\ge 0$):**
       - If $|B_{\text{omni}}[g, k]| > 10^{-12}$: assign $\operatorname{sign}(B_{\text{omni}}[g, k])$ (OmniPath `Sig -> GRN` mechanistic sign).
       - Else if $|B_{\text{dict}}^{\text{raw}}[g, k]| > 10^{-12}$: assign $\operatorname{sign}(B_{\text{dict}}^{\text{raw}}[g, k])$ (experimental Cytokine Dictionary sign).
       - Else: assign `+1.0` (positive-only regulatory induction fallback; fraction of entries using each sign source is logged in the coverage audit).
    5. **Column $L_2$ scale-matching (locked):** For each column $k$ with $\|B_{\text{nn}}^{\text{signed}}[:, k]\|_2 > 10^{-12}$, scale to $L_2$ norm $s_R$ (zero columns remain zero).
  - **Injection on $g \in L$:**
    $$\text{drive}[g] \leftarrow \text{drive}[g] + c_g \cdot (B_{\text{nn}}[g, :] \cdot w_{\text{all}}).$$

- **Fail-Closed Contract:**
  - Enabling `cytokine_dict_ligands` or `nichenet_v2_ligands` without a loaded, validated `ligand_induction_gene_idx` and `ligand_induction_matrix` MUST raise `ValueError`.
  - Loading a compact ligand-induction `.npz` via `CytoSigPriors.from_npz(..., ligand_induction_npz_path=...)` validates required keys (`ligand_symbols`, `cytokines`, `ligand_induction_matrix`), finiteness, exact cytokine alignment, and non-zero content (fail-closed if all-zero or mismatched).
  - Default `ligand_induction_mode="none"` remains 100% backward-compatible.

---

## 3. Pinned Base Priors (Carried from Phase 22)

- **Mouse:** `neural_response_phase16_mouse.npz` (`63e3c946476474313d066610069a07f562f71f532e15c5c2435fac81ec2003cd`), `omnipath_lr_mouse.tsv` (`3467267f...`), `omnipath_sig_mouse.tsv` (`f1411cf5...`), `omnipath_grn_mouse.tsv` (`a712a0da...`).
- **Human:** `neural_response_phase16_human.npz` (`9b1ed42b9ddc2a1597a43e228996318a69b11ecca40dd6f612bed76a5af99d30`), `omnipath_lr_human.tsv` (`2cb27253...`), `omnipath_sig_human.tsv` (`d99889b2...`), `omnipath_grn_human.tsv` (`c5e626d0...`).
- **Extracted Phase 23 compact priors:** Saved under gitignored `benchmarks/data/phase23_priors/` with recorded SHA-256 digests and coverage audit JSON (`phase23_priors_manifest.json`).

---

## 4. Upgraded Evaluation Metrics & Optional Step 23.4 Gate

1. **Phase 20 4-Study Post-Lock Audit (`benchmarks/data/phase23_audit/phase23_eval.json`, `archive_ok=True`):**
   - Compare `edge_context_p20`, `22b_omnipath_grn`, `23a_cytokine_dict`, `23b_nichenet_v2` on Calibration Floor (`vs_independent`, `vs_scale99`), Specificity Gate (`perm_full`, `perm_t500`, `ind_t500`, `swap_t500`), and `GSE359667` `direct - transwell` contrasts.
2. **Exploratory `GSE135382` Diagnostic (`20h` primary + `3h`/`48h` trajectory):**
   - Report all three gene-set views for every arm and partner (`DC`, `T`):
     - **Full-$G$** (`|G| = 12,785`): Spearman, sign agreement, MAE (continuity with Phase 22.4).
     - **Active-Responder set** $A_{\text{union}} = \{g \in G : |\text{agg}_{\text{two}, g}| > 0 \lor |\text{agg}_{\text{one}, g}| > 0\}$: Spearman, sign agreement, MAE (removes `basal_attenuation` rank dominance over ~12k background genes).
     - **Top-500** largest observed $|\Delta x|$ within $G$: Spearman, MAE.
   - Report exact 2-hop cycle spectral radius `estimate_intercellular_loop_gain(..., edge_context=...)` (`rho_loop < 1.0` required).
3. **Optional Step 23.4 Prospective Gate Trigger:**
   - Trigger an untouched prospective Stage-A freeze (e.g., `GSE185214` tumor-side `0d -> 3d`) **only if** `23a` or `23b`:
     1. Is strictly contractive (`max_rho < 1.0`),
     2. Preserves the Phase 20 Calibration Floor (`ind >= 10/12`, `s99 >= 7/12`, `archive_ok=True`) without regressing Specificity, AND
     3. Clearly outperforms `22b` on `GSE135382` `20h` active-responder feedback (winning `two_way > one_way` and `two_way > partner_swap` on both `DC` and `T`, resolving `22b`'s T-cell `partner_swap` failure).

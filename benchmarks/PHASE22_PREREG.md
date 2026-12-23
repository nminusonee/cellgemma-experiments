# Phase 22 Pre-Registration: Prior-Driven Reciprocal Ligand Induction (3 Zero-Fit Sub-Arms)

Date: 2026-12-23. Written and committed **BEFORE** any Stage-B outcome expression (`GSE135382` co-culture/transwell/doublet plates or `GSE200084` `GSM6008407-10`) is loaded or any Phase 22 benchmark audit (`run_phase20_eval.py`) is executed.

## 1. Phase 21 Baseline Closeout (Pre-Outcome)
- Phase 21 baseline forecasts (`benchmarks/phase21_frozen/GSE135382_forecasts.npz` sha `9c346395...`, `GSE200084_forecasts.npz` sha `fd8ee9b6...`) were generated from Stage-A mono/baseline profiles only.
- Pre-outcome diagnostic (`benchmarks/diagnose_phase21_inert.py` + Jacobian block decomposition) proved:
  1. The baseline operator is **not** inert (`|dRecv|_1 = 185–638`), and ligand saturation $l/(K_m+l)$ is **not** the bottleneck ($d\text{sat}/dl \in [0.07, 1.46]$).
  2. `estimate_feedback_lipschitz` returned `48–236` due to a **diagonal receiver-self cusp** at unexpressed receptors (`r = 0`) under `edge_aggregation="expressed_mean"`, whereas the true 2-hop intercellular loop spectral radius is $\rho(J_{01} J_{10}) = 5\times 10^{-6}$ to $2.2\times 10^{-4}$.
  3. **Root cause of one-way behavior:** Hill competition splits `w_para` across 6–33 active cytokines (`max(w_para) ~ 0.15–0.30`), pushing pre-threshold ligand drives (`0.08–0.22`) just below `response_threshold = 0.25`. Soft-thresholding at `0.25` (designed for ~25k background genes) zeros out 100% of canonical ligand induction at 20h mouse and 24h/48h human.
- Therefore, Phase 21 baseline is closed as **`INCONCLUSIVE-NONIDENTIFIABLE` on Stage-A alone**, preserving Stage-B outcomes untouched for Phase 22.

## 2. Locked Prior-Driven Mechanisms (3 Sub-Arms, Zero Fitted Parameters)

All 3 sub-arms operate strictly inside `PairwiseCytoSigOperator._pairwise_message_and_activity` **after** `w_all` incorporates `EdgeContext` (`contact`, `soluble`, `cognate`, `dose`) and `juxtacrine_scale`, and flow exclusively through `pairwise_message(...)` so `PermutedSender` remains an exact negative control. Non-ligand genes (~25k–52k) remain completely unchanged (`response_threshold = 0.25`).

Let $L$ be the set of canonical cytokine ligand gene indices present in `priors.cytokine_lr_edges` (~53–63 genes), $R \in \mathbb{R}^{G \times C}$ be `priors.response_matrix`, and $c \in [0, 1]^G$ be `priors.gene_confidence` (or $1$ if absent).

- **Arm `22a` (`unthresh_cytosig_ligands`):**
  - On $g \in L$, replace the post-threshold `drive[g]` with the un-thresholded experimental/propagated CytoSig drive:
    $$\text{drive}_{22a}[g] = c_g \cdot (R_{g,:} \cdot w_{\text{all}}), \quad g \in L.$$
  - Zero new files, zero fitted parameters.

- **Arm `22b` (`omnipath_grn_ligands`):**
  - Programmatically construct a compact signed cytokine $\to$ canonical-ligand induction matrix $B_{\text{omni}} \in \mathbb{R}^{|L| \times C}$ from species-matched `omnipath_lr_{species}.tsv`, `omnipath_sig_{species}.tsv`, and `omnipath_grn_{species}.tsv`:
    1. Parse directed edges with unambiguous sign (`is_stimulation=True` xor `is_inhibition=True`; drop conflicting rows where both are True, and skip `COMPLEX:` / multi-subunit underscore tokens not present as single gene symbols).
    2. Normalize incoming edges by $1/\sqrt{\text{in\_deg}(t)}$ separately for `sig` and `grn`.
    3. For each cytokine $k$ with receptor set $R(k)$ from `omnipath_lr`: seed $r \in R(k)$ with $w_0 = 1/\sqrt{|R(k)|}$; propagate 1-hop `sig` (weight `1.0`) and 2-hop `sig` (weight `0.5`, excluding self-backtracks $r \to h_1 \to r$) to compute TF activity scores; map TF $\to$ target ligand $g \in L$ via 1-hop signed `grn`.
    4. **Scale-matching (no fitted parameters):** Let $s_R = \text{median}_{k:\, \|(c \odot R)_{L,k}\|_2 > 0} \|(c \odot R)_{L,k}\|_2$ be the prior median $L_2$ norm of `response_matrix` on canonical ligand rows (`~0.89` for both species). For each column $k$ of $B_{\text{omni}}$ with $\|B_{\text{omni}}[:, k]\|_2 > 10^{-12}$, normalize to $L_2$ norm $s_R$ (zero columns remain zero; no division by zero).
  - On $g \in L$, add $c_g \cdot (B_{\text{omni}}[g, :] \cdot w_{\text{all}})$ to the baseline post-threshold `drive[g]`.

- **Arm `22c` (`cytosig_plus_omnipath_ligands`):**
  - Equal-weight average of the two prior ligand drives on $g \in L$ (avoids double-counting overlapping priors):
    $$\text{drive}_{22c}[g] = 0.5 \cdot c_g \cdot (R_{g,:} \cdot w_{\text{all}}) + 0.5 \cdot c_g \cdot (B_{\text{omni}}[g, :] \cdot w_{\text{all}}), \quad g \in L.$$

- **Fail-closed contract:** Enabling `22b` or `22c` without `ligand_induction_matrix` loaded in `CytoSigPriors` MUST raise `ValueError`. Default mode is `"none"` (100% backward-compatible).

## 3. Pinned External Priors & Provenance (SHA-256 Verified Before Freezing)

Both datasets use **species-native** priors (superseding the stale v2 note about mouse-to-human uppercase mapping):
- **Mouse (`GSE135382`, `tau = 12.0h`, `steps = 4`):**
  - `neural_response_phase16_mouse.npz`: `63e3c946476474313d066610069a07f562f71f532e15c5c2435fac81ec2003cd`
  - `omnipath_lr_mouse.tsv`: `3467267f233c06e557a47d9e7051b261b8fe74bd2e8de07c3f5fdb5c75e6fd5c`
  - `omnipath_sig_mouse.tsv`: `f1411cf5252378015a2c11da43d15ee1d4176cf4eee3a06a2805e9d777c601c4`
  - `omnipath_grn_mouse.tsv`: `a712a0da02c1c54b7fb3e8f874d8aef4ea889b255142d7b00c4cb539e18ce6af`
  - `GSE135382_metadata2.txt.gz`: `61929742eef82ded54efde3e229d37de9a4979935c32307f42aca4b533c0fdc1`
- **Human (`GSE200084`, `tau = 96.0h`, `steps = 4`):**
  - `neural_response_phase16_human.npz`: `9b1ed42b9ddc2a1597a43e228996318a69b11ecca40dd6f612bed76a5af99d30`
  - `omnipath_lr_human.tsv`: `2cb27253570178f7d90e61dd5eb424cf755d21f93e61f1f0513cc98307732eaa`
  - `omnipath_sig_human.tsv`: `d99889b2737a83c0604ad8af965230109209fed4fbb2b69f6aa25ad85b450125`
  - `omnipath_grn_human.tsv`: `c5e626d059ad5c759104029967531b2e2b4937d98f9ef0a003a968ce4a9d1b06`

## 4. Datasets, Identifiability Pre-Check & Evaluation Rules

- **Dataset A (`GSE135382`, mouse BMDC + CD4 T, primary):**
  - Primary gate: `20h`, both partners (`DC`, `T`), `n=2` replicates; transwell contrast at `20h` rep 2 (`n=1`). `3h` and `48h` descriptive only.
  - `partner_swap` fix (superseding Phase 21 lexicographic bug): sort groups numerically by `(hours, rep)` and always pick a sender from a **different timepoint** (`tt != t`) so both `20h` replicates test an identical cross-timepoint negative control.
  - `EdgeContext`: co-culture `(contact=1.0, soluble=1.0, cognate=1.0)`; transwell `(contact=0.0, soluble=0.4125, cognate=1.0)`.
- **Dataset B (`GSE200084`, human SC-islet + PBMC, exploratory):**
  - `n=2` donors (`BWH4`, `BWH7`) × `24h`/`48h` (repeated measures on `n=2` donors, not `n=4` independent units; PBMC side labeled time-confounded).
  - Case-insensitive symbol aggregation (`.upper()`) when building pseudo-bulk so `from_npz` alignment has no duplicate-case split.
  - `EdgeContext`: all `1.0`.
- **Corrected Identifiability Pre-Check (per arm, evaluated on Stage-A before Stage B):**
  - Define the true cytokine-responder set $A = \{g : |\text{agg}_{\text{one}, g}| > 0\}$ (excluding `basal_attenuation` shifts on non-responders).
  - An arm is **identifiable** on a receiver unit iff:
    1. $|A| \ge 10$, AND
    2. $\text{median}_{g \in A} |\text{two\_way}_g - \text{one\_way}_g| \ge 10^{-3} \cdot \text{median}_{g \in A} |\text{one\_way}_g - \text{own}_g|$ OR $\max_{g \in G} |\text{two\_way}_g - \text{one\_way}_g| \ge 10^{-2}$ with $\sum_{g \in G} |\text{two\_way}_g - \text{one\_way}_g| \ge 0.1$ (excluding `basal_attenuation`-only drift).
  - Also report exact ligand-subspace 2-hop cycle spectral radius $\rho(J_{01} J_{10})$ via `estimate_intercellular_loop_gain(..., edge_context=...)` (contractive if $< 1.0$).
- **Multiplicity & Single-Shot Reveal Rule:**
  - All 3 arms (`22a`, `22b`, `22c`) + `baseline` are frozen in `benchmarks/phase22_frozen/` (exclusive `"xb"` creation) **before** Stage-B outcomes are opened.
  - The Phase 20 benchmark replay (`phase22_eval.json`) is strictly a **post-lock audit** — no arm may be pruned or tuned based on `GSE264477`, `GSE168405`, `GSE359667`, or `GSE264276`.
  - At Stage B (single-shot reveal), all 3 arms are scored side-by-side on `GSE135382` and `GSE200084` (never pooled across species). Because 3 correlated arms are evaluated on `n=2` replicates/donors, any positive result is strictly **exploratory**; report all 3 arms transparently without cherry-picking.
  - Per-arm `GSE135382` `GO` (exploratory): both partners individually have `two_way > one_way` Spearman in `2/2` 20h reps, `two_way > partner_swap` in `2/2`, and `(two_way - one_way)` Spearman advantage larger in co-culture than transwell (`20h` rep 2). Single failing partner = `NO-GO` for reciprocity.
  - `GSE200084` verdict per arm in `{SUPPORTIVE, NOT SUPPORTIVE, INCONCLUSIVE}` (never pooled with mouse).

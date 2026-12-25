# Phase 25 Pre-Registration: Cognate-Synapse Effector Activation Channel

Date: 2026-12-25. Written and committed **BEFORE** downloading `GSE160311_all.fpkm_anno.txt.gz`, modifying `simulator/pairwise_cytosig.py`, or touching any new prospective holdout (`GSE307755`, `GSE242428`).

---

## 1. Motivation (Verified by Phase 24 Gate 1 Diagnostic)

The Phase 24 single-shot prospective reveal on `GSE185214` (human GBO + CAR-T `0d -> 3d`) validated 1st-order coupling and real biological `partner_swap` specificity (`9/10` / `5/5` patients vs `CD19` swap, `10/10` `top500 < uncoupled`), but `two_way` lost to `one_way` on `Neoplastic` active responders (`0/10` `fix1b`, `4/10` `fix2`). The Phase 24 Gate 1 diagnostic (`benchmarks/diagnose_phase24_gse185214_tcell.py`, development-grade) empirically confirmed the root cause:

1. **Massive unobserved effector burst on cognate T cells (`4/4` `3d` T-cell units `>= 50` cells):** `IFNG` (`+4.233`), `GZMB` (`+4.412`), `CCL3` (`+4.572`), `CSF2` (`+3.800`), `CCL4` (`+3.782`), `IL2RA` (`+2.541`), `TNF` (`+1.673`), `FASLG` (`+0.880`), `TNFSF10` (`+0.750`), `IL2` (`+0.294`).
2. **Opposite-sign `IFNG` suppression by generic paracrine induction:** All three Phase 24 arms pushed T-cell `IFNG` **negative** (`-0.025` `baseline`, `-0.061` `fix1b`, `-0.102` `fix2`; `0/4` sign match), and `fix1b` additionally spiked `IL10` (`+0.172` `T -> Neo` activity jump, 13x larger than any other cytokine) which competitively suppressed `IFNG` in the Hill denominator. Consequently, **`93.9%` (`fix1b`) and `93.4%` (`fix2`)** of the top-20 `Neoplastic` `|y2 - y1|` shifts had the **wrong sign**, suppressing IFNγ-driven ISGs (`GBP1`, `ISG15`, `RSAD2`, `IFIT1`, `CXCL10`, `IRF1`).
3. **Exact `|agg| > 0` mask audit:** Re-scoring `GSE185214` under the exact prereg `|agg| > 0` mask (`t=0` and rollout union) produced zero verdict changes across all 3 arms.

**Core mechanistic hypothesis for Phase 25:** Cognate TCR/CAR antigen-synapse activation of effector T cells is a **contact- and antigen-gated activation channel** distinct from generic paracrine `cytokine -> ligand` induction. Separating this channel from generic paracrine feedback should restore the `T -> Target` effector burst (`IFNG`/`TNF`/`CSF2`/`IL2`/`TNFSF10`/`FASLG`) on cognate direct-contact T-cell edges while leaving non-T-cell tissues and transwell/non-cognate controls untouched.

---

## 2. Mathematical Formulation (2-Cell $\to$ $N$-Cell, Permutation-Invariant)

Inside `PairwiseCytoSigOperator._pairwise_message_and_activity(receiver, sender, *, contact, soluble, cognate, dose)`, add an optional, default-off (`synapse_activation_mode="none"`) directed pairwise effector-ligand term on canonical ligand rows $L$:

$$m^{\text{syn}}_{j \to i}(x_i, x_j)[L] = s_{\text{syn}} \cdot \text{contact}_{ij} \cdot \text{cognate}_{ij}^{\gamma_{\text{syn}}} \cdot \text{dose}_{ij} \cdot g_{\text{eff}}(x_i) \cdot g_{\text{tgt}}(x_j) \cdot v_{\text{syn}}$$

where:
- **Receiver T-cell/effector competence gate $g_{\text{eff}}(x_i) \in [0, 1]$** (zero hand-labeled cell types, $C^\infty$ Lipschitz-continuous):
  $$e_{\text{tcr}}(x_i) = \frac{1}{|M_{\text{tcr}}|} \sum_{g \in M_{\text{tcr}}} \frac{\max(x_{i,g}, 0)}{s_{\text{rec}}}, \qquad g_{\text{eff}}(x_i) = \frac{e_{\text{tcr}}(x_i)^2}{K_{\text{eff}}^2 + e_{\text{tcr}}(x_i)^2}$$
  with canonical TCR/CD3 complex markers $M_{\text{tcr}} = \{\text{CD3D}, \text{CD3E}, \text{CD3G}, \text{CD247}\}$ (case-insensitive uppercase, covering both human and mouse orthologs), $s_{\text{rec}}$ the existing RMS receiver scale, and fixed $K_{\text{eff}} = 0.5$ (zero-fit). On non-T-cell receivers (`CD3* == 0`), $g_{\text{eff}}(x_i) = 0$ identically.
- **Sender target/synapse-adhesion competence gate $g_{\text{tgt}}(x_j) \in [0, 1]$** (ensures `PermutedSender` remains an exact, informative negative control):
  $$e_{\text{tgt}}(x_j) = \frac{1}{|M_{\text{tgt}}|} \sum_{g \in M_{\text{tgt}}} \frac{\max(x_{j,g}, 0)}{s_{\text{snd}}}, \qquad g_{\text{tgt}}(x_j) = \frac{e_{\text{tgt}}(x_j)^2}{K_{\text{tgt}}^2 + e_{\text{tgt}}(x_j)^2}$$
  with canonical MHC-I/adhesion markers $M_{\text{tgt}} = \{\text{B2M}, \text{ICAM1}\}$ (human/mouse orthologous symbols) and fixed $K_{\text{tgt}} = 0.5$ (zero-fit). Under `PermutedSender`, `B2M`/`ICAM1` are permuted to random mostly-zero genes so $g_{\text{tgt}}(\pi(x_j)) \approx 0$.
- **Canonical-ligand-only effector burst vector $v_{\text{syn}} \in \mathbb{R}_{\ge 0}^{L}$:** Restricted strictly to canonical CytoSig ligand genes $L$ (`53–63` genes), unit-$L_2$-normalized ($\|v_{\text{syn}}\|_2 = 1$). Because $g_{\text{eff}}$ and $g_{\text{tgt}}$ depend only on non-ligand structural markers (`CD3*`, `B2M`, `ICAM1`), $m^{\text{syn}}_{j \to i}$ acts as a bounded, state-gated source term that does **not** destabilize the intercellular ligand-to-ligand loop spectral radius $\rho_{\text{loop}}$.
- **Application:** Added directly to `drive[li]` after `response_threshold` (alongside `ligand_induction_mode`), scaled by `gene_confidence[li]` if present, and respecting `expressed_only` if enabled. Also contributes `active_load` only when `active_load > 0` already (preserving `PermutedSender` basal-attenuation parity).

---

## 3. Strictly External Prior Extraction & Calibration (Zero Target Leakage)

No constants, gene weights, or exponents may be tuned on any of the 4 primary benchmarks (`GSE264477`, `GSE168405`, `GSE359667`, `GSE264276`), `GSE135382`, `GSE200084`, `GSE185214`, or any prospective holdout (`GSE307755`, `GSE242428`).

1. **Effector burst direction $v_{\text{syn}}$ — from FACS-sorted `GSE160311` (*Homo sapiens*, external):**
   - Source: `GSE160311_all.fpkm_anno.txt.gz` (`6.9M`, SHA-256 recorded on fetch), 36 time-course samples of FACS-sorted primary human `CD8+` `CAR-T`, `TCR-T`, and `STAR-T` cells co-cultured with `EGFR+ NY-ESO-1+ A549` at `0h, 6h, 24h, 72h` (`n=3` each).
   - Transform: `log1p(FPKM)` per sample, uppercase gene symbols (sum/mean duplicates).
   - For each receptor architecture $a \in \{\text{CAR-T}, \text{TCR-T}, \text{STAR-T}\}$ and canonical ligand $l \in L$, compute $\Delta_{a,l} = \frac{1}{2}(\bar{x}_{a,24\text{h},l} + \bar{x}_{a,72\text{h},l}) - \bar{x}_{a,0\text{h},l}$.
   - Take the cross-architecture median $\bar{\Delta}_l = \text{median}_a(\Delta_{a,l})$, retain positive effector induction $u_l = \max(0, \bar{\Delta}_l)$, and $L_2$-normalize: $v_{\text{syn}} = u / \|u\|_2$.
   - Mouse ortholog mapping: exact uppercase symbol match (standard HGNC $\leftrightarrow$ MGI for canonical cytokines `IFNG`/`Ifng`, `TNF`/`Tnf`, `CSF2`/`Csf2`, `IL2`/`Il2`, `TNFSF10`/`Tnfsf10`, `FASLG`/`Fasl` alias handled via `CYTOSIG_LIGAND_ALIASES` / canonical ligand index).
2. **Amplitude $s_{\text{syn}}$ and cognate exponent $\gamma_{\text{syn}}$ — from external `GSE223987` + `GSE160311`:**
   - **Zero-fit scale anchor $s_R$:** median $L_2$ norm of `(gene_confidence * response_matrix)` on canonical ligand rows $L$ (exact same scale anchor used in Phases 22–24).
   - **Cognate exponent $\gamma_{\text{syn}} \in \{1, 2, 3\}$ and multiplier $c_{\text{syn}} \in \{0.5, 1.0, 2.0, 4.0\}$ (so $s_{\text{syn}} = c_{\text{syn}} \cdot s_R$):**
     - Calibrated strictly on external `GSE223987` (`MRC-5 + Flu T cells`: `noPeptide` vs `1ng`, `10ng`, `100ng` — minimizing mean active-responder MAE across the 4 dose/cognate arms under 4-step `etd2` rollout with `contact=1.0` on co-culture and `cognate=0.300` on `noPeptide`, `1.0` on `100ng`, subject to strict `100ng > noPeptide` responder-MAE separation).
     - Fail-closed guard: if `c_syn > 0` fails to improve `GSE223987` `100ng` responder MAE over `c_syn = 0`, log the failure and pause before modifying any benchmark evaluation.

---

## 4. Locked Experimental Arms

All arms use species-native Phase 16 priors, `dynamics_mode="equilibrium_etd"`, `integrator="etd2"`, `normalize_scale=True`, `edge_aggregation="expressed_mean"`, and Phase 20.3 externally calibrated `EdgeContext` constants (`soluble_transwell=0.4125`, `cognate_noncognate=0.300`):

1. **`p25_baseline`:** `ligand_induction_mode="none"`, `synapse_activation_mode="none"` (Phase 20.3 reference).
2. **`p25a_synapse_only`:** `ligand_induction_mode="none"`, `synapse_activation_mode="cognate_tcell_ligands"` (isolates cognate synapse activation alone).
3. **`p25b_synapse_plus_fix2`:** `ligand_induction_mode="cytokine_dict_ligands"` (`fix2_23a_22b_sign_agree`) + `synapse_activation_mode="cognate_tcell_ligands"`.
4. **`p25c_synapse_plus_fix1b`:** `ligand_induction_mode="nichenet_v2_ligands"` (`fix1b_nn_purified_top5`) + `synapse_activation_mode="cognate_tcell_ligands"`.

---

## 5. Staged Execution & Go/No-Go Gates

- **Step 25.1 (External Prior Extraction & Calibration):** Build `benchmarks/build_phase25_synapse_prior.py`, fetch `GSE160311_all.fpkm_anno.txt.gz` (SHA-256 logged), build compact `synapse_effector_{human,mouse}.npz` + manifest in gitignored `benchmarks/data/phase25_priors/`, and calibrate `(c_syn, gamma_syn)` strictly on `GSE223987`.
- **Step 25.2 (Simulator Wiring & Unit Tests):** Wire `synapse_activation_mode` into `simulator/pairwise_cytosig.py` and `benchmarks/frozen_replay.py` + comprehensive unit tests (`simulator/test_synapse_activation.py`: default-off backward compatibility, `g_eff == 0` on non-T-cell receivers, `contact == 0` transwell silence, `PermutedSender` drop, $N$-cell permutation invariance, fail-closed missing prior).
- **Step 25.3 (Gate 25A — 4-Study Frozen Replay + Contractivity + Dev-Grade Sanity Check):**
  - **Hard Gate 25A-1 (4-Study Frozen Replay, `archive_ok=True`):**
    1. Zero regression on non-T-cell studies (`GSE168405`, `GSE359667`, `GSE264276`) relative to each arm's paracrine base (`p25a` vs `baseline`, `p25b` vs `fix2`, `p25c` vs `fix1b`) — must match to `< 1e-12` on every non-T-cell group.
    2. Preserve Calibration Floor (`ind >= 10/12`, `s99 >= 8/12` on `p25b`/`p25c`) and improve or hold `GSE264477` (`OVA` vs `WT` specificity / `perm_full` / `swap_t500`).
  - **Hard Gate 25A-2 (Contractivity):** `rho_loop < 1.0` across all `GSE135382` (`3h/20h/48h`) and `GSE185214` (`3d`) units.
  - **Dev-Grade Sanity Check (`GSE185214`, explicitly non-prospective):** Verify that `two_way` flips T-cell `IFNG` positive (`4/4` units) and resolves `Neoplastic` `two_way < one_way` ISG suppression (`med(2-1) > 0` on exact `|agg| > 0` active responders and `2>1 >= 7/10` cognate units).
- **Step 25.4 (Prospective Holdout Gate — Separate Pre-Registration):**
  - Only if Gate 25A passes, write a dedicated Stage-A/Stage-B prospective pre-registration for an untouched holdout from `benchmarks/data/phase25_holdout_candidates.md`:
    - **`GSE307755`** (*Homo sapiens*, `n=53`, `d0/d3/d7`, `hepatocyte` + `imac`, direct contact vs conditioned media) for **innate paracrine + juxtacrine** two-way feedback.
    - **`GSE242428`** (*Homo sapiens*, `n=24`, `CD4/CD8` T + `MoDC` MLR `D1 -> D2/D5/D6`) or a newly vetted untouched cognate T-cell two-sided co-culture with `t=0` baselines for **cognate T-cell synapse** prospective validation.

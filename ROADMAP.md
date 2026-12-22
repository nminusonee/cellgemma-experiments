# Cell Replay Lab — Project Roadmap

> **Living plan for two-way cell-to-cell interaction simulation (`2-cell -> N-cell`).**
> Agents working in this repository MUST read this file before carrying out any prompt and update the status & Experiment Ledger after completing a milestone or benchmark run (see [AGENTS.md](./AGENTS.md)).

---

## Current Status

- **Active Phase:** Phase 14a COMPLETED (Fail-Closed `neural_scale = 0.0` on Modal T4 `ananimm052`) — Planning Phase 14b (Real Paired Perturbation Corpora)
- **Immediate Next Step:** Phase 14a validated the pure-NumPy receiver-state-conditioned neural residual pipeline and Tahoe-100M encoder pretraining (`12,000` profiles $\times$ `1,024` genes), and failed closed cleanly (`neural_scale_accepted = 0.0` for both human & mouse because the synthetic residual target could not beat `0.0` on held-out L1 MAE). Next (**Phase 14b**): ingest real paired `(x_ctrl, cytokine, delta_x)` perturbation corpora (e.g., direct Immune Dictionary mouse cytokine `.h5ad`/tables or Parse 10M PBMC Cytokine `.h5ad` pseudobulked on Modal, with whole-transcriptome `log1p(CPM)` parity and empirical held-out `GSE129486`/`GSE318807` calibration).
- **Last Completed:** **Phase 14a COMPLETED (Neural Residual Architecture + Tahoe-100M Pretraining on Modal T4 `ananimm052`) & Phase 13 COMPLETED (Prospective `GSE264276` Opening)**:
  - **Phase 14a:** Added pure-NumPy `_eval_neural_residual` to `simulator/pairwise_cytosig.py` + `simulator/test_neural_response.py` (`33/33` simulator tests passing), pretrained the receiver-state encoder on `12,000` Tahoe-100M profiles (`modal_apps/train_neural_response.py`, `T4` GPU `ap-MDGNW9aws1P0uD3K5M1vex`), and exported `neural_response_phase14_{human,mouse}.npz` (`sha256: 1ea26d7c...` / `43405d38...`) with fail-closed `neural_scale_accepted = 0.0` (exact Phase 12 parity).
  - **Phase 13:** Implemented `benchmarks/import_hsc_ico.py` (`35,624` unique `gene_name` symbols, `n = 3` per arm, excluding `HSC_day0` and `HSC_plasticmonoculture_day7`), registered `GSE264276` in `run_cytosig_replay.py`, `frozen_replay.py`, and `compare_replay.py`, froze Phase 12 predictions (`FROZEN_BUNDLE_SHA256 = 8ff96bd7...`), and saved [benchmarks/reports/GSE264276.json](./benchmarks/reports/GSE264276.json): `HSC` `0.25605945` (beats `scale99` `-0.000031`, loses to `sender_permutation` `+0.000014` and `direct` `+0.053626`; `direct` beats `independent` by `-0.054838`), `ICO` `0.11650734` (beats `sender_permutation` `-0.000021` & `direct` `-0.092860`, loses to `scale99` `+0.000076`).

---

## Non-Negotiable Constraints

1. **Strict Zero-Leakage (`benchmarks/PROTOCOL.md`):** Never fit, tune, or select parameters on target study outcomes. Predictions must be frozen from $t=0$ expression and public design metadata only, scored across the full measured gene panel in `log1p(RPKM)` (`GSE264477`) or `log1p(CPM)` (`GSE168405`, `GSE359667`, `GSE264276`).
2. **Primary Success Gate:** Use frozen predictions and recompute full-panel MAE. Require a strict improvement over every applicable control in each primary group, plus both PDAC contrasts. Historical score tables are descriptive only.
3. **2-Cell $\to$ $N$-Cell Architecture:** Every interaction operator must be formulated as a directed pairwise message $m_{j \to i} = \phi(x_i, x_j)$ with permutation-invariant neighbor aggregation so 2-population co-culture generalizes directly to $N$-cell spatial graphs.
4. **Modal Compute (`ananimm052`):** Target Modal workspace `ananimm052` for GPU/heavy workloads. Always clear overriding shell tokens before running Modal CLI/SDK commands:
   ```powershell
   Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
   $env:MODAL_PROFILE = 'ananimm052'
   ```
5. **Git Policy:** Work on `main`. Do **not** push to `origin` unless the user explicitly asks. Keep raw GEO matrices, OmniPath downloads, and temporary score TSVs out of git.

---

## Phases & Go/No-Go Gates

### Phase 0: Roadmap & Persistent Agent Enforcement
- [x] Create `ROADMAP.md` with phased milestones, Go/No-Go gates, and Experiment Ledger.
- [x] Create repo-level `AGENTS.md` requiring agents to consult and update `ROADMAP.md`.

### Phase 1: Benchmark & Diagnostic Infrastructure
- [x] Fetch, hash-verify, and partition `GSE264477` (mouse melanoma + CD8 T cells, 35,976 genes, 22 samples) via `benchmarks/import_tcell.py`.
- [x] Fetch, hash-verify, and partition `GSE168405` (human assembloid epithelium + stroma, 20,697 genes, 12 profiles) via `benchmarks/import_assembloid.py`.
- [x] Add `benchmarks/diagnostics.py` implementing `PROTOCOL.md` secondary diagnostics:
  - Exact three-way sign agreement on $\Delta x = x(t) - x(0)$.
  - Tie-averaged Spearman correlation on $\Delta x$.
  - Top-500 changing gene MAE vs. full-panel MAE (to separate pathway-level signal from genome-wide noise).
- [x] **Exit Criterion:** Both primary studies can be scored cleanly with both `compare_replay.py` and `diagnostics.py`.

### Phase 2: Mechanistic Pairwise L–R Operator v2 (Fast Local Iteration)
- [x] Implement `simulator/pairwise_lr.py` v1 (OmniPath `ligrecextra` $\to$ `omnipath` signaling $\to$ `collectri` GRN) + unit tests (`simulator/test_pairwise_lr.py`).
- [x] Upgrade `simulator/pairwise_lr.py` to v2:
  1. **Heterotypic-minus-autocrine differential signaling:** $\Delta r_{j \to i} = \max(0, r(x_i, x_j) - r(x_i, x_i))$ to avoid double-counting $t=0$ basal steady state.
  2. **Strictly signed edges:** Drop unsigned OmniPath edges that previously defaulted to `+1.0`, plus activity thresholding so weakly-linked genes stay at baseline.
  3. **One-way ablations:** Support `first_receives` and `second_receives` adjacency masks alongside symmetric `exchange`.
- [x] Download human OmniPath priors (`organisms=9606`) and evaluate v2 on both `GSE264477` and `GSE168405`.
- [x] **Go/No-Go Gate 2:**
  - Result: `3/4` on `GSE264477` (tiny `~1e-6` delta) and `0/2` on `GSE168405` (`+0.020` vs `independent`).
  - Decision: Logged in Experiment Ledger $\to$ advancing to **Phase 3**.

### Phase 3: Hybrid L–R + Pretrained Multi-Cell / Perturbation Backbone (Modal `ananimm052`)
- [x] Create `modal_apps/cell_replay_worker.py` targeting workspace `ananimm052` (GPU inference, frozen prediction export).
- [x] Evaluate zero-shot pretrained multi-cell / spatial backbone (`TerminatorJ/SpatialFormer` `pair_input_checkpoint_5k`, heterotypic-minus-autocrine MLM log-prob shift).
- [x] Score frozen outputs locally with `benchmarks/compare_replay.py` and `benchmarks/diagnostics.py` on `GSE264477` and `GSE168405`.
- [x] Phase 3b: Add zero-shot sparse gating on `delta_z` (preventing noise on ~3,000 unexpressed genes from diluting full-panel MAE) + couple with homeostatic relaxation baseline (`independent`) and re-evaluate Gate 3.
- [x] Phase 3c: Test **Hybrid Mechanistic-Gated SpatialFormer** (`benchmarks/run_hybrid_replay.py`: dual-support sign consensus between OmniPath L–R and cached `SpatialFormer` deltas).
- [x] Phase 3d-B: Implement `simulator/pairwise_cytosig.py` + `benchmarks/run_cytosig_replay.py` coupling OmniPath heterotypic-minus-autocrine L–R engagement to **CytoSig** (20,591 experimental cytokine-perturbation profiles across 43 cytokines, completely disjoint from `GSE264477` and `GSE168405`).
- [x] **Go/No-Go Gate 3 PASSED:** `pairwise_cytosig` beat the best uncoupled control on **4/4** primary groups in `GSE264477` (`Follow up: yes`) and **2/2** primary groups in `GSE168405` (`Follow up: yes`) strictly zero-shot with zero outcome leakage $\to$ advancing to **Phase 4**.

### Phase 4: Scaling from 2-Cell Co-Culture to $N$-Cell Tissue Simulation
- [x] Validate permutation-invariant $N$-cell rollout using `PairwiseCytoSigOperator` on spatial ring geometries matching `simulator/lab.html` (`simulator/spatial_rollout.py`, `simulator/test_spatial_rollout.py`, 17/17 simulator tests passing).
- [x] Run one-way ablations (`first_receives`, `second_receives`) on `GSE264477` and `GSE168405` under the historical gate. The single-step test cannot establish feedback.
- [x] Audited `GSE243039` (`benchmarks/GSE243039.samples.tsv`): confirmed single-population stromal-only design (no partner population for two-way co-culture).

### Phase 5: Freeze, Reproducibility & Release
- [x] Freeze final prediction & score TSV artifacts with SHA-256 hashes per `benchmarks/PROTOCOL.md`:
  - `GSE264477.pairwise_cytosig.scores.tsv`: `40D3DB2747986485E45882951614C6AC42119CDFBBD898D318A1114307A565B7`
  - `GSE264477.pairwise_cytosig.predictions.tsv`: `08F30CF9B2C1C37A24C3345712E4A77039CDB4967831C2D172F0023A82454209`
  - `GSE168405.pairwise_cytosig.scores.tsv`: `432525FC6D13CF6A8634CEB9D48061FC8488D3618E1AF97AE0906193E7FE838F`
  - `GSE168405.pairwise_cytosig.predictions.tsv`: `F60CA71EEC493A34CB5F176D99C9CD73B5DF9075D00C6D1509D69A9D9C8CE317`
- [x] Update `README.md` with reproducible commands and verified benchmark tables.
- [x] Commit cleanly on `main` (do **not** push to `origin` until explicit user approval).

### Phase 6: Stronger Two-Way Coupling, Modal Nonlinear Response & New GEO Generalization
- [x] Separate freeze from scoring, add scale and partner controls and verify the two archived outcomes.
- [x] Test direct versus transwell masking with synthetic contact annotations.
- [x] Verify PDAC time labels and contact annotations independently of outcomes. *(Phase 9 metadata audit: monoculture baseline and `direct`/`transwell` `n=3` arms confirmed; co-culture duration is not recorded in public GEO/SRA/BioProject metadata and no companion paper exists yet.)*
- [ ] Publish the exact priors, predictions and scores for the two historical candidates where licensing permits, plus Phase 12 frozen-replay reports for `GSE264477`, `GSE168405`, and `GSE359667` in `benchmarks/reports/`.
- [x] Register a fourth study and lock the model and control hashes before outcomes are accessed. *(Pre-registered `GSE264276` metadata-only in `docs/PREREGISTRATION_GSE264276.md` in Phase 9; opened as an exploratory prospective benchmark with user authorization in Phase 13.)*

The entries below record prior runs under the retired gate. Their win counts and interpretations remain unverified.

- [x] **Track A (Multi-Step Reciprocal Feedback & Broader Priors):**
  - Fixed receptor-count dilution (`edge_aggregation="expressed_mean"`) and added multi-step coupled rollout (`rollout(..., n_steps=4)`) in `simulator/pairwise_cytosig.py`; tripled `GSE168405` `epithelial 96h` gain (`-0.00000415` vs `-0.00000146`) while holding `6/6` (`Follow up: yes`).
  - Integrated `PROGENy` (14 canonical signaling pathways, `699,832` OmniPath rows) with `CytoSig` + `OmniPath/CollecTRI`.
- [x] **Track B (Modal GPU `ananimm052` — External Perturbation-Trained Graph Propagator):**
  - Built `modal_apps/train_cytosig_propagator.py` on Modal Tesla T4 GPU (`ananimm052`), trained strictly on external `CytoSig + PROGENy + OmniPath` priors (zero target leakage): 5-fold gene CV Pearson `r = 0.5059` (mouse) / `0.5088` (human), imputing `308` new high-confidence target genes.
  - Scored `modal_prop` strictly zero-shot across all 3 real studies: **`10/10`** (`GSE264477` `4/4`, `GSE168405` `2/2`, `GSE359667` `4/4`), setting new best `GSE264477` `melanoma OVA 12h` (`-0.00005202`).
- [x] **Track D (3rd Real GEO Co-Culture Benchmark — `GSE359667`):**
  - Downloaded, SHA-256 hashed, and partitioned `GSE359667` (mouse PDAC mT3 + BMDM macrophages, `26,188` genes, direct & transwell co-culture) via `benchmarks/import_pdac_macrophage.py`.
  - Achieved **`4/4`** strictly zero-shot wins on both `cytosig_v2` and `modal_prop`.

### Phase 7: Stable Iterative Two-Way Calibration (Contractive ETD2 + Option B External Modal Calibration)
- [x] **Step 1 (Medium):** Reformulated `simulator/pairwise_cytosig.py` & `simulator/spatial_rollout.py` with contractive equilibrium-seeking ETD1/ETD2 coupled ODE, scale-normalized L–R engagement, per-gene confidence gating, and `estimate_feedback_lipschitz(...)`.
- [x] **Step 2 (Low):** Added `simulator/test_iterative_stability.py` proving 100-step boundedness vs. additive blowup, quadratic ETD2 step-size convergence, $L_{\text{fb}} < 1$, Markov chaining consistency, and scale invariance (`22/22` simulator tests passing).
- [x] **Step 3–4 (Low -> Medium):** Option B — Fetched external 9-timepoint cytokine RNA-seq `GSE129486` (`175` samples, `0..24h`) + expanded CytoSig (`6,467` genes $\times$ `51` cytokines) and ran `modal_apps/calibrate_iterative_operator.py` on Modal Tesla T4 GPU (`ananimm052`): `7,606` mouse / `7,560` human genes with 5-fold epistemic uncertainty gating, held-out `GSE129486` `12h` Pearson `r = 0.654`, $\gamma_{\text{cal}} \approx 0.41\text{ hr}^{-1}$.
- [x] **Step 5–6 (Low):** Added `benchmarks/benchmark_iterative_rollout.py` and verified **`14/14`** zero-shot wins (`GSE264477` `4/4` primary + `4/4` 6h secondary, `GSE168405` `2/2`, `GSE359667` `4/4`) with zero step-count drift (`n_steps = 2..32` identical to 7 decimal places) and bounded 10x long-horizon rollout (`10x_drift = 0.0031`).

### Phase 8: Frozen-Replay Audit & Juxtacrine Contact Priors
- [x] **Step 8.1:** Built `benchmarks/build_contact_priors.py` (OmniPath `intercell` `plasma_membrane_transmembrane=True & secreted=False`: 271 mouse / 500 human pure juxtacrine pairs).
- [x] **Step 8.2:** Extended `benchmarks/frozen_replay.py` backward-compatibly for `--calibrated-npz` + `--dynamics-mode equilibrium_etd` (`17/17` benchmark tests passing).
- [x] **Step 8.3:** Ran tamper-evident frozen replays (`archive_match == True` on `GSE264477` & `GSE168405`): `etd2_cal_zero_override` beat `sender_permutation` on `7/10` primary groups (`4/4` on `GSE359667`) and `scale99` on `2/10` (`GSE264477 melanoma WT 12h`, `GSE359667 pdac transwell 24h`); `development_follow_up == False` across all 3 studies.
- [x] **Step 8.4:** Evaluated uncalibrated juxtacrine `direct - transwell` contact priors (`etd2_juxtacrine` / `cytosig_juxtacrine`, adding 85 mouse / 92 human pure juxtacrine ligands): `max_abs_prediction = 0.36–1.01`, `mae > null_mae` (`development_follow_up == False`).
- [x] **Step 8.5:** Verified basal shrinkage on external `GSE129486` unstimulated replicates (L1-optimal $\lambda = 0.9990$, $\Delta\text{MAE}=0$, so no artificial `0.99` factor added) and identified two untouched 4th-study prospective candidates (metadata-only, outcomes untouched): `GSE228094` (human isogenic adipocytes + M1/M2 macrophages, 2 arms) and `GSE264276` (mouse HSC + cholangiocyte organoids, balanced $n=3$).
- [x] **Step 8.6:** Updated `ROADMAP.md`, `README.md`, and `walkthrough.md`, verified full `simulator` and `benchmarks` test suites, and committed Phase 8 cleanly on `main`.

### Phase 9: Separate-Channel External Juxtacrine Calibration & Prospective 4th-Study Pre-Registration
- [x] **Step 9.1 (Medium):** Diagnosed Phase 8 juxtacrine failure (Michaelis–Menten denominator dilution across 136–143 combined ligands + sparse 2-hop L2-norm spike) and added separate-channel `is_juxtacrine` + `juxtacrine_scale` support in `simulator/pairwise_cytosig.py` + unit tests in `simulator/test_pairwise_cytosig.py` (`29/29` simulator tests passing).
- [x] **Step 9.2 (Low):** Audited `GSE359667` (PDAC) GEO/SRA/BioProject metadata independently (confirmed monoculture baseline + `direct`/`transwell` arms; no co-culture duration recorded publicly yet) and fetched external pure-juxtacrine `JAG1` perturbation count matrices (`GSE235637` `0/2/4/24h`, `GSE252953` `6h`).
- [x] **Step 9.3 (Medium):** Updated `modal_apps/calibrate_iterative_operator.py` with signaling-to-GRN propagation (`A_grn @ (r + A_sig r + 0.5 A_sig^2 r)`) and fail-closed external `GSE235637` `JAG1` calibration on Modal Tesla T4 GPU (`ananimm052`). Verified that static OmniPath/CollecTRI graph propagation fails held-out `24h` `JAG1` L1 MAE (`juxtacrine_scale_accepted = 0.0` for both mouse and human), proving experimental juxtacrine perturbation signatures are required.
- [x] **Step 9.4 (Low):** Ran Phase 9 frozen-replay audit across `GSE264477`, `GSE168405`, and `GSE359667`: confirmed zero paracrine dilution (`archive_match == True`, `7/10` vs `sender_permutation`, `2/10` vs `scale99`) and zero juxtacrine overshoot (`contrast mae == null_mae`, `development_follow_up == False`).
- [x] **Step 9.5 (Medium):** Selected `GSE264276` over `GSE228094` (metadata-only) and wrote pre-registration [docs/PREREGISTRATION_GSE264276.md](./docs/PREREGISTRATION_GSE264276.md) locking design, exclusions, full-panel rules, and SHA-256 prior digests (outcomes untouched).
- [x] **Go/No-Go Gate 9:** Track A selected by user — build an experimental juxtacrine perturbation matrix + broader external genome-wide drift/perturbation prior to target `development_follow_up == True` on all 3 dev studies while keeping `GSE264276` outcomes untouched.

### Phase 10: Experimental Juxtacrine Perturbation Matrix (`JuxtaSig`) & External Genome-Wide Drift Prior (Track A)
- [x] **Step 10.1 (Low):** Audited existing `GSE235637`/`GSE252953` count tables and fetched 11 additional public immobilized-ligand juxtacrine RNA-seq studies from GEO (`GSE318807`, `GSE254335`, `GSE183631`, `GSE163568`, `GSE223734`, `GSE191040`, `GSE122149`, `GSE174860`, `GSE352080`, `GSE105187`, `GSE268894`).
- [x] **Step 10.2 (Medium):** Built `benchmarks/build_juxtacrine_signatures.py` producing `JuxtaSig` (`35,440` genes $\times$ 6 ligands: `JAG1`, `DLL4`, `CD274`, `PDCD1LG2`, `ICOSLG`, `CD80`; excluding discordant unstimulated `GSE352080` and holding out `GSE318807` for cross-study calibration). Verified cross-study `DLL4` `6h -> 24h` (`r = +0.4007`, active `r = +0.7243`).
- [x] **Step 10.3 (Medium):** Analyzed external stimulated `GSE129486` (`None`, `TNF (1)`, `TNF+IL17 (1)`, `TNF+IL17 (10)`), discovering monotonic dose-dependent compositional basal attenuation (`med_ratio` `0.999 -> 0.991 -> 0.981 -> 0.975`) and implementing signaling-load-dependent `basal_attenuation` in `simulator/pairwise_cytosig.py`.
- [x] **Step 10.4 (Medium):** Upgraded `modal_apps/calibrate_iterative_operator.py` and calibrated mouse (`23,327` genes) and human (`23,247` genes) bundles on Modal Tesla T4 GPU (`ananimm052`): all three fail-closed external gates passed (`basal_attenuation = 0.017`, `juxtacrine_scale = 0.75` on held-out `GSE318807` `NT3`).
- [x] **Step 10.5 (Low):** Ran tamper-evident frozen-replay audit across `GSE264477`, `GSE168405`, and `GSE359667` (catching and fixing a `PermutedSender` subclass-dispatch bug in `pairwise_cytosig.py`, verified by `30/30` simulator tests and `26/26` Windows benchmark tests).
- [x] **Step 10.6 (Low):** Updated `ROADMAP.md` and `README.md`, and committed Phase 10 cleanly on `main` (no push to `origin`).
- [x] **Go/No-Go Gate 10:** Option A selected by user — fix `PermutedSender` compositional load saturation and expand `JuxtaSig` with broader myeloid/epithelial contact-ligand RNA-seq while keeping `GSE264276` untouched.

### Phase 11: Fair Compositional Load Saturation & Expanded Myeloid/Epithelial `JuxtaSig` (Option A)
- [x] **Step 11.1 (Low):** Fetched 6 additional public contact-ligand GEO bulk RNA-seq datasets (`GSE165911`, `GSE138620`, `GSE138622` for `EFNA5`; `GSE226507` for `SEMA6D`; `GSE102903` `EPHB1`; `GSE260757` `EFNB1` reverse).
- [x] **Step 11.2 (Medium):** Fixed the `PermutedSender` compositional load artifact in `simulator/pairwise_cytosig.py` via smooth active-signaling saturation (`raw_loads / (1e-3 + raw_loads)`) matching `GSE129486` stimulated-calibration parity + unit test in `simulator/test_pairwise_cytosig.py` (`30/30` passing).
- [x] **Step 11.3 (Medium):** Expanded `benchmarks/build_juxtacrine_signatures.py` to 8 experimental ligands (`46,823` genes, adding `EFNA5` & `SEMA6D`, keeping `GSE318807` strictly held out) and recalibrated mouse (`25,632` genes) and human (`25,574` genes) bundles on Modal Tesla T4 GPU (`ananimm052`).
- [x] **Step 11.4 (Low):** Ran Phase 11 tamper-evident frozen-replay audit across `GSE264477`, `GSE168405`, and `GSE359667` (`7/10` vs `scale99`, `2/2` on `GSE168405` vs `scale99` & `partner_swap`, `3/10` full-gate wins, `pdac` contrast `< null_mae`, `archive_match == True`) + full simulator (`30/30`) & Windows benchmark (`26/26`) test suites.
- [x] **Step 11.5 (Low):** Updated `ROADMAP.md`, `README.md`, and committed Phase 11 cleanly on `main` (no push to `origin`).
- [x] **Go/No-Go Gate 11:** Option A (Phase 12 `JuxtaSig` pruning & confidence weighting) completed, followed by user authorization to open pre-registered `GSE264276` in Phase 13.

### Phase 12: Refined `JuxtaSig` Pruning & Single-Study Confidence Weighting
- [x] Pruned noisy 30-min `EFNA5` studies (`GSE138620`/`GSE138622`) and added `0.5` confidence weighting on single-study `JuxtaSig` ligands in `benchmarks/build_juxtacrine_signatures.py`; recalibrated on Modal T4 (`ananimm052`) and confirmed plateau on the 3 dev benchmarks (`7/10` vs `scale99`, `3/10` full-gate, `development_follow_up == False`).

### Phase 13: Exploratory Prospective Evaluation of Pre-Registered `GSE264276`
- [x] **Step 13.1:** Built `benchmarks/import_hsc_ico.py` and registered `GSE264276` in `benchmarks/run_cytosig_replay.py` and `benchmarks/frozen_replay.py`.
- [x] **Step 13.2:** Downloaded `GSE264276_Count_QC-raw-count_tab.txt.gz` (`84a15a29...`), verified sample mapping from `GSE264276_series_matrix.txt.gz`, partitioned `35,624` unique genes into `initial.tsv` / `outcome.tsv` / `samples.tsv`, and froze Phase 12 predictions (`FROZEN_BUNDLE_SHA256 = 8ff96bd7...`) into `docs/PREREGISTRATION_GSE264276.md` **before** scoring `outcome.tsv`.
- [x] **Step 13.3:** Scored frozen `GSE264276` predictions and saved `benchmarks/reports/GSE264276.json` (`0/2` full-gate, `2/2` vs `independent`/`pooled`, `1/2` vs `scale99` on `HSC`, `1/2` vs `sender_permutation` on `ICO`; `direct` mixture control `-0.0548` vs `independent` and `-0.0536` vs `candidate` on FACS-sorted `HSC`).
- [x] **Step 13.4:** Verified `simulator` and `benchmarks` test suites, updated `ROADMAP.md` and `README.md`, and committed Phase 13 cleanly on `main` (no push to `origin`).

### Phase 14: Receiver-State-Conditioned Neural Response Model (Modal `T4`)
- [x] **Step 14.1:** Added pure-NumPy receiver-state-conditioned neural residual (`_eval_neural_residual`) to `simulator/pairwise_cytosig.py` + unit tests in `simulator/test_neural_response.py` (`33/33` simulator tests passing, zero-activity invariant, 100% backward-compatible with Phase 7–12 `.npz` bundles).
- [x] **Step 14.2 (Phase 14a):** Built `modal_apps/train_neural_response.py` (`cell-replay-neural-response`, Volume `cell-replay-phase14-data`), cached `12,000` Tahoe-100M receiver-state profiles (`1,024` genes) on Volume, ran encoder pretraining + single 80/20 L1 residual check on Modal `T4` (`ap-MDGNW9aws1P0uD3K5M1vex`), and pulled `/artifacts/neural_response_phase14_{human,mouse}.npz` (`sha256: 1ea26d7c...` / `43405d38...`). Fail-closed gate rejected `neural_scale > 0` (`neural_scale_accepted = 0.0`, exact Phase 12 parity) because synthetic residual targets (`~0.00027` L1) could not beat `0.0`.
- [ ] **Step 14.3 (Phase 14b):** Ingest real paired `(x_ctrl, cytokine, delta_x)` corpora (Immune Dictionary mouse + Parse 10M PBMC Cytokine pseudobulked in whole-transcriptome `log1p(CPM)`), train with 5-fold leave-cell-type-out CV + empirical held-out `GSE129486`/`GSE318807` calibration, and run frozen-replay evaluation across all 4 studies.

---

## Experiment Ledger

| Date (UTC) | Model | Study | Primary Wins | Worst / Best Delta vs Control | Key Takeaway |
| :--- | :--- | :--- | :---: | :--- | :--- |
| 2026-12-20 | `pairwise_lr` v1 (OmniPath L–R + sig + CollecTRI, `step=0.05`, unsigned=`+1`) | `GSE264477` | `0/4` | `+0.006205` (melanoma OVA 12h) / `+0.000034` (CD8 WT 12h) | Positive sign bias + lack of autocrine baseline subtraction causes genome-wide drift; `topk_sign_agree` ~0.52–0.55, `spearman_delta` ~0.00–0.012. |
| 2026-12-20 | `pairwise_lr` v2 (heterotypic-minus-autocrine, strict signs, `thr=0.05`, arm starts) | `GSE264477` | `3/4` | `+0.000000015` (melanoma OVA 12h) / `-0.00000127` (CD8 WT 12h) | Eliminated positive drift and beat persistence on 3/4 groups, but effect size is tiny (`~1e-6` MAE). |
| 2026-12-20 | `pairwise_lr` v2 (heterotypic-minus-autocrine, strict signs, `thr=0.05`, patient starts) | `GSE168405` | `0/2` | `+0.020466` (epithelial 96h) / `+0.019063` (stromal 96h) | Tracks patient persistence (`0.487` / `0.474`), loses to `independent` relaxation (`0.467` / `0.455`). Confirms need for Phase 3 learned intracellular response. |
| 2026-12-20 | `spatialformer_pair` v1 (`pair_input_checkpoint_5k`, `max_len=500`, dense `step=0.05`) | `GSE264477` | `0/4` | `+0.000470` (CD8 WT 12h) / `+0.000363` (CD8 OVA 12h) | **Breakthrough directional signal on melanoma:** `spearman_delta` = **`+0.244`** (OVA 12h) / **`+0.161`** (WT 12h), `topk_sign_agree` = **`0.571–0.708`**, `topk_mae` improved by **`-0.072` to `-0.089`**. Full-panel MAE diluted by dense updates to ~5,464 matched genes. |
| 2026-12-20 | `spatialformer_pair` v1 (`pair_input_checkpoint_5k`, `max_len=500`, dense `step=0.05`) | `GSE168405` | `0/2` | `+0.020920` (epithelial 96h) / `+0.019718` (stromal 96h) | `topk_sign_agree` improved over `pairwise_lr_v2` (`0.376–0.391` vs `0.343–0.349`), `spearman_delta` near 0 (`+0.005`/`-0.007`); starts `0.020` behind `independent` relaxation. |
| 2026-12-20 | `spatialformer_pair_v2` (sparse `|z|>=1.5`, expressed-only, homeostatic base) | `GSE264477` | `1/4` | `+0.000090` (melanoma OVA 12h) / `-0.0000017` (melanoma WT 12h) | 5x smaller full-panel MAE gap; beat persistence on `melanoma WT 12h` (+ `6h` WT groups) while preserving `+0.239` Spearman and `-0.071` top-500 MAE on melanoma OVA. |
| 2026-12-20 | `spatialformer_pair_v2` (sparse `|z|>=1.5`, expressed-only, homeostatic base) | `GSE168405` | `0/2` | `+0.000085` (epithelial 96h) / `+0.000040` (stromal 96h) | Closed 99.6% of gap to `independent` (`0.46688` vs `0.46679`), `spearman_delta` = `+0.302`/`+0.294` (homeostatic base); SpatialFormer delta slightly adds noise (`+4e-5`). |
| 2026-12-20 | `hybrid_lr_sf` (OmniPath L–R + SpatialFormer sign-consensus gate, `|z|>=1.0`, homeostatic base) | `GSE264477` | `1/4` | `+0.000036` (melanoma WT 12h) / `-0.0000134` (CD8 OVA 12h) | Largest primary CD8 OVA gain (`-1.34e-5`) + `6h` wins on `CD8 WT` and `melanoma OVA` across 229–270 dual-support genes. |
| 2026-12-20 | `hybrid_lr_sf` (OmniPath L–R + SpatialFormer sign-consensus gate, `|z|>=1.0`, homeostatic base) | `GSE168405` | `0/2` | `+0.000025` (stromal 96h) / `+0.000018` (epithelial 96h) | Halved residual gap to `independent` across 66–92 dual-support genes, confirming static spatial MLM alone lacks temporal $\Delta x$ calibration. |
| 2026-12-20 | `pairwise_cytosig` (OmniPath L–R $\to$ CytoSig experimental centroids, `step=0.25`, `thr=0.25`, homeostatic base) | `GSE264477` | **`4/4`** | `-0.0000182` (CD8 WT 12h) / **`-0.0000516`** (melanoma OVA 12h) | **PASSED (`Follow up: yes`).** Beat controls on 4/4 primary (`12h`) + 3/4 secondary (`6h`) groups zero-shot; `spearman_delta` = `+0.243` (melanoma OVA). |
| 2026-12-20 | `pairwise_cytosig` (OmniPath L–R $\to$ CytoSig experimental centroids, `step=0.25`, `thr=0.25`, homeostatic base) | `GSE168405` | **`2/2`** | `-0.0000015` (epithelial 96h) / **`-0.0000396`** (stromal 96h) | **PASSED (`Follow up: yes`).** Beat `independent` on 2/2 primary (`96h`) groups zero-shot; recovered canonical HGF/BMP/FGF2 (stromal$\to$epi) & TNFA/LIF/IL1A (epi$\to$stromal) paracrine axes. |
| 2026-12-20 | `cytosig_first_receives` (one-way ablation: pop 1 only) | `GSE264477` / `GSE168405` | `2/4` / `1/2` | `0.0000000` (unreceived pop) / `-0.0000275` (CD8 OVA 12h) | `Follow up: no` on both studies; the disabled receiver reverts to the independent forecast by construction. |
| 2026-12-20 | `cytosig_second_receives` (one-way ablation: pop 2 only) | `GSE264477` / `GSE168405` | `2/4` / `1/2` | `0.0000000` (unreceived pop) / `-0.0000516` (melanoma OVA 12h) | `Follow up: no` on both studies; exact mirror of `first_receives`, which does not establish feedback. |
| 2026-12-20 | `cytosig_v2` (`expressed_mean`, `n_steps=4` coupled rollout) | `GSE264477` / `GSE168405` / `GSE359667` | **`4/4` / `2/2` / `4/4`** | `-0.00000415` (epi 96h, 2.8x better) / `-0.00003631` (macrophage direct) | **`10/10` zero-shot wins** across 3 independent studies; both PDAC arms used the same forecast for each population. |
| 2026-12-20 | `modal_prop` (Modal T4 GPU `CytoSig+PROGENy+OmniPath` 2-hop propagator, CV `r=0.51`) | `GSE264477` / `GSE168405` / `GSE359667` | **`4/4` / `2/2` / `4/4`** | `-0.00000220` (epi 96h) / **`-0.00005202`** (melanoma OVA 12h, best yet) | **`10/10` zero-shot wins**; expanded gene coverage by +250–285 genes strictly from external priors with zero target leakage. |
| 2026-12-20 | `scale99` (exploratory, PR #2) | `GSE168405` / `GSE264477` | `2/2` and `4/4` vs historical controls | `-0.00000174` to `-0.00549051` | No partner input. All 72 archived uncoupled scores match to rounding. New frozen-replay gate requires beating `scale99`. |
| 2026-12-20 | `PDAC contact mask` (PR #2) | Synthetic fixture only | N/A | Identical arms without contact annotations | Only transwell changed with the mask. No real PDAC result. |
| 2026-12-21 | `etd2_cal` (exploratory `step_scale=0.50` paracrine damping sensitivity check; Contractive ETD2 + Option B 51-cytokine/7.6k-gene bundle, `norm_scale`) | `GSE264477` / `GSE168405` / `GSE359667` | **`4/4` (+`4/4` 6h) / `2/2` / `4/4`** (vs historical controls) | `-0.00000786` (CD8 WT 12h) / **`-0.00007029`** (melanoma OVA 12h) | Exploratory paracrine damping sensitivity check (`step_scale=0.50`): `14/14` across primary & 6h secondary groups (`14x` stronger human epi `-0.00002063`), zero step-count drift (`n_steps=2..32`), `10x_drift=0.0031`. |
| 2026-12-21 | `etd2_cal_zero_override` (`alpha_cal=3.5259` mouse / `3.5246` human directly from `GSE129486`, ZERO manual override, smooth $C^\infty$ soft-threshold ETD2) | `GSE264477` / `GSE168405` / `GSE359667` | **`9/10` primary (`3/4` / `2/2` / `4/4`; plus `3/4` 6h secondary)** (vs historical controls) | `melanoma OVA 12h = -0.0001171` / `pdac direct = -0.0000792` | Pure zero-override calibrated ETD2 with smooth soft-thresholding, RMS scale norm & smooth receptor-presence weights; held-out `GSE129486` 12h–24h MAE `0.2590` vs `0.2670` (R² `+0.1184`); zero step-count drift across `n_steps=2..32`, `10x_drift = 0.0073–0.0152`. Pending `frozen_replay.py` verification vs `scale99`. |
| 2026-12-21 | `etd2_cal_zero_override` (`benchmarks/frozen_replay.py` `--calibrated-npz` + `equilibrium_etd`, `archive_match == True` on `GSE264477`/`GSE168405`) | `GSE264477` / `GSE168405` / `GSE359667` | `2/10` vs `scale99` (`7/10` vs `sender_permutation`, `4/4` on `GSE359667`) | Beats `scale99` on `GSE264477 melanoma WT 12h` & `GSE359667 pdac transwell 24h` | `development_follow_up == False` across all 3 studies due to `scale99` (`0.99 * independent`) & PDAC `direct - transwell` contrast; `GSE129486` unstimulated replicates confirmed $\lambda=0.9990$ ($\Delta\text{MAE}=0$, no artificial `0.99`). |
| 2026-12-21 | `etd2_juxtacrine` (`benchmarks/frozen_replay.py` + `cytosig_juxtacrine` from `benchmarks/build_contact_priors.py`, +85 mouse / +92 human pure juxtacrine ligands) | `GSE264477` / `GSE168405` / `GSE359667` | `0/10` vs `null_mae` (`development_follow_up == False`) | `max_abs_prediction = 0.36–1.01`, `mae > null_mae` | Uncalibrated juxtacrine contact priors overshoot full-panel MAE despite isolating `plasma_membrane_transmembrane=True & secreted=False` pairs (271 mouse / 500 human). |
| 2026-12-21 | `etd2_juxt_cal` (separate-channel `is_juxtacrine`, signaling$\to$GRN propagation, fail-closed external `GSE235637` `JAG1` 0–24h calibration on Modal T4) | `GSE264477` / `GSE168405` / `GSE359667` | `2/10` vs `scale99` (`7/10` vs `sender_permutation`, `9/10` vs `independent`, `archive_match == True`) | `contrast mae == null_mae` (`max_abs = 0.0`); `GSE129486` held-out $R^2 = +0.105/+0.117$ | External `GSE235637` `JAG1` 24h held-out L1 check rejected static OmniPath graph propagation (`juxtacrine_scale_accepted = 0.0`, corroborated by `GSE252953` `6h`), eliminating Phase 8 overshoot and restoring un-diluted paracrine parity (`development_follow_up == False`). Pre-registered `GSE264276` metadata-only. |
| 2026-12-21 | `etd2_phase10` (experimental `JuxtaSig` 6 ligands + `basal_attenuation=0.017` from `GSE129486` + `juxtacrine_scale=0.75` from held-out `GSE318807` `DLL4` 24h on Modal T4) | `GSE264477` / `GSE168405` / `GSE359667` | `3/10` full-gate (`4/10` vs `scale99`, `5/10` vs `sender_permutation`, `9/10` vs `independent`, `archive_match == True`) | `melanoma OVA -0.000106`, `melanoma WT -0.000041`, `mac transwell -0.000003`; remaining `scale99` gaps shrunk 5x–50x | First passing cross-study external juxtacrine (`r=+0.393`, active `r=+0.711`) and compositional (`0.227505 < 0.229896`) calibration; `mac direct-transwell` `max_abs=0.487` (`mae=0.237317` vs `null=0.237275`), `pdac max_abs=2.2e-6`; `development_follow_up == False` (`GSE264276` untouched). |
| 2026-12-21 | `etd2_phase11` (smooth `K_att=1e-3` compositional saturation + expanded 8-ligand `JuxtaSig` adding `EFNA5` & `SEMA6D`, Modal T4 `25.6k` genes) | `GSE264477` / `GSE168405` / `GSE359667` | `3/10` full-gate (**`7/10` vs `scale99`**, `2/2` on `GSE168405` vs `scale99` & `partner_swap`, `5/10` vs `sender_permutation`, `archive_match == True`) | `melanoma OVA -0.000138`, `stromal 96h -0.000017` (`-0.000516` vs `scale99`), `mac transwell -0.000034` | First full-gate win on `GSE168405` (`stromal`) and first strict win on `GSE359667` `pdac` `direct - transwell` contrast (`0.175654660256 < 0.175654660290`); `mac` contrast within `+9e-6` of null (`0.237284` vs `0.237275`); `development_follow_up == False` (`GSE264276` untouched). |
| 2026-12-21 | `etd2_phase12` (pruned noisy 30-min `EFNA5` studies `GSE138620`/`GSE138622` + `0.5` confidence weight on single-study `JuxtaSig` ligands, Modal T4 `22.4k` genes) | `GSE264477` / `GSE168405` / `GSE359667` | `3/10` full-gate (**`7/10` vs `scale99`**, `2/2` on `GSE168405` vs `scale99` & `partner_swap`, `5/10` vs `sender_permutation`, `archive_match == True`) | `melanoma OVA -0.000142`, `stromal 96h -0.000018` (`-0.000516` vs `scale99`), `mac transwell -0.000036` | Improved external calibration (`GSE129486 R^2 = +0.1267/+0.1292`, `GSE318807 NT3 r = +0.3940/+0.3948`, active `r = +0.7107`); confirms plateau on existing 3 benchmarks (`development_follow_up == False`, `GSE264276` still untouched). |
| 2026-12-21 | `etd2_phase12` (prospective zero-leakage frozen replay, `FROZEN_BUNDLE_SHA256=8ff96bd7...`, single-commit exploratory run `acb91e1`) | `GSE264276` (mouse `HSC` + `ICO`, 168h, `35,624` genes) | `0/2` full-gate (`2/2` vs `independent`/`pooled`, `1/2` vs `scale99`, `1/2` vs `sender_permutation`) | `HSC`: `0.256059` (beats `scale99` `-0.000031`, loses to `sender_perm` `+0.000014` & `direct` `+0.053626`); `ICO`: `0.116507` (beats `sender_perm` `-0.000021`, loses to `scale99` `+0.000076`) | Exploratory prospective benchmark opened with user authorization (`development_follow_up == False`). `direct` `(own+partner)/2` control beats `independent` by `-0.054838` (`-0.053626` vs `candidate`) on FACS `tdTomato-` `HSC`, confirming the pre-registered FACS separation caveat. |
| 2026-12-22 | `neural_response_phase14a` (Tahoe-100M encoder pretrain `12k` profiles + synthetic residual check on Modal T4 `ap-MDGNW9aws1P0uD3K5M1vex`) | External validation only (`neural_scale_accepted = 0.0`) | N/A (fail-closed -> Phase 12 parity) | `val_neural_l1 == val_base_l1` (`0.000267` human / `0.000266` mouse) | Pure-NumPy neural export pipeline & Tahoe-100M streaming verified; fail-closed gate cleanly rejected synthetic residual (`neural_scale = 0.0`). Real paired cytokine perturbation corpora required in Phase 14b. |

# Phase 21 Pre-Registration (GSE185214 primary) - written BEFORE any outcome expression is loaded

Date: 2026-12-23. Only `GSE185214_metadata.txt.gz` (801 KB, SHA-256 583C9D2ADAC243FFC43669754A2A1E4A14C798EB5B71068A1EA9A3A2260C71F3) was read; it holds labels, no expression.

## Metadata findings (change the spec; recorded pre-outcome)
- 0d: tumor organoids are per-patient (8167, 8539, 8673, 8977, 9057; 863-3751 Neoplastic cells, `CART=Untreated`). 0d T cells are POOLED (`Tumor=Tcells`, one monoculture per construct 2173/806/CD19; 8607/6053/3967 cells), not per patient.
- 3d Neoplastic units >=50 cells: 5 patients x 3 constructs (15 units). 3d T cells >=50 cells: only 8167(2173,806), 8673(2173), 9057(2173) -> n=4 units, no patient with CD19 T cells (all <=5 cells).
- Consequence: **primary gate is receiver = Neoplastic (tumor response to CAR-T), 0d->3d**. CD19 difference-in-differences is feasible only on this side. T-cell-side response is descriptive only (n=4, no CD19 control). 1d/2d (2 patients) and 14d (4 patients, few T cells) descriptive only.

## Locked spec
1. Unit = patient x construct (never cells/genes). Pseudo-bulk = summed counts -> CPM -> log1p; >=50 cells else drop. Partner (sender) profile for forecast = pooled 0d T-cell monoculture of the SAME construct (CD19 sender for CD19 arm).
2. Observed delta = pb(3d, patient, construct) - pb(0d, patient, Untreated) on gene set G = genes in CytoSig response matrix and/or LR edges (`PairwiseCytoSigOperator` priors) that are expressed (CPM>0 in >=10% of units) at 0d and 3d. G fixed by rule, computed from priors+presence only, never from delta.
3. Forecasts from 0d only: tumor receiver, T-cell sender; arms `two_way` (adj both ways), `one_way` (T->tumor), `partner_swap` (sender from another construct/patient), `uncoupled` (independent baseline), all with Phase 20 `EdgeContext` constants (soluble=1, contact=1, cognate=1.0 for 2173/806; **cognate=0.300 for CD19**, the Phase 20.3 constant), steps=4 over dt=3d/tau, tau=pre-registered `HOURS` of existing GSE264477 config (no tuning).
4. Metric per unit: Spearman(pred delta, obs delta) over G, and sign agreement. Aggregate across units (patients) only.
5. GO iff all: (a) two_way > one_way on Spearman in >= 4/5 patients (cognate arms averaged) with mean margin >= 0.02; (b) DiD: (two_way - one_way) advantage on cognate (2173,806) minus on CD19 > 0 in >= 4/5 patients; (c) two_way > partner_swap in >=4/5 patients. NO-GO: >=3 patients available and (a) fails with mean margin <= 0. Otherwise INCONCLUSIVE (also: <3 patients, >30% units dropped, composition-sensitive: sign flips when requiring >=200 cells). n=5 -> GO exploratory only; a null is not evidence of a missing mechanism.
6. Never touch/fit: GSE264477, GSE168405, GSE359667, GSE264276 + all Phase 18/20 studies. Zero-GPU.

## Frozen-forecast ordering (honest deviation from "before downloading")
The counts file is one 164 MB gzip matrix; 0d columns cannot be fetched separately. Stage A (`benchmarks/phase21_forecast.py`) will stream the file reading ONLY columns whose metadata is `0d`, discarding other columns unparsed, then write forecasts NPZ + SHA-256 and commit them with pinned code commit. Stage B (outcome pseudo-bulk) runs only after that commit. The raw file's SHA-256 is trust-on-first-use.

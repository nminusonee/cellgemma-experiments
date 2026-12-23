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

---
# v2 (2026-12-23, supersedes v1 gates; still metadata-only, no expression loaded)

User requirement: clean reciprocal test on BOTH partners. GSE185214 cannot do this (T-cell side). Run two datasets, each judged separately, never pooled (different species/constants).

Metadata additionally read: `GSE135382_metadata2.txt.gz` (306 KB), `GSE200084_filelist.txt`, `GSE200084_series_matrix.txt.gz`. Allowlist becomes {GSE185214 (tumor-side descriptive only), GSE135382, GSE200084}.

## Dataset A: GSE135382 (mouse BMDC + CD4 T, sorted singlets of both partners) - primary
- Cells: in-vitro, Number_of_cells==1. Units = (partner, condition, timepoint, replicate); pseudo-bulk = summed UMI -> CPM -> log1p; drop <50 cells.
- Replication reality: co-culture/mono at 20h has replicates 1 and 2; 3h and 48h replicate 1 only; transwell 20h replicate 2 only. **Primary gate = 20h, both partners, n=2 replicates (transwell contrast n=1)**; 3h/48h descriptive trajectory.
- Observed effect per partner: E = pb(co-culture, t, rep) - pb(mono-culture same partner, t, rep). Transwell effect: pb(transwell,20h,rep2) - pb(mono,20h,rep2).
- Forecast input = mono pseudo-bulk of both partners at same t/rep (no outcome columns). Genes: mouse symbol uppercased and matched to human CytoSig/LR symbols (no external ortholog table; only G = priors genes expressed in >=10% of units). Existing CytoSig priors reused unchanged, no mouse refit.
- Arms: two_way, one_way (T->DC and DC->T separately), partner_swap (other-replicate/time mono as sender), uncoupled. Co-culture EdgeContext: contact=1, soluble=1, cognate=1; transwell: contact=0, soluble=0.4125 (Phase 20.3 constants).
- Per-partner Spearman + sign agreement of predicted vs observed E over G.
- **Identifiability pre-check:** if median |two_way - one_way| over G is < 1e-3 (relative to |E|) the operator does not express feedback; verdict INCONCLUSIVE-NONIDENTIFIABLE (recorded as a model finding, not a data failure).
- GO (exploratory): both partners individually: two_way > one_way Spearman in 20h reps (2/2), two_way > partner_swap (2/2), and (two_way - one_way) advantage larger in co-culture than transwell. A single failing partner = NO-GO for reciprocity (it is a two-sided claim).

## Dataset B: GSE200084 (human PBMC + SC-islets) - secondary, exploratory
- Libraries: PBMC alone 0h (BWH4 GSM6008411, BWH7 GSM6008412); SC-islet alone 24h/48h (GSM6008405/6, not donor matched); SCb+PBMC 24h/48h x BWH4/BWH7 (GSM6008407-10). 629 MB RAW tar; mixed libraries -> cell types assigned by pre-declared markers only (islet: INS, GCG, SST, CHGA, PDX1; immune: PTPRC, CD3E, LYZ, MS4A1, NKG7), ambiguous cells dropped, <50 cells/unit dropped.
- Units = donor x time (4 co-culture units); effect: islet side = pb(islet in co-culture, t) - pb(islet alone, t); immune side = pb(PBMC in co-culture, t, donor) - pb(PBMC alone 0h, donor). Note immune baseline is 0h vs co-culture at 24/48h (time confounded; no mono-culture PBMC control at same time) -> immune-side result labeled time-confounded.
- No contact/antigen control exists -> only two_way vs one_way vs partner_swap (swap donor), no DiD. n=2 donors: GO impossible beyond exploratory; verdict in {SUPPORTIVE, NOT SUPPORTIVE, INCONCLUSIVE}.
- Same identifiability pre-check and Spearman/sign metrics; EdgeContext all 1.0 (allogeneic, contact presumed).

## Combined verdict
Reported separately per dataset. "Reciprocal feedback supported" only if A=GO and B!=NOT SUPPORTIVE. A=INCONCLUSIVE-NONIDENTIFIABLE implies Phase 21.4 should be a mechanism change (make feedback expressible), not a calibration.

## Forecast ordering
Both datasets: forecasts use only mono/baseline libraries. GSE135382 has small per-plate files, so mono plates are parsed first, forecasts NPZ+SHA-256 committed, then co-culture/transwell plates loaded. GSE200084 loads only PBMC-alone and islet-alone libraries first (per-GSM files, separately downloadable) -> true pre-outcome ordering. (The v1 caveat about the single 164 MB matrix applies only to GSE185214.)

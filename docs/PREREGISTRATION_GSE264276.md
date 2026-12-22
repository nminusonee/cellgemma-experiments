# Prospective Study Registration & Exploratory Run: `GSE264276`

> **Status:** `OPENED — EXPLORATORY PROSPECTIVE BENCHMARK (PHASE 13, USER-AUTHORIZED, COMMIT acb91e1)` (2026-12-21)
> **Strict Zero-Leakage & Provenance Note:** Forecasts were frozen from `initial.tsv` and external Phase 12 priors (`FROZEN_BUNDLE_SHA256 = 8ff96bd729c2620cfe3d7ed41275f26d4239fed2abe84b02a7281b9160d6338c`) before `outcome.tsv` was scored. Note that the Phase 12 prior update, frozen digest, and `benchmarks/reports/GSE264276.json` were committed together in exploratory commit `acb91e1` (rather than in separate pre-/post-scoring git commits), while study design and exclusions were locked earlier in Phase 9 commit `4a2caf1`.

---

## 1. Study Identity & Selection Rationale

- **GEO Accession:** `GSE264276` (PMID `39892785` / `PMC11968293`, *Cellular and Molecular Gastroenterology and Hepatology*, 2025)
- **Organism / Platform:** *Mus musculus* / Illumina NovaSeq 6000 (`GPL24247`, Smart-seq2)
- **Cell Populations (2-population reciprocal direct co-culture):**
  1. `HSC` — primary freshly-isolated wild-type mouse hepatic stellate cells (`tdTomato-`)
  2. `ICO` — mouse intrahepatic cholangiocyte organoids (`tdTomato+`)
- **Why `GSE264276` was selected over `GSE228094`:**
  - True **direct 3D Matrigel contact co-culture** (whereas `GSE228094` bulk RNA-seq is transwell-only).
  - Uniform **`n = 3` replicates per arm** across all arms (whereas `GSE228094` `M1control` has `n = 2`).
  - Primary mouse cells with explicit Kallisto `GRCm39` gene-level raw counts (`GSE264276_Count_QC-raw-count_tab.txt.gz`), avoiding `GSE228094`'s counts-vs-RPKM metadata conflict and single-donor WTC11 iPSC design.

---

## 2. Experimental Design, Arms & Pre-Registered Exclusions

`GSE264276` contains 18 samples (`GSM8215349`–`GSM8215366`, `n = 3` per arm) across 6 arms:

| Arm (GEO Metadata) | Population | Role in Primary Benchmark | Replicates | Included? |
| :--- | :--- | :--- | :---: | :---: |
| `HSC_matrigelmonoculture_day7` (3D `MCM`) | `HSC` | `initial` (matched 3D Matrigel monoculture baseline) | `n = 3` | **Yes** |
| `ICO_monoculture_day7` (3D `MCM`) | `ICO` | `initial` (matched 3D Matrigel monoculture baseline) | `n = 3` | **Yes** |
| `HSC_coculture_day7` (3D `CCM`) | `HSC` | `outcome` (primary endpoint, `168h`, FACS `tdTomato-`) | `n = 3` | **Yes** |
| `ICO_coculture_day7` (3D `CCM`) | `ICO` | `outcome` (primary endpoint, `168h`, FACS `tdTomato+`) | `n = 3` | **Yes** |
| `HSC_day0` (freshly isolated quiescent) | `HSC` | Excluded (no matched `ICO_day0` baseline exists) | `n = 3` | **No** |
| `HSC_plasticmonoculture_day7` (2D `MCP`) | `HSC` | Excluded (2D plastic substrate differs from 3D Matrigel) | `n = 3` | **No** |

- **Primary Endpoints:** 2 primary groups (`HSC` direct 3D Matrigel co-culture Day 7, `ICO` direct 3D Matrigel co-culture Day 7; `time_hours = 168`, normalized `t = 1.0`).
- **Independent Sample Units:** `n = 3` biological replicates per arm. Monoculture and co-culture replicates are unpaired; treat each outcome replicate as a separate observation with equal-weight sample means per population.
- **Separation Caveat:** Post-coculture separation is FACS (`tdTomato+` vs `tdTomato-`).

---

## 3. Full Panel & Transformation Rules

- **Source File:** `GSE264276_Count_QC-raw-count_tab.txt.gz` (Kallisto v0.46.1 `GRCm39` gene-level raw counts; SHA-256 `84a15a2969982d767cc4bb7f6ba39eca6da396a504f2e43a9891395e81ad6681`).
- **Transformation:** `log1p(CPM)` (`transform_log1p(raw, "counts")`), identical to `GSE168405` and `GSE359667`.
- **Full-Panel Requirement:** Every measured gene in the raw count table must appear in both `initial.tsv` and `outcome.tsv` with finite, nonnegative values; zero gene filtering or subsetting is permitted.

---

## 4. Exact Priors, Provenance & Model Configuration

All priors were built and calibrated strictly on external data (`CytoSig-expand`, `OmniPath`, `PROGENy`, `JuxtaSig`, `GSE129486`, and held-out `GSE318807`) with zero access to `GSE264276` (code revision: `acb91e1`):

| Artifact | Provenance | SHA-256 Digest |
| :--- | :--- | :--- |
| `cytosig_phase12_mouse.npz` | Modal T4 GPU (`ananimm052`) `modal_apps/calibrate_iterative_operator.py` on `CytoSig-expand` + `PROGENy` + `OmniPath` + `JuxtaSig` (Phase 12, 8 ligands, pruned 30-min `EFNA5`, `0.5` single-study confidence) + `GSE129486` (`basal_attenuation=0.017`) + held-out `GSE318807` (`juxtacrine_scale=0.75`) | `e07ea524ac7933f3b53e7ef4f9bed3e9f0730a0a441fad88878ae54c37afe8d4` |
| `omnipath_lr_mouse.tsv` | OmniPath `ligrecextra` (`organisms=10090`) | `3467267f233c06e557a47d9e7051b261b8fe74bd2e8de07c3f5fdb5c75e6fd5c` |
| `GSE264276_Count_QC-raw-count_tab.txt.gz` | NCBI GEO `GSE264276` raw Kallisto `GRCm39` counts (`35,667` rows -> `35,624` unique `gene_name` symbols via exact count summation of 40 duplicate symbols) | `84a15a2969982d767cc4bb7f6ba39eca6da396a504f2e43a9891395e81ad6681` |

- **Fixed Forecast Configuration (`benchmarks/frozen_replay.py`):**
  - `--dynamics-mode equilibrium_etd` (`integrator="etd2"`)
  - `--normalize-scale` (`True`)
  - `--steps 4`, `edge_aggregation="expressed_mean"`, `response_threshold=0.25`, `threshold_mode="soft"`, `seed=1729`
  - `step_scale = alpha_cal` (`3.32532477`, zero manual override)
- **Frozen Forecast Digest:** `8ff96bd729c2620cfe3d7ed41275f26d4239fed2abe84b02a7281b9160d6338c` (locked *before* scoring `outcome.tsv`, `outcome_sha256 = 9f204a4f70bbdc2866d0f766ef05fecac5bf7d06f7e09d052124176cff20390e`).

---

## 5. Decision Rule & Pre-Opening Gate

- **Primary Gate (`benchmarks/PROTOCOL.md`):** Candidate full-panel endpoint MAE must be **strictly lower** than every applicable control (`pooled`, `independent`, `direct`, `scale99`, `sender_permutation`) in **both** primary groups (`HSC` Day 7 and `ICO` Day 7).
- **Opening Status:** Authorized by user as an exploratory prospective benchmark in Phase 13 (`acb91e1`); full tamper-evident report saved to [benchmarks/reports/GSE264276.json](../benchmarks/reports/GSE264276.json) (`wins = 0/2`, `development_follow_up == False`).

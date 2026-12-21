# Prospective Study Pre-Registration: `GSE264276` (Metadata-Only)

> **Status:** `PRE-REGISTERED — OUTCOMES UNTOUCHED` (2026-12-21)
> **Strict Zero-Leakage Guarantee:** No expression matrix, count table, or outcome file from `GSE264276` has been downloaded, opened, or inspected. All study details below come exclusively from public NCBI GEO series/sample metadata and PMC11968293.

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

- **Source File (untouched):** `GSE264276_Count_QC-raw-count_tab.txt.gz` (Kallisto v0.46.1 `GRCm39` gene-level raw counts).
- **Transformation:** `log1p(CPM)` (`transform_log1p(raw, "counts")`), identical to `GSE168405` and `GSE359667`.
- **Full-Panel Requirement:** Every measured gene in the raw count table must appear in both `initial.tsv` and `outcome.tsv` with finite, nonnegative values; zero gene filtering or subsetting is permitted.

---

## 4. Exact Priors, Provenance & Model Configuration

All priors were built and calibrated strictly on external data (`CytoSig-expand`, `OmniPath`, `PROGENy`, `GSE129486`, and `GSE235637`) with zero access to `GSE264276`:

| Artifact | Provenance | SHA-256 Digest |
| :--- | :--- | :--- |
| `cytosig_juxt_cal_mouse.npz` | Modal T4 GPU (`ananimm052`) `modal_apps/calibrate_iterative_operator.py` on `CytoSig-expand` + `PROGENy` + `OmniPath` + `GSE129486` (`TNF`, 0–24h) + `GSE235637` (`JAG1`, 0–24h; fail-closed `juxtacrine_scale=0.0`) | `57b2137c61b02d93632eeb8a66239667c9b8d7adc62b32b4804994cb58dedffc` |
| `omnipath_lr_mouse.tsv` | OmniPath `ligrecextra` (`organisms=10090`) | `3467267f233c06e557a47d9e7051b261b8fe74bd2e8de07c3f5fdb5c75e6fd5c` |
| `contact_lr_mouse.tsv` | `benchmarks/build_contact_priors.py` (`plasma_membrane_transmembrane=True & secreted=False`, 271 mouse pairs) | `f13de4178148b14c4971aa2ccd0034c8fa20739c3eb6883b6e06e405c30f322b` |
| `GSE235637_counts.tsv.gz` | External immobilized `JAG1` time-series (`0h, 2h, 4h, 24h`, PMID `38574735`) | `4c4226b6b8e184a4022220d5e1b6058eed279e637e74c9f484b7cfd409975686` |

- **Fixed Forecast Configuration (`benchmarks/frozen_replay.py`):**
  - `--dynamics-mode equilibrium_etd` (`integrator="etd2"`)
  - `--normalize-scale` (`True`)
  - `--steps 4`, `edge_aggregation="expressed_mean"`, `response_threshold=0.25`, `threshold_mode="soft"`, `seed=1729`
  - `step_scale = alpha_cal` (`3.5270`, zero manual override)
- **Frozen Forecast Digest:** `PENDING` (to be recorded here *before* `outcome.tsv` is exposed to any scorer).

---

## 5. Decision Rule & Pre-Opening Gate

- **Primary Gate (`benchmarks/PROTOCOL.md`):** Candidate full-panel endpoint MAE must be **strictly lower** than every applicable control (`pooled`, `independent`, `direct`, `scale99`, `sender_permutation`) in **both** primary groups (`HSC` Day 7 and `ICO` Day 7).
- **Pre-Opening Hold:** Per `benchmarks/PROTOCOL.md`, do **not** download or score `GSE264276` outcomes until:
  1. A dedicated importer (`benchmarks/import_hsc_ico.py`) and `frozen_replay.py` study registration are implemented and reviewed.
  2. Either all 3 development studies achieve `development_follow_up == True` (solving the `scale99` baseline and experimental juxtacrine contact priors) OR the user explicitly authorizes opening `GSE264276` as an exploratory prospective benchmark.

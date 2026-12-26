# CellduoReplay

**Can a simulation predict what a lab will measure when two cell populations share an environment?**

CellduoReplay is a research project, mechanistic two-way cell-interaction simulator, and evaluation harness for exploring that question. The goal is to start with the recorded conditions of an experiment, predict how gene expression changes in each population, then compare those predictions with measurements held back from the simulation.

The current benchmarks cover baseline predictions, synthetic tests, and a zero-shot mechanistic + experimental cytokine-response operator (`PairwiseCytoSigOperator`) that scales from 2-population co-culture to $N$-cell spatial tissue graphs.

## Two-Way Cell-to-Cell Interaction (`PairwiseCytoSigOperator`)

`simulator/pairwise_cytosig.py` implements a symmetric, directed pairwise operator $m_{j \to i} = \phi(x_i, x_j)$ coupling OmniPath heterotypic-minus-autocrine ligand–receptor engagement to the experimental **CytoSig** cytokine-perturbation response matrix (43–51 cytokines, 20,591 profiles, strictly disjoint from the benchmark evaluation studies). `simulator/spatial_rollout.py` extends the same pairwise operator to $N$-cell 2D spatial graphs (permutation-invariant neighbor aggregation, matching the `mixed` / `clustered` / `separated` ring layouts in `simulator/lab.html`).

### Current benchmark status

**Phases 0–28 complete; CellduoReplay `v1.0.0` Bidirectional Immune–Target Co-Culture Simulator packaged and validated across 6 prospective studies (`8/8` Phase 28 pre-registered gates across `GSE215803` `4/4` and `GSE154040` `4/4`, following Phase 27's `8/9` + `2/2` Secondary PROGENy Superiority across `GSE255002` `4/4` and `GSE137824` `4/5`, and Phase 26's `10/11` across `GSE272885` `3/3` and `GSE205864` `7/8`; `97/97` simulator + `55/55` benchmark unit tests pass on Windows).**

- **V1 Domain Scope & Lab-Utility Benchmark (`benchmarks/lab_utility.py`):** Explicitly scoped v1 to **active Immune–Target co-cultures (`6h–72h`)** (T-cell / CAR-T / TCR-T + tumor/target; CLI/JSON emit an explicit scope warning when `--hours > 72`, with optional `--no-target-replenished` single-challenge clearance contraction) using Q1–Q4 Lab-Utility Decision Metrics (`sig_d = x_pred - x_cb_only`, 14-pathway PROGENy + 12-gene TCR effector attribution, Q3a donor ranking / Q3b `ΔΔx` contrast triage, bidirectional Q4 `two_way - one_way` feedback) with mandatory anti-blowup, true coupled stability (`max_rho_off < 1.0`, `max_Re_eig < 1.0` at both $t=0$ and $x(T)$), and exact `0.000e+00` non-T-cell zero-leak guardrails (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`, `GSE205864:DRG+B16`).
- **Phase 28 Bidirectional Two-Way Physics & Dual Prospective Sweep (`p28_twoway`, `autocrine_mode="delta_occ"`, decoupled `p28_fast_lig` [`c_fast=3.0, rate_mult=6.0`] + `p28_intra` [`c_intra=8.0, gamma_syn=3`], MHC-I `g_tgt` `floor=0.25`, `ICAM1` adhesion `0.25`, fail-closed `GSE201871` `checkpoint_scale=0.0`):** Calibrated strictly on external `GSE160311` + `GSE284664` + `GSE201871` (`benchmarks/phase28_frozen/phase28_calibration_manifest.json`), passed `GATE_28_3_PASS (6/6)` (lifting `GSE137824 Mel624 6h P@20 0.000 -> 0.350`, `PROG +0.339 -> +0.675`), then swept two brand-new untouched cross-species holdouts (`8/8` primary gates):
  - **`GSE215803` (Mouse `KPC3-OVA` `Epi/Mes` + `OT-I` T cells, `0h -> 6h & 24h`, `n=3`, `53,817` MGI genes):** **PASS `4/4` primary gates (vs `p27` `3/4`) + Secondary `6h` Early-Burst Superiority** (`Epi|6h`: `2w P@20 = 0.517 [139.0x]` vs `p27 0.450`, `1w = 0.000`, `swap = 0.350`, `perm = 0.000`, `Dir = 0.90`, `PROG = +0.556`; `Mes|6h/24h`: `PROG = +0.688 / +0.678`; `max_rho = 0.08965`).
  - **`GSE154040` (Human `D10` & `SK-MEL-147` melanoma `sgCTR/sgSTUB1` + primary T cells, `0h -> 4h & 8h`, `n=4` units/arm, `26,700` HGNC genes):** **PASS `4/4` primary gates** (`sgCTR 4h/8h`: `P@20 = 0.550 / 0.613 [73.4–81.8x]`, `Dir = 0.88–0.90`, `PROG = +0.584 / +0.516`, `swap = 0.075–0.100`, `1w/perm = 0.000`; `sgSTUB1 4h`: `P@20 = 0.613 [81.8x] > p27 0.550`; **Q3b `sgSTUB1 - sgCTR 8h`**: unlocked positive sensitization contrast `P@20 = 0.100 [13.4x], Dir = 0.725, PROG = +0.291, EFF_sign = 1.0` where `p27` was `-0.439`).
- **Phase 27 Dual Prospective Validation (`GSE255002` `4/4` & `GSE137824` `4/5`):** Validated `N=4` human donor `CD4+/CD8+` `DARIC33` ON/OFF/UTD + `MV4-11` AML (`CD8 ON P@20 = 0.350 [73.6x], PROG = +0.691`, `CD4 ON P@20 = 0.425 [89.4x], PROG = +0.776`, Q3a exact `4/4` donor ranking `eff_sp = +1.000`) and 2-sided `Mel624` + primary `NY-ESO-1` TCR T cells (`Tcell P@20 = 0.367 [51.3x], PROG = +0.648`).
- **Retired leads:** Pretrained `SpatialFormer` (`alpha=0, head_scale=0`), Phase 14–16 neural residuals, and `fix1b` NicheNet v2 ligand induction. See [ROADMAP.md](ROADMAP.md) and [USEFULFINDS.md](USEFULFINDS.md) for the full ledger.

## Quickstart: CellduoReplay v1 CLI & Python API

Install the package in editable mode (Python 3.11+, `numpy`, `scipy`):

```sh
pip install --no-build-isolation --no-deps -e .
```

Fetch public OmniPath L–R and PROGENy priors idempotently (with retry/backoff and SHA-256 verification), and optionally assemble a self-contained single-file bundle (`cellduoreplay_v1_{human,mouse}.npz`):

```sh
cellduoreplay fetch-priors --out-dir ./priors --species human
```

Run paired `two_way` / `one_way` / `cb_only` co-culture triage from a single-file v1 bundle (supports `.csv`, `.tsv`, and `.gz`, optional Q3 `ΔΔx` contrast via `--alt-target-csv`, `--alt-cognate`, or `--alt-checkpoint-blockade`, and `--no-target-replenished` for exploratory `> 72h` clearance contraction):

```sh
cellduoreplay triage \
  --bundle cellduoreplay_v1_human.npz \
  --effector-csv effector_profile.csv \
  --target-csv target_profile.csv \
  --transform log1p \
  --hours 24 \
  --alt-cognate 0.30 \
  --out-json triage_report.json
```

Or use the Python API directly for 2-cell pairs and $N$-cell spatial tissues (`cKDTree`-accelerated for $N > 512$):

```python
from pathlib import Path
from cellduoreplay import load_v1_operator
from simulator import EdgeContext, simulate_tissue

op, op_cb, priors = load_v1_operator(genes, Path("cellduoreplay_v1_human.npz"))
res = simulate_tissue(op, states, coords, labels, radius=1.5, steps=4, edge_context=edge_ctx)
```

Use the [frozen replay protocol](benchmarks/PROTOCOL.md#frozen-replay) for new
experiments. The [reports directory](benchmarks/reports/) contains archived control
reports for `GSE168405` and `GSE264477` plus the Phase 12 prospective candidate
report for `GSE264276`.

### Historical comparisons

These are previously reported results under the original controls. The old follow-up column has been retired.

| Study | Model / Ablation | Primary Wins | Old gate | Best / Worst Primary Delta vs. Control |
| :--- | :--- | :---: | :---: | :--- |
| `GSE264477` (mouse melanoma + CD8, 12h) | **`pairwise_cytosig` (`exchange`)** | **`4/4`** | **`yes`** | **`-0.0000516`** (melanoma OVA) / `-0.0000182` (CD8 WT) |
| `GSE264477` | `cytosig_first_receives` (CD8 only) | `2/4` | `no` | `-0.0000275` / `0.0000000` |
| `GSE264477` | `cytosig_second_receives` (melanoma only) | `2/4` | `no` | `-0.0000516` / `0.0000000` |
| `GSE168405` (human assembloid, 96h) | **`pairwise_cytosig` (`exchange`)** | **`2/2`** | **`yes`** | **`-0.0000396`** (stromal) / `-0.0000015` (epithelial) |
| `GSE168405` | `cytosig_first_receives` (epithelial only) | `1/2` | `no` | `-0.0000015` / `0.0000000` |
| `GSE168405` | `cytosig_second_receives` (stromal only) | `1/2` | `no` | `-0.0000396` / `0.0000000` |

### Phase 7–14: Contractive ETD2, Modal Calibration, `JuxtaSig`, & Neural Residual

`simulator/pairwise_cytosig.py` and `simulator/spatial_rollout.py` implement a contractive equilibrium-seeking ETD2 coupled ODE with scale-normalized L–R engagement, separate-channel juxtacrine signaling (`JuxtaSig` via `benchmarks/build_juxtacrine_signatures.py`), smooth compositional `basal_attenuation`, and optional pure-NumPy receiver-state-conditioned neural residuals (`modal_apps/train_neural_response.py`). All calibration parameters (`alpha_cal`, `basal_attenuation`, `juxtacrine_scale`, `neural_scale`) are fit strictly on external perturbation datasets (`GSE129486`, `GSE318807`, Tahoe-100M) with fail-closed validation gates on Modal (`ananimm052`).

### Reproduce `pairwise_cytosig`

```sh
python -B benchmarks/run_cytosig_replay.py \
  --study GSE264477 \
  --data-dir <path/to/GSE264477> \
  --prior-dir <path/to/priors> \
  --output GSE264477.pairwise_cytosig.scores.tsv

python -B benchmarks/compare_replay.py \
  --study GSE264477 \
  --candidate GSE264477.pairwise_cytosig.scores.tsv \
  --model pairwise_cytosig
```

See [ROADMAP.md](ROADMAP.md) for the full Experiment Ledger (including OmniPath-only `pairwise_lr`, Modal GPU `SpatialFormer`, and hybrid ablations).

## Run in Google Colab or Kaggle

Open a Colab link and choose **Run all**. For Kaggle, download the notebook from GitHub, import the `.ipynb` in a notebook session, and enable Internet.

| Notebook | Colab | Output |
|---|---|---|
| [02 · Co-culture controls](notebooks/02_coculture_controls.ipynb) | [Open in Colab](https://colab.research.google.com/github/nminusonee/CellduoReplay/blob/main/notebooks/02_coculture_controls.ipynb) | CSV and chart for three numerical models |
| [03 · Runtime check](notebooks/03_runtime_check.ipynb) | [Open in Colab](https://colab.research.google.com/github/nminusonee/CellduoReplay/blob/main/notebooks/03_runtime_check.ipynb) | GPU and public configuration diagnostics in JSON |

## Run the synthetic simulator

Download [lab.html](simulator/lab.html) using GitHub’s **Download raw file** button and open it in a browser. The example runs immediately, entirely offline. No account, GPU, server, or package installation is needed.

1. Edit the two starting values and the fraction each receives from the other.
2. Add or remove phases. Each phase sets a duration, a target for each value, and the fraction of the remaining distance to move per step.
3. Select **Run simulation**. Drag the slider to inspect any step. Dashed lines show the same schedule with exchange disabled.
4. Export the trajectory as CSV or save the environment as JSON. Drag a saved file onto the import area to reproduce the run. See [example.json](simulator/example.json).

Each population is represented by one dimensionless number. Targets are external inputs to a toy equation and are unrelated to held-out measurements. The output is synthetic and cannot be used as a biological prediction or a benchmark submission.

### Explore distance in the dish

Choose **Spatial layout** in the same file to compare three arrangements of 63 points per group on the same six rings. Pick any point or move the position slider to inspect its nearest neighbor from the other group, and export the layout as CSV.

## Explore the project

- [Project overview](docs/PROJECT.md) explains what a replay should show.
- [Benchmark protocol](benchmarks/PROTOCOL.md) describes the public GEO datasets (`GSE168405`, `GSE264477`, `GSE359667`, `GSE264276`) and evaluation rules.
- [Model reference](docs/model_reference.md) documents CellGemma input/output formatting notes.

Compare saved predictions against the best control in each group offline with:

```sh
python -B benchmarks/compare_replay.py
```

Run the local unit tests from the repository root:

```sh
python -B -m unittest discover -s benchmarks  # 55/55 pass on Windows (1 Linux bwrap test skipped)
python -B -m unittest discover -s simulator   # 97/97 pass (requires Node.js for test_lab.py)
```

## Earlier CellGemma Stress-Test & Diagnostics

The earlier single-agent Tahoe-100M, K562 CRISPR, and heuristic tumor–T-cell stress tests (and their zero-GPU reproducible failure-mode audit) have been moved to a dedicated standalone repository:

- **[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)**

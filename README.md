# Cell Replay Lab

**Can a simulation predict what a lab will measure when two cell populations share an environment?**

Cell Replay Lab is a research project and evaluation harness for exploring that question. The goal is to start with the recorded conditions of an experiment, predict how gene expression changes in each population, then compare those predictions with measurements held back from the simulation.

The current benchmarks cover baseline predictions, synthetic tests, and a zero-shot mechanistic + experimental cytokine-response operator (`PairwiseCytoSigOperator`) that scales from 2-population co-culture to $N$-cell spatial tissue graphs.

## Two-Way Cell-to-Cell Interaction (`PairwiseCytoSigOperator`)

`simulator/pairwise_cytosig.py` implements a symmetric, directed pairwise operator $m_{j \to i} = \phi(x_i, x_j)$ coupling OmniPath heterotypic-minus-autocrine ligand–receptor engagement to the experimental **CytoSig** cytokine-perturbation response matrix (43–51 cytokines, 20,591 profiles, strictly disjoint from all four benchmark studies). `simulator/spatial_rollout.py` extends the same pairwise operator to $N$-cell 2D spatial graphs (permutation-invariant neighbor aggregation, matching the `mixed` / `clustered` / `separated` ring layouts in `simulator/lab.html`).

### Current benchmark status

**Phases 0–27 complete; v1 Immune–Target Co-Culture Simulator (`cellreplay` 1.0.0) packaged and double-validated (`8/9` Phase 27 pre-registered prospective gates + `2/2` Secondary PROGENy Superiority PASS across `GSE255002` `4/4` and `GSE137824` `4/5`, following Phase 26's `10/11` across `GSE272885` `3/3` and `GSE205864` `7/8`; `86/86` simulator + `55/55` benchmark unit tests pass on Windows).**

- **V1 Domain Scope & Lab-Utility Benchmark (`benchmarks/lab_utility.py`):** Explicitly scoped v1 to **acute Immune–Target co-cultures** (`6h–72h` T-cell / CAR-T / TCR-T + tumor/target) using Q1–Q4 Lab-Utility Decision Metrics (target-gene triage on `sig_d = x_pred - x_cb_only`, independent 14-pathway PROGENy + 12-gene TCR effector attribution, Q3a donor ranking / Q3b `ΔΔx` contrast triage, Q4 `two_way - one_way` feedback lift) with mandatory anti-blowup, true coupled stability (`max_rho_off < 1.0`, `max_Re_eig < 1.0` at both $t=0$ and $x(T)$), and `< 1e-12` non-T-cell zero-leak guardrails (`GSE168405`, `GSE359667`, `GSE264276`, `GSE307755`, `GSE205864:DRG+B16`).
- **Phase 27 Calibration & Dual Prospective Validation (`p27_tcr_intracellular`, `c_syn=10.0, gamma_syn=3`, floor-protected MHC-I `g_tgt` `floor=0.25`):** Calibrated strictly on MACS-sorted external `GSE284664` (`N=4` donors) via minimax donor-arm `full_mae_ratio` (`0.9824`), then locked with SHA-256 Stage-A manifests before single-shot Stage-B reveals on two brand-new untouched holdouts:
  - **`GSE255002` (Human `N=4` donors sorted `CD4+/CD8+` `DARIC33` ON/OFF/UTD + `MV4-11` AML, `24h` primary & `168h` exploratory):** **PASS `4/4` primary gates + Secondary PROGENy Superiority (`+0.691` vs `+0.198`)** (`CD8 ON`: `P@20 = 0.350 [73.6x]`, `Dir = 0.85`, `AUPRC = 0.084`, `PROG = +0.691`, `COMB = +0.733`, `t500_d = -0.1532`, `ratio = 0.9922`; `CD4 ON`: `P@20 = 0.425 [89.4x]`, `PROG = +0.776`, `COMB = +0.806`; Q3b `ON-OFF PROG = +0.582`; Q3a CD8 donor ranking `eff_sp = +1.000` [4/4]; `168h` chronic stimulation cleanly defines the acute `<= 72h` validity boundary).
  - **`GSE137824` (Human 2-sided `Mel624` melanoma + primary `NY-ESO-1` TCR T cells, NCI Restifo Lab, `0hr -> 6hr`, `n=3`):** **PASS `4/5` primary gates + Secondary PROGENy Superiority (`+0.648` vs `+0.351`)** (`NY-ESO-1 Tcell`: `P@20 = 0.367 [51.3x]`, `Dir = 0.93`, `PROG = +0.648`, `COMB = +0.657`, `t500_d = -0.0418`, `ratio = 0.9942`; `Mel624` `two_way PROG = +0.352 > one_way +0.298`; `max_rho_off = 0.00054`).
- **Retired leads:** Pretrained `SpatialFormer` (`alpha=0, head_scale=0`), Phase 14–16 neural residuals, and `fix1b` NicheNet v2 ligand induction. See [ROADMAP.md](ROADMAP.md) and [USEFULFINDS.md](USEFULFINDS.md) for the full ledger and Phase 28 direction.

## Quickstart: CellReplay v1 CLI & Python API

Install the package in editable mode (Python 3.11+, `numpy`, `scipy`):

```sh
pip install --no-build-isolation --no-deps -e .
```

Fetch public OmniPath L–R and PROGENy priors idempotently (with retry/backoff and SHA-256 verification), and optionally assemble a self-contained single-file bundle (`cellreplay_v1_{human,mouse}.npz`):

```sh
cellreplay fetch-priors --out-dir ./priors --species human
```

Run paired `two_way` / `one_way` / `cb_only` co-culture triage from a single-file v1 bundle (supports `.csv`, `.tsv`, and `.gz`, plus optional Q3 `ΔΔx` contrast via `--alt-target-csv` or `--alt-cognate`):

```sh
cellreplay triage \
  --bundle cellreplay_v1_human.npz \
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
from cellreplay import load_v1_operator
from simulator import EdgeContext, simulate_tissue

op, op_cb, priors = load_v1_operator(genes, Path("cellreplay_v1_human.npz"))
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
| [02 · Co-culture controls](notebooks/02_coculture_controls.ipynb) | [Open in Colab](https://colab.research.google.com/github/nminusonee/cellgemma-experiments/blob/main/notebooks/02_coculture_controls.ipynb) | CSV and chart for three numerical models |
| [03 · Runtime check](notebooks/03_runtime_check.ipynb) | [Open in Colab](https://colab.research.google.com/github/nminusonee/cellgemma-experiments/blob/main/notebooks/03_runtime_check.ipynb) | GPU and public configuration diagnostics in JSON |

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
python -B -m unittest discover -s simulator   # 86/86 pass (requires Node.js for test_lab.py)
```

## Earlier CellGemma Stress-Test & Diagnostics

The earlier single-agent Tahoe-100M, K562 CRISPR, and heuristic tumor–T-cell stress tests (and their zero-GPU reproducible failure-mode audit) have been moved to a dedicated standalone repository:

- **[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)**

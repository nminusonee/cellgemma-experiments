# Cell Replay Lab

**Can a simulation predict what a lab will measure when two cell populations share an environment?**

Cell Replay Lab is a research project and evaluation harness for exploring that question. The goal is to start with the recorded conditions of an experiment, predict how gene expression changes in each population, then compare those predictions with measurements held back from the simulation.

The current benchmarks cover baseline predictions, synthetic tests, and a zero-shot mechanistic + experimental cytokine-response operator (`PairwiseCytoSigOperator`) that scales from 2-population co-culture to $N$-cell spatial tissue graphs.

## Two-Way Cell-to-Cell Interaction (`PairwiseCytoSigOperator`)

`simulator/pairwise_cytosig.py` implements a symmetric, directed pairwise operator $m_{j \to i} = \phi(x_i, x_j)$ coupling OmniPath heterotypic-minus-autocrine ligand–receptor engagement to the experimental **CytoSig** cytokine-perturbation response matrix (43 cytokines, 20,591 profiles, strictly disjoint from both benchmark studies). `simulator/spatial_rollout.py` extends the same pairwise operator to $N$-cell 2D spatial graphs (permutation-invariant neighbor aggregation, matching the `mixed` / `clustered` / `separated` ring layouts in `simulator/lab.html`).

### Current benchmark status

**Phase 10 experimental `JuxtaSig` & compositional `basal_attenuation` audit is complete (`development_follow_up == False`).** `benchmarks/build_juxtacrine_signatures.py` builds a 35,440-gene $\times$ 6-ligand experimental juxtacrine perturbation matrix (`JAG1`, `DLL4`, `CD274`, `PDCD1LG2`, `ICOSLG`, `CD80`) from 9 public immobilized-ligand GEO RNA-seq contrasts (`GSE318807` strictly held out), and `simulator/pairwise_cytosig.py` adds signaling-load-dependent compositional `basal_attenuation` calibrated on external `GSE129486`. On Modal Tesla T4 (`ananimm052`), both mouse (`23,327` genes) and human (`23,247` genes) bundles passed all three fail-closed external gates: paracrine `GSE129486` (`R^2 = +0.1268/+0.1293`), compositional `basal_attenuation = 0.017` (`0.227505 < 0.229896`), and cross-study `juxtacrine_scale = 0.75` (`GSE318807` `DLL4` `24h` held-out `NT3` `0.162113 < 0.164463`, `r = +0.393`, active 261 Notch targets `r = +0.711`). In tamper-evident frozen replays (`archive_match == True` on `GSE264477`/`GSE168405`), full-gate wins rose to `3/10` (`4/10` vs `scale99`, `5/10` vs `sender_permutation`, `9/10` vs `independent`) while shrinking remaining `scale99` gaps by 5x–50x (`development_follow_up == False`). The 4th prospective study (**`GSE264276`**, mouse primary HSC + `tdTomato+` ICO direct 3D Matrigel co-culture) remains pre-registered metadata-only in [docs/PREREGISTRATION_GSE264276.md](docs/PREREGISTRATION_GSE264276.md) with outcomes untouched.

Use the [frozen replay protocol](benchmarks/PROTOCOL.md#frozen-replay) for new
experiments. The [control reports](benchmarks/reports/) record all sample
metrics, aggregate errors and input hashes for both available studies.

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

### Phase 7–8: Contractive ETD2, Modal Calibration & Frozen-Replay Audit

`simulator/pairwise_cytosig.py` and `simulator/spatial_rollout.py` implement a contractive equilibrium-seeking ETD2 coupled ODE with scale-normalized L–R engagement, paired with the Option B Modal GPU external-calibration bundle (`modal_apps/calibrate_iterative_operator.py`: 51 cytokines, ~7.6k genes with 5-fold uncertainty gating, calibrated against external `GSE129486` time-series). Under historical uncoupled controls (`benchmarks/benchmark_iterative_rollout.py`), the exploratory damped bundle scored `14/14` (`n_steps = 2..32` step-count invariant; verified in `simulator/test_iterative_stability.py`), while the zero-override calibrated bundle (`etd2_cal_zero_override`) scored `9/10` vs historical controls and **`2/10` vs `scale99`** (`7/10` vs `sender_permutation`, `development_follow_up == False`) in `benchmarks/frozen_replay.py` (`--calibrated-npz` + `--dynamics-mode equilibrium_etd`). Pure juxtacrine contact priors built via `benchmarks/build_contact_priors.py` await external amplitude calibration before re-testing `direct - transwell` contrasts.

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
- [Benchmark protocol](benchmarks/PROTOCOL.md) describes the public GEO datasets (`GSE168405`, `GSE243039`, `GSE264477`) and evaluation rules.
- [Model reference](docs/model_reference.md) documents CellGemma input/output formatting notes.

Compare saved predictions against the best control in each group offline with:

```sh
python -B benchmarks/compare_replay.py
```

Run the local unit tests from the repository root:

```sh
python -B -m unittest discover -s benchmarks
python -B -m unittest discover -s simulator  # requires Node.js to test the embedded JS
```

## Earlier CellGemma Stress-Test & Diagnostics

The earlier single-agent Tahoe-100M, K562 CRISPR, and heuristic tumor–T-cell stress tests (and their zero-GPU reproducible failure-mode audit) have been moved to a dedicated standalone repository:

- **[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)**

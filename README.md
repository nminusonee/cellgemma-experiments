# Cell Replay Lab

**Can a simulation predict what a lab will measure when two cell populations share an environment?**

Cell Replay Lab is a research project and evaluation harness for exploring that question. The goal is to start with the recorded conditions of an experiment, predict how gene expression changes in each population, then compare those predictions with measurements held back from the simulation.

The current benchmarks cover baseline predictions, synthetic tests, and a zero-shot mechanistic + experimental cytokine-response operator (`PairwiseCytoSigOperator`) that scales from 2-population co-culture to $N$-cell spatial tissue graphs.

## Two-Way Cell-to-Cell Interaction (`PairwiseCytoSigOperator`)

`simulator/pairwise_cytosig.py` implements a symmetric, directed pairwise operator $m_{j \to i} = \phi(x_i, x_j)$ coupling OmniPath heterotypic-minus-autocrine ligand–receptor engagement to the experimental **CytoSig** cytokine-perturbation response matrix (43–51 cytokines, 20,591 profiles, strictly disjoint from all four benchmark studies). `simulator/spatial_rollout.py` extends the same pairwise operator to $N$-cell 2D spatial graphs (permutation-invariant neighbor aggregation, matching the `mixed` / `clustered` / `separated` ring layouts in `simulator/lab.html`).

### Current benchmark status

**Phase 13 exploratory prospective evaluation of `GSE264276` and Phase 14a neural-residual pipeline validation are complete (`development_follow_up == False`).** Using the locked Phase 12 mouse bundle (`cytosig_phase12_mouse.npz`, `e07ea524...`, `--dynamics-mode equilibrium_etd --normalize-scale`), forecasts for `GSE264276` (mouse primary `HSC` + `ICO` 3D Matrigel direct co-culture, Day 7 / `168h`, `35,624` genes) were frozen (`FROZEN_BUNDLE_SHA256 = 8ff96bd7...`) and scored in [benchmarks/reports/GSE264276.json](benchmarks/reports/GSE264276.json) (see [docs/PREREGISTRATION_GSE264276.md](docs/PREREGISTRATION_GSE264276.md)). `candidate` scored `0/2` full-gate wins (`2/2` vs `independent`/`pooled`, `1/2` vs `scale99` on `HSC`, `1/2` vs `sender_permutation` on `ICO`), with the `direct` `(own + partner)/2` mixture control beating `independent` by `-0.0548` (`-0.0536` vs `candidate`) on FACS-sorted `tdTomato-` `HSC` (confirming the pre-registered FACS separation caveat). Across all 4 studies (`12` primary groups), Phase 12 `etd2` holds **`8/12` vs `scale99`**, `6/12` vs `sender_permutation`, `11/12` vs `independent`, and `3/12` full-gate wins (`development_follow_up == False`). Phase 14a added pure-NumPy receiver-state-conditioned neural residual support to `simulator/pairwise_cytosig.py` and verified Tahoe-100M encoder pretraining on Modal `T4` (fail-closed `neural_scale = 0.0` pending real paired cytokine perturbation corpora in Phase 14b).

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
python -B -m unittest discover -s benchmarks  # 26/27 pass on Windows (test_isolated_freeze requires Linux sh)
python -B -m unittest discover -s simulator   # requires Node.js to test the embedded JS
```

## Earlier CellGemma Stress-Test & Diagnostics

The earlier single-agent Tahoe-100M, K562 CRISPR, and heuristic tumor–T-cell stress tests (and their zero-GPU reproducible failure-mode audit) have been moved to a dedicated standalone repository:

- **[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)**

# Cell Replay Lab

**Can a simulation predict what a lab will measure when two cell populations share an environment?**

Cell Replay Lab is a research project and evaluation harness for exploring that question. The goal is to start with the recorded conditions of an experiment, predict how gene expression changes in each population, then compare those predictions with measurements held back from the simulation.

The current benchmarks cover baseline predictions, synthetic tests, and a zero-shot mechanistic + experimental cytokine-response operator (`PairwiseCytoSigOperator`) that scales from 2-population co-culture to $N$-cell spatial tissue graphs.

## Two-Way Cell-to-Cell Interaction (`PairwiseCytoSigOperator`)

`simulator/pairwise_cytosig.py` implements a symmetric, directed pairwise operator $m_{j \to i} = \phi(x_i, x_j)$ coupling OmniPath heterotypic-minus-autocrine ligand–receptor engagement to the experimental **CytoSig** cytokine-perturbation response matrix (43–51 cytokines, 20,591 profiles, strictly disjoint from all four benchmark studies). `simulator/spatial_rollout.py` extends the same pairwise operator to $N$-cell 2D spatial graphs (permutation-invariant neighbor aggregation, matching the `mixed` / `clustered` / `separated` ring layouts in `simulator/lab.html`).

### Current benchmark status

**Phases 0–25 complete; audit & cleanup pass complete (`0` valid `GO (prospective)` verdicts across all tested benchmarks).**

- **4-study frozen-replay development benchmarks (`GSE264477`, `GSE168405`, `GSE359667`, `GSE264276`):** `development_follow_up == False` on all 4 studies (`archive_match == True` on archived controls). 1st-order `PairwiseCytoSigOperator` shows genuine zero-shot directional signal on activated immune axes (`GSE264477` melanoma OVA, `GSE185214` GBO + CAR-T `9/10` / `5/5` patients vs non-cognate `CD19` `partner_swap` and `10/10` `top500` vs matched `basal_attenuation`), whereas >99% of full-panel MAE gains over `independent`/`scale99` come from uniform compositional shrinkage (`basal_attenuation = 0.017`, effectively `0.9893 * x_0`).
- **Prospective reciprocal-feedback holdouts (`GSE135382`, `GSE200084`, `GSE185214`, `GSE307755`, `GSE255888`):** None has passed a clean prospective `GO` gate yet (`GSE307755`'s initial `GO` was retracted due to an arithmetic-mean `CD3D` hepatocyte leak and a `log2(RPKM)` transform bug; `GSE255888` `p25c`'s apparent `4/4` `2>1` win was driven by `fix1b` degrading its own `one_way` baseline). Strict geometric-mean lineage/synapse gating (`CD3D/E/G/247`, `B2M/ICAM1`) is now enforced in `simulator/pairwise_cytosig.py` (`69/69` simulator unit tests pass).
- **Retired leads:** Pretrained `SpatialFormer` (`alpha=0, head_scale=0`), Phase 14–16 neural residuals, and `fix1b` NicheNet v2 ligand induction (non-contractive `rho = 1.76 > 1.0` on `GSE307755`; suppresses IFNγ ISGs on `GSE185214`/`GSE255888`).
- **Active path forward (Phase 26):** Properly re-calibrate the geometric-mean-gated cognate effector-synapse channel (`p25a_synapse_only`, without `fix1b`) on a sorted external T-cell co-culture where `g_eff_geom >= 0.50` (replacing the invalidated `GSE223987` calibration where `g_eff_geom == 0.0`). See [ROADMAP.md](ROADMAP.md) and [USEFULFINDS.md](USEFULFINDS.md) for the full audit trail.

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
python -B -m unittest discover -s benchmarks  # 30/31 pass on Windows (test_isolated_freeze requires Linux sh)
python -B -m unittest discover -s simulator   # 69/69 pass (requires Node.js for test_lab.py)
```

## Earlier CellGemma Stress-Test & Diagnostics

The earlier single-agent Tahoe-100M, K562 CRISPR, and heuristic tumor–T-cell stress tests (and their zero-GPU reproducible failure-mode audit) have been moved to a dedicated standalone repository:

- **[nminusonee/cellgemma-diagnostics](https://github.com/nminusonee/cellgemma-diagnostics)**

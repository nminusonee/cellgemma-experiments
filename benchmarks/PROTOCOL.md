# Development benchmarks

See [Frozen replay](#frozen-replay) for the current gate.

## Historical controls, 19 December 2026

Freeze before scoring. Prior persistence results are public. These studies are
development data with unknown training overlap. No fitting or parameter selection.
Use the existing importers, log1p RPKM for mouse, log1p CPM for human. Require every
initial gene at every endpoint. Any missing sample, gene or nonfinite value
invalidates the comparison. Record per-sample errors and equal-weight sample
means per population, arm and time. Patients receive equal weight. Treat mouse
replicates as separate observations with unknown pairing. WT and OVA share CD8
inputs. Six hours is secondary. Primary endpoints are 12 and 96 hours.

Compare pooled persistence, patient-specific persistence where available,
independent relaxation toward each population's initial gene-wise median,
a direct endpoint midpoint of the two initial population means, and symmetric
exchange with each direction removed in turn. Use patient-specific starts for
human dynamics. For mouse use arm means. Normalize elapsed time by the primary
horizon. Use unit rates and exact linear solutions. Independent relaxation
retains exp(-t) of deviation from the median. Exchange uses the exact solution
in synthetic.py. These are numerical controls with arbitrary time scale.
External conditions are indexed by arm only. There is no calibrated medium effect.

Primary metric is full-panel endpoint MAE, equivalent to MAE of changes
relative to a common initial profile. Secondary metrics use changes relative
to each sample's corresponding start, with exact three-way sign agreement
and tie-averaged Spearman (undefined for constant vectors). Report sample
range as descriptive variability. With two mouse samples or three human
donors per group, reserve inference for independent confirmation. Flag a
method for follow-up only if primary MAE is strictly lower than every
uncoupled control in each population and arm. Assay-level acceptance
thresholds require independent reproducibility estimates.

## Reproduction

Use Python 3.12+ and Linux Bubblewrap with the system Python under /usr.
After the import steps in [the replay notes](../docs/AUDIT_AND_REPLAY.md),
run from the repository root. The freeze process sees the system runtime,
three scripts, the sample sheet and the initial matrix. The full design includes
sample counts, which the numerical controls ignore. Strip outcome-derived
metadata before exposing a design to learned models.

```sh
sh benchmarks/freeze_controls.sh tcell/initial.tsv benchmarks/GSE264477.samples.tsv RPKM > mouse.json
sh benchmarks/freeze_controls.sh endo/initial.tsv endo/samples.tsv counts > human.json
python -B benchmarks/score_controls.py mouse.json benchmarks/GSE264477.samples.tsv tcell/outcome.tsv > mouse.tsv
python -B benchmarks/score_controls.py human.json endo/samples.tsv endo/outcome.tsv > human.tsv
diff benchmarks/GSE264477.controls.tsv mouse.tsv
diff benchmarks/GSE168405.controls.tsv human.tsv
```

## Results

Prediction SHA-256 values from Python 3.14.10 were
`b77ddda0f2644865e154381c721cb6073c33c0f27105aded406ed675b75f4a62` (mouse)
and `7bc3d7a4878ea86b2500d8907dff9d342a936b55f2b5b749e882954829a5a402` (human).
All 138 sample-method scores covered the entire panel. All 22 pooled errors
reproduced the archived values. The first receiving population is CD8 for
mouse and epithelium for human. Each single-direction ablation fixes the
other population at baseline. The two mouse replicates make their median
equal to their mean, so independent relaxation duplicates persistence there.

| Primary group | Pooled | Patient | Independent | Midpoint | Exchange |
|---|---:|---:|---:|---:|---:|
| WT CD8 | .10691 | — | .10691 | .16904 | .15413 |
| OVA CD8 | .10795 | — | .10795 | .17166 | .15659 |
| WT melanoma | .08109 | — | .08109 | .14886 | .13240 |
| OVA melanoma | .10032 | — | .10032 | .16216 | .14650 |
| Epithelium | .49950 | .48725 | .46679 | .54051 | .52433 |
| Stroma | .48380 | .47435 | .45530 | .55589 | .53612 |

Simple exchange increases MAE in all six primary groups. This comparison
tests a particular mixing rule. CellGemma inference remains pending.

## Compare a replay with the archived controls

Run these from the repository root. Only the Python standard library and
checked-in score files are needed. No model weights or raw matrices are read.

```sh
python -B benchmarks/compare_replay.py
python -B benchmarks/compare_replay.py --model first_receives
python -B benchmarks/compare_replay.py --model second_receives
```

Each command validates all 138 control rows against the sample IDs, group
labels, panel sizes and pooled errors in the two persistence reports.
It writes group means and sample ranges as TSV on stdout. The summary on
stderr counts only primary groups. A negative delta means lower mean MAE
than the best of pooled, patient (where available), independent and direct.
Tied controls are listed together. Both one-way variants and full exchange
improved **0 of 6** primary groups each. These are descriptive comparisons
of the saved controls. They do not measure CellGemma performance.

For an independently scored candidate, supply one study at a time.

```sh
python -B benchmarks/compare_replay.py --study GSE264477 --model trial --candidate trial.tsv
```

Use a tab-separated header with the columns below. Include one row for every
outcome, even secondary times. For a format example, see the rows labelled
`exchange` in [the mouse scores](GSE264477.controls.tsv).

- Copy `population`, `arm`, `hours`, `sample` and `genes` from the matching reference row.
- Set `model` to the supplied name. Use the same name on every row.
- Supply finite, nonnegative `mae` in the study's log1p units at the scorer's
  precision of up to eight decimal places. Additional columns are ignored.

Invalid files exit with an error before any table is printed. A valid comparison
exits successfully even if the candidate loses. This interface cannot award follow-up. Score files alone cannot prove that a
candidate used the correct gene identities or kept outcomes hidden. Preserve
the frozen predictions and verify the full panel separately.

## Frozen replay

Use Python 3.12+, NumPy and SciPy. Separate prediction and scoring. Run
prediction with the outcome file inaccessible. The forecast command reads
only the initial matrix, the sample design and optional external priors.
It ignores cell counts in the design. Freeze outputs outside git.

```sh
python benchmarks/frozen_replay.py --study GSE264477 \
  --initial tcell/initial.tsv --sheet benchmarks/GSE264477.samples.tsv \
  --bundle /tmp/mouse.npz > /tmp/mouse.sha256
```

This example runs controls only. Add both `--centroid PATH` and `--lr PATH`
for a candidate. Use the same files as the historical CytoSig runner.
The centroid header contains cytokine names only. Each data row begins
with a gene. The LR table uses source_genesymbol and target_genesymbol.
Use the imported samples.tsv for GSE168405 and GSE359667. PDAC uses counts
and log1p CPM. Its 24 h endpoint and monoculture baseline are importer
assumptions pending source verification.

Record the digest independently before exposing outcomes. Preserve the NPZ
(float64 forecasts, genes, sample IDs, input and code hashes, configuration),
the exact source files, runtime versions and launch command. A hash detects
changes against a trusted pin. It cannot prove when predictions were made.
Publish the pin in a dated registration and store large files externally.

```sh
python benchmarks/compare_replay.py --bundle /tmp/mouse.npz \
  --sha256 "$(cat /tmp/mouse.sha256)" --outcome tcell/outcome.tsv > /tmp/mouse.json
```

The scorer recomputes MAE from all genes, verifies the outcome digest and
uncoupled scores where archived, and reports per-sample direction agreement,
Spearman correlation of changes and MAE and direction on the 500 largest
observed changes. The latter are descriptive only. Undefined correlations
are null. Paired differences compare models on the same sample. Their
range and leave-one-out means describe sensitivity to individual samples.
Mouse replicate independence is unknown. Do not treat genes as replicates.

### Development decision

Freeze four steps, expressed_mean, step scale 0.25, response threshold 0.25
and seed 1729. A candidate must strictly beat every applicable comparator in
each primary group at 12, 96 or 24 h. Controls-only runs cannot pass.

* Retain pooled, patient where applicable, independent and direct midpoint.
  Add scale99, exactly 0.99 times independent in log space. This was a
  post hoc challenge on development data. It beat the old controls in
  six of six groups. See [human](reports/GSE168405.json) and
  [mouse](reports/GSE264477.json) for the exact controls-only runs.
* Rotate sender donors for human samples and swap WT/OVA melanoma senders
  for CD8. Keep the receiver fixed. Shared CD8 and shared PDAC partners
  have no eligible swap. Separately permute sender gene indices with a
  fixed seed on every message as a negative control.
* PDAC must also beat a zero direct-minus-transwell contrast in full-panel
  MAE for each population. Supply `--contact PATH` with tab-separated
  ligand, receptor and source columns for externally documented contact-only
  pairs. The transwell operator excludes these pairs, retaining other edges.
  Without annotations both arms share a forecast and fail the contrast.
  No real contact list is bundled. Do not choose edges using outcomes.

The JSON development_follow_up field is study-specific. Require all three
studies before advancing. The fourth study must be untouched. Before opening
its outcomes, register the accession, design, exclusions, primary endpoints,
full panel, independent sample units, exact priors and their provenance,
code revision and frozen forecast digest. Keep the settings and decision rule
above fixed. A new design requires a reviewed importer and controls before
scoring. None of the three development runs qualifies as prospective evidence.

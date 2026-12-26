# CellduoReplay: Replaying two-way cell–cell experiments

Can a simulation predict what a lab measured when two cell populations shared an environment?

CellduoReplay is a framework for describing a paired co-culture experiment once and seeing predicted and measured transcriptional responses side by side. A researcher should be able to tell where the simulation agrees with the experiment, where it misses, and which measurements it cannot predict.

## What a replay should show

- **Starting conditions.** What was known about each population and its environment at the start.
- **Predictions.** What the simulator expects for each population at the times the lab took measurements.
- **Comparison.** The measured values alongside the predictions, with missing observations marked explicitly.

The simulator should record its predictions before it sees the measured outcomes. A useful first test is whether it predicts change more accurately than simply carrying the starting values forward. Agreement alone cannot establish why the cells changed.

## Current scope

The [CellGemma diagnostics report](https://github.com/nminusonee/cellgemma-diagnostics) documents the earlier CellGemma stress-test experiments and failure modes. Reproducing held-out lab measurements across interacting cell populations remains a research goal. The initial focus is gene expression. Other lab readouts need their own validation.

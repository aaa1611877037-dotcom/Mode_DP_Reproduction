# MODE-DP reproduction status

Updated: 2026-11-17

## Scope

This repository reproduces the two stages of the MODE-DP paper on the
six-class NEU-CLS steel-surface-defect dataset.  The dataset is split at a
6:2:2 train/validation/test ratio (1,080/360/360 images) with bicubic resize
to 299x299, grayscale-to-three-channel conversion, and horizontal-flip plus
rotation augmentation during training.

The dataset and all generated weights are intentionally excluded from Git.
Experiment metadata and aggregate results remain under `experiments/`.

## Completed baseline experiments

Three independent seeds (42, 52, 62) were run for the baseline models.

| Model | Test accuracy by seed (%) | Mean test accuracy (%) |
| --- | --- | --- |
| ResNet-50 | 95.56, 96.39, 96.11 | 96.02 |
| MobileNetV3 | 98.33, 98.61, 98.06 | 98.33 |
| DenseNet-121 | 98.33, 97.50, 98.06 | 97.96 |

The historical `DynamicResNet50` D-DNN experiment was rerun with a distinct
training seed per deepening round.  Its test accuracies were 93.89%, 95.83%,
and 95.83% (mean 95.19%).  This is retained as a legacy comparison only: its
ResNet-50 backbone and fixed two-layer/64-channel added blocks do not match
the paper's randomly configured residual blocks.

## Paper-aligned automatic deepening

New files `models/paper_mode_dp.py`, `algorithms/paper_deepening.py`, and
`run_paper_mode_dp.py` implement an isolated paper-aligned deepening path.
It uses the paper's stated settings:

- ten random candidates per deepening round;
- 4--12 residual layers and 8--64 filters per added block;
- SGD learning rate 0.001;
- stop a candidate after five validation epochs without improvement;
- stop the architecture search after two successive rounds without an
  improvement.

The paper does not disclose the full initial DNN topology.  The implementation
therefore records an explicit assumption: four initial residual blocks, each
with four residual layers and 32 channels; their downsampling flags are
`False, True, True, True`.

For seed 42, the initial network early-stopped after 24 epochs at 90.83%
validation accuracy.  Automatic deepening evaluated 70 candidates across
seven rounds, accepted four added blocks, and stopped after two non-improving
rounds.  The selected eight-block model achieved 98.06% validation accuracy
and has 1,581,941 parameters.  Full per-candidate histories and selected
architectures are in:

`experiments/paper_mode_dp/seed_42/results/deepening_summary.json`.

## Not yet completed

- Test-set evaluation and FLOPs measurement for the paper-aligned seed-42
  final DNN.
- MODE binary filter-pruning implementation, its 30-member/40-generation
  evolutionary search, knee selection, and 200-epoch retraining.
- Independent paper-aligned runs for seeds 52 and 62.

Consequently, the current repository is a reproducible deepening-stage
implementation and baseline study, not yet a complete numerical reproduction
of MODE-DP's pruning results.

# MODE-DP reproduction status

Updated: 2026-11-20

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

The selected, unpruned model was evaluated on the fixed validation and test
splits on 2026-11-20: validation accuracy 98.06% (353/360), test accuracy
98.06% (353/360), and test macro F1 0.9805. Its per-image convolution and
linear FLOPs are 5.0792 GFLOPs (two operations per multiply-accumulate;
batch normalization, activations, pooling, and bias additions excluded).
The checkpoint hash, class-level results, confusion matrix, and per-module
FLOPs are in `experiments/paper_mode_dp/seed_42/results/baseline_evaluation/`.
This is a single-seed result for the explicitly assumed initial architecture.

## Not yet completed

- Full-network MODE binary filter-pruning search (30 members, 40 generations),
  knee selection, and 200-epoch retraining.
- Independent paper-aligned runs for seeds 52 and 62.

Consequently, the current repository is a reproducible deepening-stage
implementation and baseline study, not yet a complete numerical reproduction
of MODE-DP's pruning results.

## MODE pruning pilot (2026-11-20)

Added physically compact pruning for the first convolution within each
residual layer, plus DE/current/1, nondominated sorting, crowding-distance
selection and preference-weighted knee selection. Residual output channels,
shortcut channels and the stem remain intact. This restricted search does not
cover all filters in the paper. Out-of-range mutation handling uses floor then
clip as an implementation assumption, and empty layers are repaired to one
channel.

The pilot used 4 individuals, 1 generation and 1 fine-tuning epoch at SGD
learning rate 0.01, evaluating only the training and validation splits. It
completed 8 evaluations. The unpruned individual fell from 98.06% to 30.83%
validation accuracy after fine-tuning. The chosen pilot knee achieved 50.56%
validation accuracy at 4.9764 GFLOPs. The 2.5605 GFLOPs candidate reached
44.17% validation accuracy. These are pipeline checks, not competitive pruning
results. The knee checkpoint was reloaded and its accuracy and FLOPs verified.

Pilot records: `experiments/paper_mode_dp/seed_42/pruning_pilot_20261120/`.
Next: investigate fine-tuning instability with controlled validation-only
experiments, extend the channel dependencies, and verify the full algorithm
before committing to the 30-by-40 run.

## Fine-tuning diagnosis (2026-11-20)

Ran six controlled conditions on the same seed and train/validation splits:
unpruned model versus the fixed pilot `g000_i003` mask, each with three SGD
epochs at learning rates 0.01, 0.001 and 0.0001. The random seed was reset
after constructing each model to match training order and augmentation.

| Model | Learning rate | Before | Epoch 1 | Epoch 2 | Epoch 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unpruned | 0.01 | 98.06% | 43.06% | 48.33% | 40.00% |
| Unpruned | 0.001 | 98.06% | 94.17% | 19.72% | 89.44% |
| Unpruned | 0.0001 | 98.06% | 97.22% | 96.67% | 96.94% |
| Pruned | 0.01 | 19.72% | 34.44% | 47.50% | 54.72% |
| Pruned | 0.001 | 19.72% | 28.89% | 37.22% | 44.72% |
| Pruned | 0.0001 | 19.72% | 22.22% | 33.89% | 47.50% |

The 0.0001 setting preserved the unpruned model better in this single run,
but 0.01 recovered more quickly for this particular heavily pruned mask.
This comparison alone does not isolate the cause of instability or establish
the best search hyperparameters. The source checkpoint hash and per-epoch
losses are recorded in
`experiments/paper_mode_dp/seed_42/finetune_diagnosis_20261120/results.json`.

## Pruning rate and BatchNorm diagnosis (2026-11-20)

Compared nested random masks removing approximately 0%, 10%, and 25% of
residual conv1 channels. Each mask was evaluated with BatchNorm running
statistics updated or frozen; BatchNorm affine parameters remained trainable
in both cases. Each condition used the same starting checkpoint, training
seed, SGD learning rate 0.001 and three epochs. Only train/validation splits
were used. Frozen-statistics behavior was checked with the BatchNorm batch
counter; updated conditions advanced 204 batches and frozen conditions zero.

| Nominal pruning | BN running statistics | Validation before | Validation epochs 1 / 2 / 3 | GFLOPs |
| ---: | --- | ---: | --- | ---: |
| 0% | update | 98.06% | 94.17% / 19.72% / 89.44% | 5.0792 |
| 0% | freeze | 98.06% | 16.67% / 16.67% / 16.67% | 5.0792 |
| 10% | update | 29.44% | 84.72% / 89.17% / 94.44% | 4.6018 |
| 10% | freeze | 29.44% | 16.67% / 16.67% / 16.67% | 4.6018 |
| 25% | update | 6.11% | 38.33% / 43.06% / 81.67% | 3.8221 |
| 25% | freeze | 6.11% | 28.61% / 39.72% / 30.00% | 3.8221 |

The 10% and 25% masks actually remove 194 and 481 of 1,913 encoded channels
respectively because each residual layer is rounded independently. Results
are a single mask and training seed per rate, not evidence that updating BN is
universally superior or that the precise cause of the frozen-statistics collapse
is known. This diagnostic saves metrics and masks but not fine-tuned weights.
Records are in `experiments/paper_mode_dp/seed_42/bn_pruning_diagnosis_20261120/results.json`.

## Multiple-mask validation (2026-11-20)

Evaluated five independent random 10% masks (mask seeds 4200--4204) with the
same parent, training seed 42, SGD learning rate 0.001, updated BatchNorm
statistics and three training epochs. All masks remove 194 of 1,913 encoded
conv1 channels and have 4.6018 GFLOPs. The first mask and its three validation
accuracies exactly matched the previous BN diagnosis. Each mask's best
validation checkpoint (including epoch 0) was saved locally; the checkpoint
for seed 4201 was reloaded and its validation loss, accuracy and FLOPs matched.

| Mask seed | Before | Epoch 1 | Epoch 2 | Epoch 3 | Best epoch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4200 | 29.44% | 84.72% | 89.17% | 94.44% | 3 |
| 4201 | 57.22% | 89.72% | 93.61% | 84.17% | 2 |
| 4202 | 46.11% | 91.94% | 82.50% | 86.11% | 1 |
| 4203 | 50.83% | 90.56% | 56.11% | 94.44% | 3 |
| 4204 | 17.78% | 92.50% | 90.83% | 93.89% | 3 |

Epoch-3 accuracy was 90.61% ± 5.05 percentage points (sample standard
deviation); the per-mask best-epoch average was 93.67% ± 1.03 points. The
best-epoch statistic is selected on the same validation split, so it can be
optimistic. These five masks share one training seed and one dataset split and
the restricted conv1-only search space. The test set was not used.

Records: `experiments/paper_mode_dp/seed_42/mask_validation_20261120/results.json`.
Saved checkpoints are ignored by Git and should be backed up separately if
needed. Next investigate validation instability and broaden physical pruning
to the remaining channel dependencies before a full MODE search.

## BatchNorm recalibration and residual-output pruning (2026-11-20)

Re-estimated all BatchNorm running statistics on one sequential,
non-augmented training pass, resetting the statistics and using PyTorch's
cumulative batch average. This was evaluated as a paired diagnostic on the
unpruned checkpoint and the five validation-selected 10% mask checkpoints.
No trainable parameter changed; each BN processed 68 batches. Validation
accuracy decreased in every case: unpruned 98.06% to 55.00%, and the five
pruned models from 91.94--94.44% to 47.78--60.56%. This rejects this specific
recalibration procedure as a useful fix for these checkpoints; it does not
identify the cause of the prior training fluctuations. Records are in
`experiments/paper_mode_dp/seed_42/bn_recalibration_20261120/results.json`.

Added physical pruning of stem/output groups shared across identity shortcuts,
projection shortcuts, conv1 intermediate channels and classifier inputs in
`algorithms/residual_channel_pruning.py`. Unit tests verify exact all-ones
equivalence, equivalence to an explicitly masked model across shortcuts, and
rejection of empty groups. The existing MODE runner still uses the earlier
conv1-only representation; this new representation is not yet integrated.

In a single 10% nominal random mask pilot on the actual seed-42 model, the
new physical model had 1,278,280 parameters and 4.1630 GFLOPs, versus
1,581,941 and 5.0792 GFLOPs before pruning. Validation accuracy was 12.22%
before training and 87.50%, 60.56%, 88.33% after epochs 1--3 (SGD 0.001,
updating BatchNorm). The best checkpoint was reloaded and its accuracy, loss
and FLOPs reproduced. This is one diagnostic mask, not a MODE result. Results:
`experiments/paper_mode_dp/seed_42/residual_channels_pilot_20261120/results.json`.
Next integrate group-aware genomes into MODE and test their evolution and
checkpoint restoration before any full 30-by-40 run.

## Group-aware MODE pilot (2026-11-20)

`algorithms/group_genome.py` and `run_group_mode_pruning.py` integrate the
residual output groups and intermediate channels into the MODE search. The
genome has 2,204 binary entries, one segment for each dependent output group
and independent intermediate layer; invalid empty segments are repaired.
Unit tests cover segmentation, mutation and selection, checkpoint round-trip,
parent hash protection, and physical output equivalence across shortcuts.

A pilot used 4 individuals, one generation, one epoch per evaluation,
SGD 0.001, 90% initial keep probability, and F0=0.4/Cr=0.1. Eight models
were evaluated using only train and validation data. The preference-weighted
knee was `g000_i001`, with validation accuracy 85.56%, 4.0580 GFLOPs and
1,286,330 parameters after one epoch. Its checkpoint was reloaded and its
validation accuracy, loss and FLOPs exactly matched the recorded values. The
pilot is a functionality check, not an estimate of full MODE performance.

Important limitations before scaling: the implementation assumes floor then
clip to handle out-of-range genes. With binary input and 0<F<1, this makes
mutation one-directional (1 can become 0, while 0 cannot become 1 except when
repairing an empty segment). One offspring in this pilot duplicated its
parent and both appeared in the final Pareto front. These are material
diversity concerns requiring investigation against the paper or authors'
implementation before claiming faithful reproduction. Search initialisation,
learning rate and epoch count also differ from the full paper configuration.
Records: `experiments/paper_mode_dp/seed_42/group_mode_pilot_20261120/`.

## Binary mapping and selection review (2026-11-20)

Paper Algorithm 3 specifies floor after DE/current/1 and crossover but does not
state how out-of-range values are made binary. Floor then clip is therefore an
implementation assumption. Paper Algorithm 1 first compares each parent with
its corresponding offspring, then applies nondominated sorting and crowding
if the pooled survivors exceed the population. The earlier group pilot used
global union selection instead; it has been corrected in the group runner.
Replaying that pilot's exact parent/offspring scores happened to give the same
four survivors under both selection rules; this equivalence is not general.

An operator-only paired simulation compared floor+clip, nearest+clip and
stochastic rounding+clip. It used 30 candidates, 2,204 genes, five population
seeds, F0=0.4, Cr=0.1, independent generation indices 0/20/39, and 0.5/0.9
initial keep probabilities. There was no model training, fitness or
multi-generation selection. With 0.5 keep probability, floor+clip changed
approximately 884.6 ones to zero per population at each of those indices,
despite the declining mutation factor; approximately 0.2 zeros became one
due to empty-group repair. Nearest+clip changed no genes. Stochastic rounding
changed both directions early (313.4 zero-to-one and 353.4 one-to-zero on
average at generation 0), decaying as F decreased. The nearest and stochastic
methods are exploratory alternatives, not the paper's specified floor.
Records: `experiments/paper_mode_dp/seed_42/mode_binarization_20261120/results.json`.

A paired real-model pilot then compared floor+clip and stochastic+clip with
four individuals, one generation, one epoch and 90% initial keep probability;
initial masks and validation objectives were verified identical. Both selected
the same initial knee: 85.56% validation accuracy at 4.0580 GFLOPs. A
stochastic child reached 90.83% at 4.9362 GFLOPs; its checkpoint was reloaded
and accuracy, loss and FLOPs matched. In this single seed and one generation,
neither method produced a zero-to-one flip and each had a duplicate child.
These results do not establish which method converges better. Reports:
`experiments/paper_mode_dp/seed_42/group_mode_floor_compare_20261120/` and
`experiments/paper_mode_dp/seed_42/group_mode_stochastic_compare_20261120/`.

Next: preserve floor+clip as the explicitly qualified paper-oriented path;
investigate the paper's missing boundary handling with its authors or released
code, and compare stochastic rounding separately across multiple seeds and
generations before considering a larger search.

## Paired multiseed, multigeneration binary mapping pilot (2026-11-20)

Ran floor+clip and exploratory stochastic+clip with paired seeds 42, 52, 62;
each run had population 4, three generations, one fine-tuning epoch per
individual, SGD 0.001, and initial keep probability 0.9. Each pair started
with the same initial four genomes and identical measured objectives; later
populations could diverge. All six runs reused the same seed-42 deepened source
checkpoint and the same train/validation split; seeds cover search and
fine-tuning randomness, not independent deepening or dataset splits.

| Seed | Floor knee val / GFLOPs | Stochastic knee val / GFLOPs |
| ---: | --- | --- |
| 42 | 95.56% / 4.9288 | 95.56% / 4.9098 |
| 52 | 95.83% / 5.0792 | 96.67% / 5.0773 |
| 62 | 96.11% / 5.0324 | 84.72% / 4.1998 |

Knee means and sample standard deviations were 95.83% ± 0.28 percentage
points and 5.0135 ± 0.0770 GFLOPs for floor, versus 92.31% ± 6.60 points
and 4.7290 ± 0.4659 GFLOPs for stochastic. These validation-selected knees
represent different accuracy/FLOPs trade-offs and cannot determine an
overall winner. Across 36 offspring per method, floor had 19 duplicates of
their parent, 0 zero-to-one and 346 one-to-zero changes; stochastic had 14
duplicates, 16 zero-to-one and 107 one-to-zero changes. The counts include
any changes from empty-group repair. Each of the six knee checkpoints was
reloaded and its validation accuracy and FLOPs matched. No test set was used.

All 96 candidate records and aggregate metrics are under
`experiments/paper_mode_dp/seed_42/group_mode_multiseed_20261120/`.
These are small pilots; they do not replicate the paper's 30-by-40 search,
3-epoch candidate training, 0.01 learning rate or 200-epoch retraining.
Search of publicly indexed material did not locate a confirmed author
implementation; ScienceDirect's full-page fetch returned 403, so code
availability remains unresolved.

## Duplicate handling and fixed-architecture stability (2026-11-20)

Added two independent, opt-in controls to the group MODE runner. The
`--reuse-duplicate-genomes` option reuses the first evaluation and checkpoint
for an identical genome within one fixed-seed run; this assumes repeated
training is deterministic and does not itself increase population diversity.
The `--deduplicate-survivors` option prefers unique genomes after the paper's
pairwise dominance stage; it is an exploratory deviation from the paper and
fills remaining slots with duplicates if the survivor pool has too few unique
genomes. Both controls default to off.

In a one-generation fixed-seed comparison, evaluation reuse saved one of
eight training runs while all recorded genomes, objectives, selected
population, and knee matched the earlier uncached run. A separate seed-42,
four-individual, three-generation pilot with both controls preserved 4 unique
genomes per generation, compared with 3, 2, 2 under the prior default run.
Its knee reached 83.89% validation accuracy at 3.8612 GFLOPs; the default
run's knee reached 95.56% at 4.9288 GFLOPs. This is one seed and two
different accuracy/FLOPs trade-offs, not evidence of a universal advantage.
Three evaluations reused earlier checkpoints. Results:
`experiments/paper_mode_dp/seed_42/group_mode_unique_pilot_20261120/`.

For stability, fixed the unpruned genome and the floor and stochastic seed-62
knee genomes from the preceding validation-based search, then retrained each
for three epochs using training seeds 42, 52 and 62, SGD 0.001 and updating
BatchNorm. All conditions start from inherited weights of the same unpruned
parent; they do not start from the previously fine-tuned knee weights. Only
train and validation data were used. Epoch-3 validation accuracies were:

| Fixed genome | FLOPs | Seed 42 | Seed 52 | Seed 62 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unpruned | 5.0792G | 89.44% | 84.44% | 96.67% | 90.19% ± 6.14 pp |
| Floor seed-62 knee | 5.0324G | 95.28% | 95.00% | 80.28% | 90.19% ± 8.58 pp |
| Stochastic seed-62 knee | 4.1998G | 88.06% | 55.00% | 69.44% | 70.83% ± 16.57 pp |

These are three training seeds for three preselected structures on one data
split, not independent architecture-search replications. Results and
per-epoch histories:
`experiments/paper_mode_dp/seed_42/group_training_stability_20261120/results.json`.
The exploratory unique-selection knee and one stability checkpoint were
reloaded and their recorded accuracy and FLOPs matched. No full paper-scale
search or test-set selection was performed.

## Paired learning-rate stability check (2026-11-20)

Repeated the same three fixed genomes, same parent checkpoint, same data split
and training seeds 42, 52 and 62 for three epochs using SGD 0.0001. Compared
against the prior paired 0.001 runs, verifying genome equality, source hash,
settings and per-seed results. The model weights in each run were inherited
from the common unpruned parent, not the prior fine-tuned knee checkpoint.

| Fixed genome | LR 0.001: epoch-3 mean ± sample SD | LR 0.0001: epoch-3 mean ± sample SD |
| --- | ---: | ---: |
| Unpruned, 5.0792G | 90.19% ± 6.14 pp | 96.94% ± 0.00 pp |
| Floor knee, 5.0324G | 90.19% ± 8.58 pp | 96.76% ± 0.42 pp |
| Stochastic knee, 4.1998G | 70.83% ± 16.57 pp | 90.83% ± 5.30 pp |

Mean within-run validation range across the three training epochs fell from
30.37, 13.43, and 19.91 percentage points respectively at 0.001 to 0.74,
0.65, and 5.74 at 0.0001. A saved low-rate checkpoint was reloaded and its
validation accuracy, loss and FLOPs matched. With only three seeds and one
validation split, even the zero observed sample standard deviation does not
establish zero uncertainty. The comparison uses models previously selected on
this validation set, and 0.0001 is an exploratory search-evaluation setting,
not the paper's 0.01 candidate-training learning rate. No test split was used.

Results: `experiments/paper_mode_dp/seed_42/group_lr_comparison_20261120/results.json`;
individual low-rate runs: `experiments/paper_mode_dp/seed_42/group_training_lr0001_20261120/results.json`.
For a subsequent exploratory search, use a fixed epoch and multiple training
seeds for candidate scoring, report mean and dispersion separately, and
compare compute cost and ranking against a paper-parameter branch. Do not
replace the paper-oriented setting or claim formal superiority from this
small validation-selected diagnostic.

## Paired candidate scoring and cost check (2026-11-20)

Repeated the same three fixed genomes and training seeds 42/52/62 for exactly
three epochs at SGD learning rates 0.0001 (exploratory) and 0.01 (the paper's
candidate-training learning rate). Accuracy score is the arithmetic mean of
the three epoch-3 validation accuracies; the reported sample SD is across
training seeds. FLOPs remain the second minimization objective. All candidates
were inherited from the same unpruned parent, not previous knee weights.

| LR | Accuracy rank | Fixed genome | Epoch-3 validation mean ± sample SD | GFLOPs | Three-seed wall time |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0.0001 | 1 | unpruned | 96.94% ± 0.00 pp | 5.0792 | 114.8 s |
| 0.0001 | 2 | floor seed-62 knee | 96.76% ± 0.42 pp | 5.0324 | 99.4 s |
| 0.0001 | 3 | stochastic seed-62 knee | 90.83% ± 5.30 pp | 4.1998 | 100.3 s |
| 0.01 | 1 | floor seed-62 knee | 50.74% ± 8.66 pp | 5.0324 | 99.6 s |
| 0.01 | 2 | unpruned | 42.69% ± 7.72 pp | 5.0792 | 115.0 s |
| 0.01 | 3 | stochastic seed-62 knee | 38.70% ± 12.43 pp | 4.1998 | 100.4 s |

Under 0.0001 all three are nondominated on mean error and FLOPs; under 0.01
the unpruned candidate is dominated by the floor knee. Accuracy rank alone
does not resolve the multiobjective preference. The wall times are sums of
three sequential diagnostic runs on this machine; each includes construction,
initial validation, FLOPs profiling, per-epoch train/validation and checkpoint
save, with possible GPU warm-up/load effects. They are not a paper benchmark.
Both branches used the same candidate genomes, parent hash, training seeds and
split, and the 0.0001 histories matched the preceding experiment. One checkpoint
from each branch was reloaded and verified. Three seeds and candidates chosen
on the same validation set do not establish generalization, and the paper-rate
branch does not reproduce all paper architecture, selection and search settings.
No test data was used. Records:
`experiments/paper_mode_dp/seed_42/candidate_scoring_comparison_20261120/results.json`.

## Multi-seed candidate scoring and new-seed knee validation (2026-11-20)

Integrated optional fixed-seed scoring into `run_group_mode_pruning.py`. Each
candidate is independently trained from the same parent for a fixed number
of epochs with each specified seed; its MODE objectives are mean final-epoch
validation error and physical FLOPs, with sample SD recorded separately.
Individual seed checkpoints are retained. The candidate's representative
checkpoint is the seed whose accuracy is closest to the mean (smaller seed
breaks ties); its weights are not an ensemble and do not embody the mean.
The original single-seed default remains available.

An exploratory seed-42 search used population 4, generation 1, candidate
training seeds 42/52/62, three epochs, SGD 0.0001, initial keep probability
0.9 and floor+clip with duplicate-evaluation reuse. This differs from the
paper's candidate learning rate and full search scale. Eight candidate slots
were scored; one identical genome reused a previous three-seed result, so 21
independent fine-tunings were performed. The selected knee `g001_i001` is a
cached duplicate of `g000_i001`. Its three validation accuracies were 94.72%,
95.28%, 95.00%, giving 95.00% ± 0.28 percentage points (sample SD); it has
1,286,330 parameters and 4.0580 GFLOPs, compared with 5.0792 GFLOPs for the
unpruned parent. All three checkpoints were reloaded and verified, and the
pairwise selection, front and knee were independently recomputed from records.
Mean per-candidate fresh scoring time was 92.7 seconds on the current machine,
including training, data loading, evaluation, profiling and checkpoint saves.

After the knee was fixed, retrained the same genome from the original parent
using disjoint training seeds 72/82/92, again for three epochs at 0.0001.
Final validation accuracies were 95.56%, 95.28%, 94.44%, giving 95.09% ±
0.58 percentage points (sample SD), at the same 4.0580 GFLOPs. The new-seed
representative checkpoint was reloaded and its validation accuracy, loss and
FLOPs matched. This is a new-training-seed check, not a new dataset split or
independent architecture search; all scoring used the same validation set
and no test set. It is not a full MODE-DP result or final 200-epoch retraining.

Search: `experiments/paper_mode_dp/seed_42/group_mode_multiseed_score_pilot_20261120/`.
New-seed check: `experiments/paper_mode_dp/seed_42/group_knee_new_seeds_20261120/`.

## Exploratory knee retraining (started 2026-11-20)

Started a 200-epoch, SGD 0.0001, seed-72 retraining of the representative
seed-62 checkpoint of the selected small-search knee. This is an exploratory
model; its architecture was not produced by the paper-scale search. The
representative weights are one trained model, not the multi-seed score's
mean model. The training and validation splits are used; the test split is
not loaded. Best checkpoint selection uses validation accuracy and then loss,
including the inherited epoch-0 model.

`retrain_group_knee.py` saves model, best state, optimizer and Python/NumPy/
Torch/CUDA/data-loader RNG states after every completed epoch. In a two-epoch
check, uninterrupted training and one-epoch pause/resume produced identical
histories, model tensors, best states and data-loader generator state.
For current status inspect
`experiments/paper_mode_dp/seed_42/knee_retrain_seed_72_20261120/manifest.json`.
The final best checkpoint is produced upon completion; model weights and
resumption states are ignored by Git and need separate backup. The local
resumption checkpoint contains Python/NumPy state and should only be loaded
from trusted local files.

## Exploratory knee retraining: fixed-split test evaluation (2026-11-20)

The seed-72 retraining completed 200 epochs. Its validation-selected best was
epoch 183 at 98.89% validation accuracy and loss 0.0988. The completed best
checkpoint was then evaluated on the fixed 360-image test split: 352 correct,
97.78% accuracy, macro precision 97.82%, macro recall 97.78%, and macro F1
97.78%. Physical complexity is 1,286,330 parameters and 4.0580 GFLOPs under
the same Conv/Linear convention as the parent.

For the previously evaluated unpruned parent on this fixed split, accuracy was
98.06% (353/360), macro F1 98.05%, with 1,581,941 parameters and 5.0792
GFLOPs. The exploratory knee has one fewer correct prediction, 20.11% fewer
counted FLOPs and 18.69% fewer parameters. These single-run results do not
establish statistical equivalence or generalization to a new split. The test
split was previously used for baseline reporting, and the knee came from a
small exploratory search rather than the paper-scale MODE search; no claim of
full paper reproduction follows. The best checkpoint's validation metrics
were reproduced before testing, and the checkpoint hash, matrix totals and
per-module FLOPs were verified.

Evaluation results:
`experiments/paper_mode_dp/seed_42/knee_retrain_seed_72_20261120/test_evaluation/results.json`.

## Additional retraining seeds (completed 2026-11-20)

Started sequential seed-82 and seed-92, 200-epoch SGD 0.0001 retraining runs
for the same fixed exploratory knee, starting each from the same selected
seed-62 representative checkpoint as the completed seed-72 retraining.
These are separate retraining random seeds, not independently searched
architectures or independent dataset splits. Seed 82 runs first, followed by
seed 92. Checkpoints and logs are isolated; each completed epoch has a
resume-safe state. The launcher checks that each completed run matches the
reference protocol and source checkpoint, and does not load the test split.
The three seeds are not new holdouts: seeds 82/92 were previously used in the
three-epoch diagnostic and seed 72 has already been reported on the test set.
Progress:
`experiments/paper_mode_dp/seed_42/knee_retrain_multiseed_20261120/progress.json`.

Both additional runs completed all 200 epochs without reported errors. Their
validation-selected best checkpoints were reloaded and independently evaluated;
the recorded validation accuracy and loss matched. Alongside seed 72:

| Retraining seed | Best epoch | Validation accuracy | Validation loss |
| ---: | ---: | ---: | ---: |
| 72 | 183 | 98.89% (356/360) | 0.09879 |
| 82 | 180 | 98.89% (356/360) | 0.08385 |
| 92 | 191 | 99.17% (357/360) | 0.09242 |

The three best validation accuracies average 98.98% with a sample standard
deviation of 0.16 percentage points. Best epochs were selected on the same
fixed validation split, so this figure can be optimistic; it is neither a test
score nor a measure of independent architecture searches or data splits. Seeds
82 and 92 had not yet been evaluated on the test set at the end of 2026-11-20.
The seed-72 fixed-split test result is reported in the preceding section.

## Fixed-knee multiseed test evaluation (2026-11-21)

Evaluated the completed, validation-selected seed-82 and seed-92 best
checkpoints on the existing fixed test split using `evaluate_retrained_knee.py`.
The script checked the parent hash, checkpoint metadata and reproduced the
validation accuracy and loss before testing. No model was selected based on
these test outcomes. Together with the previously reported seed-72 result:

| Retraining seed | Best epoch | Test accuracy | Test macro F1 |
| ---: | ---: | ---: | ---: |
| 72 | 183 | 97.78% (352/360) | 0.9778 |
| 82 | 180 | 99.44% (358/360) | 0.9944 |
| 92 | 191 | 98.61% (355/360) | 0.9862 |

Test accuracy averaged 98.61% with a sample standard deviation of 0.83
percentage points across the three retraining seeds. All use the same fixed
architecture, representative initialization and data split. The test split
was previously used for baseline reporting, so this is not a fresh blind
holdout; the runs are not independent architecture searches or dataset splits.
These are exploratory, small-search results and do not establish completion of
the paper-scale MODE-DP reproduction.

Individual result records are under
`experiments/paper_mode_dp/seed_42/knee_retrain_multiseed_20261120/seed_82/test_evaluation_20261121/`
and the corresponding `seed_92/test_evaluation_20261121/` directory.

## Full-search readiness and data audit (2026-11-21)

The paper's Table II specifies population 30, 40 iterations, F0=0.4,
Cr=0.1, three candidate-training epochs at learning rate 0.01, preference
[1, 2], and 200 retraining epochs at learning rate 0.0001. Algorithm 3
initializes binary sequences, applies floor after crossover, and does not
explain out-of-range handling. The group runner uses floor+clip as an explicit
assumption, repairs empty groups, and initializes one all-ones individual
with the rest Bernoulli 0.9; the latter choices are not established paper
settings. Its knee weighting and objectives match the stated formulas under
the recorded FLOPs convention, but its architecture and channel dependencies
remain implementation assumptions. The search runner saves candidate results
but currently has no search-state resume mechanism.

At the current runner's accounting, 30 initial plus 40 x 30 offspring gives
1,230 candidate slots. Seven fresh candidates in the previous exploratory pilot
averaged 92.71 seconds for three scoring seeds, suggesting approximately
10.56 hours for one seed or 31.68 hours for three seeds by linear scaling.
These are rough, hardware- and configuration-dependent estimates, exclude
retraining and operational overhead, and ignore duplicate reuse; they are not
measured runtimes for the paper-rate full search. The 21 checkpoints in that
pilot total 120,449,799 bytes; scaling the mean yields about 6.6 GiB for 1,230
single-seed candidate checkpoints or 19.7 GiB for three seeds, excluding
metadata and other artifacts. The current G: drive reported 153,759,629,312
bytes free at the time of this check.

Paper section 4.2 states same-coil/component grouping across splits. The
repository's `split_dataset.py` instead splits images per class with no group
metadata. `audit_split_duplicates.py` audited all 1,800 current split images:
one train/test pair is identical both in file SHA-256 and decoded RGB pixels:
`train/patches/Pa_101.bmp` and `test/patches/Pa_105.bmp`. Results are in
`experiments/paper_mode_dp/seed_42/split_audit_20261121/results.json`.
This proves an exact duplicate crosses those splits; it does not quantify its
effect on accuracy. No other exact cross-split pair was found. Near duplicates
and same-coil/component overlap were not assessed, and source grouping cannot
be inferred from these checks. Previous test metrics remain historical results
on the original split and should not be described as fully independent tests.

Before a long search, design a separate reproducible split that keeps exact
duplicates together and, if reliable source-group metadata is available, also
keeps coil/component groups together. Preserve the existing split and results.
Use the revised split consistently for retraining and comparison, reserving a
test set without using its outcomes for tuning. Implement and validate
search-state resume before the 30-by-40 search, then run a paper-rate pilot on
the revised split to reassess stability and cost. The missing boundary rule and
data grouping remain qualified assumptions if primary evidence is unavailable.

## Duplicate-grouped split (2026-11-21)

Created `datasets/NEU-CLS-split-exact-groups-20261121` from the organized
1,800-image source with `split_dataset_exact_groups.py`, seed 20261121.
Decoded RGB images with the same size and SHA-256 are assigned as a group;
class-conflicting exact duplicates cause an error. Seeded capacity-weighted
assignment respects per-class quotas of 180 train, 60 validation and 60 test,
for totals 1,080/360/360. Original files are copied and each copy is checked
against its source SHA-256. The old split remains untouched.

The source and output assignments, hashes, seed, Python version and settings
are recorded in `experiments/paper_mode_dp/seed_42/split_exact_groups_20261121/manifest.json`.
Recomputing the plan matched the manifest exactly. An independent audit found
zero exact file or decoded RGB duplicates across the new splits; ImageFolder
loaded all three splits with matching class mappings and expected sizes.
The original flat source contains 1,800 BMP images and a Thumbs.db cache, but
no coil/component grouping table was found. Near duplicates and shared source
coils remain unverified, so this is not evidence of source-level independence.

The new test split contains 215 images previously used in the old training
split, so existing models/checkpoints must not be treated as independent
evaluations on it. Rebuild models and conduct the full experiment from scratch
using the new split, and avoid selecting settings from new-test outcomes. It is
the same previously inspected dataset, not a fresh external blind dataset.
Training loaders currently default to the original split; the new directory
has not silently replaced that default. The subsequent section records the
new explicit dataset-path configuration and provenance checks. Dataset files
remain excluded from Git.

## Dataset provenance for the paper-oriented pipeline (2026-11-21)

Added `--data-dir` to `run_paper_mode_dp.py`, `run_group_mode_pruning.py`,
`retrain_group_knee.py`, `evaluate_paper_deepening.py`, and
`evaluate_retrained_knee.py`. The multi-seed retraining launcher propagates
the reference run's data path. Defaults retain the original dataset path.
New paper-oriented checkpoints and run records contain a dataset fingerprint:
SHA-256 over sorted split-relative image paths and individual file SHA-256
digests for train, validation and test. This reads test files for identity
only; it does not evaluate the models on the test set. Parent checkpoints,
search artifacts, retraining resumes, and evaluation inputs are checked
against the requested split before use. Legacy checkpoints lacking provenance
are permitted only with the legacy default path; their actual historic source
cannot be cryptographically verified. The check is an accidental-mixing guard,
not proof that an untrusted checkpoint's provenance is truthful.

Verified the new split fingerprint is
`b48bdd712798921e266bad480786ac668b9e981711e0770412ca145b0feb60cb`.
Ran an isolated pipeline smoke check on train/validation only: one initial
training epoch, one deepening candidate for one epoch, one 3-member/1-generation
MODE search with one epoch per candidate, and one retraining epoch. The
protocol, final parent, search config, chosen candidate and retraining manifest
all carried the same fingerprint. These smoke checkpoints and validation scores
are functionality checks, not meaningful trained models or formal results.
Negative checks rejected both an old parent and old knee on the new split,
and rejected the new smoke checkpoint on the old split. Provenance, grouped
MODE, multiseed compatibility and retraining RNG/atomic-write tests passed.

Other legacy training and diagnostic scripts have not all been migrated to
the explicit path/provenance mechanism; use the five paper-oriented entry
points above for this workflow. No formal new-split training or test evaluation
was run in this check. Source-group/near-duplicate limitations and prior
exposure of this dataset remain as documented above.

## Candidate-boundary search resume (2026-11-21)

`run_paper_mode_dp.py` and `run_group_mode_pruning.py` now support `--resume`.
Use the same output directory, data directory, parent checkpoint and search
settings as the initial invocation; resume rejects changed search parameters,
source hash, data fingerprint or recorded runtime. Checkpoints and progress
state are atomically replaced. Deepening tracks the active round, already
evaluated candidates, parent checkpoint and hashes; each candidate starts from
its deterministic round/candidate seed. MODE tracks population, children,
evaluated records, both NumPy evolution RNG states and checkpoint hashes;
its duplicate cache is rebuilt from completed evaluations. Candidate artifacts
referenced by the active state are checked when resuming.

Both modes resume at a **completed candidate boundary**, not within a
candidate's training epochs: an interruption mid-candidate repeats that
candidate. Initial-network training has no epoch-level resume; if interrupted
before `initial_parent.pth` is produced, start that phase in a fresh output
directory. Old searches without these new state files cannot be resumed with
this mechanism. Full equivalence across different hardware, software versions
or non-deterministic kernels is not established; runtime matching and fixed
seeds do not guarantee determinism on every system. Model checkpoint files are
ignored by Git; backing up progress JSON alone is insufficient for resumption.

On this machine, compared an uninterrupted run with two separately paused and
resumed MODE runs (population 3, one generation, one epoch per candidate,
stochastic binarization and duplicate reuse): one paused during initial
population, the other during offspring generation. All candidate genomes,
metrics, histories and model tensors, selections, evolution RNG states and
selected knee matched. A deepening run with two one-epoch candidates was also
compared with a pause after candidate 1 and resume; candidate metrics, histories,
model tensors, selection and final model tensors matched. Changed-learning-rate
resume attempts were rejected for both modes. These are controlled small-run
checks, not tests of every crash point or a full paper-scale experiment.
The results and comparison code are `experiments/paper_mode_dp/split_exact_groups_20261121/resume_comparison_20261121.json`
and `verify_search_resume.py`. No model was evaluated on the test split.

For example, resume an interrupted deepening search by rerunning its original
command with `--resume`; use `--phase deepening` if the initial parent was
already created. For MODE, rerun its original search command with `--resume`.
`--max-candidates-this-run` and `--max-evaluations-this-run` are optional
controlled pause limits for deepening and MODE respectively, not changes to
the search protocol. No full new-split search has been started.

## New-split formal deepening run (completed 2026-11-21)

Started a new seed-42 automatic-deepening experiment from randomly initialized
weights using `datasets/NEU-CLS-split-exact-groups-20261121` and the isolated
output directory `experiments/paper_mode_dp/split_exact_groups_20261121/formal_seed_42`.
The initial network uses the documented architecture assumption, SGD 0.001,
five-epoch early-stopping patience and an implementation cap of 200 epochs.
Once initial training finishes, the same process will automatically run the
deepening search with ten candidates per round, at most ten rounds and five
epochs of patience (200-epoch cap) per candidate. No historical model weights
are inherited. The dataset fingerprint matched the recorded new split before
launch; the process uses training/validation data for model fitting and
selection, and has not evaluated the test split. Dataset fingerprinting reads
test files solely to verify split identity.

Launch process ID was 15340. Output and error logs are
`experiments/paper_mode_dp/split_exact_groups_20261121/formal_seed_42.stdout.log`
and `experiments/paper_mode_dp/split_exact_groups_20261121/formal_seed_42.stderr.log`.
At launch verification the process was active, initial epoch 1 completed,
and stderr was empty. Inspect the process and logs for the current status;
PID alone can be reused. Initial training has no epoch-level resume, whereas
the deepening search can resume at completed candidate boundaries once its
initial checkpoint and deepening state exist. The recorded new split still
does not establish coil-level independence or exclude near-duplicate images.

The run subsequently completed without reported errors. Initial training
early-stopped after 18 epochs; its best validation result was 88.61% at epoch
13 (loss 0.367406). Five deepening rounds evaluated 50 candidates, accepted
three added blocks, and stopped after two rounds without improvement. The
parent validation accuracies entering rounds 1--5 were 88.61%, 96.39%, 97.78%,
98.06%, and 98.06%. Reloading the final checkpoint on the same validation split
reproduced 98.06% (353/360), loss 0.0844979534. The final seven-block model
has 949,091 parameters and 4.6444 GFLOPs, counted for convolution and linear
layers with two operations per multiply-accumulate and excluding BN, activation,
pooling and bias additions. Its checkpoint SHA-256 is
`09a793718e4fc218abf5b6a74c22f9bff7cfd46169b74bab78592082a9718f75`.
These are single-seed, validation-selected results on the same validation split
used for architecture search. At this stage no new-split test evaluation or
pruning had been performed. The old split's results are not directly comparable
as paired tests.

## Paper-learning-rate pruning pilot on new split (2026-11-21)

Using the newly trained seed-42 parent, ran a single-seed, train/validation-only
grouped MODE pilot: population 4, one generation, three training epochs per
candidate, SGD 0.01, F0=0.4, Cr=0.1, and preference [1, 2]. Initialization
uses 0.9 keep probability with one all-ones individual; floor+clip and empty
group repair remain documented assumptions. All eight candidate slots were
trained; no duplicate reuse was enabled. This is a diagnostic search, not
the paper's 30-by-40 search.

| Candidate | Final validation accuracy | GFLOPs |
| --- | ---: | ---: |
| g000_i000 (unpruned) | 31.94% | 4.6444 |
| g000_i001 | 40.83% | 3.8267 |
| g000_i002 (selected knee) | 58.33% | 3.5491 |
| g000_i003 | 45.00% | 3.7973 |
| g001_i000 | 42.22% | 4.5971 |
| g001_i001 | 53.89% | 3.7220 |
| g001_i002 | 47.22% | 3.4280 |
| g001_i003 | 45.00% | 3.7973 |

The parent was 98.06% before candidate training, whereas the same unpruned
genome reached 31.94% after three epochs at 0.01. This one-seed comparison
indicates a problem with this evaluation setup; it does not isolate the cause
or establish universal learning-rate behavior. Only final-epoch validation was
recorded for each candidate; within-candidate validation fluctuations were not
measured. The selected knee was reloaded and its validation accuracy, loss
(1.0872146712) and FLOPs (3,549,091,488) matched the record; parent/offspring
selection and knee were independently recomputed. Seven distinct genomes were
evaluated in eight slots.

Candidate times averaged 31.73 seconds (253.83 seconds total), including
training, final validation, FLOPs profiling and checkpoint save, with a slow
first candidate and normal hardware/load variation. Linear extrapolation to
1,230 single-seed slots is about 10.84 hours, excluding final retraining and
other overhead; this is not a measured full-run duration. Results:
`experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_pilot_seed42_20261121/`.
No new-split test predictions were made. Next run a paired, fixed-architecture
learning-rate diagnosis with validation each epoch and multiple training seeds;
keep the paper-rate branch distinct from exploratory adjustments.

## Paired learning-rate diagnosis on new split (2026-11-21)

Compared SGD learning rates 0.01 (paper candidate rate) and 0.0001
(exploratory) for the same two fixed structures: the unpruned seed-42 parent
and the knee selected by the preceding small pilot. For each structure and
rate, seeds 42, 52 and 62 started independently from the original parent
weights, not the pilot's fine-tuned weights; each ran three epochs with BN
running statistics updated. Data order and augmentation seeds, masks, parent
hash, dataset fingerprint and evaluation protocol were paired. Validation was
measured before training and after each epoch; no test predictions were made.

| Structure | LR | Epoch-3 validation seeds 42 / 52 / 62 | Mean ± sample SD (percentage points) | Mean within-run epoch 1--3 range |
| --- | ---: | --- | ---: | ---: |
| Unpruned | 0.01 | 33.61% / 60.56% / 56.39% | 50.19% ± 14.50 pp | 19.26 pp |
| Unpruned | 0.0001 | 97.78% / 97.50% / 97.22% | 97.50% ± 0.28 pp | 0.37 pp |
| Pilot knee | 0.01 | 44.72% / 53.89% / 19.72% | 39.44% ± 17.68 pp | 26.11 pp |
| Pilot knee | 0.0001 | 93.06% / 92.50% / 90.00% | 91.85% ± 1.63 pp | 7.87 pp |

Before training, inherited unpruned accuracy was 98.06%; the physical knee
was 16.67%, indicating that pruning strongly disturbed this model. The two
learning-rate branches had matching pre-training loss/accuracy and FLOPs for
every paired seed. A saved unpruned 0.01 checkpoint (best epoch 0) and a
saved knee 0.0001 checkpoint (seed 62, best epoch 3) were reloaded and their
validation accuracy, loss and FLOPs reproduced. Results and pairing checks:
`experiments/paper_mode_dp/split_exact_groups_20261121/lr_diagnosis_comparison_20261121/results.json`.

These are two fixed structures, three seeds and one dataset split; the knee and
parent were selected on this validation set. The findings do not isolate the
cause of the accuracy changes or prove general superiority across structures.
The diagnostic performs extra validation before and between epochs compared
with the preceding pilot's final-only validation; validation iterator creation
may affect the random stream, so per-seed values need not reproduce that pilot.
The two diagnosis branches share the same diagnostic protocol. Epoch-3 means,
not best-validation checkpoints, are compared above. The low rate is a
separate exploratory deviation from the paper and does not establish a formal
paper-parameter reproduction. Next investigate the paper-rate behavior while
preserving the paper branch, and compare candidate ranking and trade-offs under
matched fixed evaluation budgets before any full-scale search.

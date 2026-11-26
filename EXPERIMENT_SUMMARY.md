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

## Matched low-rate MODE pilot (2026-11-23)

Ran a seed-42 exploratory low-rate search on the new split using the same parent, initial population and settings as the 2026-11-21 paper-rate pilot, except SGD learning rate 0.0001 instead of 0.01. Both used 4 individuals, one generation and 3 candidate-training epochs, floor+clip, and train/validation scoring. The parent SHA-256 and dataset fingerprint matched. All 8 candidate-slot genomes, including offspring, were verified identical between these two particular runs; one genome is duplicated, so they do not represent 8 distinct architectures.

| Candidate | SGD 0.01 final validation | SGD 0.0001 final validation | GFLOPs |
| --- | ---: | ---: | ---: |
| g000_i000 | 31.94% | 97.22% | 4.6444 |
| g000_i001 | 40.83% | 90.56% | 3.8267 |
| g000_i002 | 58.33% | 93.06% | 3.5491 |
| g000_i003 | 45.00% | 95.00% | 3.7973 |
| g001_i000 | 42.22% | 97.78% | 4.5971 |
| g001_i001 | 53.89% | 91.39% | 3.7220 |
| g001_i002 | 47.22% | 93.33% | 3.4280 |
| g001_i003 | 45.00% | 95.00% | 3.7973 |

Initial-population accuracy ranking changed from i002 > i003 > i001 > i000 at 0.01 to i000 > i003 > i002 > i001 at 0.0001. The paper-rate knee was g000_i002 (58.33%, 3.5491 GFLOPs); the low-rate knee was g001_i000 (97.78%, 4.5971 GFLOPs), with different compute/accuracy trade-offs. The low-rate knee checkpoint was reloaded, its validation accuracy, loss (0.1007931254) and FLOPs (4,597,086,004) matched, and selection and knee calculations were independently reproduced. Mean candidate wall times were approximately 31.73 and 26.60 seconds, respectively; this was not a controlled hardware timing benchmark.

These are fixed three-epoch validation scores from one training seed and one split; the search is tiny, and 0.0001 is not the paper candidate learning rate. No test-set predictions were made; dataset identity checks read file bytes only. No conclusion about full-search or final-model superiority follows. Outputs: experiments/paper_mode_dp/split_exact_groups_20261121/low_lr_paired_pilot_seed42_20261123/.

## Fixed initial candidates, paired training seeds (2026-11-23)

Compared the four pre-existing initial-population genomes under SGD 0.01 and
0.0001 for three epochs with training seeds 42, 52 and 62. All runs use the
same seed-42 deepened parent, dataset split, fixed masks, data/augmentation
seed and final-epoch validation protocol. Seed-42 scores and checkpoint hashes
were reused from the two prior paired pilots; 16 additional runs were trained
for seeds 52/62. Initial masks, parent hashes, dataset fingerprints, source
checkpoint hashes and per-structure FLOPs were checked. No model was evaluated
on the test split; dataset fingerprinting reads test files only for identity.

| Initial candidate | GFLOPs | LR 0.01: val mean ± sample SD | LR 0.0001: val mean ± sample SD |
| --- | ---: | ---: | ---: |
| g000_i000, unpruned | 4.6444 | 33.43% ± 15.33 pp | 97.31% ± 0.16 pp |
| g000_i001 | 3.8267 | 46.76% ± 16.38 pp | 91.20% ± 0.70 pp |
| g000_i002 | 3.5491 | 40.74% ± 17.23 pp | 90.56% ± 2.27 pp |
| g000_i003 | 3.7973 | 40.46% ± 8.10 pp | 92.13% ± 2.78 pp |

Accuracy-mean rankings were i001 > i002 > i003 > i000 at 0.01 and i000 >
i003 > i001 > i002 at 0.0001. For this fixed four-candidate set and objectives
mean validation error/FLOPs, the nondominated sets were {i001, i002} and
{i000, i002, i003}; preference [1, 2] would pick i001 and i000 respectively.
This is a retrospective decision on four candidates, not a new MODE search.
One newly trained checkpoint from each learning-rate branch was reloaded and
its validation accuracy, loss and FLOPs reproduced. The completed-run resume
check preserved all 24 recorded runs and verified checkpoint hashes; the 21
existing unit tests passed. Records:
`experiments/paper_mode_dp/split_exact_groups_20261121/fixed_candidates_multiseed_20261123/results.json`.

The original seed-42 architecture and three training seeds share one data split;
the candidates were previously exposed to the same validation set. These are
not independent architecture searches or new holdout datasets, and three seeds
do not establish generalization. The exploratory low learning rate is not the
paper rate. The older epoch-by-epoch diagnostic consumes validation iterators
between epochs; its results are a different protocol and must not be mixed
with this final-epoch-only candidate scoring.

## Two-generation multi-seed exploratory MODE search (2026-11-23)

Ran seed-42 search on the new split and its from-scratch deepened parent with
population 4, 2 generations, SGD 0.0001, 3 candidate-training epochs,
F0=0.4, Cr=0.1, floor+clip, initial keep probability 0.9 and candidate scoring
seeds 42/52/62. Candidate objectives are mean final-epoch validation error and
FLOPs. This is exploratory: the candidate rate differs from the paper's 0.01,
and the search is much smaller than 30 individuals and 40 generations. The
paper-rate pilot remains separately recorded. Data identity includes test-file
hashes, but model training and evaluation used train/validation only.

Twelve candidate slots were processed, with 10 distinct fresh evaluations
(30 model fine-tunings) and two identical-genome reuses. Final population:

| Candidate | Mean validation ± sample SD | GFLOPs | Parameters |
| --- | ---: | ---: | ---: |
| g001_i000 | 97.41% ± 0.32 pp | 4.5971 | 929,442 |
| g002_i000, duplicate of g001_i000 | 97.41% ± 0.32 pp | 4.5971 | 929,442 |
| g002_i001 | 81.94% ± 19.01 pp | 3.4011 | 724,538 |
| g002_i002, selected knee | 92.69% ± 1.70 pp | 3.7963 | 776,174 |

The knee's per-seed validation scores were 93.06%, 90.83% and 94.17%; seed 42
is the representative checkpoint because it is closest to the mean, not a
model that represents the average. Relative to the 949,091-parameter,
4.6444-GFLOP parent, its parameters and counted FLOPs are approximately 18.22%
and 18.26% lower respectively. The 92.69% value is a validation mean after
three epochs, not a test score or a post-200-epoch retraining result.

The three knee checkpoints were independently reloaded; validation accuracy,
loss and FLOPs matched, as did the recomputed mean. Both generations' paired
selection, nondominated front and knee were recomputed from the saved records.
The four initial masks' per-seed scores exactly matched the prior fixed-mask
experiment. The final front has four entries but only three distinct masks due
to a duplicate; diversity remains a concern, and duplicate reuse relies on
deterministic training under the same setup. These results are for one search
seed, one deepening parent and one split; three candidate fine-tuning seeds are
not independent architecture searches or independent data splits. Records:
`experiments/paper_mode_dp/split_exact_groups_20261121/group_mode_multiseed_2gen_low_20261123/`.

## New-seed knee stability check (2026-11-23)

Fixed the two-generation search knee `g002_i002` and initialized each run by
physically pruning the original, unpruned deepening parent; the previously
fine-tuned search checkpoints were not the training starting weights. Three
training seeds 72/82/92, disjoint from the search scoring seeds 42/52/62, used
SGD 0.0001 for three epochs on the same training and validation split.

| Training seed | Validation epoch 1 | Epoch 2 | Epoch 3 |
| ---: | ---: | ---: | ---: |
| 72 | 91.11% | 90.00% | 92.22% |
| 82 | 90.83% | 91.94% | 93.06% |
| 92 | 88.89% | 93.61% | 93.61% |

The fixed final-epoch mean was 92.96% ± 0.70 percentage points (sample SD),
versus 92.69% ± 1.70 pp for the search scoring seeds. All three final
checkpoints were reloaded and reproduced validation accuracy, loss and FLOPs.
Each intermediate validation observation preserves Python, NumPy, Torch, CUDA
and train-loader RNG states. A separate seed-72 run without intermediate
validation produced exactly the same final model tensors; the 22 existing
tests, including an RNG-restoration test, passed. Source search, parent and
dataset provenance checks were added to `validate_group_knee_independent.py`.

These are new training seeds, not a new dataset split or an independently
searched architecture; the knee was selected on the same validation data.
Prior projects also used some of these seed numbers on another split. No test
predictions were made and the result is not a 200-epoch retrained model.
Records:
`experiments/paper_mode_dp/split_exact_groups_20261121/group_knee_independent_20261123/results.json`.

## New-split knee retraining (completed 2026-11-23)

Started 200-epoch retraining of `g002_i002` from the completed two-generation
exploratory MODE search. The starting weights are its representative seed-42
search checkpoint (the closest individual score to the search mean), not an
average of model weights. Training uses seed 72 and SGD 0.0001, with train and
validation only; seed 72 was already used in the preceding short stability
check. Best checkpoint selection uses validation accuracy, with loss as a
tiebreaker, including the initial epoch-0 checkpoint.

At launch, PID 25920 was active, an epoch-level resume checkpoint existed and
stderr was empty. By the fifth epoch the recorded best validation accuracy was
96.39%; this is an early observation, not a completed result. Current progress
is in `experiments/paper_mode_dp/split_exact_groups_20261121/knee_retrain_seed72_20261123/manifest.json`;
logs are alongside that directory. The process may finish or stop after this
record was written; verify process identity and manifest for current status.
Each completed epoch saves optimizer and RNG states to `latest.pth`; checkpoints
are excluded from Git and require separate backup. Dataset fingerprints read
test files for identity, but no test-set model evaluation is performed by this
training. The run uses a small-search exploratory model, not full MODE-DP.

The run completed all 200 epochs; stderr was empty. The best validation
checkpoint was epoch 148: 99.44% (358/360) accuracy and 0.0342976987 loss.
The last epoch's validation accuracy was 98.89%. Reloading the final best
checkpoint reproduced the best validation accuracy and loss, with 776,174
parameters and 3.7963 GFLOPs. The data fingerprint, original parent and
representative source hashes, and saved checkpoint metadata matched the
retraining manifest. Final checkpoint SHA-256:
`c890cc0038d07842301bfc95af15cfd29cd396a1b7b868a6bbfa0bd4de74ecd4`.

This is one validation-selected retraining seed, using a validation set that
also guided architecture selection, and seed 72 was used in a previous
short-run diagnostic. It is not a test accuracy, an independently searched
architecture or a full paper-scale result. No model was evaluated on the test
split as part of the retraining or checkpoint verification.

## Additional new-split knee retraining seeds (completed 2026-11-23)

Started sequential 200-epoch retraining for seeds 82 and 92 using the same
selected knee, representative seed-42 search checkpoint, data fingerprint,
learning rate and other settings as the completed seed-72 run. Both seeds were
already used in the preceding three-epoch stability diagnostic. Seed 82 runs
first; seed 92 starts only after seed 82 finishes and its manifest is checked.
This is a fixed-structure, fixed-split training-seed comparison, not independent
architecture search or an independent dataset. The launcher does not evaluate
the test set; fingerprint checks read test-file bytes only.

At launch, launcher PID 23916 and seed-82 PID 18060 were active. Seed 82 had
completed four epochs, its best validation accuracy was 95.28%, its epoch-level
resume checkpoint existed, and both error logs were empty. This is only an
early observation; inspect the manifest and process identity for current status.
Progress is recorded at
`experiments/paper_mode_dp/split_exact_groups_20261121/knee_retrain_multiseed_20261123/progress.json`.
If interrupted, individual training can be resumed from its epoch checkpoint;
the sequential launcher itself does not automatically resume its queue.

Both additional runs completed all 200 epochs; launcher and child stderr logs
were empty. The final validation-selected checkpoints for all three seeds were
reloaded and reproduced their recorded validation accuracy, loss and FLOPs;
the parent/source hashes, checkpoint metadata, data fingerprint and retraining
settings matched. Each model has 776,174 parameters and 3.7963 GFLOPs.

| Retraining seed | Best epoch | Best validation accuracy | Validation loss | Epoch-200 validation accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 72 | 148 | 99.44% (358/360) | 0.03430 | 98.89% |
| 82 | 67 | 99.72% (359/360) | 0.04566 | 99.17% |
| 92 | 190 | 99.72% (359/360) | 0.02466 | 99.17% |

The best-epoch validation accuracy mean is 99.63% ± 0.16 percentage points
(sample SD). Best epochs were selected on the same validation set used during
the preceding search, so this can be optimistic and is not test accuracy.
The runs share the same fixed architecture, initial representative weights and
data split; they are not independent searches or data splits. No model was
evaluated on the test split during these runs or the reload verification.

## Fixed-knee three-seed test evaluation (2026-11-23)

After all three 200-epoch retrainings completed, fixed their validation-selected
checkpoints, hashes, dataset fingerprint and evaluation metrics in
`experiments/paper_mode_dp/split_exact_groups_20261121/knee_retrain_test_protocol_20261123.json`.
Evaluated every fixed checkpoint on the same new-split test set; no checkpoint
was selected based on these test results. Each checkpoint reproduced its best
validation accuracy and loss before test evaluation. Source and data hashes,
model identity and confusion matrix counts were verified.

| Retraining seed | Test accuracy | Test macro F1 |
| ---: | ---: | ---: |
| 72 | 99.44% (358/360) | 0.9944 |
| 82 | 98.61% (355/360) | 0.9861 |
| 92 | 98.89% (356/360) | 0.9889 |

Test accuracy mean was 98.98% ± 0.42 percentage points (sample SD); macro F1
mean was 0.9898 ± 0.0042 (sample SD). The models each have 776,174 parameters
and 3.7963 GFLOPs. Their 200-epoch checkpoints, test reports and confusion
matrices are retained locally; aggregate metadata is in
`experiments/paper_mode_dp/split_exact_groups_20261121/knee_retrain_test_aggregate_20261123.json`.

The three retraining seeds share one validation-selected architecture, common
initialization and the same test images; they are not independent searches or
independent test splits. This dataset was already used in previous experiments,
the split was derived from those same images, and source-coil independence and
near-duplicate overlap remain unresolved. Thus this is not a fresh external
blind test or a complete paper-scale reproduction. Comparison to historical
baselines on the old split is not a paired test on the new split.

## Same-split unpruned parent versus fixed pruning knee (2026-11-23)

Evaluated the from-scratch seed-42 unpruned parent on the current split and
re-evaluated the three already fixed, validation-selected pruned checkpoints
using the identical deterministic preprocessing and test images. Prior pruned
test accuracy, loss, macro F1, confusion matrices, hashes, FLOPs and parameter
counts were reproduced. The parent also reproduced its recorded validation
accuracy/loss before testing. Saved a row for each of the 360 test samples,
including its relative filename, true class and each model's prediction, in
`experiments/paper_mode_dp/split_exact_groups_20261121/paired_parent_pruned_20261123/predictions.json`.

| Model | Test accuracy | Macro F1 | Parameters | GFLOPs |
| --- | ---: | ---: | ---: | ---: |
| Unpruned parent, deepening seed 42 | 98.61% (355/360) | 0.9861 | 949,091 | 4.6444 |
| Pruned knee, retrain seed 72 | 99.44% (358/360) | 0.9944 | 776,174 | 3.7963 |
| Pruned knee, retrain seed 82 | 98.61% (355/360) | 0.9861 | 776,174 | 3.7963 |
| Pruned knee, retrain seed 92 | 98.89% (356/360) | 0.9889 | 776,174 | 3.7963 |

On these same images, seed 72 corrected three parent mistakes and introduced
no new mistakes; seed 82 corrected one and introduced one; seed 92 corrected
one and introduced none. These counts were independently recomputed from the
saved rows. Relative to the parent, the pruned architecture has 18.22% fewer
parameters and 18.26% fewer counted Conv/Linear FLOPs. This is one unpruned
parent compared with three correlated retrainings from its weights, not
independent architecture searches; the observed differences of 0--3 test
images do not establish general superiority or equivalence. The same 360 test
images and prior validation-driven architecture selection were used; the
dataset is not a fresh external holdout and source-coil independence remains
unverified. ResNet/MobileNet/DenseNet historical baselines used the old split
and still require from-scratch same-split training for a direct comparison.
The comparison protocol and full results are in the same output directory.

## Same-split baseline training queue (completed)

Started sequential random-initialization baseline training on
`datasets/NEU-CLS-split-exact-groups-20261121`: ResNet-50, MobileNetV3-Large
and DenseNet-121, each with seeds 42/52/62, 200 epochs, batch size 16 and SGD
0.001 without momentum or weight decay. Architecture initialization uses
`weights=None`; train/evaluation resizing, augmentation and class mapping use
the shared project pipeline. The best epoch is the first epoch reaching the
highest validation accuracy. The input pipeline uses an explicitly seeded
training DataLoader generator; older baseline scripts used a global generator,
so these are newly defined runs, not exact repeats of the old script RNG stream.

The queue fits and selects using only training and validation sets. Dataset
fingerprinting reads the test files for identity, but does not compute test
predictions. All nine baselines should be fixed before planning their common
test evaluation. The unpruned and pruned models already have test results on
this same reused dataset; it is not a fresh external blind holdout, and the
source-coil / near-duplicate limitations remain.

`train_baseline_new_split.py` saves full model, best state, optimizer and RNG
states at each completed epoch; `run_baselines_new_split.py` runs the queue
sequentially and supports `--resume` with the same settings. If a run stops
before its first epoch checkpoint, inspect the isolated stage before restart.
Existing model weights and datasets remain excluded from Git. A two-epoch
MobileNetV3 continuous-versus-resume check produced identical histories, best
states, final model tensors and loader-generator state; all three architecture
output shapes and complexity profiles were checked and 24 unit tests passed.

At launch, queue PID 15460 and ResNet-50 seed-42 PID 3100 were active. The
first run had completed four epochs and saved an epoch checkpoint; error logs
were empty. This is an early observation; inspect current process identity and
`experiments/baselines_new_split_20261123/progress.json` for up-to-date status.

All nine runs subsequently completed 200 epochs, with empty launcher and child
error logs. All nine best checkpoints were independently reloaded: validation
accuracy/loss, checkpoint hashes, dataset fingerprints, first-best epoch,
model parameter counts and Conv/Linear FLOPs matched their manifests.

| Model | Best validation accuracy: seed 42 / 52 / 62 | Mean ± sample SD | Parameters | GFLOPs |
| --- | --- | ---: | ---: | ---: |
| ResNet-50 | 98.33% / 96.67% / 98.33% | 97.78% ± 0.96 pp | 23,520,326 | 15.2513 |
| MobileNetV3-Large | 98.61% / 97.78% / 98.33% | 98.24% ± 0.42 pp | 4,209,718 | 0.8022 |
| DenseNet-121 | 98.89% / 98.33% / 98.61% | 98.61% ± 0.28 pp | 6,960,006 | 9.8733 |

Each score is selected as the first epoch with the best validation accuracy
among 200 epochs and can therefore be optimistic. The three seeds share a data
split and these are validation metrics, not test results. No baseline test
predictions were computed by training or this reload check. FLOPs count Conv2d
and Linear at two operations per multiply-accumulate, excluding BN, activation,
pooling and bias, the same convention used for the pruned D-DNN. The baselines
are independently initialized; the three pruned-model retrainings share their
source weights and structure, so their seed variability has a different scope.
The existing test split is derived from previously used images and is not a
fresh external blind test; source-coil independence remains unverified.

## Same-split baseline test evaluation (2026-11-26)

Evaluated the nine validation-selected checkpoints from the completed baseline
queue. The protocol recorded their SHA-256 hashes before inference. Each model
reproduced its validation accuracy, loss, parameters and FLOPs. Data fingerprint,
class order and the 360 test image IDs and labels matched the parent/pruned
comparison. All three seeds per baseline are included in the averages.

| Model | Test accuracy seed 42 / 52 / 62 | Mean ± sample SD | Mean Macro F1 | Parameters | GFLOPs |
| --- | --- | --- | ---: | ---: | ---: |
| ResNet-50 | 96.39% / 96.67% / 95.83% | 96.30% ± 0.42 pp | 0.9631 | 23,520,326 | 15.2513 |
| MobileNetV3-Large | 98.06% / 97.22% / 97.22% | 97.50% ± 0.48 pp | 0.9750 | 4,209,718 | 0.8022 |
| DenseNet-121 | 98.33% / 98.61% / 98.33% | 98.43% ± 0.16 pp | 0.9843 | 6,960,006 | 9.8733 |
| Unpruned D-DNN parent | 98.61% (single seed 42) | 98.61% | 0.9861 | 949,091 | 4.6444 |
| Pruned D-DNN knee | 99.44% / 98.61% / 98.89% (retraining seeds 72 / 82 / 92) | 98.98% ± 0.42 pp | 0.9898 | 776,174 | 3.7963 |

The pruned knee had the highest observed mean accuracy and the fewest
parameters. MobileNetV3-Large had the lowest counted Conv2d/Linear FLOPs.
The baselines start from random initialization, while the pruned seeds share
a search checkpoint. The standard deviations describe training-seed variation
on one test split. The matched-budget unpruned control is reported below.

The [baseline evaluation](experiments/baselines_new_split_20261123/test_evaluation_20261126/results.json)
includes per-run counts, confusion matrices and paired counts against the parent.
Accuracy, Macro F1 and confusion matrices were recomputed from the
[saved predictions](experiments/baselines_new_split_20261123/test_evaluation_20261126/predictions.json).
The [protocol](experiments/baselines_new_split_20261123/test_evaluation_20261126/protocol.json)
records the model and data identities. All 24 unit tests passed.

## Matched-budget unpruned retraining control (2026-11-26)

Started the unpruned control from `g000_i000_seed_42.pth`, the original
all-channel individual of the same search that selected `g002_i002`. Both
starting checkpoints inherit from the same deepened parent and have three
warm-up epochs with scoring seed 42 and SGD 0.0001. The unpruned source has
949,091 parameters and 4.6444 counted GFLOPs. It reproduces its original
97.22% validation accuracy before retraining.

The control queue takes training seeds 72, 82 and 92 and the 200-epoch
protocol from the completed pruned queue, including SGD 0.0001 and selection
by validation accuracy then loss, with epoch zero eligible. It checks
source hashes and data provenance. Each seed starts from the same unpruned
source. Model fitting and checkpoint selection use train/validation.
The setup matches the training budget for this selected architecture pair.

At launch, seed 72 had completed its first epoch and saved a resumable
checkpoint. The launcher and seed 72 error logs were empty. Seeds 82 and 92
were queued. See the [control progress](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/progress.json)
for live status. The existing 24 unit tests passed.

All three runs completed 200 epochs, and all launcher and child error logs
were empty. The unpruned checkpoints reproduced their validation accuracy and
loss. Checkpoint hashes, all-channel masks, parameter counts (949,091),
FLOPs (4.6444 GFLOPs), and training settings were verified. Below are
validation results for the matched retraining seeds.

| Seed | Unpruned best epoch | Unpruned best accuracy and loss | Pruned best accuracy | Accuracy at epoch 200, both arms |
| ---: | ---: | ---: | ---: | ---: |
| 72 | 166 | 99.44% (358/360), 0.02999 | 99.44% (358/360) | 98.89% |
| 82 | 199 | 99.44% (358/360), 0.03021 | 99.72% (359/360) | 99.17% |
| 92 | 138 | 99.44% (358/360), 0.02942 | 99.72% (359/360) | 99.17% |

Best validation accuracy was 99.44% ± 0.00 percentage points for the
unpruned control and 99.63% ± 0.16 for the pruned arm (sample SD).
The mean gap was 0.19 percentage points. The selected checkpoints used the
same validation images as the search.

### Matched-budget test evaluation (2026-11-26)

Verified all six checkpoint hashes and the matched retraining settings before
inference. The three unpruned checkpoints reproduced their validation scores
and were evaluated on the same 360 test images as the three pruned
checkpoints. Alignment used both image ID and ground-truth label. The pruned
metrics were recomputed from the saved predictions.

| Retraining seed | Unpruned test accuracy | Pruned test accuracy | Pruned minus unpruned | Unpruned-only correct / pruned-only correct |
| ---: | ---: | ---: | ---: | ---: |
| 72 | 99.44% (358/360) | 99.44% (358/360) | 0.00 pp | 1 / 1 |
| 82 | 99.72% (359/360) | 98.61% (355/360) | −1.11 pp | 4 / 0 |
| 92 | 99.44% (358/360) | 98.89% (356/360) | −0.56 pp | 2 / 0 |
| Mean ± sample SD | 99.54% ± 0.16 pp | 98.98% ± 0.42 pp | −0.56 ± 0.56 pp | — |

Mean Macro F1 was 0.9954 for the unpruned arm and 0.9898 for the pruned
arm. Pruning reduced parameters from 949,091 to 776,174 (18.22%) and counted
Conv2d/Linear FLOPs from 4.6444 to 3.7963 GFLOPs (18.26%). The paired scores
describe the observed trade-off for one parent, one selected pruning mask and
one fixed test split. The standard deviations describe variability across
retraining seeds.

Both arms' accuracy, Macro F1 and paired counts were independently recomputed
from the saved test predictions. The existing 24 unit tests passed.
[Frozen protocol](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/protocol.json) ·
[Results](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/results.json) ·
[Per-image predictions](experiments/paper_mode_dp/split_exact_groups_20261121/unpruned_retrain_control_20261126/test_evaluation_20261126/predictions.json)

## Candidate learning-rate trajectory and BatchNorm diagnosis (2026-11-26)

Replayed the all-channel candidate `g000_i000` and the fixed pruned
candidate `g000_i002` from the same deepened parent. Both ran three epochs
from inherited weights with plain SGD and learning rates 0.01 and 0.0001,
each paired across seeds 42, 52 and 62. Measured validation before training
and after each epoch. The validation and calibration iterators used separate
random-number generators to preserve the training stream.

| Candidate | SGD rate | Before training | Validation after epochs 1 / 2 / 3 | Validation loss after epochs 1 / 2 / 3 |
| --- | ---: | ---: | --- | --- |
| All-channel | 0.01 | 98.06% | 38.80% / 47.31% / 33.43% | 1.8316 / 2.4757 / 3.0540 |
| All-channel | 0.0001 | 98.06% | 97.87% / 97.59% / 97.31% | 0.0798 / 0.0886 / 0.0904 |
| Fixed pruned | 0.01 | 16.67% | 28.70% / 47.59% / 40.74% | 2.1786 / 1.7323 / 2.3892 |
| Fixed pruned | 0.0001 | 16.67% | 87.69% / 87.96% / 90.56% | 0.5313 / 0.4707 / 0.3609 |

Values are three-seed means. The 0.01 branch lost accuracy in the first
epoch even with every channel retained. The pruned candidate began at 16.67%
in both branches and recovered more slowly at 0.01. All 36 training-epoch
records and all 12 final validation scores matched the final-only
fixed-candidate comparison, with loss verified to an absolute tolerance of
`1e-6`. Neither branch made test predictions.

Each epoch also tested a copy of the trained model after resetting only
BatchNorm running statistics. One unaugmented pass over the training split
re-estimated the statistics using cumulative batch averages. This first pass
preserved file order, which yielded 64 single-class batches out of 68.
[Trajectory and sequential recalibration results](experiments/paper_mode_dp/split_exact_groups_20261121/candidate_lr_bn_diagnosis_20261126/results.json).

To check batch composition, reloaded the 12 final checkpoints and matched
their SHA-256 hashes and original validation scores. Re-estimated the
statistics with the same unaugmented training images shuffled using the
training seed plus 10,000. Both recalibration methods use the same trained
parameters and differ in how the training images are batched.

| Candidate | SGD rate | Original BatchNorm statistics | Sequential calibration | Shuffled calibration |
| --- | ---: | ---: | ---: | ---: |
| All-channel | 0.01 | 33.43% | 54.26% | 59.72% |
| All-channel | 0.0001 | 97.31% | 57.04% | 97.04% |
| Fixed pruned | 0.01 | 40.74% | 53.80% | 58.06% |
| Fixed pruned | 0.0001 | 90.56% | 53.43% | 92.22% |

Using shuffled batches, the mean gains at 0.01 were 26.30 percentage points
for the all-channel candidate and 17.31 points for the pruned candidate.
The corresponding cross-entropy losses fell from 3.0540 to 1.0440 and
from 2.3892 to 1.0310. The 0.01 checkpoints still trailed the recalibrated
0.0001 checkpoints by 37.31 and 34.17 percentage points. BatchNorm statistics
therefore explain part of the drop for these candidates. The remainder calls
for further investigation of the candidate training trajectory. The result
covers one parent, two masks and three paired training seeds on a single
validation split. All 24 existing unit tests passed.
[Calibration batch-order comparison](experiments/paper_mode_dp/split_exact_groups_20261121/candidate_bn_calibration_order_20261126/results.json).

## Candidate ranking and Pareto front after BatchNorm recalibration (2026-11-26)

Reloaded all 24 final-epoch checkpoints from the fixed initial population
(four masks, two learning rates and three seeds). Each checkpoint matched its
recorded SHA-256, mask, original validation accuracy, loss and FLOPs. For
each model, re-estimated BatchNorm running statistics using the same shuffled,
unaugmented training pass as above (training seed plus 10,000), then evaluated
the same validation images again. Direct tensor comparisons confirmed that
the recalibration preserved trainable parameters in all 24 runs. The 12
previous shuffled-calibration results also reproduced.

| Candidate | GFLOPs | SGD 0.01 original → recalibrated | SGD 0.0001 original → recalibrated |
| --- | ---: | ---: | ---: |
| `g000_i000` (all-channel) | 4.6444 | 33.43% → 59.72% | 97.31% → 97.04% |
| `g000_i001` | 3.8267 | 46.76% → 64.81% | 91.20% → 90.46% |
| `g000_i002` | 3.5491 | 40.74% → 58.06% | 90.56% → 92.22% |
| `g000_i003` | 3.7973 | 40.46% → 51.85% | 92.13% → 93.15% |

Each accuracy is the mean for seeds 42, 52 and 62. The Pareto objectives were
one minus mean validation accuracy and counted FLOPs, with knee preference
`[1, 2]`. IDs below omit the common `g000_` prefix.

| SGD rate | Original accuracy ranking | Recalibrated accuracy ranking | Pareto front under both scores | Knee under both scores |
| --- | --- | --- | --- | --- |
| 0.01 | i001 > i002 > i003 > i000 | i001 > i000 > i002 > i003 | i001, i002 | i001 |
| 0.0001 | i000 > i003 > i001 > i002 | i000 > i003 > i002 > i001 | i000, i003, i002 | i000 |

The mean-score fronts and knees were stable even though the accuracy rankings
changed. The per-seed results were more sensitive. At 0.01, seed 42's knee
moved from i002 to i001, and the front composition changed for seeds 42 and 52.
At 0.0001, seed 62's front changed and all three seeds picked i000 in both
conditions. These results cover four fixed masks from one search population.
Calibration and the subsequent validation averaged 6.29 seconds per
checkpoint on this run. All 24 existing unit tests passed, and rankings,
Pareto fronts and knees were independently recomputed from saved per-seed
scores. [Candidate comparison results](experiments/paper_mode_dp/split_exact_groups_20261121/candidate_bn_pareto_20261126/results.json).

## Medium-scale 0.01 MODE search (2026-11-26)

Checked Algorithm 3 (PDF page 7), the adaptive factor in Eq. (13), and
Table II (PDF page 8) in the supplied paper. Algorithm 3 applies floor
after crossover. The repository additionally clips to the binary domain
and restores the first bit of an empty channel group. When the parent and
donors are binary and the adaptive factor lies strictly between zero and
one, floor plus clip can remove a retained channel, while reactivating a
channel requires the empty-group repair. The synthetic 8-individual operator
check on this parent showed this directionality across the five tested
population seeds. [Operator audit](experiments/paper_mode_dp/split_exact_groups_20261121/medium_binarization_audit_20261126/results.json).

Used eight initial individuals and three offspring generations (32 slots),
the fixed seed-42 deepened parent and current NEU-CLS split, and search and
candidate-training seed 42. Each distinct mask started from the inherited
parent weights and ran three epochs of SGD at 0.01. Settings were
`F0=0.4`, `Cr=0.1`, `floor_clip`, one full-channel initial mask and
0.9 initial retention probability for the other masks. Exact same-run masks
reuse their original scores and checkpoints. Survivor selection uses the
existing pairwise dominance and crowding rules, with validation error and
FLOPs as the objectives. This search uses train/validation scoring.

Paused after the first three initial candidates and resumed with the same
configuration and saved RNG state. The first four initial candidates matched
the earlier 0.01 pilot on masks, metrics, training histories and all checkpoint
tensors. The paused records were preserved in the resumed search.
[Paused state](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_seed42_20261126/paused_search_state.json).

| Generation | Fresh evaluations / slots | Unique survivor masks / 8 | Mean pairwise Hamming distance | Unique Pareto masks | Knee | Validation accuracy | GFLOPs |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Initial | 8 / 8 | 8 / 8 | 15.72% | 2 | `g000_i007` | 64.44% | 3.6623 |
| 1 | 7 / 8 | 7 / 8 | 15.62% | 5 | `g001_i006` | 65.83% | 3.6902 |
| 2 | 7 / 8 | 8 / 8 | 14.12% | 3 | `g002_i003` | 72.78% | 3.5560 |
| 3 | 6 / 8 | 6 / 8 | 15.63% | 4 | `g002_i003` | 72.78% | 3.5560 |

The final knee reproduced **262/360 (72.78%)** validation accuracy,
cross-entropy loss **0.779923**, **742,164** parameters and **3,556,010,124**
FLOPs after checkpoint reload. FLOPs fell by **23.43%** relative to the
all-channel candidate (4,644,409,730). The final Pareto front had five
entries across four masks, with a cached copy of the selected knee.

Replaying the actual donor and crossover draws reproduced all 32 masks,
parent links, survivor populations and the saved RNG state. The 24
offspring had 43 raw coordinates below zero and 256 above one. The clipped
and repaired masks had 238 flips from one to zero, zero flips from zero to
one, and zero repaired empty groups. Four slots reused exact masks. The
paused prefix and all 28 checkpoint SHA-256 hashes were verified, and the
24 existing unit tests passed.

The pause and resumed processes took **792.28 seconds** combined (13 min
12 s). Fresh candidate evaluations averaged **28.00 seconds**, and the
28 checkpoints used **91,933,676 bytes (87.68 MiB)**. The complete search
directory including metadata used **89.19 MiB** after the audit. A linear
projection for 1,230 fresh single-seed slots is about **9.57 hours** and
**3.76 GiB** of checkpoints using this run's means. Actual cache hits,
candidate sizes and runtime overhead will vary across a larger search.

The result covers one search seed and one validation split. Candidate
evaluation uses the three-epoch search budget. The new knee and front can
be rescored with additional candidate-training seeds before expanding the
search. [Trajectory audit](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_seed42_20261126/trajectory_audit.json) ·
[Search result](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_seed42_20261126/summary.json) ·
[Process timing](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_seed42_20261126/process_timing.json).

## Multi-seed rescoring of the medium-search front (2026-11-26)

Fixed the four unique masks on the completed seed-42 front. The
`g003_i002` entry reused the `g002_i003` mask and its original training
record. Scores for seed 42 come from the search. For seeds 52 and 62, each
mask started again from the same deepened parent and trained for three
epochs with SGD 0.01. The protocol used the same training and validation
split and final-epoch scoring. All eight new runs completed, with a recorded
combined candidate time of **289.38 seconds**.

| Candidate | GFLOPs | Seed 42 | Seed 52 | Seed 62 | Mean 52/62 | Mean ± sample SD, all three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `g002_i002` | 3.480127 | 62.78% | 48.61% | 34.17% | 41.39% | 48.52% ± 14.31 pp |
| `g003_i001` | 3.443643 | 51.11% | 51.67% | 48.06% | 49.86% | 50.28% ± 1.94 pp |
| `g002_i003` | 3.556010 | 72.78% | 60.56% | 32.50% | 46.53% | 55.28% ± 20.65 pp |
| `g003_i004` | 3.441966 | 44.72% | 46.39% | 35.56% | 40.97% | 42.22% ± 5.83 pp |

Using the original seed 42 alone, all four masks were on the Pareto
front and `g002_i003` was the knee. The mean for the two additional seeds
put `g003_i001` and `g003_i004` on the front. The all-seed mean also
retained `g002_i003`, which had the highest mean validation accuracy with
seed 42 included. Both multi-seed comparisons selected `g003_i001` at
preference `[1, 2]`. The same mask ranked first by validation accuracy
across the two additional seeds. These comparisons measure training-seed
sensitivity for the fixed four-mask set on the current validation split.
[Rescoring results](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_front_rescore_20261126/results.json).

Reloaded all 12 checkpoints and reproduced validation accuracy, loss,
parameter count and FLOPs. An independent calculation from the validation
counts matched the reported rankings, fronts and knees. The original
knee's seed-62 run was repeated from the parent to investigate its 32.50%
validation accuracy. The replay reproduced **117/360**, loss **2.543781**,
each epoch's training metrics and every saved model tensor. The batch
passed all checks and the original scores were retained. All 24 unit tests
passed. [Verification and targeted replay](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_medium_front_rescore_20261126/verification.json).

## Paired search-time versus post-search multi-seed scoring (2026-11-26)

Compared two four-individual, two-generation searches using the same
seed-42 parent, initial masks, search seed, data split and duplicate-mask
cache policy. Both started every candidate from inherited parent weights
and used three SGD epochs at 0.01 with final-epoch validation. The initial
masks and their seed scores were reused from the earlier fixed-candidate
comparison after verifying hashes, stored masks and source provenance.

- The single-seed search used seed 42 for each selection decision, then
  rescored the unique masks of its final front with seeds 52 and 62.
- The multi-seed search used the mean score of seeds 42, 52 and 62 for
  every candidate before deciding which parents and offspring survived.

The reported strategy training counts include the earlier initial-mask
evaluations. Current process timings start with the shared initial
scores already loaded. The two policies use the same final scoring seeds
and the same knee preference `[1, 2]`.

| Policy | Search seed-trainings | Front rescoring | Total policy trainings | New trainings in this run | Current process time | Final knee | Three-seed validation mean ± sample SD | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Single seed, then front rescoring | 10 | 4 | 14 | 10 | 355.77 s | `g002_i001` | 43.43% ± 10.10 pp | 3.2916 |
| Three seeds during search | 27 | 0 | 27 | 15 | 473.20 s | `g001_i002` | 57.22% ± 9.09 pp | 3.4280 |

Initial masks and first-generation offspring masks matched exactly. The
survivor paths diverged once the policies selected using their respective
scores. The single-seed search's front contained two masks after generation
two. After rescoring, `g002_i001` dominated the original knee `g000_i002`
and became the sole front member. The three-seed search ended with three
distinct survivor masks and `g001_i002` as the sole front member. The
three-seed policy gained **13.80 percentage points** in the final scoring
seeds, with **4.14%** more knee FLOPs and **1.93 times** as many policy
trainings. The actual time ratio for the resumed processes was **1.33**.
The policy checkpoints, including referenced initial weights, totalled
**44.02 MiB** and **89.25 MiB**, respectively. Nine common mask/seed
combinations agreed on validation scores and checkpoint tensors.
[Paired strategy results](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_scoring_pair_20261126/comparison.json).

### Check with two additional training seeds

Rebuilt both selected masks from the deepened parent and rescored them
with seeds 72 and 82. These seeds were absent from both policies' selection
scores. The training budget stayed at three epochs and the validation split
was the same. These four runs are separate from the policy training counts
above.

| Selection policy | Seed 72 | Seed 82 | Mean ± sample SD |
| --- | ---: | ---: | ---: |
| Single seed, then front rescoring | 56.11% | 50.28% | **53.19% ± 4.12 pp** |
| Three seeds during search | 35.28% | 33.06% | **34.17% ± 1.57 pp** |

The order of the two selected knees reversed. On the additional seeds,
the post-search knee scored **19.03 percentage points** higher and used
fewer FLOPs. This is one paired search with one parent and two follow-up
training seeds on the same validation split. Both selected checkpoints
and all four additional checkpoints reproduced their validation accuracy,
loss and FLOPs after reload. Pareto fronts and knees were independently
recomputed from validation counts. All 24 unit tests passed.
[Additional-seed runs](experiments/paper_mode_dp/split_exact_groups_20261121/paper_lr_scoring_pair_20261126/independent_knees/results.json).

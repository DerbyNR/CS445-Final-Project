# Findings and experiment record

Updated December 2, 2026. These are development experiments for the CS 445
project, not a claim of universal AI-music detection. Setup and commands are in
[README.md](README.md). Suno evaluation and the checkpoint report are deferred
until after this stage's findings have been reviewed together.

## Research questions

1. Does mixed spectral augmentation preserve strong clean-audio classification?
2. Does it improve robustness to familiar filters and transfer to transformations
   not present in training?
3. Does it improve detection of generators excluded from training?

Balanced accuracy averages real-class and fake-class recall equally. Chance
performance is 50% under random guessing. Fake is the positive class; the
decision threshold is 0.5. Ordinary accuracy, precision and F1 depend on the
evaluation class proportions and are reported separately.

## Main takeaways from the completed three-seed stage

- Clean balanced accuracy stayed high: **98.55 ± 0.24% baseline versus
  99.00 ± 0.32% augmented**. The mean difference is +0.45 percentage points,
  but its conditional source-bootstrap interval includes zero. This is not a
  demonstrated universal improvement in clean detection.
- **MP3 benefits repeated in all three seeds**: mean improvements were +1.26
  points at 128 kbps and +1.54 at 64 kbps. Suppressing the new 2,000–2,500 Hz
  band also improved in every seed, by about 0.91 points on average. These are
  limited transfer benefits under particular transformations.
- **Noise and pitch shifts remain major failures.** At 20 dB noise, mean BA was
  60.67% baseline / 60.03% augmented. Augmented models retained 100% real recall
  but detected only 20.06% of fakes. Pitch-shifted performance was also weak and
  lower on average with augmentation. The models often miss altered fakes;
  strong clean performance does not establish broad robustness.
- **Seed variability changes the interpretation.** For the unseen 2 kHz
  low-pass setting, augmentation differences were +1.21, −2.87, and +8.22
  points. Positive source-bootstrap intervals for these fitted-model means do
  not establish a stable improvement across future training runs. Report
  training-seed SD separately; do not select the winning seed.
- The PSD reference performs well on clean audio but has different failure
  modes: better noise performance, worse MP3 performance. The separate
  normalization-order control barely changes its selected-condition results.
  Neither similar clean scores nor these failures identify the CNN's precise
  features or prove architectural artifacts. Source/codec confounds remain.

These results concern **known generators under unfamiliar transformations**.
They do not establish detection of a generator absent from training. Suno and
the reserved final test remain for the next stage.

## Data, splits, and limitations

- All 27,605 official FakeMusicCaps fake recordings were downloaded. The pinned
  community real-audio mirror contains 4,574 MusicCaps source IDs, rather than
  all 5,521 original MusicCaps sources.
- Full ten-second preparation retained **4,572 matched source groups / 27,432
  recordings**: one real and five generated versions per source. Two source
  groups were excluded because exact audio duplicates linked them to other IDs.
- Source roles: 3,159 training, 338 checkpoint validation, 338 development
  evaluation, 676 protected final-test, and 61 reserved external source groups.
  Every version of a source stays in one role. Final-test IDs never appeared in
  the pilot; duplicate groups inherit previous exposure.
- Training samples real and fake classes with equal probability while retaining
  access to all five fake versions. Development evaluation contains five fakes
  per real, so balanced accuracy is the primary metric.
- Real and fake audio may differ in prior codecs, acquisition, musical content,
  or bandwidth. Matched captions do not mean identical musical performances.
  Resampling to 16 kHz mono does not remove all such differences. Source-ID
  grouping does not establish artist/song disjointness across different IDs.
- Checksum and duplicate audits are in [results/data-audit](results/data-audit).
  Audio, transformed caches, and model weights remain local and untracked.

## Original pilot: three training seeds

500 source groups, one real plus one fake per source; 350/75/75 groups for
training/validation/evaluation. Centered eight-second inputs; 700,786-parameter
residual CNN. Seeds 445/446/447 used the same evaluation source pairs.

Mean development balanced accuracy:

| Condition | Baseline | Mixed augmentation |
| --- | ---: | ---: |
| Clean | 88.22% | 90.00% |
| Low-pass 4 kHz | 82.00% | 88.44% |
| High-pass 300 Hz | 86.67% | 89.56% |
| Suppress 500–1,000 Hz band | 64.89% | 90.22% |

![Pilot results](results/summary/three_seed_robustness.png)

Augmentation helped on these familiar filter conditions, especially band
suppression. Error bars show sample SD across training seeds, not independent
test sets or confidence intervals. This does not establish transfer to a new
transformation family or generator.

## Smaller-model generator-held-out experiments

For each of five folds, exclude one generator and its 100 evaluation source
pairs from training/validation. Train on 350 other source pairs, select using
50 validation pairs. This reuses the pilot pool as development data. Different
generator folds contain different source cohorts.

Three-seed mean clean balanced accuracy:

| Excluded generator | Baseline | Broad filters | Broad + band suppression |
| --- | ---: | ---: | ---: |
| AudioLDM2 | 67.5% | 63.7% | 63.2% |
| MusicGen | 61.7% | 61.8% | 63.8% |
| MusicLDM | 59.8% | 61.0% | 63.3% |
| Mustango | 88.2% | 89.7% | 88.2% |
| Stable Audio Open | 58.5% | 56.0% | 57.0% |
| Macro average | 67.1% | 66.4% | 67.1% |

![Generator transfer](results/transfer-summary/three_seed_generator_transfer.png)

**No consistent generator-transfer improvement.** The full-data larger model
has not undergone generator-held-out training or Suno evaluation yet.

Additional single-seed development diagnostics:

| Candidate | Result |
| --- | --- |
| Smooth random EQ, 50% clean / 50% EQ at eight anchors, ±6 dB | 68.5% macro generator-transfer BA, versus matched baseline 70.6%; no overall improvement |
| Subtract each frequency bin's temporal mean before normalization | 67.6% baseline / 66.2% broad-augmented macro BA; no overall improvement over the original representation |

These candidates were not promoted to the full-data comparison. Individual
plots and source snapshots remain in their results directories.

## Full-data model pair: seed 445

Ten-second inputs, log-power STFT (FFT size 512, hop 128), residual CNN with
64/128/256/512 channels and 11,171,266 parameters. Adam with learning rate 1e-4,
batch size 16, up to 60 epochs, and early stopping after 10 epochs without a
better clean-validation checkpoint. Baseline stopped after 34 epochs and selected
24; augmented stopped after 36 and selected 26.

Mixed augmentation uses 50% original audio and equal shares of low-pass
(3–7 kHz), high-pass (100–500 Hz), and training-derived 500–1,000 Hz suppression.
It is applied to both classes. All other training choices and source splits are
matched. The expanded-data improvement over the pilot cannot be attributed to
one factor: data, width, duration, STFT hop and optimizer changed together.

| Development condition | Baseline BA | Augmented BA |
| --- | ---: | ---: |
| Clean | 98.55% | 98.73% |
| Low-pass 4 kHz | 97.90% | 97.90% |
| High-pass 300 Hz | 98.88% | 98.96% |
| Suppress 500–1,000 Hz | 97.90% | 98.70% |

![Full-data seed 445](results/full-summary/development_results.png)

Clean ordinary accuracy: 99.16% baseline and 99.26% augmented (17 versus 15 errors
among 2,028 recordings). Clean BA difference +0.18 percentage points, paired
source-bootstrap 95% interval −0.39 to +0.77. Band-suppression difference +0.80
points, interval +0.15 to +1.57. These pointwise intervals condition on this one
fitted pair; they do not measure training randomness or correct for testing
multiple conditions. The stronger baseline is already robust on these filters.

## Spectral diagnostics and the literature connection

A StandardScaler + logistic regression classifier on 4,096 log Welch-PSD bins
achieved **97.99% clean development BA** on the same full-data split. Its C value
was selected using clean validation. This shows long-term spectral statistics
are informative; it does not prove the CNN uses those same statistics or that
their origin is necessarily architectural rather than musical/source-related.

The suppression band was chosen by the largest absolute mean real/fake spectral
difference among 500 Hz candidate bands using training audio only. It is
**data-driven band suppression**, not verified architectural-artifact removal.
The finer-resolution training-only audit records repeated spectral differences;
musical pitch and codecs remain alternative explanations.

![Training-only spectra](results/training-spectral-audit/training_paired_spectra.png)

Afchar et al.'s [Fourier paper](https://arxiv.org/abs/2506.19108) relates peak
patterns to decoder upsampling structure. Mapping actual decoder configurations
to predicted peaks and testing selective suppression is future work. Our current
band selection does not implement that architecture-derived method.

The 99.8% result in [Afchar et al.](https://arxiv.org/abs/2501.10111) used FMA and
autoencoded reconstructions under a different task/protocol. Our results are not
a direct reproduction or a numerical comparison on the same benchmark.

## December 2: unfamiliar transformations and full-data replication

The [fixed plan](results/robustness-plan.json) was recorded before viewing the
new transformation outcomes. It follows earlier development results and is not
preregistration. Checkpoints and thresholds remain frozen during evaluation.
Seeds 446/447 repeat the same full-data baseline/augmentation configuration.

Familiar filters remain reference conditions. New tests include cutoffs outside
training ranges, new suppression bands, white noise at 30/20 dB SNR, nominal ±2
semitone pitch shifts with duration correction, and MP3 at 128/64 kbps. The same
transformed recordings are used for both classes, models and training seeds.
Applying the same new codec to both classes tests sensitivity but does not
eliminate different prior compression histories. No new manipulation is added
to training in this stage.

<!-- ROBUSTNESS_RESULTS_START -->
Completed on the fixed development corpus: **338 source groups / 2,028 recordings**.
CNN entries are mean ± sample SD across training seeds 445/446/447.
The frozen PSD reference is one fitted classifier, not three replications.
All conditions and severities were fixed before viewing these outcomes.

| Condition | Baseline BA | Mixed-augmented BA | PSD reference BA |
| --- | ---: | ---: | ---: |
| clean | 98.55 ± 0.24% | 99.00 ± 0.32% | 97.99% |
| lowpass_4000 | 97.92 ± 0.59% | 98.30 ± 0.67% | 97.87% |
| highpass_300 | 98.86 ± 0.24% | 99.20 ± 0.22% | 96.42% |
| train_selected_notch | 98.11 ± 0.19% | 98.94 ± 0.33% | 50.74% |
| lowpass_2000 | 90.79 ± 3.03% | 92.98 ± 2.85% | 95.77% |
| highpass_800 | 98.52 ± 0.57% | 99.16 ± 0.19% | 80.62% |
| notch_2000_2500 | 97.72 ± 0.16% | 98.63 ± 0.17% | 59.91% |
| notch_4500_5000 | 96.03 ± 2.31% | 97.46 ± 0.99% | 57.72% |
| noise_snr30 | 75.02 ± 2.33% | 75.72 ± 4.25% | 92.75% |
| noise_snr20 | 60.67 ± 0.85% | 60.03 ± 2.89% | 82.31% |
| pitch_minus2 | 61.84 ± 5.61% | 59.72 ± 1.30% | 53.55% |
| pitch_plus2 | 60.70 ± 3.04% | 58.46 ± 0.90% | 50.38% |
| mp3_128 | 97.38 ± 1.08% | 98.64 ± 0.44% | 58.34% |
| mp3_64 | 96.62 ± 1.42% | 98.16 ± 0.62% | 58.49% |

Clean-audio secondary metrics (means across CNN seeds; PSD is one fit):

| Model | Ordinary accuracy | Real recall | Fake recall | Fake precision | Fake F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 99.10% | 97.73% | 99.37% | 99.55% | 99.46% |
| augmented | 99.19% | 98.72% | 99.29% | 99.74% | 99.52% |
| psd | 98.42% | 97.34% | 98.64% | 99.46% | 99.05% |

Paired differences, augmented minus baseline, in **percentage points**.
The intervals resample source groups while keeping models, seeds and all
versions paired; the mean is taken across the three fitted model pairs.
They condition on these models and do not combine source and seed uncertainty.

| Condition | Mean difference | Pointwise source-bootstrap 95% interval |
| --- | ---: | ---: |
| clean | +0.45 | [-0.05, +1.01] |
| lowpass_4000 | +0.38 | [-0.13, +0.93] |
| highpass_300 | +0.35 | [-0.07, +0.78] |
| train_selected_notch | +0.84 | [+0.31, +1.40] |
| lowpass_2000 | +2.19 | [+1.35, +3.06] |
| highpass_800 | +0.64 | [+0.17, +1.13] |
| notch_2000_2500 | +0.91 | [+0.45, +1.35] |
| notch_4500_5000 | +1.43 | [+0.92, +1.95] |
| noise_snr30 | +0.70 | [+0.16, +1.22] |
| noise_snr20 | -0.64 | [-1.08, -0.21] |
| pitch_minus2 | -2.12 | [-3.04, -1.22] |
| pitch_plus2 | -2.24 | [-2.84, -1.56] |
| mp3_128 | +1.26 | [+0.80, +1.81] |
| mp3_64 | +1.54 | [+0.95, +2.16] |

`lowpass_4000`, `highpass_300`, and `train_selected_notch` are familiar augmentation conditions.
`lowpass_2000`, `highpass_800`, and the two new notch bands test new
settings within familiar filter families. Noise, pitch shifting and MP3
test transformation families absent from training. These distinctions
must not be collapsed into a single universal-robustness claim.

Clean mean BA difference: **+0.45 percentage points**.
At MP3 64 kbps, baseline mean real/fake recalls were **97.73% / 95.50%**.
At MP3 64 kbps, augmented mean real/fake recalls were **98.13% / 98.19%**.
At MP3 64 kbps, psd mean real/fake recalls were **17.16% / 99.82%**.

Novel conditions with positive pointwise difference intervals: `lowpass_2000`, `highpass_800`, `notch_2000_2500`, `notch_4500_5000`, `noise_snr30`, `mp3_128`, `mp3_64`.
Novel conditions with negative pointwise difference intervals: `noise_snr20`, `pitch_minus2`, `pitch_plus2`.
These are descriptive multiple-condition comparisons without a multiplicity correction.

![All fixed conditions](results/robustness-summary/robustness_by_condition.png)

![Paired model differences](results/robustness-summary/paired_differences.png)

![Per-class recalls on selected fixed conditions](results/robustness-summary/class_recalls.png)

Full per-seed metrics, per-generator recalls, probabilities, checkpoint hashes,
frozen transformation provenance and audit records are saved with the runs.
**Suno and the reserved final test were not evaluated.**
<!-- ROBUSTNESS_RESULTS_END -->

## PSD normalization-order control

After inspecting the first model pair's outcomes, we checked whether the PSD
reference's pre-transformation RMS normalization explained its different
failures. This is an explicitly post-hoc diagnostic with the same frozen PSD
weights, not another fitted model or a change to the primary CNN evaluation.
We repeated RMS normalization after transforming the audio on four conditions:

| Condition | Original PSD pipeline BA | Post-transform RMS BA |
| --- | ---: | ---: |
| Clean | 97.99% | 97.99% |
| White noise, 20 dB SNR | 82.31% | 82.34% |
| Pitch −2 semitones | 53.55% | 53.55% |
| MP3, 64 kbps | 58.49% | 58.49% |

The large differences between CNN and PSD behavior in these conditions are not
explained by this normalization-order change. This does not identify which
features either classifier uses. Predictions and the executed source are in
[results/psd-normalization-control](results/psd-normalization-control).

## Reserved next-stage evaluation

Suno is deliberately deferred at the user's request. Its prepared benchmark has
61 real and 243 fake clips from 61 source groups. All are excluded from full-data
training/validation; 48 source IDs appeared in the earlier pilot and 13 are fresh
relative to the whole project. Future evaluation should report both the whole
set and the fresh subset, with related versions grouped for uncertainty.
This older 2024 Suno V3 set does not establish performance on current generators.
The separate 676-source final test also remains unused.

# CS 445 Final Project

This James Madison University CS 445 research project investigates whether
spectral augmentation improves the robustness of AI-generated music detection.
We plan to compare a baseline residual CNN inspired by ResNet18 with a classifier
trained on mixed original and spectrally augmented audio, measuring balanced
accuracy, robustness, precision, recall, and F1. The repository includes metadata
inspection and a small, paired audio training experiment.

The main research question is whether spectral augmentation improves robustness
to frequency manipulation while preserving strong clean-audio performance.
Transfer to unseen generators is a separate evaluation: good filtering results
do not establish generator generalization.

## Dataset

We use [FakeMusicCaps on Hugging Face](https://huggingface.co/datasets/DeepFense/FakeMusicCaps).
The `DeepFense/FakeMusicCaps` repository provides a small Parquet metadata table
containing recording IDs, audio file paths, labels, and dataset names. Loading
this table does not download the audio corpus. Its current metadata contains only
the `spoof` label, so real recordings will also be needed for future binary
classification experiments.

## Installation

For metadata inspection, Python and the Hugging Face `datasets` package are enough.
The training pipeline also uses PyTorch, NumPy, SciPy, SoundFile, PyArrow,
scikit-learn, and Matplotlib. The local GPU setup was checked with Python 3.14
and CUDA-enabled PyTorch on an RTX 5070. TensorFlow is not required.

```sh
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```sh
source .venv/bin/activate
```

For metadata inspection alone, install the dependency:

```sh
python -m pip install datasets
```

## Run the dataset inspection

From the repository directory, with the environment activated:

```sh
python model.py
```

The script loads and caches the metadata, then prints the available splits,
example counts for each split, columns and feature types, label distributions
(when a label column exists), and up to three sample records per split. It does
not open the referenced audio files or train a model.

## Prepare audio and train the pilot

Install GPU-enabled PyTorch first, then the remaining dependencies. This command
was used for the local Windows/NVIDIA setup; see the
[PyTorch installation selector](https://pytorch.org/get-started/locally/) for other systems.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest test_training.py
python prepare_data.py --groups 500 --seed 445
```

On PowerShell, set this before training for deterministic CUDA matrix operations:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
```

Run the first experiment and two additional seeds, then summarize every run:

```sh
python train.py --epochs 20 --seed 445 --output results/pilot
python train.py --epochs 20 --seed 446 --output results/pilot-seed-446
python train.py --epochs 20 --seed 447 --output results/pilot-seed-447
python summarize_results.py
```

Data preparation downloads two real-audio shards (about 973 MB) from the community
[MusicCaps audio mirror](https://huggingface.co/datasets/jproboszcz/split-musiccaps)
and checks their IDs and timestamps against
[Google's MusicCaps metadata](https://huggingface.co/datasets/google/MusicCaps).
The mirror is a community rehosting, not an official Google audio release.
Selected fake recordings are fetched by byte ranges from the authors'
[FakeMusicCaps archive](https://zenodo.org/records/15063698), with ZIP CRC checks;
the complete 12.9 GB archive is not downloaded. Audio remains local under `data/`.
Respect the source datasets' terms and cite the original datasets in project work.
FakeMusicCaps reference: Comanducci, Bestagini, and Tubaro (2025),
[FakeMusicCaps: A Dataset for Detection and Attribution of Synthetic Music Generated via Text-to-Music Models](https://doi.org/10.3390/jimaging11070242).

The pilot uses 500 source IDs, with one real and one generated recording per ID.
Fake clips are spread equally across the five generators. Both classes are
resampled to mono 16 kHz and center-cropped to 8 seconds to avoid padding cues.
Source IDs are randomly assigned 70%/15%/15% to training, validation, and test;
the real and generated version of an ID always stay together. This pilot samples
only two mirror shards and does not represent a full-dataset benchmark.

`train.py` trains two identical, randomly initialized residual CNNs using
ResNet18-style block counts and narrower channels (16/32/64/128):

- **Baseline:** original audio only.
- **Augmented:** 50% original audio, with the rest divided between low-pass,
  high-pass, and narrow-band suppression. All augmentations preserve the label.

Inputs are normalized log-power STFT spectrograms. The narrow suppression band
is the 500 Hz band with the largest mean real/fake spectral difference in the
training set. It is exploratory: a dataset-specific spectral difference is not
proof of an AI generation artifact. Both models use identical initial seeds,
sample ordering, optimizer settings, and training budgets. Checkpoints are
selected by clean validation balanced accuracy, with validation loss breaking
ties. The test split is evaluated after both models are frozen.

Outputs in `results/pilot/` include metrics, per-example test predictions,
training histories, a robustness figure, training spectra, data provenance,
the frozen source manifest, and local model checkpoints. Metrics include
balanced accuracy, precision, recall, F1, and confusion matrices (fake is the
positive class). Paired source-ID bootstrap intervals describe uncertainty in
the improvement. They do not cover variation between training seeds.

Evaluation compares clean audio, 4 kHz low-pass filtering, 300 Hz high-pass
filtering, and the training-selected suppression band. These are known filter
families during augmented training, so this measures robustness to those
conditions rather than generalization to arbitrary unseen attacks. Different
source IDs can still share an artist or song; artist-level disjointness is not
established. Repeat across more data and seeds before drawing broad conclusions.

The preparation script refuses to overwrite an existing manifest, and training
refuses to overwrite completed metrics. Preserve the frozen splits and use a new
output directory for another run. Audio, environments, caches, and checkpoints
are excluded from Git; code and small result artifacts can be committed.

## Preliminary results — November 30, 2026

Six models were trained locally on the RTX 5070: baseline and augmented models
for seeds 445, 446, and 447, with 20 epochs per run. Each run used the same
700/150/150 train/validation/test examples, with no source-ID overlap. The notch
band selected from training data was 500–1,000 Hz.

Test balanced accuracy, mean ± sample standard deviation across training seeds:

| Audio condition | Baseline | Augmented |
| --- | ---: | ---: |
| Clean | 88.2% ± 3.2 | 90.0% ± 3.1 |
| Low-pass at 4 kHz | 82.0% ± 3.1 | 88.4% ± 3.3 |
| High-pass at 300 Hz | 86.7% ± 1.3 | 89.6% ± 2.8 |
| Suppress 500–1,000 Hz | 64.9% ± 16.7 | 90.2% ± 3.3 |

![Three-seed pilot robustness comparison](results/summary/three_seed_robustness.png)

Augmentation improved notch-condition balanced accuracy in all three runs, but
the baseline's sensitivity to that condition varied substantially. These are
preliminary results on 75 held-out pairs, not 450 independent test examples;
every seed uses the same test set. Error bars show variation across three
training seeds, not confidence intervals. The filter families were included
during augmented training, and the notch band is not a verified AI artifact.
More source IDs, unseen filtering conditions, and broader split checks are
needed before making a general robustness claim.

Per-run metrics, paired bootstrap intervals, training logs, and predictions are
in `results/pilot*`; the three-seed summary and all four classification metrics
are in `results/summary/three_seed_metrics.csv`. The exact environment is saved
with each run. Trained checkpoint files and audio remain local and are ignored
by Git.

## Generator-held-out development study

`generator_holdout.py` excludes one generator and all of its pilot source IDs
from training and validation, then tests on 100 real/fake source pairs from that
generator. Each fold has 350 training and 50 validation source pairs. These
experiments reuse the pilot cohort and are development evidence, not a blind
final test. Different generator folds have different source IDs.

```sh
python generator_holdout.py --seed 445
python generator_holdout.py --seed 446
python generator_holdout.py --seed 447
python summarize_transfer.py
```

Clean balanced accuracy, averaged across training seeds 445–447:

| Excluded generator | Baseline | Broad filters only | Broad filters + band suppression |
| --- | ---: | ---: | ---: |
| AudioLDM2 | 67.5% | 63.7% | 63.2% |
| MusicGen | 61.7% | 61.8% | 63.8% |
| MusicLDM | 59.8% | 61.0% | 63.3% |
| Mustango | 88.2% | 89.7% | 88.2% |
| Stable Audio Open | 58.5% | 56.0% | 57.0% |
| Macro average | 67.1% | 66.4% | 67.1% |

![Three-seed generator transfer](results/transfer-summary/three_seed_generator_transfer.png)

The current augmentations do not consistently improve clean detection of an
excluded generator. Their benefit on familiar filtering conditions must be
reported separately. Single-seed random-EQ and temporal-centering ablations are
also development diagnostics, not established improvements. The PSD diagnostic
in `psd_baseline.py` provides a simple spectral classifier for checking whether
long-term frequency statistics alone explain useful performance.

## Expanded corpus and stronger clean baseline

The complete FakeMusicCaps archive and all 18 available real-audio mirror shards
have been downloaded and checksum-verified locally. Full ten-second preparation
retains 4,572 matched source groups and 27,432 recordings after removing two
source groups with exact duplicate audio. Each retained source has one real and
five generated recordings. These are the available matched recordings, not all
5,521 original MusicCaps IDs.

`prepare_full_data.py` checks raw and processed audio for exact duplicates before
splitting. External benchmark IDs take priority during deduplication; previous
pilot exposure is inherited across duplicate groups. It reserves 676 final-test
source IDs that were never in the pilot, plus 61 Suno-linked external source IDs.
Every version of a source stays in the same role.

The remaining full-data validation sources are split into checkpoint selection
and development evaluation halves. Neither protected role enters training or
development evaluation. The full clean experiment contains 18,954 training
recordings and 2,028 recordings in each development split. Training uses all
five fake variants with class-balanced sampling: approximately half the sampled
examples are real and half fake. Batchwise loading keeps the corpus out of RAM.

The larger baseline uses 64/128/256/512 channels (about 11.2 million parameters),
ten-second inputs, a 512-point STFT with hop 128, Adam at 1e-4, batch size 16,
and up to 60 epochs with validation-based early stopping. This is a stronger
local reference, not an exact reproduction of a published benchmark.

```sh
python prepare_real_audio.py --seconds 10 --output data/full10
python run_full_baseline.py --fake-zip "C:/Users/sawil/Downloads/FakeMusicCaps.zip"
```

The runner preserves completed preparation/manifests and trains the clean
baseline only. Its scores must be assessed before claiming that augmentation
improves a strong baseline. Historical pilot scores remain separate.

The first full-data baseline (seed 445) stopped after 34 epochs and selected
epoch 24 using clean validation. On 338 separate development source groups
(338 real plus 1,690 fake recordings), its results were:

| Development condition | Baseline balanced accuracy | Augmented balanced accuracy |
| --- | ---: | ---: |
| Original audio | 98.55% | 98.73% |
| Low-pass 4 kHz | 97.90% | 97.90% |
| High-pass 300 Hz | 98.88% | 98.96% |
| Suppress training-selected 500–1,000 Hz band | 97.90% | 98.70% |

Clean ordinary accuracy was 99.16%: 330/338 real and 1,681/1,690 fake clips were
classified correctly. Clean fake-class precision/recall/F1 were
99.53%/99.47%/99.50%. The source-bootstrap 95% interval for clean balanced
accuracy was 97.69–99.32%; this does not measure training-seed variability.
These are single-seed development results. Final and external evaluations have
not been run. The stronger clean model is already robust on these filters, so
the pilot's large augmentation gain must not be assumed to persist.

The matched full-data augmented model was trained from scratch with the same
configuration and seed. It stopped after 36 epochs and selected epoch 26.
Clean ordinary accuracy was 99.26%, with 15 mistakes among 2,028 recordings.
The paired clean balanced-accuracy difference was +0.18 percentage points
(source-bootstrap 95% interval −0.39 to +0.77), so this run does not establish
a clean-performance improvement. Band-suppression performance improved by
0.80 percentage points (interval +0.15 to +1.57). These are pointwise intervals
for one fitted model pair, not evidence across training seeds or independent
generators. The low-pass result was unchanged in balanced accuracy. Replication
and generator-held-out evaluation of the larger model remain necessary.

![Full-data matched comparison](results/full-summary/development_results.png)

The full-data PSD/logistic-regression diagnostic reached 97.99% clean
development balanced accuracy (338 real and 1,690 fake recordings). This is a
simple frequency-statistics reference, not a CNN or external-test result.

`summarize_full_results.py` checks saved predictions against their manifests and
reported metrics, then produces per-generator recalls and source-group bootstrap
intervals. For a matched clean/augmented comparison, run:

```sh
python summarize_full_results.py results/full-baseline/seed-445 results/full-augmented/seed-445
```

`inspect_training_spectra.py` examines only the 3,159 full-data training source
groups. It records mean Welch spectra and narrow spectral differences repeated
across two source halves. Candidate peaks are descriptive: musical pitches,
codecs, and recording-source effects can produce peaks too. This analysis does
not establish an architectural artifact or change the current augmentation.

The 99.8% result in [Afchar et al.](https://arxiv.org/html/2501.10111v1) uses FMA
music and nine autoencoded reconstructions per track. That task, corpus, and
representation differ from our generated MusicCaps experiment. We should seek
a competitive clean baseline and explain protocol differences rather than
claim a direct numerical reproduction.

## Protected external benchmark

[SunoCaps](https://www.kaggle.com/datasets/miguelcivit/sunocaps) contains four
Suno V3 versions for each of 64 MusicCaps descriptions. The downloaded snapshot
is verified by SHA-256. Forty-eight source IDs appeared in the earlier pilot;
61 have available matched real audio, including 13 IDs never used in the pilot.
All external source IDs and their FakeMusicCaps counterparts are excluded from
future full-data model training and validation.

```sh
python prepare_sunocaps.py
```

This command prepares center-cropped ten-second audio and a protected manifest;
it does not run predictions. Related versions must be grouped by source when
estimating uncertainty. This older Suno V3 collection does not establish
performance on current commercial generators, and source/codec differences
remain possible confounds. See the
[dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11332804/) for provenance.

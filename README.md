# CS 445 Final Project

This James Madison University CS 445 research project investigates whether
spectral augmentation improves the robustness of AI-generated music detection.
We plan to compare a baseline residual CNN inspired by ResNet18 with a classifier
trained on mixed original and spectrally augmented audio, measuring balanced
accuracy, robustness, precision, recall, and F1. The repository includes metadata
inspection and a small, paired audio training experiment.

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

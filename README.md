# CS 445 Final Project

James Madison University research on whether spectral augmentation improves
AI-generated music detection while preserving clean-audio performance. We compare
a residual CNN trained on original recordings with the same CNN trained on mixed
original/filtered recordings. Unseen audio transformations and unseen generators
are separate research questions.

**Results and interpretation:** [findings.md](findings.md).
The December 2 stage evaluates unfamiliar transformations and repeats the full
experiment with three training seeds. Suno and the reserved final test remain
for the next stage.

## Installation

Run commands from the repository root. The tested local environment is Python
3.14, PyTorch 2.11.0+cu128, and an NVIDIA RTX 5070. Exact package versions are
saved with each completed training run. Use the official
[PyTorch installer](https://pytorch.org/get-started/locally/) for other systems.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` on macOS/Linux. Then install:

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest test_training.py test_robustness.py test_runners.py
```

`imageio-ffmpeg` supplies the FFmpeg binary used for pitch shifting and MP3
encoding. No separate system FFmpeg installation is needed. Before CUDA training
on PowerShell, set:

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
```

On macOS/Linux use `export CUBLAS_WORKSPACE_CONFIG=:4096:8`.

## Inspect dataset metadata only

For this command alone, only the `datasets` dependency is needed:

```sh
python -m pip install datasets
python model.py
```

This loads the [FakeMusicCaps metadata](https://huggingface.co/datasets/DeepFense/FakeMusicCaps)
and prints splits, example counts, features, available label distributions, and
sample records. It does not download audio or train a model. The metadata table
contains fake (`spoof`) recordings; binary training also needs real audio.

## Prepare audio

Audio and checkpoints stay local and are ignored by Git. Respect the source
datasets' terms. Our real audio comes from a community mirror, not an official
Google audio release; IDs and timestamps are checked against MusicCaps metadata.

For the historical 500-source pilot:

```sh
python prepare_data.py --groups 500 --seed 445
```

This downloads two real-audio shards and selected fake ZIP members. It also
creates the source IDs used to reserve fresh sources in later experiments.
Run this preparation step before the expanded-corpus recipe too: the full-data
preparer uses its manifest and metadata to identify previously exposed sources.

For the expanded corpus, download the official
[FakeMusicCaps.zip](https://zenodo.org/records/15063698) to a local path such as
`data/downloads/FakeMusicCaps.zip`, then download all 18 real-audio shards:

```sh
hf download jproboszcz/split-musiccaps --repo-type dataset --revision a5d8b1c5638a52b41c1ae3fd09f80c51c1a88816 --include "data/*.parquet" --local-dir data/downloads/musiccaps-full
python prepare_full_data.py --fake-zip data/downloads/FakeMusicCaps.zip --output data/full10 --seconds 10 --external-ids results/data-audit/reserved-external-source-ids.json
python build_full_experiment.py --data data/full10
```

Replace the ZIP path with your own location. Preparation verifies checksums,
removes exact duplicates by whole source group, and keeps all versions of each
source together. It preserves existing inventories rather than replacing their
splits. The tracked external-ID list reserves sources without downloading or
evaluating Suno audio. See [findings.md](findings.md) for coverage and exclusions.

## Train the fixed full-data model pairs

```sh
python run_replications.py --seeds 445 446 447 --output-root results/local-full
```

Each seed trains a baseline and mixed-augmentation model from scratch with the
same data, architecture and training budget. Checkpoints are chosen using clean
validation balanced accuracy. Published results have no Git-tracked weights;
use a new output root when reproducing them. Completed results are preserved.

To run only the original seed-445 baseline, preparation and training are also
available through:

```sh
python run_full_baseline.py --fake-zip data/downloads/FakeMusicCaps.zip --output results/local-baseline/seed-445
```

## Evaluate frozen models on unfamiliar transformations

The fixed protocol is [results/robustness-plan.json](results/robustness-plan.json).
It evaluates only the existing development-evaluation sources, with identical
transformations for both classes and all model comparisons. No retraining or
threshold adjustment occurs. The prepared transformation cache uses about 13 GB.

```sh
python robustness.py --prepare
python robustness.py --run results/local-full/seed-445 --output results/local-robustness/seed-445
python robustness.py --run results/local-full/seed-446 --output results/local-robustness/seed-446
python robustness.py --run results/local-full/seed-447 --output results/local-robustness/seed-447
python summarize_robustness.py results/local-robustness/seed-445 results/local-robustness/seed-446 results/local-robustness/seed-447 --output results/local-robustness-summary
```

These commands save probabilities, confusion matrices, balanced accuracy,
precision/recall/F1, per-generator results, and plots. Summary checks reproduce
metrics from predictions and distinguish seed variability from paired
source-bootstrap intervals. `--partial` explicitly labels incomplete summaries.
Use `python SCRIPT.py --help` for additional options and diagnostics.

To reproduce the optional frozen PSD reference on a fresh checkout, fit it on
the same development manifest before evaluation:

```sh
python psd_baseline.py --manifest data/full10/experiments/clean/manifest.csv --seconds 10 --single-cohort --multi-variants --clean-only --lazy-audio --output results/local-psd --model-prefix full-psd-diagnostic
```

Then add `--include-psd` to the seed-445 evaluation command above. Its local
model file is `data/psd_models/full-psd-diagnostic-cohort.joblib`; an existing
reference is preserved rather than overwritten. Evaluate this one fitted
reference once, not as three independently trained PSD models.

## Data and literature

- [FakeMusicCaps paper](https://doi.org/10.3390/jimaging11070242)
- [Real-audio mirror](https://huggingface.co/datasets/jproboszcz/split-musiccaps)
- [Original MusicCaps metadata](https://huggingface.co/datasets/google/MusicCaps)
- [AI-Generated Music Detection and its Challenges](https://arxiv.org/abs/2501.10111)
- [A Fourier Explanation of AI-music Artifacts](https://arxiv.org/abs/2506.19108)

# CS 445 Final Project

Nathan Derby and Spencer Wilford, James Madison University, CS 445.

**Research question:** Does suppressing generator-specific spectral fingerprints
during training improve detection of music from unseen generators?

Our intended experiment is to identify candidate fingerprints, train an
original-audio baseline and a comparable suppression-trained model, and test both
on generators excluded from training and tuning. The checkpoint reports only the
completed data pipeline, three-seed original-audio baseline, and training-only
spectral analysis. Verified targeted suppression and its unseen-generator
comparison remain unfinished. Results and limitations are in [findings.md](findings.md).

## Completed data and baseline

The usable FakeMusicCaps/MusicCaps cohort contains **4,572 matched source groups
and 27,432 recordings**: one real and five generated recordings per group. Related
recordings stay together, with exact duplicate groups removed.

| Source role | Groups |
| --- | ---: |
| Training | 3,159 |
| Checkpoint validation | 338 |
| Development evaluation | 338 |
| Reserved final test | 676 |
| Reserved Suno V3 external benchmark | 61 |

The final-test and Suno V3 sets remain strictly reserved and unevaluated. Grouping
prevents overlap of source IDs across roles; it does not establish artist/song
independence or remove source/codec confounds.

The original-audio baseline is an approximately 11.2-million-parameter residual
CNN inspired by ResNet18, using ten-second mono 16 kHz log-power spectrograms.
Across seeds 445, 446, and 447 it achieves **98.55 +/- 0.24% balanced accuracy**,
**97.73% real recall**, and **99.37% synthetic recall** on familiar generators.
These are development results, not evidence of unseen-generator detection.

## Installation and checks

Use Python and install the dependencies in a local virtual environment:

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell, or
`source .venv/bin/activate` on macOS/Linux. Then run:

```sh
python -m pip install -r requirements.txt
python -m unittest test_training.py test_runners.py
```

Dependencies are datasets, NumPy, SciPy, SoundFile, PyArrow, scikit-learn,
Matplotlib, and PyTorch. For a CUDA-specific PyTorch installation, use the
[official installer](https://pytorch.org/get-started/locally/). Historical package
versions are preserved in each completed run's `environment.txt`.

## Inspect dataset metadata

```sh
python model.py
```

This prints available splits, example counts, features, label distributions, and
sample records from `DeepFense/FakeMusicCaps`. It does not download the audio
corpus or train a model. The Hugging Face metadata contains synthetic recordings;
real audio is prepared separately.

## Reproduce the checkpoint summary without training

```sh
python summarize_full_results.py results/full-baseline/seed-445 results/full-replications/seed-446 results/full-replications/seed-447 --output results/local-baseline-summary
```

This reads saved manifests, executed-source snapshots, metrics, and predictions;
it does not load audio or run inference. It verifies the manifest hashes,
source separation, model protocol, and clean baseline metrics. It reports only
`baseline` / `clean`, even when historical augmented records share a run folder.
Outputs are `baseline_per_seed.csv`, `baseline_summary.csv`, `baseline_clean.png`,
and `baseline_audit.json`. Existing summary outputs are never overwritten.

The checked three-seed summary is in `results/full-baseline-summary/`. Existing
seed-445 summaries and all raw baseline records remain historical records.
`results/full-replications/` preserves the seed-446/447 logs and metrics unchanged,
including earlier augmented entries; those augmented results are not reported
for this checkpoint. Weights and audio are local and ignored by Git.

## Data preparation and baseline reproduction

These are reproduction instructions, not steps required to read the results.
Download [FakeMusicCaps.zip](https://zenodo.org/records/15063698) and the real-audio
shards from the pinned [community MusicCaps mirror](https://huggingface.co/datasets/jproboszcz/split-musiccaps/tree/a5d8b1c5638a52b41c1ae3fd09f80c51c1a88816).
The real audio is not an official Google audio release. Respect dataset terms.

The preparers require `data/manifest.csv` and `data/downloads/musiccaps-public.csv`
to track earlier source exposure. Preserve these files in an existing workspace.
For a fresh setup, the retained preparation utility can reconstruct this legacy
metadata with `python prepare_data.py --groups 500 --seed 445`; this downloads
selected audio but does not run a pilot model. Its provenance snapshot is in
`results/data-audit/pilot_preparation_source.txt`.

Place all 18 real-audio Parquet shards under `data/downloads/musiccaps-full/data`
and the fake archive at the path supplied below:

```sh
python prepare_full_data.py --fake-zip data/downloads/FakeMusicCaps.zip --output data/full10 --seconds 10 --external-ids results/data-audit/reserved-external-source-ids.json
python build_full_experiment.py --data data/full10
```

Preparation verifies checksums, removes exact duplicate groups, reserves external
and final sources, and preserves existing inventories. `prepare_real_audio.py`
provides the separate real-audio preprocessing step. `prepare_sunocaps.py` is
retained for benchmark preparation/provenance; it is not an evaluation command.
Do not use reserved Suno or final-test recordings for development or tuning.

For an explicitly requested future baseline reproduction, choose a new output
root so historical results and environments are preserved:

```sh
python run_full_baseline.py --fake-zip data/downloads/FakeMusicCaps.zip --output results/local-baseline/seed-445
python run_replications.py --seeds 446 447 --output-root results/local-baselines
```

These commands train original-audio baselines only. The recipe uses balanced
sampling, Adam at 0.0001, batch size 16, at most 60 epochs, and early stopping with
patience 10. Checkpoints maximize clean validation balanced accuracy. For CUDA
reproduction, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python.
The current baseline includes all five generators: holding out one of these
requires retraining both comparison models with that generator excluded.

## Training-only spectral audit

The saved Welch-PSD analysis is in `results/training-spectral-audit/`. To reproduce
it separately after preparing audio:

```sh
python inspect_training_spectra.py --manifest data/full10/experiments/clean/manifest.csv --output results/local-training-spectral-audit
```

Only training sources are read. Mean spectra and repeatable local peaks suggest
candidates for further investigation, not verified architectural fingerprints.
The current 16 kHz pipeline cannot investigate frequencies above 8 kHz. Target
validation, controlled fingerprint suppression, and unseen-generator evaluation
remain the next research steps.

## Use of AI Tools

AI coding tools were used to scaffold data pipelines and training scripts and to
help summarize experiment records. Off-topic exploratory runs involving MP3,
pitch shifting, white noise, and pilot diagnostics were archived to
[`archive/pre-cleanup`](https://github.com/DerbyNR/CS445-Final-Project/tree/archive/pre-cleanup)
to keep `main` focused on the core hypothesis. Their results are not checkpoint
evidence for targeted fingerprint suppression or unseen-generator improvement.

## References

- Comanducci, L., Bestagini, P., & Tubaro, S. (2025). FakeMusicCaps: A dataset for
  detection and attribution of synthetic music generated via text-to-music models.
  *Journal of Imaging, 11*(7), 242. https://doi.org/10.3390/jimaging11070242
- Afchar, D., Meseguer-Brocal, G., & Hennequin, R. (2025). AI-generated music
  detection and its challenges. In *2025 IEEE International Conference on
  Acoustics, Speech and Signal Processing (ICASSP)* (pp. 1-5). IEEE.
  https://doi.org/10.1109/ICASSP49660.2025.10890655
- Afchar, D., Meseguer-Brocal, G., Akesbi, K., & Hennequin, R. (2025). A Fourier
  explanation of AI-music artifacts. In *Proceedings of the 26th International
  Society for Music Information Retrieval Conference (ISMIR 2025)* (pp. 739-746).
  https://doi.org/10.5281/zenodo.17811475

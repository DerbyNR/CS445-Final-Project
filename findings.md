# Checkpoint findings

Research question: **Does suppressing generator-specific spectral fingerprints
during training improve detection of music from unseen generators?**

This record matches the December 3, 2026 CS 445 progress report by Nathan Derby
and Spencer Wilford. It reports the completed corpus preparation, original-audio
baseline, and training-only spectral audit. Verified fingerprint suppression and
its unseen-generator comparison remain unfinished.

## Corpus and separation

The matched cohort contains **4,572 source groups / 27,432 recordings**: one real
MusicCaps recording and five generated versions per source, from AudioLDM2,
MusicGen, MusicLDM, Mustango, and Stable Audio Open. The available real-audio mirror
has 4,574 source IDs; two exact duplicate source groups were excluded. This is not
the complete set of original MusicCaps sources.

| Role | Source groups |
| --- | ---: |
| Training | 3,159 |
| Checkpoint validation | 338 |
| Development evaluation | 338 |
| Strictly reserved final test | 676 |
| Strictly reserved Suno V3 external benchmark | 61 |

All versions of a source stay together. The preparer initially reserves 676
validation-role groups, which the experiment builder separates into the 338
checkpoint-validation and 338 development groups. Final and external groups are
excluded from full-data training, validation, and development evaluation. Neither
reserved set has been evaluated. Prior exposure metadata is retained: 48 of the
61 external source IDs appeared in the earlier pilot, so the external sources
cannot all be described as historically untouched. The final-test source IDs
exclude earlier pilot exposure.

The development set contains 338 real and 1,690 synthetic recordings. Balanced
accuracy averages real and synthetic recall equally. Source-ID separation does
not establish artist/song independence. Previous codecs, acquisition, bandwidth,
and musical content remain possible confounds. See `results/data-audit/` for
checksums, duplicate exclusions, source exposure, and preparation provenance.

## Three-seed original-audio baseline

The baseline is a custom residual CNN inspired by ResNet18, with 11,171,266
parameters. Inputs are ten-second mono 16 kHz log-power spectrograms. Training
uses class-balanced sampling, Adam at learning rate 0.0001, batch size 16, up to
60 epochs, and early stopping with patience 10. Clean checkpoint-validation
balanced accuracy selects the checkpoint. Seeds 445, 446, and 447 use the same
source split and recipe.

| Training seed | Original-audio development balanced accuracy |
| --- | ---: |
| 445 | 98.55% |
| 446 | 98.79% |
| 447 | 98.31% |
| Mean +/- sample SD | **98.55 +/- 0.24%** |

Mean real recall is **97.73%**; mean synthetic recall is **99.37%**. These scores
concern familiar generators represented in training. They establish the baseline
implementation and clean performance, not successful fingerprint removal or
unseen-generator generalization. The SD measures variation across three training
seeds on one fixed development split, not independent datasets or a confidence
interval.

### Records and reproduction

- Seed 445: `results/full-baseline/seed-445/`.
- Seeds 446 and 447: `results/full-replications/seed-446/` and `seed-447/`.
- Audited clean baseline summaries: `results/full-baseline-summary/baseline_*`.
- Training-only audit: `results/training-spectral-audit/`.

**`results/full-replications/` contains historical seed-446/447 logs alongside
earlier augmented runs. Only the original-audio baseline results are reported for
this checkpoint.** Raw metrics, prediction files, training-source snapshots, and
environment logs are preserved unchanged. Older seed-445 summary files and
per-run filtered-condition plots also remain as historical records; they are not
evidence for the checkpoint hypothesis. Use the `baseline_*` summary files for
the clean three-seed results.

`summarize_full_results.py` audits only saved `baseline` / `clean` predictions,
checks source manifests and executed training-source hashes, and independently
recomputes the metrics. It ignores augmented entries and does not need
`results/full-augmented/`, audio, or checkpoints. The README gives the command.

![Original-audio baseline by training seed](results/full-baseline-summary/baseline_clean.png)

## Training-only Welch spectral audit

The audit reads only the 3,159 training source groups. Ten-second audio is
RMS-normalized; mean log Welch power spectra use 8,192-sample segments. It compares
each generated recording with the matched real source and checks patterns across
two source-disjoint training halves (1,579 and 1,580 groups). Local peak screening
subtracts a 51-bin local median, approximately 100 Hz.

![Training-only spectra](results/training-spectral-audit/training_paired_spectra.png)

The descriptive audit found repeated local peak candidates, including one near
6.10 kHz. These are **not verified generator-specific architectural fingerprints**.
The audit does not link a peak to a decoder architecture, demonstrate CNN reliance
on it, or exclude musical/source/codec explanations. Shared peaks across the
five observed generators do not establish transfer to an unseen generator.
The current 16 kHz pipeline limits the analysis to 0-8 kHz; higher-frequency
investigation requires original-rate recordings.

## Remaining central experiment

1. Identify and justify candidate generator fingerprints using training data and
   the architecture-dependent peak analysis in Afchar et al. (2025b). Check
   repeatability and source/codec explanations.
2. Train an original-audio baseline and a targeted fingerprint-suppression model
   with matched architecture, training budget, and source splits. Choose targets
   and tune the policy without the evaluation generator. Apply suppression
   consistently to both classes.
3. Freeze the procedure and compare both models on unseen generators and familiar
   original audio, reporting balanced accuracy, class recalls, precision, F1, and
   seed variability. Keep Suno V3 and the 676-source final test reserved until a
   separately authorized frozen evaluation.

The current full baseline includes all five FakeMusicCaps generators. Holding
out one of those generators requires retraining both models with it excluded;
it cannot be turned into an unseen-generator result by merely selecting that
generator's current predictions. No claim of improved unseen-generator detection
or completed targeted fingerprint suppression is supported yet.

## Archive and historical audits

Exploratory experiment code and results are preserved on
[`archive/pre-cleanup`](https://github.com/DerbyNR/CS445-Final-Project/tree/archive/pre-cleanup),
created from commit `3cb1637` before cleanup. Local audio and weights are ignored
by Git and were not deleted. `results/data-audit/dec02-fidelity-tests.txt` is a
historical combined 22-test log, including retained core tests and four archived
robustness tests; it is not the current cleanup validation. The robustness-only
cache provenance was removed. Corpus/protection audits remain historical records
without changing their contents.

## References

- Comanducci, L., Bestagini, P., & Tubaro, S. (2025). FakeMusicCaps: A dataset for
  detection and attribution of synthetic music generated via text-to-music models.
  *Journal of Imaging, 11*(7), 242. https://doi.org/10.3390/jimaging11070242
- Afchar, D., Meseguer-Brocal, G., & Hennequin, R. (2025a). AI-generated music
  detection and its challenges. In *2025 IEEE International Conference on
  Acoustics, Speech and Signal Processing (ICASSP)* (pp. 1-5). IEEE.
  https://doi.org/10.1109/ICASSP49660.2025.10890655
- Afchar, D., Meseguer-Brocal, G., Akesbi, K., & Hennequin, R. (2025b). A Fourier
  explanation of AI-music artifacts. In *Proceedings of the 26th International
  Society for Music Information Retrieval Conference (ISMIR 2025)* (pp. 739-746).
  https://doi.org/10.5281/zenodo.17811475

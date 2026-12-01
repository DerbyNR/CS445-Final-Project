"""Describe training-only spectral differences without calling them artifacts.

Welch spectra resolve narrower frequency structure than the CNN's STFT. Two
source halves check whether observed peaks repeat within this training corpus.
Neither repeatability nor a shared peak proves an architectural origin.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, welch

from prepare_data import GENERATORS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/full10/experiments/clean/manifest.csv")
    parser.add_argument("--output", default="results/training-spectral-audit")
    args = parser.parse_args()
    manifest, out = Path(args.manifest), Path(args.output)
    if out.exists():
        raise SystemExit("Preserving an existing spectral audit; choose a new output")
    with manifest.open(encoding="utf-8", newline="") as source:
        records = [r for r in csv.DictReader(source) if r["split"] == "train"]
    if any(r.get("role") != "train" for r in records):
        raise ValueError("This diagnostic requires explicitly marked training sources")
    by_group = {}
    for row in records:
        by_group.setdefault(row["group_id"], {})[row["generator"]] = row
    if any(set(versions) != {"real", *GENERATORS} for versions in by_group.values()):
        raise ValueError("Matched real and all five fake versions are required")
    groups = sorted(by_group)
    random.Random(445).shuffle(groups)
    halves = {group: int(i >= len(groups)//2) for i, group in enumerate(groups)}
    names = ["real", *GENERATORS]
    sums = np.zeros((2, len(names), 4097), dtype=np.float64)
    counts = np.zeros(2, dtype=int)
    for i, group in enumerate(groups):
        half = halves[group]
        counts[half] += 1
        for j, generator in enumerate(names):
            audio = np.load(manifest.parent / by_group[group][generator]["path"])
            if audio.shape != (160000,) or not np.isfinite(audio).all():
                raise ValueError("Expected finite ten-second 16 kHz mono audio")
            audio = audio - audio.mean()
            audio = audio / max(float(np.sqrt(np.mean(audio**2))), 1e-6)
            frequencies, power = welch(audio, fs=16000, nperseg=8192, noverlap=4096)
            sums[half, j] += 10 * np.log10(np.maximum(power, 1e-12))
        if (i+1) % 500 == 0:
            print(f"Training sources inspected: {i+1}/{len(groups)}", flush=True)
    means = sums / counts[:, None, None]
    overall = sums.sum(0) / counts.sum()
    differences = means[:, 1:] - means[:, :1]
    # Remove the local broad envelope to describe narrow spectral structure.
    narrow = differences - median_filter(differences, size=(1, 1, 51), mode="nearest")
    common_peak = narrow.min(axis=(0, 1))
    peaks, _ = find_peaks(common_peak, distance=13)
    peaks = [int(i) for i in peaks if 500 <= frequencies[i] <= 7500 and common_peak[i] > 0]
    peaks = sorted(peaks, key=lambda i: common_peak[i], reverse=True)[:10]
    out.mkdir(parents=True)
    shutil.copyfile(__file__, out / "source_snapshot.txt")
    np.savez_compressed(out / "training_spectra.npz", frequencies=frequencies, means=means,
                        counts=counts, differences=differences, narrow=narrow)
    with (out / "mean_profiles.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["frequency_hz", *[f"{name}_mean_log_power_db" for name in names]])
        writer.writerows(zip(frequencies, *overall))
    report = {"status": "Training-only descriptive diagnostic; no validation, development, final or external audio read",
              "training_source_groups": len(groups), "source_halves": counts.tolist(), "source_split_seed": 445,
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "method": "RMS-normalized ten-second audio; mean log Welch PSD, 8192 samples; fake-minus-matched-real; subtract 51-bin local median (~100 Hz)",
              "shared_positive_peak_candidates": [{"frequency_hz": float(frequencies[i]),
                  "minimum_local_excess_db_across_five_generators_and_two_halves": float(common_peak[i])} for i in peaks],
              "limitations": ["These are descriptive spectral differences, not verified generation artifacts or significance tests",
                              "Real-source codec and acquisition differences can produce shared differences",
                              "Shared across these five generators does not establish transfer to another generator",
                              "This diagnostic does not change the frozen full-data augmentation comparison"]}
    (out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    for j, name in enumerate(names):
        axes[0].plot(frequencies, overall[j], label=name, linewidth=1)
    for j, name in enumerate(GENERATORS):
        axes[1].plot(frequencies, differences[:, j].mean(0), label=name, linewidth=.8)
    axes[0].set(ylabel="Mean log power (dB/Hz)", title=f"Training recordings only: {len(groups)} matched source groups")
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set(xlabel="Frequency (Hz)", ylabel="Fake minus matched real (dB)",
                title="Spectral differences can include codec and dataset effects")
    for ax in axes:
        ax.set_xlim(0, 8000)
        ax.legend(fontsize=8, ncol=3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "training_paired_spectra.png", dpi=200)
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Summarize all three pilot seeds without selecting a winner."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import CONDITIONS


def main():
    paths = [Path("results/pilot"), Path("results/pilot-seed-446"), Path("results/pilot-seed-447")]
    runs = [json.loads((path / "metrics.json").read_text(encoding="utf-8")) for path in paths]
    if [run["metadata"]["config"]["seed"] for run in runs] != [445, 446, 447]:
        raise ValueError("Expected seeds 445, 446, and 447")
    for key in ["manifest_sha256", "code_sha256", "notch_hz", "split_counts"]:
        if any(run["metadata"][key] != runs[0]["metadata"][key] for run in runs):
            raise ValueError(f"Runs disagree on {key}")
    out = Path("results/summary")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition in CONDITIONS:
        for name in ["baseline", "augmented"]:
            row = {"model": name, "condition": condition, "seeds": "445;446;447"}
            for metric in ["balanced_accuracy", "precision", "recall", "f1"]:
                values = [run[name]["test"][condition][metric] for run in runs]
                row[f"mean_{metric}"] = float(np.mean(values))
                row[f"sd_{metric}"] = float(np.std(values, ddof=1))
            rows.append(row)
            print(f'{condition:24s} {name:10s} balanced accuracy '
                  f'{100*row["mean_balanced_accuracy"]:.2f}% +/- '
                  f'{100*row["sd_balanced_accuracy"]:.2f}% SD', flush=True)
    with (out / "three_seed_metrics.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    positions = np.arange(len(CONDITIONS))
    for offset, (name, color) in enumerate([("baseline", "#245c86"), ("augmented", "#d28135")]):
        values = [row for row in rows if row["model"] == name]
        means = [100 * row["mean_balanced_accuracy"] for row in values]
        deviations = [100 * row["sd_balanced_accuracy"] for row in values]
        bars = ax.bar(positions + (offset - .5) * .36, means, .36, yerr=deviations,
                      capsize=3, color=color, label=name)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in means], padding=8, fontsize=9)
    lo, hi = runs[0]["metadata"]["notch_hz"]
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=positions, xticklabels=["Clean", "Low-pass\n4 kHz", "High-pass\n300 Hz", f"Notch\n{lo}–{hi} Hz"],
           ylabel="Test balanced accuracy (%)", ylim=(0, 108),
           title="Pilot comparison: mean across three training seeds")
    ax.set_yticks(np.arange(0, 101, 20))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    fig.text(.5, -.015, "Same 75 held-out source pairs in every run. Error bars: sample SD across seeds, not confidence intervals.",
             ha="center", fontsize=8)
    fig.savefig(out / "three_seed_robustness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved summary to {out}", flush=True)


if __name__ == "__main__":
    main()

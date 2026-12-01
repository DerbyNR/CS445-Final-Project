"""Aggregate every excluded-generator fold across the three training seeds."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_data import GENERATORS
from train import CONDITIONS


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    roots = {445: Path("results/generator-holdout"),
             446: Path("results/generator-holdout-seed-446"),
             447: Path("results/generator-holdout-seed-447")}
    rows = []
    for generator in GENERATORS:
        manifest_hash = None
        for seed, root in roots.items():
            reports = {mode: json.loads((root / generator / mode / "metrics.json").read_text()) for mode in ["mixed", "broad"]}
            for report in reports.values():
                metadata = report["metadata"]
                if metadata["config"]["seed"] != seed or metadata["heldout_generator"] != generator:
                    raise ValueError("Generator/seed metadata mismatch")
                manifest_hash = manifest_hash or metadata["manifest_sha256"]
                if metadata["manifest_sha256"] != manifest_hash:
                    raise ValueError("Source split changed between training seeds")
            if reports["mixed"]["baseline"]["test"] != reports["broad"]["baseline"]["test"]:
                raise ValueError("Repeated baselines disagree")
            for method in ["baseline", "broad", "mixed"]:
                report = reports["mixed"] if method == "baseline" else reports[method]
                model = "baseline" if method == "baseline" else "augmented"
                for condition in CONDITIONS:
                    score = report[model]["test"][condition]
                    rows.append({"generator": generator, "seed": seed, "method": method, "condition": condition,
                                 **{key: score[key] for key in ["balanced_accuracy", "precision", "recall", "f1"]}})
    out = Path("results/transfer-summary")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "all_seed_metrics.csv", rows)
    aggregated = []
    for generator in GENERATORS:
        for method in ["baseline", "broad", "mixed"]:
            for condition in CONDITIONS:
                selected = [r for r in rows if r["generator"] == generator and r["method"] == method and r["condition"] == condition]
                record = {"generator": generator, "method": method, "condition": condition, "training_seeds": 3}
                for metric in ["balanced_accuracy", "precision", "recall", "f1"]:
                    record[f"mean_{metric}"] = float(np.mean([r[metric] for r in selected]))
                    record[f"sd_{metric}"] = float(np.std([r[metric] for r in selected], ddof=1))
                aggregated.append(record)
    write_csv(out / "by_generator.csv", aggregated)
    macro = []
    for method in ["baseline", "broad", "mixed"]:
        for condition in CONDITIONS:
            values = [np.mean([r["balanced_accuracy"] for r in rows if r["seed"] == seed and r["method"] == method and r["condition"] == condition])
                      for seed in roots]
            macro.append({"method": method, "condition": condition, "mean_balanced_accuracy": float(np.mean(values)),
                          "sd_across_training_seeds": float(np.std(values, ddof=1))})
    write_csv(out / "macro_metrics.csv", macro)
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    for offset, (method, color) in enumerate([("baseline", "#245c86"), ("broad", "#4c8b69"), ("mixed", "#d28135")]):
        selected = [r for r in aggregated if r["method"] == method and r["condition"] == "clean"]
        means = [100*r["mean_balanced_accuracy"] for r in selected]
        deviations = [100*r["sd_balanced_accuracy"] for r in selected]
        bars = ax.bar(np.arange(5) + (offset-1)*.25, means, .25, yerr=deviations, capsize=2, label=method, color=color)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in means], padding=10, fontsize=8)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=np.arange(5), xticklabels=GENERATORS, ylim=(0, 112), ylabel="Clean test balanced accuracy (%)",
           title="Generator transfer: mean across three training seeds")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, -.015, "100 held-out source pairs per generator. Error bars: seed SD; reused development cohort, not a blind final test.", ha="center", fontsize=8)
    fig.savefig(out / "three_seed_generator_transfer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Clean macro balanced accuracy (mean +/- seed SD):", flush=True)
    for row in macro:
        if row["condition"] == "clean":
            print(f'{row["method"]}: {100*row["mean_balanced_accuracy"]:.2f}% +/- {100*row["sd_across_training_seeds"]:.2f}%', flush=True)


if __name__ == "__main__":
    main()

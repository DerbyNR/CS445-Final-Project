"""Audit and summarize completed full-data development runs, never protected audio.

Supply a baseline run, optionally followed by its matched augmented run. Source
IDs are the bootstrap unit because generated versions share a description.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import CONDITIONS, metrics, paired_uncertainty


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def summarize(runs, output):
    output = Path(output)
    reports, predictions, reference_manifest, reference_config = {}, [], None, None
    rows, generator_rows = [], []
    for run in map(Path, runs):
        report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config = {key: value for key, value in report["metadata"]["config"].items()
                  if key not in ["models", "output", "augmentation"]}
        if reference_config is not None and config != reference_config:
            raise ValueError("Matched comparison requires the same training protocol and seed")
        reference_config = config
        manifest_bytes = (run / "source_manifest.csv").read_bytes()
        if reference_manifest is not None and reference_manifest != manifest_bytes:
            raise ValueError("Comparison requires identical source manifests")
        reference_manifest = manifest_bytes
        if hashlib.sha256(manifest_bytes).hexdigest() != report["metadata"]["manifest_sha256"]:
            raise ValueError("Manifest hash does not match the completed run")
        snapshot = run / "training_source.txt"
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != report["metadata"]["code_sha256"]["train.py"]:
            raise ValueError("Executed training source snapshot hash differs")
        manifest = read_csv(run / "source_manifest.csv")
        if any(r.get("role") in ["final_test", "external_test"] for r in manifest):
            raise ValueError("Protected sources cannot enter this development summary")
        groups = {s: {r["group_id"] for r in manifest if r["split"] == s} for s in ["train", "val", "test"]}
        if any(groups[a] & groups[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
            raise ValueError("Source leakage")
        expected = Counter((r["group_id"], r["generator"], int(r["label"])) for r in manifest if r["split"] == "test")
        run_predictions = read_csv(run / "test_predictions.csv")
        for p in run_predictions:
            p["label"], p["prediction"] = int(p["label"]), int(p["prediction"])
            p["fake_probability"] = float(p["fake_probability"])
            if p["prediction"] != int(p["fake_probability"] >= .5):
                raise ValueError("Saved prediction disagrees with probability threshold")
        for name in [key for key in ["baseline", "augmented"] if key in report]:
            if name in reports:
                raise ValueError("Each model may occur only once")
            reports[name] = report[name]
            for condition in CONDITIONS:
                selected = [p for p in run_predictions if p["model"] == name and p["condition"] == condition]
                if Counter((p["group_id"], p["generator"], p["label"]) for p in selected) != expected:
                    raise ValueError("Predictions do not cover the development manifest exactly once")
                measured = metrics([p["label"] for p in selected], [p["prediction"] for p in selected])
                for key, value in measured.items():
                    if not np.allclose(value, report[name]["test"][condition][key], atol=1e-12, rtol=0):
                        raise ValueError(f"Saved {name}/{condition}/{key} disagrees with predictions")
                source_ids = sorted(groups["test"])
                counts = np.array([[sum(p["prediction"] == label for p in selected if p["group_id"] == group and p["label"] == label),
                                    sum(p["label"] == label for p in selected if p["group_id"] == group)]
                                   for group in source_ids for label in [0, 1]]).reshape(-1, 4)
                draws = np.random.default_rng(445).integers(len(source_ids), size=(2000, len(source_ids)))
                totals = counts[draws].sum(1)
                scores = .5 * (totals[:, 0] / totals[:, 1] + totals[:, 2] / totals[:, 3])
                low, high = np.quantile(scores, [.025, .975])
                rows.append({"model": name, "condition": condition, "source_groups": len(source_ids),
                             "accuracy": float(np.mean([p["prediction"] == p["label"] for p in selected])),
                             **{key: measured[key] for key in ["balanced_accuracy", "precision", "recall", "f1"]},
                             "source_bootstrap_95_low": float(low), "source_bootstrap_95_high": float(high)})
                for generator in sorted({p["generator"] for p in selected}):
                    subset = [p for p in selected if p["generator"] == generator]
                    generator_rows.append({"model": name, "condition": condition, "generator": generator,
                                           "examples": len(subset), "correct_fraction": np.mean([p["prediction"] == p["label"] for p in subset])})
        predictions.extend(run_predictions)
    output.mkdir(parents=True, exist_ok=True)
    for filename, values in [("metrics.csv", rows), ("per_generator.csv", generator_rows)]:
        with (output / filename).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    comparison = paired_uncertainty(predictions, 445) if set(reports) == {"baseline", "augmented"} else {}
    (output / "audit.json").write_text(json.dumps({"evaluation_status": "Development evaluation; final and external tests remain protected",
        "runs": list(map(str, runs)), "prediction_and_manifest_audit": "passed", "bootstrap_samples": 2000,
        "uncertainty_limit": "Source-sampling uncertainty for these fitted models, not training-seed uncertainty",
        "paired_comparison": comparison}, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for i, (name, report) in enumerate(reports.items()):
        values = [r for r in rows if r["model"] == name]
        y = np.array([r["balanced_accuracy"] for r in values])
        error = np.array([[r["balanced_accuracy"] - r["source_bootstrap_95_low"] for r in values],
                          [r["source_bootstrap_95_high"] - r["balanced_accuracy"] for r in values]])
        x = np.arange(len(values)) + (i - (len(reports)-1)/2) * .35
        axes[0].bar(x, y, .35, yerr=error, capsize=3, label=name)
        axes[1].plot([r["epoch"] for r in report["history"]], [r["val_balanced_accuracy"] for r in report["history"]], label=name)
    axes[0].set(xticks=range(4), xticklabels=["Clean", "Low-pass", "High-pass", "Band removed"], ylim=(0, 1.05),
                ylabel="Development balanced accuracy", title=f"{len(groups['test'])} source groups; source-bootstrap 95% intervals")
    axes[1].set(xlabel="Epoch", ylabel="Clean validation balanced accuracy", ylim=(.5, 1.01), title="Checkpoint-selection data")
    for ax in axes:
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "development_results.png", dpi=200)
    plt.close(fig)
    print(json.dumps({"scores": rows, "comparison": comparison}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", default="results/full-summary")
    args = parser.parse_args()
    summarize(args.runs, args.output)

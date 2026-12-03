"""Audit saved original-audio baseline predictions; never load or evaluate audio.

Accept one or more training seeds. Historical augmented records in the same run
are deliberately ignored. Source manifests and executed training snapshots are
verified before clean metrics are reported.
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

from train import metrics


OUTPUTS = ["baseline_per_seed.csv", "baseline_summary.csv", "baseline_audit.json", "baseline_clean.png"]
SCORES = ["balanced_accuracy", "real_recall", "fake_recall", "accuracy", "precision", "recall", "f1"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(runs, output):
    output = Path(output)
    if any((output / name).exists() for name in OUTPUTS):
        raise ValueError("Summary already exists; choose a new output to preserve it")
    rows, histories, inputs = [], {}, []
    reference_manifest, reference_config = None, None
    for run in map(Path, runs):
        report = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config = report["metadata"]["config"]
        seed = config["seed"]
        if seed in histories:
            raise ValueError("Each training seed may occur only once")
        if "baseline" not in report:
            raise ValueError("Run has no original-audio baseline")
        protocol = {key: value for key, value in config.items()
                    if key not in ["models", "output", "augmentation", "seed"]}
        if reference_config is not None and protocol != reference_config:
            raise ValueError("Baseline seeds must use the same training protocol")
        reference_config = protocol
        manifest_path = run / "source_manifest.csv"
        manifest_hash = digest(manifest_path)
        if manifest_hash != report["metadata"]["manifest_sha256"]:
            raise ValueError("Manifest hash does not match the completed run")
        if reference_manifest is not None and manifest_hash != reference_manifest:
            raise ValueError("Baseline seeds must use the same source manifest")
        reference_manifest = manifest_hash
        snapshot_hash = digest(run / "training_source.txt")
        if snapshot_hash != report["metadata"]["code_sha256"]["train.py"]:
            raise ValueError("Executed training source snapshot hash differs")
        manifest = read_csv(manifest_path)
        if any(r.get("role") in ["final_test", "external_test"] for r in manifest):
            raise ValueError("Protected sources cannot enter this development summary")
        groups = {split: {r["group_id"] for r in manifest if r["split"] == split}
                  for split in ["train", "val", "test"]}
        if any(groups[a] & groups[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
            raise ValueError("Source leakage")
        expected = Counter((r["group_id"], r["generator"], int(r["label"]))
                           for r in manifest if r["split"] == "test")
        predictions_path = run / "test_predictions.csv"
        selected = [r for r in read_csv(predictions_path)
                    if r["model"] == "baseline" and r["condition"] == "clean"]
        for row in selected:
            row["label"], row["prediction"] = int(row["label"]), int(row["prediction"])
            probability = float(row["fake_probability"])
            if not 0 <= probability <= 1 or row["prediction"] != int(probability >= .5):
                raise ValueError("Saved prediction disagrees with a valid probability threshold")
        if not selected or Counter((r["group_id"], r["generator"], r["label"]) for r in selected) != expected:
            raise ValueError("Baseline predictions must cover the development manifest exactly once")
        labels = np.array([r["label"] for r in selected])
        predicted = np.array([r["prediction"] for r in selected])
        if set(labels) != {0, 1}:
            raise ValueError("Both real and synthetic classes are required")
        measured = metrics(labels, predicted)
        for key, value in measured.items():
            if not np.allclose(value, report["baseline"]["test"]["clean"][key], atol=1e-12, rtol=0):
                raise ValueError(f"Saved baseline/clean/{key} disagrees with predictions")
        rows.append({"seed": seed, "model": "baseline", "condition": "clean",
                     "source_groups": len(groups["test"]), "examples": len(selected),
                     "real_recall": float(np.mean(predicted[labels == 0] == 0)),
                     "fake_recall": float(np.mean(predicted[labels == 1] == 1)),
                     "accuracy": float(np.mean(predicted == labels)),
                     **{key: measured[key] for key in ["balanced_accuracy", "precision", "recall", "f1"]}})
        histories[seed] = report["baseline"]["history"]
        inputs.append({"run": str(run), "seed": seed, "manifest_sha256": manifest_hash,
                       "metrics_sha256": digest(run / "metrics.json"),
                       "predictions_sha256": digest(predictions_path),
                       "executed_training_source_sha256": snapshot_hash})
    if not rows:
        raise ValueError("At least one completed baseline run is required")
    rows.sort(key=lambda row: row["seed"])
    summary = [{"metric": key, "training_seeds": len(rows),
                "mean": float(np.mean([r[key] for r in rows])),
                "sd_across_training_seeds": float(np.std([r[key] for r in rows], ddof=1)) if len(rows) > 1 else 0.}
               for key in SCORES]
    output.mkdir(parents=True, exist_ok=True)
    for filename, values in [(OUTPUTS[0], rows), (OUTPUTS[1], summary)]:
        with (output / filename).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for seed in sorted(histories):
        values = [r for r in rows if r["seed"] == seed][0]
        axes[0].scatter([0, 1, 2], [100 * values[key] for key in SCORES[:3]], label=str(seed))
        history = histories[seed]
        axes[1].plot([r["epoch"] for r in history],
                     [100 * r["val_balanced_accuracy"] for r in history], label=str(seed))
    axes[0].set(xticks=[0, 1, 2], xticklabels=["Balanced accuracy", "Real recall", "Synthetic recall"],
                ylim=(0, 101), ylabel="Percent", title="Original-audio baseline: familiar generators")
    axes[1].set(xlabel="Epoch", ylabel="Validation balanced accuracy (%)", ylim=(50, 101),
                title="Checkpoint-selection data")
    for ax in axes:
        ax.legend(title="Training seed")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / OUTPUTS[3], dpi=200)
    plt.close(fig)
    audit = {"evaluation_status": "Saved baseline/clean development predictions only; no audio read or inference",
             "seeds": [r["seed"] for r in rows], "inputs": inputs,
             "prediction_and_manifest_audit": "passed", "reported_models": ["baseline"],
             "reported_conditions": ["clean"], "uncertainty": "Sample SD across training seeds on one fixed source split",
             "summary_source_sha256": digest(__file__)}
    (output / OUTPUTS[2]).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"seeds": audit["seeds"], "summary": summary}, indent=2))
    return rows, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", default="results/full-baseline-summary")
    args = parser.parse_args()
    summarize(args.runs, args.output)

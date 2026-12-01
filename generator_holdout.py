"""Development benchmark: leave one generator out of training and validation.

Reuses the existing 500-source pilot cohort. This is not a blind final test.
Each fold uses 350 training, 50 validation, and 100 test source pairs. Every
source whose fake clip uses the held-out generator is reserved for testing.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_data import GENERATORS


def prepare_fold(generator):
    source = Path("data/manifest.csv")
    with source.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    fake_generators = {r["group_id"]: r["generator"] for r in records if int(r["label"]) == 1}
    test_ids = {group for group, name in fake_generators.items() if name == generator}
    available = sorted(set(fake_generators) - test_ids)
    random.Random(445).shuffle(available)
    train_ids = set(available[:350])
    val_ids = set(available[350:])
    if (len(train_ids), len(val_ids), len(test_ids)) != (350, 50, 100):
        raise ValueError("Expected the original balanced 500-source pilot cohort")
    root = Path("data/heldout") / generator
    root.mkdir(parents=True, exist_ok=True)
    for row in records:
        row["split"] = "test" if row["group_id"] in test_ids else "train" if row["group_id"] in train_ids else "val"
        row["path"] = "../../" + row["path"]
    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    provenance = json.loads(Path("data/provenance.json").read_text())
    provenance.update({"heldout_generator": generator, "split_seed": 445,
                       "split_counts": dict(Counter(r["split"] for r in records)),
                       "evaluation_status": "Development evaluation on previously used pilot cohort; not a blind final test",
                       "protocol": "Exclude the test generator and all of its source IDs from training and validation",
                       "limitation": "Different generator folds contain different source IDs because the pilot stored one fake per ID"})
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return manifest


def summarize(root, modes):
    rows = []
    for generator in GENERATORS:
        reports = {mode: json.loads((root / generator / mode / "metrics.json").read_text()) for mode in modes}
        # Broad and mixed runs repeat exactly the same baseline as a control.
        first = reports[modes[0]]
        for mode in modes[1:]:
            if first["baseline"]["test"] != reports[mode]["baseline"]["test"]:
                raise ValueError("Repeated baselines disagree; inspect reproducibility before summarizing")
        methods = ["baseline", *[mode for mode in ["broad", "mixed", "equalizer"] if mode in modes]]
        for method in methods:
            report = first if method == "baseline" else reports[method]
            model = "baseline" if method == "baseline" else "augmented"
            clean = report[model]["test"]["clean"]
            rows.append({"heldout_generator": generator, "method": method,
                         "balanced_accuracy": clean["balanced_accuracy"], "precision": clean["precision"],
                         "recall": clean["recall"], "f1": clean["f1"], "test_pairs": 100,
                         "training_seed": report["metadata"]["config"]["seed"]})
            print(f'{generator:18s} {method:9s} unseen-generator clean balanced accuracy: {clean["balanced_accuracy"]:.3f}', flush=True)
    with (root / "clean_summary.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    colors = {"baseline": "#245c86", "broad": "#4c8b69", "mixed": "#d28135", "equalizer": "#815b93"}
    width = .8 / len(methods)
    for offset, method in enumerate(methods):
        values = [100 * row["balanced_accuracy"] for row in rows if row["method"] == method]
        bars = ax.bar(np.arange(5) + (offset - (len(methods) - 1) / 2) * width,
                      values, width, label=method, color=colors[method])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)
    ax.set(xticks=np.arange(5), xticklabels=GENERATORS, ylim=(0, 110),
           ylabel="Clean test balanced accuracy (%)", title="Development check: generator excluded from training and validation")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, -.015, "100 source-disjoint test pairs per generator; one training seed. Previously used pilot cohort, not a blind final test.",
             ha="center", fontsize=8)
    fig.savefig(root / "unseen_generator.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--seed", type=int, default=445)
    parser.add_argument("--modes", nargs="+", choices=["mixed", "broad", "equalizer"], default=["mixed", "broad"])
    parser.add_argument("--output")
    parser.add_argument("--representation", choices=["logpower", "temporal"], default="logpower")
    args = parser.parse_args()
    default_root = ("results/generator-holdout" if args.seed == 445 else f"results/generator-holdout-seed-{args.seed}")
    if args.representation != "logpower":
        default_root = f"results/generator-{args.representation}-seed-{args.seed}"
    root = Path(args.output or default_root)
    if not args.summarize_only:
        for generator in GENERATORS:
            manifest = prepare_fold(generator)
            for mode in args.modes:
                out = root / generator / mode
                if (out / "metrics.json").exists():
                    existing = json.loads((out / "metrics.json").read_text())
                    config = existing["metadata"]["config"]
                    if config["seed"] != args.seed or config.get("representation", "logpower") != args.representation:
                        raise ValueError("Existing result uses a different seed or representation")
                    if existing["metadata"]["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
                        raise ValueError("Existing result uses a different source split")
                    continue
                out.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", "train.py", "--epochs", "20", "--seed", str(args.seed),
                           "--manifest", str(manifest), "--augmentation", mode, "--output", str(out)]
                command.extend(["--representation", args.representation])
                print(f"Running generator={generator}, augmentation={mode}", flush=True)
                with (out / "training.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                    if process.wait():
                        raise RuntimeError(f"Training failed: {command}")
    summarize(root, args.modes)


if __name__ == "__main__":
    main()

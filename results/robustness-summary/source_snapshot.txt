"""Audit all fixed robustness evaluations; keep source and seed uncertainty distinct."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robustness import ALL, NOVEL, development_rows, digest, write_csv
from train import metrics


def summarize(paths, output, partial=False):
    reports, predictions = [], []
    for path in map(Path, paths):
        report = json.loads((path / "metrics.json").read_text())
        if digest(path / "source_snapshot.txt") != report["metadata"]["source_sha256"]:
            raise ValueError("Executed evaluator snapshot changed")
        if digest(path / "predictions.csv") != report["metadata"]["predictions_sha256"]:
            raise ValueError("Saved predictions changed")
        with (path / "predictions.csv").open(encoding="utf-8", newline="") as source:
            values = list(csv.DictReader(source))
        for row in values:
            for key in ["seed", "label", "prediction"]:
                row[key] = int(row[key])
            row["fake_probability"] = float(row["fake_probability"])
            if row["prediction"] != int(row["fake_probability"] >= .5):
                raise ValueError("Probability/threshold mismatch")
        reports.append(report)
        predictions.extend(values)
    for field in ["manifest_sha256", "plan_sha256", "source_sha256"]:
        if len({r["metadata"][field] for r in reports}) != 1:
            raise ValueError(f"Runs disagree on {field}")
    configurations = []
    for report in reports:
        original = json.loads((Path(report["metadata"]["run"])/"metrics.json").read_text())
        if original["metadata"]["config"]["seed"] != report["metadata"]["seed"]:
            raise ValueError("Evaluation seed differs from checkpoint training seed")
        configurations.append({k:v for k,v in original["metadata"]["config"].items() if k not in ["seed","output","models"]})
    if any(config != configurations[0] for config in configurations):
        raise ValueError("Training protocol differs across the compared models/seeds")
    records = development_rows("data/full10/experiments/clean/manifest.csv")
    if digest("data/full10/experiments/clean/manifest.csv") != reports[0]["metadata"]["manifest_sha256"]:
        raise ValueError("Development manifest differs from the evaluated corpus")
    expected = Counter((r["group_id"], r["generator"], int(r["label"])) for r in records)
    keys = sorted({(p["model"], p["seed"]) for p in predictions})
    for model, seed in keys:
        for condition in ALL:
            subset = [p for p in predictions if (p["model"], p["seed"], p["condition"]) == (model, seed, condition)]
            if Counter((p["group_id"], p["generator"], p["label"]) for p in subset) != expected:
                raise ValueError("Missing or duplicated model/seed/condition predictions")
            measured = metrics([p["label"] for p in subset], [p["prediction"] for p in subset])
            owners = [r for r in reports if r["metadata"]["seed"] == seed and model in r["scores"]]
            if len(owners) != 1 or any(not np.allclose(value, owners[0]["scores"][model][condition][metric], atol=1e-12, rtol=0)
                                       for metric, value in measured.items()):
                raise ValueError("Metrics do not reproduce from predictions")
    seeds = sorted(s for m, s in keys if m == "baseline")
    if seeds != sorted(s for m, s in keys if m == "augmented"):
        raise ValueError("Model seeds are unpaired")
    if not partial and seeds != [445, 446, 447]:
        raise ValueError("Complete summary requires seeds445/446/447; --partial labels preliminary results")
    groups = sorted({r["group_id"] for r in records})
    draws = np.random.default_rng(445).integers(len(groups), size=(2000, len(groups)))
    per_seed, summary, comparisons, per_generator = [], [], {}, []
    for condition in ALL:
        bootstrap_scores, point_scores = {}, {}
        for model in ["baseline", "augmented", "psd"]:
            model_seeds = sorted(s for m, s in keys if m == model)
            if not model_seeds:
                continue
            points, samples = [], []
            for seed in model_seeds:
                subset = [p for p in predictions if (p["model"], p["seed"], p["condition"]) == (model, seed, condition)]
                measured = metrics([p["label"] for p in subset], [p["prediction"] for p in subset])
                cm = np.array(measured["confusion_matrix"])
                per_seed.append({"model": model, "seed": seed, "condition": condition,
                                 **{k: measured[k] for k in ["balanced_accuracy", "precision", "recall", "f1"]},
                                 "accuracy": cm.trace()/cm.sum(),
                                 "real_recall": cm[0,0]/cm[0].sum(), "fake_recall": cm[1,1]/cm[1].sum()})
                by_group = {g: [0, 0, 0, 0] for g in groups}
                for p in subset:
                    offset = 0 if p["label"] == 0 else 2
                    by_group[p["group_id"]][offset] += int(p["label"] == p["prediction"])
                    by_group[p["group_id"]][offset+1] += 1
                totals = np.array([by_group[g] for g in groups])[draws].sum(1)
                samples.append(.5*(totals[:,0]/totals[:,1]+totals[:,2]/totals[:,3]))
                points.append(measured["balanced_accuracy"])
                for generator in sorted({p["generator"] for p in subset}):
                    items = [p for p in subset if p["generator"] == generator]
                    per_generator.append({"model": model, "seed": seed, "condition": condition, "generator": generator,
                                          "examples": len(items), "correct_fraction": np.mean([p["label"] == p["prediction"] for p in items])})
            bootstrap_scores[model] = np.mean(samples, axis=0)
            point_scores[model] = points
            selected = [r for r in per_seed if r["model"] == model and r["condition"] == condition]
            summary.append({"model": model, "condition": condition, "training_seeds": len(points),
                            "mean_balanced_accuracy": np.mean(points), "sd_balanced_accuracy": np.std(points, ddof=1) if len(points)>1 else 0,
                            "mean_real_recall": np.mean([r["real_recall"] for r in selected]),
                            "mean_fake_recall": np.mean([r["fake_recall"] for r in selected]),
                            "mean_accuracy": np.mean([r["accuracy"] for r in selected]),
                            "mean_precision": np.mean([r["precision"] for r in selected]),
                            "mean_f1": np.mean([r["f1"] for r in selected]),
                            "source_bootstrap_95_low": np.quantile(bootstrap_scores[model], .025),
                            "source_bootstrap_95_high": np.quantile(bootstrap_scores[model], .975)})
        delta = np.array(point_scores["augmented"])-point_scores["baseline"]
        comparisons[condition] = {"mean_augmented_minus_baseline": float(delta.mean()), "per_seed_difference": dict(zip(map(str,seeds), map(float,delta))),
                                  "sd_difference_across_seeds": float(np.std(delta, ddof=1)) if len(delta)>1 else None,
                                  "paired_source_bootstrap_95_ci": np.quantile(bootstrap_scores["augmented"]-bootstrap_scores["baseline"], [.025,.975]).tolist()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, output / "source_snapshot.txt")
    for name, rows in [("per_seed.csv", per_seed), ("summary.csv", summary), ("per_generator.csv", per_generator)]:
        write_csv(output / name, rows)
    audit = {"status": "Preliminary partial summary" if partial else "Complete three-seed development summary", "seeds": seeds,
             "audit": "All metrics, probability thresholds, source/version coverage, plan and manifest hashes passed",
             "source_groups": len(groups), "suno_and_final_test": "Not evaluated", "comparisons": comparisons,
             "uncertainty": "SD is variability across training seeds. Pointwise source-bootstrap intervals are conditional on these fitted models and preserve source/model pairing, averaged across seeds; not combined seed/source uncertainty or multiplicity corrected.",
             "evaluations": list(map(str,paths)), "source_sha256": digest(__file__)}
    names = {"clean":"Original audio", "lowpass_4000":"Low-pass, 4 kHz", "highpass_300":"High-pass, 300 Hz",
             "train_selected_notch":"Suppress 500–1,000 Hz (familiar)", "lowpass_2000":"Low-pass, 2 kHz",
             "highpass_800":"High-pass, 800 Hz", "notch_2000_2500":"Suppress 2,000–2,500 Hz",
             "notch_4500_5000":"Suppress 4,500–5,000 Hz", "noise_snr30":"White noise, 30 dB SNR",
             "noise_snr20":"White noise, 20 dB SNR", "pitch_minus2":"Pitch −2 semitones",
             "pitch_plus2":"Pitch +2 semitones", "mp3_128":"MP3, 128 kbps", "mp3_64":"MP3, 64 kbps"}
    labels = [names[c] for c in ALL]
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    for model, color, marker in [("baseline", "#245c86", "o"), ("augmented", "#d28135", "s"), ("psd", "#777777", "^")]:
        rows = [next((r for r in summary if r["model"]==model and r["condition"]==c), None) for c in ALL]
        if rows[0] is None:
            continue
        ax.errorbar([100*r["mean_balanced_accuracy"] for r in rows], np.arange(len(ALL)),
                    xerr=[100*r["sd_balanced_accuracy"] for r in rows], fmt=marker, color=color, capsize=3, label="PSD (one fixed reference)" if model=="psd" else model)
    ax.axhline(3.5, color="gray", linestyle="--", linewidth=1)
    ax.set(yticks=range(len(ALL)), yticklabels=labels, xlabel="Balanced accuracy (%); CNN error bars = SD across training seeds",
           xlim=(0, 102), title=f"Frozen development evaluation: {len(seeds)} CNN training seed(s), {len(groups)} source groups")
    ax.invert_yaxis()
    ax.legend()
    fig.savefig(output / "robustness_by_condition.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    x = np.array([100*comparisons[c]["mean_augmented_minus_baseline"] for c in ALL])
    ci = np.array([comparisons[c]["paired_source_bootstrap_95_ci"] for c in ALL])*100
    ax.errorbar(x, np.arange(len(ALL)), xerr=np.maximum(np.array([x-ci[:,0],ci[:,1]-x]),0), fmt="o", color="#245c86", capsize=3)
    ax.axvline(0, color="gray", linestyle="--")
    ax.axhline(3.5, color="gray", linestyle="--", linewidth=1)
    ax.set(yticks=range(len(ALL)), yticklabels=labels, xlabel="Augmented minus baseline (percentage points); pointwise paired source-bootstrap 95% intervals",
           title="Differences conditional on fitted models; not training-seed confidence intervals")
    ax.invert_yaxis()
    fig.savefig(output / "paired_differences.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    model_names = [m for m in ["baseline","augmented","psd"] if any(r["model"]==m for r in per_seed)]
    for ax, condition in zip(axes.flat, ["clean","noise_snr20","pitch_minus2","mp3_64"]):
        for offset, (metric, label, color) in enumerate([("real_recall","Real correctly detected","#245c86"),
                                                        ("fake_recall","Fake correctly detected","#d28135")]):
            values = [[100*r[metric] for r in per_seed if r["model"]==model and r["condition"]==condition] for model in model_names]
            ax.bar(np.arange(len(model_names))+(offset-.5)*.35, [np.mean(v) for v in values], .35,
                   yerr=[np.std(v,ddof=1) if len(v)>1 else 0 for v in values], capsize=3, color=color, label=label)
        ax.set(xticks=range(len(model_names)), xticklabels=["PSD\n(one reference)" if m=="psd" else m for m in model_names],
               ylim=(0,105), ylabel="Class recall (%)", title=names[condition])
        ax.spines[["top","right"]].set_visible(False)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=2)
    fig.suptitle("Per-class failures on selected fixed conditions; CNN error bars = training-seed SD", fontsize=12)
    fig.savefig(output / "class_recalls.png", dpi=200)
    plt.close(fig)
    temporary = output / "audit.pending.json"
    temporary.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    temporary.replace(output / "audit.json")
    print(json.dumps({"status": audit["status"], "seeds": seeds, "comparisons": comparisons}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", nargs="+")
    parser.add_argument("--output", default="results/robustness-summary")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    summarize(args.evaluations, args.output, args.partial)

"""Development diagnostic: logistic regression on long-term spectral power.

Uses a development manifest (the pilot by default). Regularization is selected
on each fold's validation split. No protected final or Suno data is read.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from generator_holdout import prepare_fold
from prepare_data import GENERATORS
from train import CONDITIONS, RATE, SpectralFrontend, load_data, metrics, select_notch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", default="results/psd-diagnostic")
    parser.add_argument("--seconds", type=int, choices=[8, 10], default=8)
    parser.add_argument("--single-cohort", action="store_true")
    parser.add_argument("--multi-variants", action="store_true")
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--lazy-audio", action="store_true")
    parser.add_argument("--model-prefix", help="Filename prefix under data/psd_models; defaults to the output folder name")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise SystemExit("Diagnostic results already exist; preserving this run")
    model_prefix = args.model_prefix or out.name
    if Path(model_prefix).name != model_prefix:
        raise SystemExit("--model-prefix must be a filename prefix, not a path")
    folds = ["cohort"] if args.single_cohort else ["pilot", *GENERATORS]
    if any((Path("data/psd_models") / f"{model_prefix}-{fold}.joblib").exists() for fold in folds):
        raise SystemExit("PSD model files already exist; preserving them. Choose a new --model-prefix.")
    manifest = Path(args.manifest)
    records, waveforms, labels = load_data(manifest, lazy=args.lazy_audio, seconds=args.seconds, paired=not args.multi_variants)
    train_ids = torch.tensor([i for i, r in enumerate(records) if r["split"] == "train"])
    notch, _, _ = select_notch(waveforms, labels, train_ids, "cpu", seconds=args.seconds)
    frontend = SpectralFrontend(notch, seconds=args.seconds)
    conditions = ["clean"] if args.clean_only else CONDITIONS
    (out / "source_snapshot.txt").write_bytes(Path(__file__).read_bytes())
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    features = {}
    for condition in conditions:
        values = []
        for batch in torch.arange(len(records)).split(16):
            audio = waveforms[batch]
            audio = audio - audio.mean(-1, keepdim=True)
            audio = audio / audio.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            audio = frontend.filter(audio, condition)
            _, power = welch(audio.numpy(), fs=RATE, nperseg=8192, noverlap=4096, axis=-1)
            values.append((10 * np.log10(np.maximum(power[:, 1:], 1e-12))).astype(np.float32))
        features[condition] = np.concatenate(values)
        print(f"Computed {condition} PSD features", flush=True)
    lookup = {(r["group_id"], r["generator"]): i for i, r in enumerate(records)}
    y = labels.numpy()
    reports, rows = {}, []
    for fold in folds:
        if fold in ["pilot", "cohort"]:
            fold_records = records
        else:
            with prepare_fold(fold).open(newline="") as source:
                fold_records = list(csv.DictReader(source))
        splits = {split: np.array([lookup[(r["group_id"], r["generator"])] for r in fold_records if r["split"] == split])
                  for split in ["train", "val", "test"]}
        best, best_score, trials = None, (-1, -float("inf")), []
        for regularization in [.001, .01, .1, 1., 10.]:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, class_weight="balanced", max_iter=1000, random_state=445))
            model.fit(features["clean"][splits["train"]], y[splits["train"]])
            probabilities = model.predict_proba(features["clean"][splits["val"]])[:, 1]
            result = metrics(y[splits["val"]], (probabilities >= .5).astype(int))
            loss = float(log_loss(y[splits["val"]], probabilities))
            trials.append({"C": regularization, "val_balanced_accuracy": result["balanced_accuracy"], "val_log_loss": loss})
            score = (result["balanced_accuracy"], -loss)
            if score > best_score:
                best, best_score = model, score
        Path("data/psd_models").mkdir(parents=True, exist_ok=True)
        joblib.dump(best, Path("data/psd_models") / f"{model_prefix}-{fold}.joblib")
        reports[fold] = {"validation_trials": trials, "test": {}}
        for condition in conditions:
            probabilities = best.predict_proba(features[condition][splits["test"]])[:, 1]
            result = metrics(y[splits["test"]], (probabilities >= .5).astype(int))
            reports[fold]["test"][condition] = result
            rows.append({"fold": fold, "condition": condition,
                         **{key: result[key] for key in ["balanced_accuracy", "precision", "recall", "f1"]}})
        print(f'{fold}: clean balanced accuracy {reports[fold]["test"]["clean"]["balanced_accuracy"]:.3f}', flush=True)
    (out / "metrics.json").write_text(json.dumps({"metadata": {
        "evaluation_status": "Development cohort; not blind or external evaluation",
        "config": vars(args), "source_sha256": source_hash,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "features": "RMS-normalized waveform, Welch PSD (8192 samples), log power, excluding DC",
        "selection": "C chosen by clean validation balanced accuracy; ties use log loss",
        "limitation": "Long-term spectral statistics can encode dataset/generator-specific differences; high scores are not proof of universal generation artifacts",
        "training_selected_notch_hz": notch}, **reports}, indent=2), encoding="utf-8")
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

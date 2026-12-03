"""Train residual CNN baselines on source-disjoint development manifests.

The development split is evaluated only after checkpoints have been selected
using clean validation balanced accuracy. No pretrained weights are used.
Existing filter utilities remain available, but do not implement verified
generator-fingerprint suppression. The default run trains a baseline only.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
from torch import nn
from torch.nn import functional as F

from audio_store import AudioStore


RATE = 16000
N_FFT = 512
HOP = 320
SECONDS = 8
CONDITIONS = ["clean", "lowpass_4000", "highpass_300", "train_selected_notch"]


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels))
        self.skip = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, inputs):
        return F.relu(self.main(inputs) + self.skip(inputs))


class ResidualCNN(nn.Module):
    """ResNet18-style [2,2,2,2] blocks with configurable channel width."""

    def __init__(self, base_channels=16, initialization="default"):
        super().__init__()
        layers = [nn.Conv2d(1, base_channels, 7, 2, 3, bias=False), nn.BatchNorm2d(base_channels),
                  nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
        previous = base_channels
        for index, channels in enumerate([base_channels * factor for factor in [1, 2, 4, 8]]):
            layers.extend([ResidualBlock(previous, channels, 1 if index == 0 else 2),
                           ResidualBlock(channels, channels)])
            previous = channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(base_channels * 8, 2)
        if initialization == "kaiming":
            for module in self.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, inputs):
        return self.classifier(self.features(inputs).flatten(1))


class SpectralFrontend(nn.Module):
    def __init__(self, notch, representation="logpower", seconds=8, hop=320):
        super().__init__()
        self.notch = notch
        self.representation = representation
        self.hop = hop
        self.register_buffer("window", torch.hann_window(N_FFT))
        self.register_buffer("frequencies", torch.fft.rfftfreq(RATE * seconds, 1 / RATE))
        anchors = torch.tensor([0., 80., 200., 500., 1000., 2000., 4000., 8000.])
        left = torch.searchsorted(anchors, self.frequencies, right=True).sub(1).clamp(0, 6)
        weight = (self.frequencies - anchors[left]) / (anchors[left + 1] - anchors[left])
        self.register_buffer("eq_left", left)
        self.register_buffer("eq_weight", weight)

    def filter(self, waveforms, condition, cutoff=None):
        frequencies = self.frequencies[None, :]
        if condition.startswith("lowpass"):
            cutoff = 4000 if cutoff is None else cutoff
            gain = torch.rsqrt(1 + (frequencies / cutoff) ** 8)
        elif condition.startswith("highpass"):
            cutoff = 300 if cutoff is None else cutoff
            gain = torch.rsqrt(1 + (cutoff / frequencies.clamp_min(.01)) ** 8)
        elif condition == "train_selected_notch":
            lo, hi = self.notch
            # Fully suppress the selected band, with 100 Hz cosine shoulders.
            distance = torch.maximum(lo - frequencies, frequencies - hi).clamp(0, 100)
            gain = .5 - .5 * torch.cos(math.pi * distance / 100)
        elif condition == "equalizer":
            controls = torch.empty((len(waveforms), 8), device=waveforms.device).uniform_(-6, 6)
            decibels = controls[:, self.eq_left] * (1 - self.eq_weight) + controls[:, self.eq_left + 1] * self.eq_weight
            gain = 10 ** (decibels / 20)
        else:
            return waveforms
        return torch.fft.irfft(torch.fft.rfft(waveforms) * gain, n=waveforms.shape[-1])

    def power(self, waveforms):
        spectrum = torch.stft(waveforms, N_FFT, self.hop, window=self.window, return_complex=True)
        return spectrum.abs().square()

    def forward(self, waveforms, condition="clean", augment=False):
        waveforms = waveforms - waveforms.mean(dim=-1, keepdim=True)
        waveforms = waveforms / waveforms.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        if augment:
            # 50% clean; the remainder uses either broad filters or all three.
            choice = torch.rand(len(waveforms), device=waveforms.device)
            if augment == "equalizer":
                bands = [(0.5, 1., "equalizer")]
            elif augment == "broad":
                bands = [(0.5, .75, "lowpass"), (.75, 1., "highpass")]
            else:
                bands = [(0.5, 2/3, "lowpass"), (2/3, 5/6, "highpass"), (5/6, 1., "train_selected_notch")]
            for low, high, name in bands:
                mask = (choice >= low) & (choice < high)
                if mask.any():
                    cutoff = None
                    if name == "lowpass":
                        cutoff = torch.empty((int(mask.sum()), 1), device=waveforms.device).uniform_(3000, 7000)
                    elif name == "highpass":
                        cutoff = torch.empty((int(mask.sum()), 1), device=waveforms.device).uniform_(100, 500)
                    waveforms[mask] = self.filter(waveforms[mask], name, cutoff)
        else:
            waveforms = self.filter(waveforms, condition)
        log_power = 10 * self.power(waveforms).clamp_min(1e-10).log10()
        floor = log_power.amax(dim=(-2, -1), keepdim=True) - 80
        log_power = torch.maximum(log_power, floor)
        return self.normalize_log_power(log_power)

    def normalize_log_power(self, log_power):
        if self.representation == "temporal":
            log_power = log_power - log_power.mean(dim=-1, keepdim=True)
        mean = log_power.mean(dim=(-2, -1), keepdim=True)
        std = log_power.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return ((log_power - mean) / std).unsqueeze(1)


def load_data(manifest, lazy=False, seconds=8, paired=True):
    with manifest.open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    if any(row.get("role") in ["final_test", "external_test"] for row in records):
        raise ValueError("Protected final/external sources cannot enter development training or evaluation")
    groups = {split: {r["group_id"] for r in records if r["split"] == split} for split in ["train", "val", "test"]}
    if any(groups[a] & groups[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("Source IDs leak across splits")
    if len({r["path"] for r in records}) != len(records):
        raise ValueError("Repeated audio path in manifest")
    paired_labels = {}
    for row in records:
        paired_labels.setdefault(row["group_id"], []).append(int(row["label"]))
    if paired and any(sorted(values) != [0, 1] for values in paired_labels.values()):
        raise ValueError("Each pilot source ID must have exactly one real and one fake recording")
    if not paired and any(set(values) != {0, 1} or values.count(0) != 1 for values in paired_labels.values()):
        raise ValueError("Each source must have one real and at least one fake recording")
    for split in groups:
        counts = Counter(int(r["label"]) for r in records if r["split"] == split)
        if counts[0] == 0 or counts[1] == 0 or (paired and counts[0] != counts[1]):
            raise ValueError(f"Expected balanced classes in {split}: {counts}")
    if lazy:
        store = AudioStore([manifest.parent / r["path"] for r in records], RATE * seconds)
        return records, store, torch.tensor([int(r["label"]) for r in records])
    waveforms = np.stack([np.load(manifest.parent / r["path"]) for r in records])
    if waveforms.shape[1:] != (RATE * seconds,) or not np.isfinite(waveforms).all():
        raise ValueError(f"Audio must be finite, mono, 16 kHz, {seconds} seconds")
    return records, torch.from_numpy(waveforms), torch.tensor([int(r["label"]) for r in records])


@torch.no_grad()
def select_notch(waveforms, labels, indices, device, seconds=8, hop=320):
    frontend = SpectralFrontend((3000, 3500), seconds=seconds, hop=hop).to(device)
    sums = torch.zeros(2, N_FFT // 2 + 1, device=device)
    counts = [0, 0]
    for batch in indices.split(32):
        audio = waveforms[batch].to(device)
        audio -= audio.mean(dim=-1, keepdim=True)
        audio /= audio.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        spectrum = 10 * frontend.power(audio).mean(-1).clamp_min(1e-10).log10()
        target = labels[batch].to(device)
        for label in [0, 1]:
            sums[label] += spectrum[target == label].sum(0)
            counts[label] += int((target == label).sum())
    means = (sums / torch.tensor(counts, device=device)[:, None]).cpu().numpy()
    frequencies = np.fft.rfftfreq(N_FFT, 1 / RATE)
    candidates = np.arange(500, 7001, 250)
    gaps = [abs((means[1] - means[0])[(frequencies >= lo) & (frequencies < lo + 500)].mean()) for lo in candidates]
    lo = int(candidates[np.argmax(gaps)])
    return (lo, lo + 500), frequencies, means


def metrics(labels, predictions):
    return {"balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "recall": float(recall_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist()}


def paired_uncertainty(predictions, seed):
    """Bootstrap source IDs, preserving each real/fake pair and model pairing."""
    grouped = {}
    for row in predictions:
        key = (row["model"], row["condition"], row["group_id"])
        values = grouped.setdefault(key, [0, 0, 0, 0])
        offset = 0 if row["label"] == 0 else 2
        values[offset] += int(row["prediction"] == row["label"])
        values[offset + 1] += 1
    groups = sorted({row["group_id"] for row in predictions})
    bootstrap = np.random.default_rng(seed).integers(0, len(groups), size=(2000, len(groups)))
    comparison = {}
    for condition in CONDITIONS:
        scores, sampled = {}, {}
        for name in ["baseline", "augmented"]:
            values = np.array([grouped[(name, condition, group)] for group in groups])
            totals = values.sum(0)
            scores[name] = .5 * (totals[0] / totals[1] + totals[2] / totals[3])
            boot_totals = values[bootstrap].sum(1)
            sampled[name] = .5 * (boot_totals[:, 0] / boot_totals[:, 1] + boot_totals[:, 2] / boot_totals[:, 3])
        comparison[condition] = {"augmented_minus_baseline": float(scores["augmented"] - scores["baseline"]),
                                 "paired_group_bootstrap_95_ci": np.quantile(sampled["augmented"] - sampled["baseline"], [.025, .975]).tolist()}
    return comparison


@torch.no_grad()
def evaluate(model, frontend, waveforms, labels, indices, device, condition, batch_size):
    model.eval()
    probabilities = []
    losses = []
    for batch in indices.split(batch_size):
        logits = model(frontend(waveforms[batch].to(device), condition))
        losses.append(float(F.cross_entropy(logits, labels[batch].to(device), reduction="sum")))
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    predictions = (np.array(probabilities) >= .5).astype(int)
    result = metrics(labels[indices].numpy(), predictions)
    result["loss"] = sum(losses) / len(indices)
    return result, probabilities


def train_one(name, args, waveforms, labels, splits, frontend, device, out):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = ResidualCNN(args.width, args.initialization).to(device)
    optimizer_class = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    optimizer = optimizer_class(model.parameters(), lr=args.lr, weight_decay=0 if args.optimizer == "adam" else 1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    order_rng = torch.Generator().manual_seed(args.seed)
    history = []
    best_score = (-1, -float("inf"))
    best_epoch = 0
    stale_epochs = 0
    start = time.monotonic()
    train_counts = torch.bincount(labels[splits["train"]], minlength=2)
    sampling_weights = 1 / train_counts[labels[splits["train"]]].float()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.class_balance == "sample":
            positions = torch.multinomial(sampling_weights, 2 * int(train_counts.min()), replacement=True, generator=order_rng)
        else:
            positions = torch.randperm(len(splits["train"]), generator=order_rng)
        shuffled = splits["train"][positions]
        loss_sum = 0
        for batch in shuffled.split(args.batch_size):
            inputs = frontend(waveforms[batch].to(device),
                              augment=args.augmentation if name == "augmented" else False)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels[batch].to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        scheduler.step()
        validation, _ = evaluate(model, frontend, waveforms, labels, splits["val"], device, "clean", args.batch_size)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(shuffled),
                        "val_loss": validation["loss"], "val_balanced_accuracy": validation["balanced_accuracy"]})
        score = (validation["balanced_accuracy"], -validation["loss"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "config": vars(args),
                        "notch_hz": frontend.notch}, out / f"{name}.pt")
        else:
            stale_epochs += 1
        print(f'{name} epoch {epoch:02d}/{args.epochs}: loss={history[-1]["train_loss"]:.4f}, '
              f'val balanced accuracy={validation["balanced_accuracy"]:.3f}', flush=True)
        if args.patience and stale_epochs >= args.patience:
            print(f"Early stopping after {args.patience} epochs without a better validation checkpoint", flush=True)
            break
    checkpoint = torch.load(out / f"{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model, {"best_epoch": best_epoch, "seconds": time.monotonic() - start, "history": history}


def make_figures(results, spectra, out):
    frequencies, means, notch = spectra
    first_result = next(iter(results.values()))
    test_examples = int(np.array(first_result["test"]["clean"]["confusion_matrix"]).sum())
    with (out / "source_manifest.csv").open(encoding="utf-8", newline="") as source:
        test_source_count = len({row["group_id"] for row in csv.DictReader(source) if row["split"] == "test"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.arange(len(CONDITIONS))
    included = [(name, color) for name, color in [("baseline", "#245c86"), ("augmented", "#d28135")] if name in results]
    for offset, (name, color) in enumerate(included):
        values = [results[name]["test"][c]["balanced_accuracy"] for c in CONDITIONS]
        bars = axes[0].bar(x + (offset - (len(included)-1)/2) * .36, values, .36, label=name, color=color)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8)
        history = results[name]["history"]
        axes[1].plot([r["epoch"] for r in history], [r["val_balanced_accuracy"] for r in history],
                     label=name, color=color)
    axes[0].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[0].set(xticks=x, xticklabels=["Clean", "Low-pass\n4 kHz", "High-pass\n300 Hz", f"Notch\n{notch[0]}–{notch[1]} Hz"],
                ylim=(0, 1.1), ylabel="Test balanced accuracy", title=f"{test_source_count} held-out source IDs, one seed")
    axes[1].set(xlabel="Epoch", ylabel="Validation balanced accuracy", ylim=(0, 1.02), title="Clean validation during training")
    for ax in axes:
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "robustness.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.plot(frequencies, means[0], label="Real", color="#245c86")
    ax.plot(frequencies, means[1], label="Fake", color="#d28135")
    ax.axvspan(*notch, color="gray", alpha=.2, label="Training-selected suppression band")
    ax.set(xlabel="Frequency (Hz)", ylabel="Mean log power (dB)", title="Training audio only: RMS-normalized spectra")
    ax.legend(fontsize=8)
    fig.savefig(out / "training_spectra.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--seed", type=int, default=445)
    parser.add_argument("--output", default="results/local-baseline/seed-445")
    parser.add_argument("--manifest", default="data/full10/experiments/clean/manifest.csv")
    parser.add_argument("--augmentation", choices=["mixed", "broad", "equalizer"], default="mixed")
    parser.add_argument("--representation", choices=["logpower", "temporal"], default="logpower")
    parser.add_argument("--lazy-audio", action="store_true", help="Read audio by batch instead of loading the full cohort into RAM")
    parser.add_argument("--seconds", type=int, choices=[8, 10], default=10)
    parser.add_argument("--hop", type=int, choices=[128, 256, 320], default=128)
    parser.add_argument("--width", type=int, choices=[16, 32, 64], default=64)
    parser.add_argument("--initialization", choices=["default", "kaiming"], default="kaiming")
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--patience", type=int, default=10, help="Early-stop after this many epochs without an improved validation checkpoint; 0 disables")
    parser.add_argument("--models", nargs="+", choices=["baseline", "augmented"], default=["baseline"])
    parser.add_argument("--class-balance", choices=["paired", "sample"], default="sample",
                        help="sample uses all fake variants with class-balanced replacement sampling")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise SystemExit("Results already exist; use a new --output to preserve this run.")
    shutil.copyfile(__file__, out / "training_source.txt")
    code_hashes = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                   for name in ["train.py", "prepare_data.py", "audio_store.py"]}
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    manifest = Path(args.manifest)
    records, waveforms, labels = load_data(manifest, lazy=args.lazy_audio, seconds=args.seconds,
                                         paired=args.class_balance == "paired")
    provenance = json.loads((manifest.parent / "provenance.json").read_text(encoding="utf-8"))
    heldout_generator = provenance.get("heldout_generator")
    if heldout_generator:
        if any(r["generator"] == heldout_generator and r["split"] != "test" for r in records):
            raise ValueError("Held-out generator appears in training or validation")
        if any(r["generator"] not in ["real", heldout_generator] and r["split"] == "test" for r in records):
            raise ValueError("Generator-held-out test contains a different fake generator")
    shutil.copyfile(manifest, out / "source_manifest.csv")
    shutil.copyfile(manifest.parent / "provenance.json", out / "data_provenance.json")
    splits = {split: torch.tensor([i for i, r in enumerate(records) if r["split"] == split])
              for split in ["train", "val", "test"]}
    print(f"Device: {device}; torch={torch.__version__}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    print(f"Examples per split: { {key: len(value) for key, value in splits.items()} }", flush=True)
    notch, frequencies, means = select_notch(waveforms, labels, splits["train"], device, seconds=args.seconds, hop=args.hop)
    print(f"Exploratory suppression band selected from TRAINING audio: {notch} Hz", flush=True)
    frontend = SpectralFrontend(notch, args.representation, seconds=args.seconds, hop=args.hop).to(device)
    models, results = {}, {}
    for name in dict.fromkeys(args.models):
        models[name], results[name] = train_one(name, args, waveforms, labels, splits, frontend, device, out)

    # Both models are frozen before any test-set evaluation.
    predictions = []
    for name in models:
        results[name]["test"] = {}
        for condition in CONDITIONS:
            result, probabilities = evaluate(models[name], frontend, waveforms, labels, splits["test"],
                                              device, condition, args.batch_size)
            results[name]["test"][condition] = result
            print(f"{name} / {condition}: {json.dumps(result)}", flush=True)
            for index, probability in zip(splits["test"].tolist(), probabilities):
                predictions.append({"model": name, "condition": condition, "group_id": records[index]["group_id"],
                                    "generator": records[index]["generator"], "label": int(labels[index]),
                                    "fake_probability": probability, "prediction": int(probability >= .5)})
    metadata = {"config": vars(args), "torch": torch.__version__, "device": str(device),
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "parameters": sum(p.numel() for p in next(iter(models.values())).parameters()),
                "code_sha256": code_hashes,
                "executed_train_source": str(out / "training_source.txt"),
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "heldout_generator": heldout_generator,
                "evaluation_status": provenance.get("evaluation_status", "Source-disjoint pilot evaluation; see data provenance"),
                "augmentation": args.augmentation,
                "notch_hz": notch, "split_counts": {key: len(value) for key, value in splits.items()},
                "selection": "Highest clean validation balanced accuracy; ties use lower validation loss",
                "positive_class": "fake", "prediction_threshold": .5,
                "limitations": ["Single training seed; see source provenance for cohort size and coverage",
                                "Source-ID split does not establish artist/song disjointness across different IDs",
                                "Notch identifies a training-set spectral difference, not a proven generation artifact",
                                ("No spectral augmentation in this baseline-only run" if "augmented" not in models else {"mixed": "All evaluated filter families occur in augmented training",
                                 "broad": "Low/high-pass families occur in augmentation; notch is excluded",
                                 "equalizer": "Only smooth random EQ occurs in augmentation; low/high-pass and notch are excluded"}[args.augmentation])]}
    comparison = paired_uncertainty(predictions, args.seed) if set(models) == {"baseline", "augmented"} else {}
    metadata["uncertainty"] = "2000 paired source-ID bootstrap samples; single training seed" if comparison else "No paired model comparison in this run"
    (out / "metrics.json").write_text(json.dumps({"metadata": metadata, "comparison": comparison, **results}, indent=2), encoding="utf-8")
    with (out / "test_predictions.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    make_figures(results, (frequencies, means, notch), out)
    print(f"Saved metrics, predictions, figures and checkpoints to {out}", flush=True)


if __name__ == "__main__":
    main()

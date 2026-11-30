"""Train matched residual CNN pilots and evaluate spectral robustness.

The test split is evaluated only after both checkpoints have been selected using
clean validation balanced accuracy. No pretrained weights are used.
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
    """ResNet18-style [2,2,2,2] blocks, narrowed to 16/32/64/128 channels."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 16, 7, 2, 3, bias=False), nn.BatchNorm2d(16),
                  nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
        previous = 16
        for index, channels in enumerate([16, 32, 64, 128]):
            layers.extend([ResidualBlock(previous, channels, 1 if index == 0 else 2),
                           ResidualBlock(channels, channels)])
            previous = channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(128, 2)

    def forward(self, inputs):
        return self.classifier(self.features(inputs).flatten(1))


class SpectralFrontend(nn.Module):
    def __init__(self, notch):
        super().__init__()
        self.notch = notch
        self.register_buffer("window", torch.hann_window(N_FFT))
        self.register_buffer("frequencies", torch.fft.rfftfreq(RATE * SECONDS, 1 / RATE))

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
        else:
            return waveforms
        return torch.fft.irfft(torch.fft.rfft(waveforms) * gain, n=waveforms.shape[-1])

    def power(self, waveforms):
        spectrum = torch.stft(waveforms, N_FFT, HOP, window=self.window, return_complex=True)
        return spectrum.abs().square()

    def forward(self, waveforms, condition="clean", augment=False):
        waveforms = waveforms - waveforms.mean(dim=-1, keepdim=True)
        waveforms = waveforms / waveforms.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        if augment:
            # 50% clean; remaining examples equally split among three filters.
            choice = torch.rand(len(waveforms), device=waveforms.device)
            for low, high, name in [(0.5, 2/3, "lowpass"), (2/3, 5/6, "highpass"),
                                    (5/6, 1., "train_selected_notch")]:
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
        mean = log_power.mean(dim=(-2, -1), keepdim=True)
        std = log_power.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return ((log_power - mean) / std).unsqueeze(1)


def load_data(manifest):
    with manifest.open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    groups = {split: {r["group_id"] for r in records if r["split"] == split} for split in ["train", "val", "test"]}
    if any(groups[a] & groups[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("Source IDs leak across splits")
    if len({r["path"] for r in records}) != len(records):
        raise ValueError("Repeated audio path in manifest")
    paired_labels = {}
    for row in records:
        paired_labels.setdefault(row["group_id"], []).append(int(row["label"]))
    if any(sorted(values) != [0, 1] for values in paired_labels.values()):
        raise ValueError("Each pilot source ID must have exactly one real and one fake recording")
    for split in groups:
        counts = Counter(int(r["label"]) for r in records if r["split"] == split)
        if counts[0] == 0 or counts[0] != counts[1]:
            raise ValueError(f"Expected balanced classes in {split}: {counts}")
    waveforms = np.stack([np.load(manifest.parent / r["path"]) for r in records])
    if waveforms.shape[1:] != (RATE * SECONDS,) or not np.isfinite(waveforms).all():
        raise ValueError("Audio must be finite, mono, 16 kHz, 8 seconds")
    return records, torch.from_numpy(waveforms), torch.tensor([int(r["label"]) for r in records])


@torch.no_grad()
def select_notch(waveforms, labels, indices, device):
    frontend = SpectralFrontend((3000, 3500)).to(device)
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
        grouped.setdefault(key, []).append(int(row["prediction"] == row["label"]))
    groups = sorted({row["group_id"] for row in predictions})
    bootstrap = np.random.default_rng(seed).integers(0, len(groups), size=(2000, len(groups)))
    comparison = {}
    for condition in CONDITIONS:
        scores = {}
        for name in ["baseline", "augmented"]:
            scores[name] = np.array([np.mean(grouped[(name, condition, group)]) for group in groups])
        delta = scores["augmented"] - scores["baseline"]
        comparison[condition] = {"augmented_minus_baseline": float(delta.mean()),
                                 "paired_group_bootstrap_95_ci": np.quantile(delta[bootstrap].mean(1), [.025, .975]).tolist()}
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
    model = ResidualCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    order_rng = torch.Generator().manual_seed(args.seed)
    history = []
    best_score = (-1, -float("inf"))
    best_epoch = 0
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = splits["train"][torch.randperm(len(splits["train"]), generator=order_rng)]
        loss_sum = 0
        for batch in shuffled.split(args.batch_size):
            inputs = frontend(waveforms[batch].to(device), augment=name == "augmented")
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
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "config": vars(args),
                        "notch_hz": frontend.notch}, out / f"{name}.pt")
        print(f'{name} epoch {epoch:02d}/{args.epochs}: loss={history[-1]["train_loss"]:.4f}, '
              f'val balanced accuracy={validation["balanced_accuracy"]:.3f}', flush=True)
    checkpoint = torch.load(out / f"{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model, {"best_epoch": best_epoch, "seconds": time.monotonic() - start, "history": history}


def make_figures(results, spectra, out):
    frequencies, means, notch = spectra
    test_examples = int(np.array(results["baseline"]["test"]["clean"]["confusion_matrix"]).sum())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.arange(len(CONDITIONS))
    for offset, (name, color) in enumerate([("baseline", "#245c86"), ("augmented", "#d28135")]):
        values = [results[name]["test"][c]["balanced_accuracy"] for c in CONDITIONS]
        bars = axes[0].bar(x + (offset - .5) * .36, values, .36, label=name, color=color)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8)
        history = results[name]["history"]
        axes[1].plot([r["epoch"] for r in history], [r["val_balanced_accuracy"] for r in history],
                     label=name, color=color)
    axes[0].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[0].set(xticks=x, xticklabels=["Clean", "Low-pass\n4 kHz", "High-pass\n300 Hz", f"Notch\n{notch[0]}–{notch[1]} Hz"],
                ylim=(0, 1.1), ylabel="Test balanced accuracy", title=f"Pilot: {test_examples // 2} held-out pairs, one seed")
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
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=445)
    parser.add_argument("--output", default="results/pilot")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise SystemExit("Results already exist; use a new --output to preserve this run.")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    records, waveforms, labels = load_data(Path("data/manifest.csv"))
    shutil.copyfile("data/manifest.csv", out / "source_manifest.csv")
    shutil.copyfile("data/provenance.json", out / "data_provenance.json")
    splits = {split: torch.tensor([i for i, r in enumerate(records) if r["split"] == split])
              for split in ["train", "val", "test"]}
    print(f"Device: {device}; torch={torch.__version__}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    print(f"Examples per split: { {key: len(value) for key, value in splits.items()} }", flush=True)
    notch, frequencies, means = select_notch(waveforms, labels, splits["train"], device)
    print(f"Exploratory suppression band selected from TRAINING audio: {notch} Hz", flush=True)
    frontend = SpectralFrontend(notch).to(device)
    models, results = {}, {}
    for name in ["baseline", "augmented"]:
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
                "parameters": sum(p.numel() for p in models["baseline"].parameters()),
                "code_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                for name in ["train.py", "prepare_data.py"]},
                "manifest_sha256": hashlib.sha256(Path("data/manifest.csv").read_bytes()).hexdigest(),
                "notch_hz": notch, "split_counts": {key: len(value) for key, value in splits.items()},
                "selection": "Highest clean validation balanced accuracy; ties use lower validation loss",
                "positive_class": "fake", "prediction_threshold": .5,
                "limitations": ["Single seed, small paired subset from two real-audio mirror shards",
                                "Source-ID split does not establish artist/song disjointness across different IDs",
                                "Notch identifies a training-set spectral difference, not a proven generation artifact",
                                "Filtered conditions are known during augmentation, not unseen attacks"]}
    comparison = paired_uncertainty(predictions, args.seed)
    metadata["uncertainty"] = "2000 paired source-ID bootstrap samples; single training seed"
    (out / "metrics.json").write_text(json.dumps({"metadata": metadata, "comparison": comparison, **results}, indent=2), encoding="utf-8")
    with (out / "test_predictions.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    make_figures(results, (frequencies, means, notch), out)
    print(f"Saved metrics, predictions, figures and checkpoints to {out}", flush=True)


if __name__ == "__main__":
    main()

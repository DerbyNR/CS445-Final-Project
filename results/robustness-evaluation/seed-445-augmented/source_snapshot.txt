"""Frozen development robustness tests. Never reads Suno or final-test audio.

Prepare identical transformed recordings once, then evaluate frozen checkpoints.
No fitting, threshold selection, or augmentation changes are performed here.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import imageio_ffmpeg
import joblib
import numpy as np
from scipy.signal import welch
import torch

from audio_store import AudioStore
from train import CONDITIONS, RATE, ResidualCNN, SpectralFrontend, evaluate, metrics


PLAN = Path("results/robustness-plan.json")
NOVEL = ["lowpass_2000", "highpass_800", "notch_2000_2500", "notch_4500_5000",
         "noise_snr30", "noise_snr20", "pitch_minus2", "pitch_plus2", "mp3_128", "mp3_64"]
ALL = [*CONDITIONS, *NOVEL]


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def development_rows(manifest):
    with Path(manifest).open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if any(r.get("role") not in ["train", "val"] for r in rows):
        raise ValueError("Only explicitly marked development sources are allowed")
    groups = {s: {r["group_id"] for r in rows if r["split"] == s} for s in ["train", "val", "test"]}
    if any(groups[a] & groups[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("Source IDs leak across development splits")
    selected = [r for r in rows if r["split"] == "test"]
    if not selected or any(r["role"] != "val" for r in selected):
        raise ValueError("Expected the development-evaluation half of the validation pool")
    return selected


def normalized(audio):
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio - audio.mean()
    return audio / max(float(np.sqrt(np.mean(audio**2))), 1e-6)


def ffmpeg_audio(audio, condition, executable):
    command = [executable, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1"]
    input_options = ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0"]
    if condition.startswith("mp3_"):
        # A seekable MP3 file retains gapless delay/padding metadata. Both classes
        # use the same encoder and bitrate. Gain prevents encoder input clipping.
        gain = .95 / max(float(np.max(np.abs(audio))), 1e-6)
        with tempfile.TemporaryDirectory(prefix="cs445-codec-") as directory:
            encoded = str(Path(directory) / "audio.mp3")
            subprocess.run(command + input_options + ["-c:a", "libmp3lame", "-b:a", condition.split("_")[1]+"k", "-y", encoded],
                           input=(audio*gain).astype("<f4").tobytes(), capture_output=True, check=True)
            result = subprocess.run(command + ["-i", encoded, "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(RATE), "-ac", "1", "pipe:1"],
                                    capture_output=True, check=True)
        output = np.frombuffer(result.stdout, dtype="<f4").copy() / gain
        if len(output) != len(audio):
            raise ValueError(f"Codec delay/padding was not removed: {len(output)} versus {len(audio)}")
        return output
    semitones = -2 if condition == "pitch_minus2" else 2
    padding = 2*RATE
    padded = np.pad(audio, (padding, padding), mode="reflect")
    shifted_rate = round(RATE * 2**(semitones/12))
    effect = f"asetrate={shifted_rate},aresample={RATE},atempo={RATE/shifted_rate:.12f}"
    result = subprocess.run(command + input_options + ["-af", effect, "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
                            input=padded.astype("<f4").tobytes(), capture_output=True, check=True)
    output = np.frombuffer(result.stdout, dtype="<f4")[padding:padding+len(audio)].copy()
    if len(output) != len(audio):
        raise ValueError("Pitch shifting failed to preserve the ten-second crop")
    return output


def transform(audio, condition, key, executable=None):
    audio = normalized(audio)
    if condition.startswith("noise_"):
        seed = int.from_bytes(hashlib.sha256((key+condition).encode()).digest()[:8], "little")
        noise = np.random.default_rng(seed).standard_normal(len(audio)).astype(np.float32)
        noise = normalized(noise)
        snr = int(condition.removeprefix("noise_snr"))
        return audio + noise * float(np.sqrt(np.mean(audio**2))) / 10**(snr/20)
    if condition.startswith(("pitch_", "mp3_")):
        return ffmpeg_audio(audio, condition, executable)
    notch = (2000, 2500) if condition == "notch_2000_2500" else (4500, 5000)
    frontend = SpectralFrontend(notch, seconds=10)
    if condition.startswith("notch_"):
        return frontend.filter(torch.from_numpy(audio)[None], "train_selected_notch")[0].numpy()
    cutoff = int(condition.split("_")[1])
    family = condition.split("_")[0]
    return frontend.filter(torch.from_numpy(audio)[None], family, cutoff)[0].numpy()


def prepare(manifest, cache, workers):
    manifest, cache = Path(manifest), Path(cache)
    rows = development_rows(manifest)
    plan_hash = digest(PLAN)
    if (cache / "provenance.json").exists():
        metadata = json.loads((cache / "provenance.json").read_text())
        if metadata["manifest_sha256"] != digest(manifest) or metadata["plan_sha256"] != plan_hash or metadata["source_sha256"] != digest(__file__):
            raise ValueError("Existing transformed corpus disagrees with frozen code, manifest, or plan")
        return
    if cache.exists() and any(cache.iterdir()):
        raise ValueError("Incomplete cache exists; inspect it and choose a new cache path")
    cache.mkdir(parents=True, exist_ok=True)
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    torch.set_num_threads(1)
    for condition in NOVEL:
        (cache / condition).mkdir()
    def one(item):
        index, row = item
        path = manifest.parent / row["path"]
        audio = np.load(path, allow_pickle=False)
        if audio.shape != (160000,) or not np.isfinite(audio).all():
            raise ValueError("Expected finite ten-second mono audio")
        outputs = []
        for condition in NOVEL:
            result = transform(audio, condition, row["group_id"]+"/"+row["generator"], executable)
            if result.shape != audio.shape or not np.isfinite(result).all():
                raise ValueError("Invalid transformed recording")
            target = cache / condition / f"{index:04d}.npy"
            np.save(target, result.astype(np.float32))
            outputs.append({"index": index, "group_id": row["group_id"], "generator": row["generator"], "label": row["label"],
                            "condition": condition, "path": target.relative_to(cache).as_posix(), "sha256": digest(target)})
        return outputs
    prepared = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(one, enumerate(rows)), 1):
            prepared.extend(result)
            if i % 200 == 0:
                print(f"Prepared transformations for {i}/{len(rows)} development recordings", flush=True)
    write_csv(cache / "manifest.csv", prepared)
    shutil.copyfile(__file__, cache / "source_snapshot.txt")
    metadata = {"manifest_sha256": digest(manifest), "plan_sha256": plan_hash, "source_sha256": digest(__file__),
                "ffmpeg_sha256": digest(executable), "ffmpeg_version": imageio_ffmpeg.get_ffmpeg_version(),
                "records": len(rows), "source_groups": len({r['group_id'] for r in rows}), "conditions": NOVEL,
                "cache_manifest_sha256": digest(cache / "manifest.csv"),
                "evaluation_status": "Development only; Suno and final-test audio excluded"}
    (cache / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Prepared frozen development transformations", flush=True)


def run_evaluation(run, manifest, cache, output, include_psd=False, device_name="cuda"):
    run, manifest, cache, output = map(Path, [run, manifest, cache, output])
    if (output / "metrics.json").exists():
        raise ValueError("Preserving existing evaluation; choose a new output")
    rows = development_rows(manifest)
    provenance = json.loads((cache / "provenance.json").read_text())
    if provenance["manifest_sha256"] != digest(manifest) or provenance["plan_sha256"] != digest(PLAN):
        raise ValueError("Frozen evaluation corpus mismatch")
    if provenance["cache_manifest_sha256"] != digest(cache / "manifest.csv"):
        raise ValueError("Cache manifest changed")
    report = json.loads((run / "metrics.json").read_text())
    if report["metadata"]["manifest_sha256"] != digest(manifest):
        raise ValueError("Checkpoint run was trained on another manifest")
    config = report["metadata"]["config"]
    if (config["seconds"], config["hop"], config["width"]) != (10, 128, 64):
        raise ValueError("Expected the frozen full-data architecture")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(device_name)
    labels = torch.tensor([int(r["label"]) for r in rows])
    indices = torch.arange(len(rows))
    raw = AudioStore([manifest.parent / r["path"] for r in rows], 160000)
    frontend = SpectralFrontend(report["metadata"]["notch_hz"], config["representation"], seconds=10, hop=128).to(device)
    models, hashes = {}, {}
    for name in [n for n in ["baseline", "augmented"] if n in report]:
        checkpoint_path = run / f"{name}.pt"
        model = ResidualCNN(64).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        models[name] = model.eval()
        hashes[name] = digest(checkpoint_path)
    psd_path = Path("data/psd_models/full-psd-diagnostic-cohort.joblib")
    psd = joblib.load(psd_path) if include_psd else None
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(__file__, output / "source_snapshot.txt")
    saved, scores = [], {}
    with (cache / "manifest.csv").open(encoding="utf-8", newline="") as source:
        cached_rows = list(csv.DictReader(source))
    for condition in ALL:
        novel = condition in NOVEL
        if novel:
            checked = [r for r in cached_rows if r["condition"] == condition]
            if len(checked) != len(rows):
                raise ValueError("Transformed manifest has missing or repeated recordings")
            for index, (expected, cached) in enumerate(zip(rows, checked)):
                if int(cached["index"]) != index or any(expected[k] != cached[k] for k in ["group_id", "generator", "label"]):
                    raise ValueError("Transformed recordings disagree with development source order")
                if digest(cache / cached["path"]) != cached["sha256"]:
                    raise ValueError("Cached transformed audio hash changed")
        audio = AudioStore([cache / condition / f"{i:04d}.npy" for i in range(len(rows))], 160000) if novel else raw
        for name, model in models.items():
            measured, probabilities = evaluate(model, frontend, audio, labels, indices, device, "clean" if novel else condition, 16)
            if not novel:
                expected = report[name]["test"][condition]
                if measured["confusion_matrix"] != expected["confusion_matrix"]:
                    raise ValueError(f"Frozen {name}/{condition} predictions failed reproduction")
            scores.setdefault(name, {})[condition] = measured
            for row, probability in zip(rows, probabilities):
                saved.append({"model": name, "seed": config["seed"], "condition": condition,
                              "group_id": row["group_id"], "generator": row["generator"], "label": int(row["label"]),
                              "fake_probability": probability, "prediction": int(probability >= .5)})
            print(f'{name}/{condition}: balanced accuracy={measured["balanced_accuracy"]:.4f}', flush=True)
        if psd is not None:
            features = []
            for batch in indices.split(16):
                wave = audio[batch]
                if not novel:
                    wave = wave-wave.mean(-1, keepdim=True)
                    wave = wave/wave.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
                    wave = frontend.filter(wave.to(device), condition).cpu()
                _, power = welch(wave.numpy(), fs=RATE, nperseg=8192, noverlap=4096, axis=-1)
                features.append((10*np.log10(np.maximum(power[:, 1:], 1e-12))).astype(np.float32))
            probabilities = psd.predict_proba(np.concatenate(features))[:, 1]
            scores.setdefault("psd", {})[condition] = metrics(labels.numpy(), (probabilities >= .5).astype(int))
            for row, probability in zip(rows, probabilities):
                saved.append({"model": "psd", "seed": 445, "condition": condition, "group_id": row["group_id"],
                              "generator": row["generator"], "label": int(row["label"]), "fake_probability": float(probability),
                              "prediction": int(probability >= .5)})
    write_csv(output / "predictions.csv", saved)
    metadata = {"run": str(run), "seed": config["seed"], "plan_sha256": digest(PLAN), "manifest_sha256": digest(manifest),
                "source_sha256": digest(__file__), "checkpoint_sha256": hashes, "cache": provenance,
                "psd_sha256": digest(psd_path) if include_psd else None, "threshold": .5,
                "predictions_sha256": digest(output / "predictions.csv"), "selection": "Frozen clean-validation checkpoints; no fitting or threshold changes",
                "evaluation_status": "Reused development cohort; novel transformations for these frozen models; not a blind final test"}
    (output / "metrics.json").write_text(json.dumps({"metadata": metadata, "scores": scores}, indent=2), encoding="utf-8")
    print(f"Completed {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/full10/experiments/clean/manifest.csv")
    parser.add_argument("--cache", default="data/robustness-v1")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--run")
    parser.add_argument("--output")
    parser.add_argument("--include-psd", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.manifest, args.cache, args.workers)
    else:
        if not args.run or not args.output:
            parser.error("Specify --prepare or both --run and --output")
        run_evaluation(args.run, args.manifest, args.cache, args.output, args.include_psd, args.device)

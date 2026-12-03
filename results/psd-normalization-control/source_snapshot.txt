"""Post-hoc PSD-only control: repeat RMS normalization after transformation.

Introduced after seed445 outcomes to check a preprocessing-order confound.
Does not fit any model or replace the frozen primary CNN evaluation.
"""
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
from scipy.signal import welch
import torch

from audio_store import AudioStore
from robustness import development_rows, digest, normalized, write_csv
from train import metrics


def main():
    output = Path("results/psd-normalization-control")
    if (output/"metrics.json").exists():
        raise SystemExit("Preserving completed diagnostic")
    manifest = Path("data/full10/experiments/clean/manifest.csv")
    records = development_rows(manifest)
    labels = np.array([int(r["label"]) for r in records])
    model_path = Path("data/psd_models/full-psd-diagnostic-cohort.joblib")
    model = joblib.load(model_path)
    original = json.loads(Path("results/robustness-evaluation/seed-445-baseline/metrics.json").read_text())
    if original["metadata"]["psd_sha256"] != digest(model_path):
        raise ValueError("Frozen PSD reference changed")
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(__file__,output/"source_snapshot.txt")
    reports, saved = {}, []
    for condition in ["clean","noise_snr20","pitch_minus2","mp3_64"]:
        paths = ([manifest.parent/r["path"] for r in records] if condition=="clean" else
                 [Path("data/robustness-v1")/condition/f"{i:04d}.npy" for i in range(len(records))])
        store = AudioStore(paths,160000)
        features = []
        for batch in torch.arange(len(records)).split(16):
            audio = np.stack([normalized(a) for a in store[batch].numpy()])
            _, power = welch(audio,fs=16000,nperseg=8192,noverlap=4096,axis=-1)
            features.append((10*np.log10(np.maximum(power[:,1:],1e-12))).astype(np.float32))
        probabilities = model.predict_proba(np.concatenate(features))[:,1]
        measured = metrics(labels,(probabilities>=.5).astype(int))
        if condition=="clean" and measured["confusion_matrix"] != original["scores"]["psd"][condition]["confusion_matrix"]:
            raise ValueError("Clean PSD reference did not reproduce")
        reports[condition] = {"original_pre_transform_rms":original["scores"]["psd"][condition], "post_transform_rms":measured}
        for row, probability in zip(records,probabilities):
            saved.append({"group_id":row["group_id"],"generator":row["generator"],"label":int(row["label"]),
                          "condition":condition,"fake_probability":float(probability),"prediction":int(probability>=.5)})
        print(condition, "original:",reports[condition]["original_pre_transform_rms"]["balanced_accuracy"],
              "post-normalized:",measured["balanced_accuracy"],flush=True)
    write_csv(output/"predictions.csv",saved)
    metadata = {"status":"Post-hoc preprocessing control after seed445 results; no fitting or CNN changes",
                "manifest_sha256":digest(manifest),"psd_model_sha256":digest(model_path),"source_sha256":digest(__file__),
                "predictions_sha256":digest(output/"predictions.csv"),"protected_audio":"Suno/final-test not accessed"}
    (output/"metrics.json").write_text(json.dumps({"metadata":metadata,"scores":reports},indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

"""Prepare a protected Suno V3 external benchmark without running predictions."""

import csv
import hashlib
import io
import json
from math import gcd
import os
from pathlib import Path
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


ARCHIVE_SHA256 = "89be218c588c7bb5272df5c6b7ccf61841e73c75344077fe0952149a8903c243"


def main():
    root = Path("data/external/sunocaps")
    out = root / "processed"
    if (out / "protected_manifest.csv").exists():
        raise SystemExit("Protected external manifest already exists; preserving its definition")
    archive_path = root / "sunocaps.zip"
    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("SunoCaps archive changed from the inspected snapshot")
    with Path("data/full10/inventory.csv").open(encoding="utf-8", newline="") as source:
        real = {row["group_id"]: row for row in csv.DictReader(source) if row["generator"] == "real"}
    with Path("data/manifest.csv").open(encoding="utf-8", newline="") as source:
        previously_used = {row["group_id"] for row in csv.DictReader(source)}
    out.mkdir(parents=True, exist_ok=True)
    prepared, exclusions = [], []
    with zipfile.ZipFile(archive_path) as archive:
        for member in sorted(name for name in archive.namelist() if name.endswith(".mp3")):
            version_id = Path(member).stem
            group, version = version_id.rsplit("_", 1)
            if group not in real:
                exclusions.append({"version_id": version_id, "reason": "No eligible matched real recording"})
                continue
            if real[group]["role"] != "external_test":
                raise ValueError(f"External source was not protected from full-data training: {group}")
            content = archive.read(member)
            waveform, sample_rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
            waveform = waveform.mean(1)
            if len(waveform) < sample_rate * 10 or not np.isfinite(waveform).all():
                exclusions.append({"version_id": version_id, "reason": "Too short or non-finite"})
                continue
            # Center crop before resampling to avoid processing the full song.
            start = (len(waveform) - sample_rate * 10) // 2
            waveform = waveform[start:start + sample_rate * 10]
            divisor = gcd(sample_rate, 16000)
            waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor).astype(np.float32)
            if waveform.shape != (160000,) or np.sqrt(np.mean(waveform**2)) < 1e-6:
                exclusions.append({"version_id": version_id, "reason": "Silent or unexpected processed length"})
                continue
            relative = f"audio/{version_id}.npy"
            (out / "audio").mkdir(exist_ok=True)
            np.save(out / relative, waveform)
            prepared.append({"path": relative, "label": 1, "group_id": group, "generator": "Suno_V3",
                             "version": version, "role": "external_test", "fresh_pilot_source": group not in previously_used,
                             "raw_sha256": hashlib.sha256(content).hexdigest()})
    groups = sorted({row["group_id"] for row in prepared})
    for group in groups:
        row = real[group]
        prepared.append({"path": Path(os.path.relpath(Path("data/full10") / row["path"], out)).as_posix(),
                         "label": 0, "group_id": group, "generator": "real", "version": "",
                         "role": "external_test", "fresh_pilot_source": group not in previously_used,
                         "raw_sha256": row["raw_sha256"]})
    prepared.sort(key=lambda row: (row["group_id"], row["generator"], row["version"]))
    if not prepared:
        raise ValueError("No valid matched external examples")
    with (out / "protected_manifest.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(prepared[0]))
        writer.writeheader()
        writer.writerows(prepared)
    summary = {"source": "https://www.kaggle.com/datasets/miguelcivit/sunocaps", "generator": "Suno V3, 2024 release",
               "archive_sha256": ARCHIVE_SHA256, "source_groups": len(groups),
               "real_examples": len(groups), "fake_examples": sum(row["label"] for row in prepared),
               "fresh_source_groups_not_in_pilot": len(set(groups) - previously_used),
               "source_groups_seen_in_earlier_pilot": len(set(groups) & previously_used),
               "excluded_versions": exclusions, "sample_rate": 16000, "seconds": 10,
               "crop": "One center crop per version; no crop was chosen using model scores",
               "evaluation_status": "PROTECTED: no model predictions or threshold selection performed",
               "limitations": ["All source IDs are excluded from full-data model training/validation",
                               "Older Suno V3 only; does not establish performance on current commercial models",
                               "Four versions per source are related; uncertainty must group by source ID",
                               "MP3/source-domain differences remain a possible confound"]}
    (out / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "excluded_versions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

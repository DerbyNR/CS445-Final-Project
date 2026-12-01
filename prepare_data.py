"""Build a paired, source-disjoint pilot from real MusicCaps and FakeMusicCaps.

Only two real-audio Parquet shards and selected fake ZIP members are downloaded.
Audio is for local research, and must not be committed to Git.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from math import gcd
from pathlib import Path
import random
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly
import soundfile as sf


FAKE_URL = "https://zenodo.org/records/15063698/files/FakeMusicCaps.zip?download=1"
REAL_REPO = "jproboszcz/split-musiccaps"
GENERATORS = ["audioldm2", "MusicGen_medium", "musicldm", "mustango", "stable_audio_open"]
RATE = 16000
SAMPLES = RATE * 8
_request_lock = threading.Lock()
_last_request = 0.0


def fetch(url, start=None, end=None):
    """Retry transient errors and respect Zenodo's request limits."""
    global _last_request
    headers = {"User-Agent": "CS445-music-robustness-research/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(5):
        if "zenodo.org" in url:
            with _request_lock:
                time.sleep(max(0, 0.65 - (time.monotonic() - _last_request)))
                _last_request = time.monotonic()
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
            if start is not None and response.status != 206:
                response.close()
                raise RuntimeError("Server ignored byte range; refusing full archive download")
            return response
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 4:
                raise
            delay = int(error.headers.get("Retry-After", 10)) if isinstance(error, urllib.error.HTTPError) else 5
            time.sleep(max(delay, 2 ** attempt))


class RemoteZipFile(io.RawIOBase):
    """Seekable HTTP reader, used just to read the ZIP central directory."""

    def __init__(self):
        self.position = 0
        with fetch(FAKE_URL, 0, 0) as response:
            self.size = int(response.headers["Content-Range"].split("/")[-1])

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        self.position = origin + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        end = self.size - 1 if size < 0 else min(self.position + size, self.size) - 1
        if end < self.position:
            return b""
        with fetch(FAKE_URL, self.position, end) as response:
            data = response.read()
        self.position += len(data)
        return data


def download(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    with fetch(url) as response, partial.open("wb") as out:
        while block := response.read(1024 * 1024):
            out.write(block)
    partial.replace(target)


def fake_bytes(info):
    # A local ZIP header has a 30-byte prefix and at most 65535 extra bytes.
    length = 30 + len(info.filename.encode("utf-8")) + 65535 + info.compress_size
    with fetch(FAKE_URL, info.header_offset, info.header_offset + length - 1) as response:
        block = response.read()
    if block[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP header: {info.filename}")
    name_size, extra_size = struct.unpack_from("<HH", block, 26)
    start = 30 + name_size + extra_size
    compressed = block[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        audio = zlib.decompress(compressed, -15)
    elif info.compress_type == zipfile.ZIP_STORED:
        audio = compressed
    else:
        raise ValueError(f"Unsupported ZIP compression: {info.compress_type}")
    if len(audio) != info.file_size or zlib.crc32(audio) != info.CRC:
        raise ValueError(f"ZIP checksum failed: {info.filename}")
    return audio


def save_audio(content, target, seconds=8):
    waveform, sample_rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    duration = len(waveform) / sample_rate
    if not 9 <= duration <= 12 or not np.isfinite(waveform).all():
        raise ValueError(f"Unexpected audio duration or values: {target}, {duration}s")
    divisor = gcd(sample_rate, RATE)
    waveform = resample_poly(waveform, RATE // divisor, sample_rate // divisor)
    # Same centered length for both classes: no class-specific padding cue.
    samples = RATE * seconds
    if len(waveform) < samples:
        raise ValueError(f"Audio is shorter than the requested {seconds} seconds: {target}")
    start = (len(waveform) - samples) // 2
    waveform = waveform[start:start + samples]
    if np.sqrt(np.mean(waveform ** 2)) < 1e-6:
        raise ValueError(f"Silent audio: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, waveform.astype(np.float32))
    return {"original_sample_rate": sample_rate, "original_duration_s": duration,
            "raw_sha256": hashlib.sha256(content).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=500)
    parser.add_argument("--seed", type=int, default=445)
    args = parser.parse_args()
    root = Path("data")
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.csv").exists():
        raise SystemExit("data/manifest.csv already exists; preserve this experiment's frozen split.")

    # Freeze the mirror revision. Google supplies IDs/timestamps, but not audio.
    with fetch(f"https://huggingface.co/api/datasets/{REAL_REPO}") as response:
        revision = json.load(response)["sha"]
    google_url = "https://huggingface.co/datasets/google/MusicCaps/resolve/main/musiccaps-public.csv"
    download(google_url, downloads / "musiccaps-public.csv")
    with (downloads / "musiccaps-public.csv").open(encoding="utf-8", newline="") as source:
        official = {row["ytid"]: row for row in csv.DictReader(source)}

    shards = [f"train-{i:05d}-of-00014.parquet" for i in range(2)]
    with fetch(f"https://huggingface.co/api/datasets/{REAL_REPO}/tree/{revision}/data?limit=100") as response:
        mirror_files = {Path(entry["path"]).name: entry for entry in json.load(response)}
    shard_hashes = {}
    for shard in shards:
        print(f"Loading real audio shard {shard}", flush=True)
        download(f"https://huggingface.co/datasets/{REAL_REPO}/resolve/{revision}/data/{shard}", downloads / shard)
        with (downloads / shard).open("rb") as source:
            shard_hashes[shard] = hashlib.file_digest(source, "sha256").hexdigest()
        if shard_hashes[shard] != mirror_files[shard]["lfs"]["oid"]:
            raise ValueError(f"Real-audio shard checksum failed: {shard}")
    real_rows = {}
    for shard in shards:
        for row in pq.read_table(downloads / shard).to_pylist():
            group = row["ytid"]
            expected = official[group]
            if int(row["start_s"]) != int(expected["start_s"]) or int(row["end_s"]) != int(expected["end_s"]):
                raise ValueError(f"Mirror timestamp disagrees with Google: {group}")
            real_rows[group] = (row, shard)

    print("Reading FakeMusicCaps ZIP directory (not the complete corpus)", flush=True)
    with zipfile.ZipFile(RemoteZipFile()) as archive:
        members = {info.filename: info for info in archive.infolist()}
    eligible = sorted(group for group in real_rows
                      if all(f"{generator}/{group}.wav" in members for generator in GENERATORS))
    if len(eligible) < args.groups:
        raise ValueError(f"Only {len(eligible)} complete pairs available; requested {args.groups}")
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    selected = eligible[:args.groups]
    generator_assignments = [GENERATORS[i % len(GENERATORS)] for i in range(args.groups)]
    rng.shuffle(generator_assignments)
    records = []
    jobs = []
    for index, (group, generator) in enumerate(zip(selected, generator_assignments)):
        split = "train" if index < int(.7 * args.groups) else "val" if index < int(.85 * args.groups) else "test"
        row, shard = real_rows[group]
        relative = f"audio/real/{group}.npy"
        details = save_audio(row["audio"]["bytes"], root / relative)
        records.append(dict(path=relative, label=0, group_id=group, generator="real", split=split,
                            source=f"{REAL_REPO}@{revision}/data/{shard}", **details))
        jobs.append((group, generator, split))

    def prepare_fake(job):
        group, generator, split = job
        member = f"{generator}/{group}.wav"
        raw_path = downloads / "fake" / member
        if raw_path.exists():
            content = raw_path.read_bytes()
        else:
            content = fake_bytes(members[member])
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(content)
        relative = f"audio/{generator}/{group}.npy"
        details = save_audio(content, root / relative)
        return dict(path=relative, label=1, group_id=group, generator=generator, split=split,
                    source=f"{FAKE_URL}#{member}", **details)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, record in enumerate(pool.map(prepare_fake, jobs), 1):
            records.append(record)
            if index % 25 == 0:
                print(f"Prepared {index}/{args.groups} fake clips", flush=True)
    records.sort(key=lambda row: (row["split"], row["group_id"], row["label"]))
    # Reject duplicate raw recordings across different source groups.
    hashes = {}
    for row in records:
        previous = hashes.setdefault(row["raw_sha256"], row["group_id"])
        if previous != row["group_id"]:
            raise ValueError("Duplicate raw audio across source groups")
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"seed": args.seed, "groups": args.groups, "sample_rate": RATE,
               "seconds": 8, "real_mirror_revision": revision,
               "selection": "Random paired subset from the first two mirror training shards; not the full dataset",
               "split_counts": dict(Counter(row["split"] for row in records)),
               "generator_counts": dict(Counter(row["generator"] for row in records)),
               "shard_sha256": shard_hashes}
    (root / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

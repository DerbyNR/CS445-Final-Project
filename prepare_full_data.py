"""Prepare all available matched real/fake audio and reserve fresh final-test IDs.

Consumes the complete local FakeMusicCaps ZIP and all 18 real-audio mirror
shards. Writes an inventory with one real and five fake recordings per source.
The inventory is not class-balanced training data. No final-test predictions
are made by this script.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import zipfile

import pyarrow.parquet as pq
import soundfile as sf

from prepare_data import GENERATORS, fetch, save_audio


ARCHIVE_MD5 = "db418dc95ab7dc378a55f29d6021fd66"
REAL_REVISION = "a5d8b1c5638a52b41c1ae3fd09f80c51c1a88816"


def reserve_sources(groups, previously_used, seed=445, external_ids=()):
    """Reserve final-test IDs only from sources never used in the pilot."""
    external = set(groups) & set(external_ids)
    main_groups = set(groups) - external
    fresh = sorted(main_groups - set(previously_used))
    rng = random.Random(seed)
    rng.shuffle(fresh)
    test_count = int(.15 * len(main_groups))
    if len(fresh) < test_count:
        raise ValueError("Not enough fresh source IDs for an untouched final test")
    test = set(fresh[:test_count])
    remaining = sorted(main_groups - test)
    rng.shuffle(remaining)
    val_count = int(.15 * len(main_groups))
    val = set(remaining[:val_count])
    train = set(remaining[val_count:])
    roles = {"train": sorted(train), "val": sorted(val), "final_test": sorted(test)}
    if external:
        roles["external_test"] = sorted(external)
    return roles


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deduplicate_sources(records, external_ids=(), previously_used=()):
    """Keep one whole source per exact-audio component, before any splitting."""
    parent = {row["group_id"]: row["group_id"] for row in records}
    conflict = set()

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    first = {}
    for row in records:
        group = row["group_id"]
        for field in ["raw_sha256", "processed_sha256"]:
            key = (field, row[field])
            if key in first:
                previous, label = first[key]
                parent[find(group)] = find(previous)
                if int(label) != int(row["label"]):
                    conflict.update([group, previous])
            else:
                first[key] = (group, row["label"])
    components = {}
    for group in parent:
        components.setdefault(find(group), []).append(group)
    dropped, report, inherited = set(), [], set()
    external_ids, previously_used = set(external_ids), set(previously_used)
    for component in components.values():
        if len(component) == 1 and not set(component) & conflict:
            continue
        component = sorted(component)
        if set(component) & conflict:
            canonical = None
            removed = component
            reason = "Identical audio has conflicting real/fake labels"
        else:
            preferred = set(component) & external_ids or set(component) & previously_used or set(component)
            canonical = min(preferred)
            removed = [group for group in component if group != canonical]
            reason = "Exact duplicate raw or processed audio under multiple source IDs"
            if set(component) & previously_used:
                inherited.add(canonical)
        dropped.update(removed)
        report.append({"source_ids": component, "canonical_source": canonical, "excluded_sources": removed, "reason": reason})
    return [row for row in records if row["group_id"] not in dropped], report, inherited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-zip", required=True, help="Path to the completed ZIP; not .crdownload")
    parser.add_argument("--real-dir", default="data/downloads/musiccaps-full/data")
    parser.add_argument("--output", default="data/full")
    parser.add_argument("--external-ids", help="JSON list of external benchmark source IDs to exclude from training and validation")
    parser.add_argument("--seconds", type=int, choices=[8, 10], default=10)
    args = parser.parse_args()
    archive_path = Path(args.fake_zip)
    root = Path(args.output)
    if (root / "inventory.csv").exists():
        raise SystemExit("Full inventory already exists; preserving this dataset and split.")
    if archive_path.suffix.lower() != ".zip" or not zipfile.is_zipfile(archive_path):
        raise SystemExit("Wait until the browser finishes and the file is a valid .zip archive.")
    shards = sorted(Path(args.real_dir).glob("*.parquet"))
    if len(shards) != 18:
        raise SystemExit(f"Expected all 18 real-audio shards; found {len(shards)}.")
    checksums_path = Path(args.real_dir).parent / "expected_checksums.json"
    if not checksums_path.exists():
        with fetch(f"https://huggingface.co/api/datasets/jproboszcz/split-musiccaps/tree/{REAL_REVISION}/data?limit=100") as response:
            expected = {Path(entry["path"]).name: entry["lfs"]["oid"] for entry in json.load(response)}
        checksums_path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    expected_hashes = json.loads(checksums_path.read_text(encoding="utf-8"))
    print("Checking the complete FakeMusicCaps archive MD5...", flush=True)
    with archive_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "md5").hexdigest()
    if digest != ARCHIVE_MD5:
        raise SystemExit("Archive checksum disagrees with the official Zenodo release.")
    with Path("data/downloads/musiccaps-public.csv").open(encoding="utf-8", newline="") as handle:
        official = {row["ytid"]: row for row in csv.DictReader(handle)}
    with Path("data/manifest.csv").open(encoding="utf-8", newline="") as handle:
        previously_used = {row["group_id"] for row in csv.DictReader(handle)}
    root.mkdir(parents=True, exist_ok=True)
    records, exclusions, seen = [], [], set()
    shard_hashes = {}
    real_cache = {}
    if (root / "real_inventory.csv").exists():
        preparation = json.loads((root / "real_preparation.json").read_text())
        if preparation["seconds"] != args.seconds:
            raise ValueError("Cached real-audio duration differs; choose the matching output directory")
        with (root / "real_inventory.csv").open(encoding="utf-8", newline="") as handle:
            real_cache = {row["group_id"]: row for row in csv.DictReader(handle)}
    with zipfile.ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=4) as pool:
        names = set(archive.namelist())

        def prepare_source(item):
            row, shard_name = item
            group = row["ytid"]
            expected = official.get(group)
            if expected is None or int(row["start_s"]) != int(expected["start_s"]) or int(row["end_s"]) != int(expected["end_s"]):
                return [], {"group_id": group, "reason": "Official ID/timestamp mismatch"}
            missing = [generator for generator in GENERATORS if f"{generator}/{group}.wav" not in names]
            if missing:
                return [], {"group_id": group, "reason": "Missing generators: " + ",".join(missing)}
            prepared = []
            try:
                for generator in ["real", *GENERATORS]:
                    member = f"{generator}/{group}.wav"
                    content = row["audio"]["bytes"] if generator == "real" else archive.read(member)
                    relative = f"audio/{generator}/{group}.npy"
                    cached = real_cache.get(group) if generator == "real" else None
                    if cached and (root / relative).exists() and hashlib.sha256(content).hexdigest() == cached["raw_sha256"]:
                        with (root / relative).open("rb") as handle:
                            if hashlib.file_digest(handle, "sha256").hexdigest() != cached["processed_sha256"]:
                                raise ValueError(f"Processed real-audio checksum failed: {group}")
                        details = {"original_sample_rate": int(cached["original_sample_rate"]),
                                   "original_duration_s": float(cached["original_duration_s"]),
                                   "raw_sha256": cached["raw_sha256"]}
                    else:
                        details = save_audio(content, root / relative, seconds=args.seconds)
                    prepared.append({"path": relative, "label": int(generator != "real"), "group_id": group,
                                     "generator": generator, "source": shard_name if generator == "real" else member,
                                     **details})
            except (ValueError, sf.LibsndfileError) as error:
                return [], {"group_id": group, "reason": str(error)}
            return prepared, None

        for shard in shards:
            print(f"Processing {shard.name}", flush=True)
            with shard.open("rb") as handle:
                shard_hashes[shard.name] = hashlib.file_digest(handle, "sha256").hexdigest()
            if shard_hashes[shard.name] != expected_hashes[shard.name]:
                raise ValueError(f"Real-audio shard checksum failed: {shard.name}")
            parquet = pq.ParquetFile(shard)
            for batch in parquet.iter_batches(batch_size=8, columns=["audio", "ytid", "start_s", "end_s"]):
                items = []
                for row in batch.to_pylist():
                    if row["ytid"] in seen:
                        raise ValueError("Repeated real source ID across mirror shards")
                    seen.add(row["ytid"])
                    items.append((row, shard.name))
                for prepared, excluded in pool.map(prepare_source, items):
                    records.extend(prepared)
                    if excluded:
                        exclusions.append(excluded)
            print(f"Complete source groups: {len(records) // 6}; excluded: {len(exclusions)}", flush=True)
    print("Auditing processed audio for exact duplicates before source splitting...", flush=True)
    for row in records:
        with (root / row["path"]).open("rb") as handle:
            row["processed_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    external_ids = json.loads(Path(args.external_ids).read_text()) if args.external_ids else []
    records, duplicate_report, inherited = deduplicate_sources(records, external_ids, previously_used)
    for item in duplicate_report:
        for group in item["excluded_sources"]:
            exclusions.append({"group_id": group, "reason": item["reason"] + "; canonical=" + str(item["canonical_source"])})
    (root / "duplicate_sources.json").write_text(json.dumps(duplicate_report, indent=2), encoding="utf-8")
    previously_used |= inherited
    groups = sorted({row["group_id"] for row in records})
    if len(groups) < 1000:
        raise ValueError("Fewer than 1000 complete source groups; inspect exclusions before proceeding")
    roles = reserve_sources(groups, previously_used, external_ids=external_ids)
    role_by_group = {group: role for role, values in roles.items() for group in values}
    for row in records:
        row["role"] = role_by_group[row["group_id"]]
    records.sort(key=lambda row: (row["group_id"], row["generator"]))
    write_csv(root / "inventory.csv", records)
    write_csv(root / "excluded_sources.csv", exclusions)
    (root / "source_splits.json").write_text(json.dumps(roles, indent=2), encoding="utf-8")
    summary = {"archive_md5": digest, "real_mirror_revision": REAL_REVISION,
               "source_groups": len(groups), "audio_files": len(records),
               "sample_rate": 16000, "seconds": args.seconds, "source_split_seed": 445,
               "source_counts": {role: len(values) for role, values in roles.items()},
               "external_previous_pilot_overlap": sorted(set(roles.get("external_test", [])) & previously_used),
               "generator_counts": dict(Counter(row["generator"] for row in records)),
               "excluded_source_count": len(exclusions), "shard_sha256": shard_hashes,
               "exact_duplicate_components": len(duplicate_report),
               "final_test_policy": "No final-test source ID was in the 500-source pilot. Do not use this split during development.",
               "class_balance": "Inventory has five fakes per real. Construct balanced experiment manifests before training.",
               "limitations": "Only available mirror recordings with all five fake versions and valid durations; not all original MusicCaps IDs."}
    (root / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

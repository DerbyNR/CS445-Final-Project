"""Decode and audit all downloaded real audio while the fake ZIP downloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from prepare_data import save_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", default="data/downloads/musiccaps-full/data")
    parser.add_argument("--output", default="data/full")
    parser.add_argument("--seconds", type=int, choices=[8, 10], default=8)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "real_inventory.csv").exists():
        raise SystemExit("Real-audio inventory already exists; preserving the audited files.")
    expected = json.loads((Path(args.real_dir).parent / "expected_checksums.json").read_text())
    shards = sorted(Path(args.real_dir).glob("*.parquet"))
    if len(shards) != 18:
        raise ValueError("All 18 real-audio shards are required")
    with Path("data/downloads/musiccaps-public.csv").open(encoding="utf-8", newline="") as source:
        official = {row["ytid"]: row for row in csv.DictReader(source)}
    records, exclusions, seen = [], [], set()

    def prepare(item):
        row, name = item
        group = row["ytid"]
        reference = official[group]
        if any(int(row[key]) != int(reference[key]) for key in ["start_s", "end_s"]):
            raise ValueError(f"Timestamp mismatch: {group}")
        relative = f"audio/real/{group}.npy"
        try:
            details = save_audio(row["audio"]["bytes"], root / relative, seconds=args.seconds)
        except (ValueError, sf.LibsndfileError) as error:
            return None, {"group_id": group, "reason": str(error)}
        with (root / relative).open("rb") as handle:
            processed_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        return {"path": relative, "label": 0, "group_id": group, "generator": "real", "source": name,
                **details, "processed_sha256": processed_hash}, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for shard in shards:
            with shard.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected[shard.name]:
                    raise ValueError(f"Checksum mismatch: {shard.name}")
            print(f"Decoding {shard.name}", flush=True)
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=["audio", "ytid", "start_s", "end_s"]):
                items = []
                for row in batch.to_pylist():
                    if row["ytid"] in seen:
                        raise ValueError("Repeated source ID")
                    seen.add(row["ytid"])
                    items.append((row, shard.name))
                for record, excluded in pool.map(prepare, items):
                    if record:
                        records.append(record)
                    if excluded:
                        exclusions.append(excluded)
            print(f"Prepared {len(records)} real clips; excluded {len(exclusions)}", flush=True)
    for name, rows in [("real_inventory.csv", records), ("real_exclusions.csv", exclusions)]:
        if rows:
            with (root / name).open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    summary = {"downloaded_sources": len(seen), "prepared_sources": len(records), "excluded_sources": len(exclusions),
               "sample_rate": 16000, "seconds": args.seconds, "quality_rule": "Finite decodable audio, 9–12 seconds before crop, non-silent and long enough for the requested crop",
               "role": "Real-audio preprocessing only; no model evaluation or final-test selection has occurred"}
    (root / "real_preparation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

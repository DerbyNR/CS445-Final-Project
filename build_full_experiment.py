"""Create development manifests without accessing protected final-test audio.

The full inventory's validation source IDs are split in half: one half selects
checkpoints and the other measures development performance. Final-test and
external-test source IDs are never included. All fake training variants are
retained; use train.py --class-balance sample --lazy-audio.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random

from prepare_data import GENERATORS


def build_manifest(root, output, heldout=None, seen_reference=False):
    root, output = Path(root), Path(output)
    if (output / "manifest.csv").exists():
        raise FileExistsError("Experiment manifest already exists; preserving its frozen source split")
    with (root / "inventory.csv").open(encoding="utf-8", newline="") as source:
        inventory = list(csv.DictReader(source))
    by_group = {}
    for row in inventory:
        by_group.setdefault(row["group_id"], {})[row["generator"]] = row
    if any(set(versions) != {"real", *GENERATORS} for versions in by_group.values()):
        raise ValueError("Every source requires one real and all five fake versions")
    if any(len({row["role"] for row in versions.values()}) != 1 for versions in by_group.values()):
        raise ValueError("Versions of a source disagree on their protected role")
    train_ids = sorted(group for group, versions in by_group.items() if versions["real"]["role"] == "train")
    validation_pool = sorted(group for group, versions in by_group.items() if versions["real"]["role"] == "val")
    if not train_ids or len(validation_pool) < 2:
        raise ValueError("Training sources and at least two validation sources are required")
    random.Random(445).shuffle(validation_pool)
    middle = len(validation_pool) // 2
    splits = {"train": train_ids, "val": validation_pool[:middle], "test": validation_pool[middle:]}
    allowed = [generator for generator in GENERATORS if generator != heldout]
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for split, groups in splits.items():
        fake_generators = GENERATORS if heldout is None or (split == "train" and seen_reference) else allowed
        if split == "test" and heldout:
            fake_generators = [heldout]
        for group in groups:
            versions = by_group[group]
            if versions["real"]["role"] not in ["train", "val"]:
                raise ValueError("Protected source reached a development manifest")
            for generator in ["real", *fake_generators]:
                row = dict(versions[generator])
                row["path"] = Path(os.path.relpath(root / row["path"], output)).as_posix()
                row["split"] = split
                rows.append(row)
    manifest = output / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protected = sorted(group for group, versions in by_group.items() if versions["real"]["role"] in ["final_test", "external_test"])
    provenance = {"heldout_generator": heldout if not seen_reference else None,
                  "target_generator": heldout, "seen_generator_reference": seen_reference,
                  "evaluation_status": "Development evaluation only. Protected final_test and external_test sources are excluded.",
                  "selection": "All available training variants; class-balanced sampling is required. Validation source IDs are partitioned into checkpoint and development-evaluation halves.",
                  "source_counts": {split: len(groups) for split, groups in splits.items()},
                  "example_counts": dict(Counter(row["split"] for row in rows)),
                  "source_split_seed": 445, "protected_source_count": len(protected),
                  "source_inventory_sha256": hashlib.sha256((root / "inventory.csv").read_bytes()).hexdigest(),
                  "limitations": "Community real-audio mirror; source-ID grouping does not establish artist/song disjointness."}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return manifest, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/full10")
    parser.add_argument("--output")
    parser.add_argument("--heldout-generator", choices=GENERATORS)
    parser.add_argument("--seen-reference", action="store_true")
    args = parser.parse_args()
    if args.seen_reference and not args.heldout_generator:
        parser.error("--seen-reference requires --heldout-generator")
    name = "clean" if not args.heldout_generator else args.heldout_generator + ("-seen-reference" if args.seen_reference else "-heldout")
    output = args.output or str(Path(args.data) / "experiments" / name)
    manifest, provenance = build_manifest(args.data, output, args.heldout_generator, args.seen_reference)
    print(manifest)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()

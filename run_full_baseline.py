"""Wait for the local archive, prepare the expanded cohort, and train a strong clean baseline.

Only development sources are evaluated. The main final test and external Suno
source IDs remain protected. This is not a reproduction of a published score.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def run(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if process.wait():
            raise RuntimeError(f"Command failed; inspect {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-zip", required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--output", default="results/full-baseline/seed-445")
    parser.add_argument("--external-ids", default="results/data-audit/reserved-external-source-ids.json")
    args = parser.parse_args()
    archive = Path(args.fake_zip)
    while not archive.exists() or not zipfile.is_zipfile(archive):
        if not args.wait:
            raise SystemExit("Completed FakeMusicCaps ZIP is not available yet")
        print("Waiting for the browser to finish FakeMusicCaps.zip...", flush=True)
        time.sleep(30)
    root = Path(args.output).parent
    output = Path(args.output)
    if (output / "metrics.json").exists() and not (output / "baseline.pt").exists():
        raise SystemExit("Published metrics exist but the local checkpoint is absent. Use --output with a new directory to reproduce training.")
    if not Path("data/full10/inventory.csv").exists():
        run([sys.executable, "-u", "prepare_full_data.py", "--fake-zip", str(archive),
             "--output", "data/full10", "--seconds", "10", "--external-ids", args.external_ids],
            root / "preparation.log")
    if not Path("data/full10/experiments/clean/manifest.csv").exists():
        run([sys.executable, "build_full_experiment.py", "--data", "data/full10"], root / "manifest.log")
    if not (output / "metrics.json").exists():
        run([sys.executable, "-u", "train.py", "--manifest", "data/full10/experiments/clean/manifest.csv",
             "--seconds", "10", "--hop", "128", "--width", "64", "--initialization", "kaiming",
             "--optimizer", "adam", "--lr", "0.0001", "--batch-size", "16", "--epochs", "60",
             "--patience", "10", "--models", "baseline", "--lazy-audio", "--class-balance", "sample",
             "--seed", "445", "--output", str(output)], root / "training.log")
        with (output / "environment.txt").open("w", encoding="utf-8") as target:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=target, check=True)
    report = json.loads((output / "metrics.json").read_text())
    print("Completed full-data clean baseline. Development clean balanced accuracy:",
          report["baseline"]["test"]["clean"]["balanced_accuracy"], flush=True)
    print("Protected final and external tests have not been evaluated.", flush=True)


if __name__ == "__main__":
    main()

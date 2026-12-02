"""Train fixed full-data baseline/augmentation pairs; leave protected tests unused."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from run_full_baseline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[446,447])
    parser.add_argument("--output-root", default="results/full-replications")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for seed in args.seeds:
        output = Path(args.output_root)/f"seed-{seed}"
        if (output/"metrics.json").exists():
            report = json.loads((output/"metrics.json").read_text())
            if report["metadata"]["config"]["seed"] != seed or not {"baseline","augmented"}.issubset(report):
                raise ValueError("Existing results are not the requested model pair")
            if any(not (output/f"{name}.pt").exists() for name in ["baseline","augmented"]):
                raise SystemExit("Published metrics exist without local weights. Use --output-root with a new directory to reproduce training.")
            print(f"Preserving completed seed{seed}; checkpoints remain local", flush=True)
            continue
        run([sys.executable,"-u","train.py","--manifest","data/full10/experiments/clean/manifest.csv",
             "--seconds","10","--hop","128","--width","64","--initialization","kaiming",
             "--optimizer","adam","--lr","0.0001","--batch-size","16","--epochs","60","--patience","10",
             "--models","baseline","augmented","--augmentation","mixed","--lazy-audio","--class-balance","sample",
             "--seed",str(seed),"--output",str(output)], output/"training.log")
        with (output/"environment.txt").open("w",encoding="utf-8") as target:
            subprocess.run([sys.executable,"-m","pip","freeze"],stdout=target,check=True)


if __name__ == "__main__":
    main()

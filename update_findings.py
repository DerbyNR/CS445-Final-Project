"""Insert audited three-seed robustness tables into findings.md."""
import argparse
import csv
import json
from pathlib import Path

from robustness import ALL, NOVEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/robustness-summary")
    parser.add_argument("--findings", default="findings.md")
    args = parser.parse_args()
    root = Path(args.summary)
    audit = json.loads((root/"audit.json").read_text())
    if audit["seeds"] != [445,446,447] or audit["status"] != "Complete three-seed development summary":
        raise ValueError("Only audited complete three-seed results can replace the pending findings")
    with (root/"summary.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    lookup = {(r["model"],r["condition"]): r for r in rows}
    has_psd = ("psd","clean") in lookup
    def score(model, condition):
        if (model,condition) not in lookup:
            return "not evaluated"
        row = lookup[(model,condition)]
        mean = 100*float(row["mean_balanced_accuracy"])
        sd = 100*float(row["sd_balanced_accuracy"])
        return f"{mean:.2f}%" if model == "psd" else f"{mean:.2f} ± {sd:.2f}%"
    lines = ["Completed on the fixed development corpus: **338 source groups / 2,028 recordings**.",
             "CNN entries are mean ± sample SD across training seeds 445/446/447.",
             ("The frozen PSD reference is one fitted classifier, not three replications." if has_psd else "The PSD reference was not included in this evaluation."),
             "All conditions and severities were fixed before viewing these outcomes.", "",
             "| Condition | Baseline BA | Mixed-augmented BA | PSD reference BA |",
             "| --- | ---: | ---: | ---: |"]
    for condition in ALL:
        lines.append(f"| {condition} | {score('baseline',condition)} | {score('augmented',condition)} | {score('psd',condition)} |")
    lines += ["", "Clean-audio secondary metrics (means across CNN seeds; PSD is one fit):", "",
              "| Model | Ordinary accuracy | Real recall | Fake recall | Fake precision | Fake F1 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for model in (["baseline","augmented","psd"] if has_psd else ["baseline","augmented"]):
        row = lookup[(model,"clean")]
        values = [float(row[key])*100 for key in ["mean_accuracy","mean_real_recall","mean_fake_recall","mean_precision","mean_f1"]]
        lines.append("| " + model + " | " + " | ".join(f"{value:.2f}%" for value in values) + " |")
    lines += ["", "Paired differences, augmented minus baseline, in **percentage points**.",
              "The intervals resample source groups while keeping models, seeds and all",
              "versions paired; the mean is taken across the three fitted model pairs.",
              "They condition on these models and do not combine source and seed uncertainty.", "",
              "| Condition | Mean difference | Pointwise source-bootstrap 95% interval |",
              "| --- | ---: | ---: |"]
    for condition in ALL:
        row = audit["comparisons"][condition]
        lo,hi = row["paired_source_bootstrap_95_ci"]
        lines.append(f"| {condition} | {100*row['mean_augmented_minus_baseline']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] |")
    familiar = "`lowpass_4000`, `highpass_300`, and `train_selected_notch` are familiar augmentation conditions."
    lines += ["", familiar,
              "`lowpass_2000`, `highpass_800`, and the two new notch bands test new",
              "settings within familiar filter families. Noise, pitch shifting and MP3",
              "test transformation families absent from training. These distinctions",
              "must not be collapsed into a single universal-robustness claim.", ""]
    clean = audit["comparisons"]["clean"]
    lines.append(f"Clean mean BA difference: **{100*clean['mean_augmented_minus_baseline']:+.2f} percentage points**.")
    for model in (["baseline","augmented","psd"] if has_psd else ["baseline","augmented"]):
        row = lookup[(model,"mp3_64")]
        lines.append(f"At MP3 64 kbps, {model} mean real/fake recalls were **{100*float(row['mean_real_recall']):.2f}% / {100*float(row['mean_fake_recall']):.2f}%**.")
    positive = [c for c in NOVEL if audit["comparisons"][c]["paired_source_bootstrap_95_ci"][0]>0]
    negative = [c for c in NOVEL if audit["comparisons"][c]["paired_source_bootstrap_95_ci"][1]<0]
    lines += ["", "Novel conditions with positive pointwise difference intervals: " + (", ".join(f"`{c}`" for c in positive) or "none") + ".",
              "Novel conditions with negative pointwise difference intervals: " + (", ".join(f"`{c}`" for c in negative) or "none") + ".",
              "These are descriptive multiple-condition comparisons without a multiplicity correction.", "",
              f"![All fixed conditions]({root.as_posix()}/robustness_by_condition.png)", "",
              f"![Paired model differences]({root.as_posix()}/paired_differences.png)", "",
              f"![Per-class recalls on selected fixed conditions]({root.as_posix()}/class_recalls.png)", "",
              "Full per-seed metrics, per-generator recalls, probabilities, checkpoint hashes,",
              "frozen transformation provenance and audit records are saved with the runs.",
              "**Suno and the reserved final test were not evaluated.**"]
    path = Path(args.findings)
    text = path.read_text(encoding="utf-8")
    start, end = "<!-- ROBUSTNESS_RESULTS_START -->", "<!-- ROBUSTNESS_RESULTS_END -->"
    if text.count(start)!=1 or text.count(end)!=1:
        raise ValueError("Expected exactly one findings update region")
    before, after = text.split(start)
    _, tail = after.split(end)
    path.write_text(before+start+"\n"+"\n".join(lines)+"\n"+end+tail, encoding="utf-8")
    print("Updated findings.md from audited complete three-seed results")


if __name__ == "__main__":
    main()

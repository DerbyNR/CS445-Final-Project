"""Published results must not silently replace training or mutate old provenance."""
from contextlib import chdir
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from subprocess import CompletedProcess

import run_full_baseline
import run_replications
import summarize_full_results


class RunnerChecks(unittest.TestCase):
    def make_summary_fixture(self, folder, role="val"):
        run = Path(folder)/"run"
        run.mkdir()
        manifest = [dict(group_id="train", generator="real", label=0, split="train", role="train"),
                    dict(group_id="validation", generator="real", label=0, split="val", role="val"),
                    dict(group_id="dev", generator="real", label=0, split="test", role=role),
                    dict(group_id="dev", generator="fake", label=1, split="test", role=role)]
        predictions = [dict(model="baseline", condition="clean", group_id="dev", generator=name,
                            label=label, prediction=label, fake_probability=.9 if label else .1)
                       for name, label in [("real",0),("fake",1)]]
        predictions.append(dict(predictions[0],model="augmented",prediction=1,fake_probability=.1))
        for name, rows in [("source_manifest.csv",manifest),("test_predictions.csv",predictions)]:
            with (run/name).open("w",newline="") as target:
                writer = csv.DictWriter(target,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (run/"training_source.txt").write_text("historical source")
        report = {"metadata":{"config":{"seed":445},
                  "manifest_sha256":hashlib.sha256((run/"source_manifest.csv").read_bytes()).hexdigest(),
                  "code_sha256":{"train.py":hashlib.sha256((run/"training_source.txt").read_bytes()).hexdigest()}},
                  "baseline":{"test":{"clean":summarize_full_results.metrics([0,1],[0,1])},
                              "history":[{"epoch":1,"val_balanced_accuracy":1.}]},
                  "augmented":{}}
        (run/"metrics.json").write_text(json.dumps(report))
        return run

    def test_summary_uses_clean_baseline_without_augmented_run_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.make_summary_fixture(folder)
            with patch("builtins.print"):
                rows, _ = summarize_full_results.summarize([run],Path(folder)/"summary")
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["model"],"baseline")
            self.assertEqual(rows[0]["balanced_accuracy"],1.)

    def test_summary_rejects_protected_manifest_before_reading_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.make_summary_fixture(folder,role="external_test")
            (run/"test_predictions.csv").unlink()
            with self.assertRaisesRegex(ValueError,"Protected"):
                summarize_full_results.summarize([run],Path(folder)/"summary")

    def test_replication_requires_new_output_when_published_weights_are_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/"seed-445"
            output.mkdir()
            (output/"metrics.json").write_text(json.dumps({"metadata":{"config":{"seed":445}},"baseline":{}}))
            with patch("sys.argv",["run_replications.py","--seeds","445","--output-root",folder]), patch.object(run_replications,"run") as execute:
                with self.assertRaisesRegex(SystemExit,"without local weights"):
                    run_replications.main()
                execute.assert_not_called()

    def test_historical_pair_needs_only_baseline_weights_and_is_not_modified(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/"seed-446"
            output.mkdir()
            report = {"metadata":{"config":{"seed":446}},"baseline":{},"augmented":{}}
            (output/"metrics.json").write_text(json.dumps(report))
            (output/"baseline.pt").touch()
            (output/"environment.txt").write_text("historical environment")
            before = {p.name:p.read_bytes() for p in output.iterdir()}
            with patch("sys.argv",["run_replications.py","--seeds","446","--output-root",folder]), patch.object(run_replications,"run") as execute, patch.object(run_replications.subprocess,"run") as command, patch("builtins.print"):
                run_replications.main()
            execute.assert_not_called()
            command.assert_not_called()
            self.assertEqual(before, {p.name:p.read_bytes() for p in output.iterdir()})

    def test_replication_requests_only_original_audio_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            def record_command(command, log_path):
                log_path.parent.mkdir(parents=True)

            with patch("sys.argv",["run_replications.py","--seeds","446","--output-root",folder]), patch.object(run_replications,"run",side_effect=record_command) as execute, patch.object(run_replications.subprocess,"run",return_value=CompletedProcess([],0)):
                run_replications.main()
            command = execute.call_args.args[0]
            self.assertEqual(command[command.index("--models") + 1], "baseline")
            self.assertNotIn("augmented", command)
            self.assertNotIn("--augmentation", command)

    def test_baseline_checks_missing_weights_before_preparing_data(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            with zipfile.ZipFile("fake.zip","w"):
                pass
            output = Path("published")
            output.mkdir()
            (output/"metrics.json").write_text("{}")
            with patch("sys.argv",["run_full_baseline.py","--fake-zip","fake.zip","--output",str(output)]), patch.object(run_full_baseline,"run") as execute:
                with self.assertRaisesRegex(SystemExit,"checkpoint is absent"):
                    run_full_baseline.main()
                execute.assert_not_called()

    def test_reusing_completed_baseline_preserves_historical_environment(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            with zipfile.ZipFile("fake.zip","w"):
                pass
            for filename in ["data/full10/inventory.csv","data/full10/experiments/clean/manifest.csv","completed/baseline.pt"]:
                path = Path(filename)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.touch()
            output = Path("completed")
            (output/"metrics.json").write_text(json.dumps({"baseline":{"test":{"clean":{"balanced_accuracy":.9}}}}))
            (output/"environment.txt").write_text("original environment")
            with patch("sys.argv",["run_full_baseline.py","--fake-zip","fake.zip","--output",str(output)]), patch.object(run_full_baseline,"run") as execute, patch.object(run_full_baseline.subprocess,"run") as command, patch("builtins.print"):
                run_full_baseline.main()
                execute.assert_not_called()
                command.assert_not_called()
            self.assertEqual((output/"environment.txt").read_text(),"original environment")


if __name__ == "__main__":
    unittest.main()

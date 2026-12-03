"""Published results must not silently replace training or mutate old provenance."""
from contextlib import chdir
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import run_full_baseline
import run_replications


class RunnerChecks(unittest.TestCase):
    def test_replication_requires_new_output_when_published_weights_are_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/"seed-445"
            output.mkdir()
            (output/"metrics.json").write_text(json.dumps({"metadata":{"config":{"seed":445}},"baseline":{},"augmented":{}}))
            with patch("sys.argv",["run_replications.py","--seeds","445","--output-root",folder]), patch.object(run_replications,"run") as execute:
                with self.assertRaisesRegex(SystemExit,"without local weights"):
                    run_replications.main()
                execute.assert_not_called()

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

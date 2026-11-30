"""Small checks for filtering behavior and split leakage guards."""

import csv
from pathlib import Path
import tempfile
import unittest

import torch

from train import RATE, SECONDS, ResidualCNN, SpectralFrontend, load_data


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.frontend = SpectralFrontend((3000, 3500))
        self.times = torch.arange(RATE * SECONDS) / RATE

    def retained_amplitude(self, frequency, condition):
        signal = torch.sin(2 * torch.pi * frequency * self.times)[None, :]
        filtered = self.frontend.filter(signal, condition)
        return float(filtered.square().mean() / signal.square().mean())

    def test_filters_suppress_the_expected_frequencies(self):
        self.assertLess(self.retained_amplitude(6000, "lowpass_4000"), .05)
        self.assertGreater(self.retained_amplitude(1000, "lowpass_4000"), .95)
        self.assertLess(self.retained_amplitude(100, "highpass_300"), .01)
        self.assertGreater(self.retained_amplitude(1000, "highpass_300"), .95)
        self.assertLess(self.retained_amplitude(3250, "train_selected_notch"), .001)
        self.assertGreater(self.retained_amplitude(1000, "train_selected_notch"), .95)

    def test_frontend_and_model_produce_finite_outputs(self):
        features = self.frontend(torch.randn(2, RATE * SECONDS))
        self.assertEqual(tuple(features.shape), (2, 1, 257, 401))
        model = ResidualCNN().eval()
        with torch.no_grad():
            logits = model(features)
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(self.frontend(torch.zeros(1, RATE * SECONDS))).all())

    def test_rejects_source_leakage_before_loading_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.csv"
            with manifest.open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=["group_id", "split", "path", "label"])
                writer.writeheader()
                writer.writerows([{"group_id": "same", "split": split, "path": f"{split}.npy", "label": 0}
                                  for split in ["train", "test"]])
            with self.assertRaisesRegex(ValueError, "leak"):
                load_data(manifest)


if __name__ == "__main__":
    unittest.main()

"""Small checks for filtering behavior and split leakage guards."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from train import RATE, SECONDS, CONDITIONS, ResidualCNN, SpectralFrontend, load_data, paired_uncertainty
from prepare_full_data import reserve_sources, deduplicate_sources
from audio_store import AudioStore
import numpy as np
from build_full_experiment import build_manifest
from prepare_data import GENERATORS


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

    def test_final_test_sources_exclude_all_previous_pilot_sources(self):
        groups = [f"source-{index}" for index in range(2000)]
        used = set(groups[:500])
        splits = reserve_sources(groups, used)
        self.assertEqual({key: len(value) for key, value in splits.items()},
                         {"train": 1400, "val": 300, "final_test": 300})
        self.assertFalse(set(splits["final_test"]) & used)
        self.assertFalse(set(splits["train"]) & set(splits["val"]))
        self.assertFalse(set(splits["train"]) & set(splits["final_test"]))
        self.assertEqual(splits, reserve_sources(groups, used))

    def test_broad_augmentation_never_uses_notch(self):
        with patch("train.torch.rand", return_value=torch.tensor([.6, .9])):
            with patch.object(self.frontend, "filter", wraps=self.frontend.filter) as filtered:
                self.frontend(torch.randn(2, RATE * SECONDS), augment="broad")
                self.assertEqual([call.args[1] for call in filtered.call_args_list], ["lowpass", "highpass"])

    def test_equalizer_obeys_gain_bounds(self):
        torch.manual_seed(445)
        signal = torch.randn(3, RATE * SECONDS)
        filtered = self.frontend.filter(signal, "equalizer")
        retained = filtered.square().sum(1) / signal.square().sum(1)
        self.assertTrue(torch.isfinite(filtered).all())
        self.assertTrue((retained >= 10 ** (-6 / 10) - 1e-5).all())
        self.assertTrue((retained <= 10 ** (6 / 10) + 1e-5).all())

    def test_temporal_representation_removes_constant_spectral_offsets(self):
        frontend = SpectralFrontend((3000, 3500), representation="temporal")
        spectra = torch.randn(2, 257, 401)
        frequency_offsets = torch.randn(2, 257, 1) * 4
        first = frontend.normalize_log_power(spectra)
        second = frontend.normalize_log_power(spectra + frequency_offsets)
        self.assertTrue(torch.allclose(first, second, atol=3e-6))

    def test_external_sources_do_not_enter_full_training_or_validation(self):
        groups = [f"source-{i}" for i in range(2000)]
        splits = reserve_sources(groups, groups[:500], external_ids=groups[:20])
        self.assertEqual(set(splits["external_test"]), set(groups[:20]))
        self.assertFalse(set(groups[:20]) & set(splits["train"] + splits["val"] + splits["final_test"]))

    def test_batchwise_audio_preserves_order_and_rejects_bad_values(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.npy" for i in range(3)]
            for i, path in enumerate(paths):
                np.save(path, np.full(8, i, dtype=np.float32))
            store = AudioStore(paths, 8)
            self.assertTrue(torch.equal(store[torch.tensor([2, 0])], torch.tensor([[2.]*8, [0.]*8])))
            np.save(paths[1], np.full(8, np.nan, dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Invalid processed audio"):
                store[torch.tensor([1])]

    def test_bootstrap_balances_classes_with_multiple_fake_versions(self):
        rows = []
        for condition in CONDITIONS:
            for group in ["a", "b"]:
                for label in [0, 1, 1, 1, 1, 1]:
                    for model in ["baseline", "augmented"]:
                        rows.append(dict(condition=condition, group_id=group, label=label, model=model,
                                         prediction=1 if model == "baseline" else label))
        result = paired_uncertainty(rows, 445)
        self.assertTrue(all(abs(value["augmented_minus_baseline"] - .5) < 1e-12 for value in result.values()))

    def test_full_manifest_excludes_protected_sources_and_generator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for i, role in enumerate(["train"]*4 + ["val"]*4 + ["final_test"]*2 + ["external_test"]*2):
                for generator in ["real", *GENERATORS]:
                    rows.append(dict(group_id=f"id-{i}", generator=generator, role=role,
                                     label=int(generator != "real"), path=f"audio/{generator}/id-{i}.npy"))
            with (root / "inventory.csv").open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            manifest, provenance = build_manifest(root, root / "experiment", heldout=GENERATORS[0])
            with manifest.open(newline="") as source:
                selected = list(csv.DictReader(source))
            self.assertEqual(provenance["source_counts"], {"train": 4, "val": 2, "test": 2})
            self.assertTrue(all(row["role"] in ["train", "val"] for row in selected))
            self.assertFalse(any(row["generator"] == GENERATORS[0] and row["split"] != "test" for row in selected))
            self.assertEqual({row["generator"] for row in selected if row["split"] == "test"}, {"real", GENERATORS[0]})

    def test_ten_second_frontend_matches_full_spectrogram_dimensions(self):
        frontend = SpectralFrontend((3000, 3500), seconds=10, hop=128)
        features = frontend(torch.zeros(1, RATE * 10))
        self.assertEqual(tuple(features.shape), (1, 1, 257, 1251))
        self.assertTrue(torch.isfinite(features).all())

    def test_exact_duplicate_groups_preserve_protection_and_exposure(self):
        rows = [dict(group_id=g, label=label, raw_sha256="same-real" if label == 0 else g,
                     processed_sha256="same-processed-real" if label == 0 else g + "-processed")
                for g in ["old", "external"] for label in [0, 1]]
        selected, report, inherited = deduplicate_sources(rows, external_ids=["external"], previously_used=["old"])
        self.assertEqual({r["group_id"] for r in selected}, {"external"})
        self.assertEqual(report[0]["excluded_sources"], ["old"])
        self.assertEqual(inherited, {"external"})

    def test_identical_audio_with_conflicting_labels_is_excluded(self):
        rows = [dict(group_id=g, label=label, raw_sha256="same", processed_sha256="same")
                for g, label in [("a", 0), ("b", 1)]]
        selected, report, _ = deduplicate_sources(rows)
        self.assertEqual(selected, [])
        self.assertIn("conflicting", report[0]["reason"])

    def test_training_rejects_protected_manifest_before_audio_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "protected.csv"
            manifest.write_text("group_id,path,label,split,role\na,missing.npy,0,train,external_test\n")
            with self.assertRaisesRegex(ValueError, "Protected"):
                load_data(manifest)


if __name__ == "__main__":
    unittest.main()

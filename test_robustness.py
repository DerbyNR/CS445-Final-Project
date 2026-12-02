"""Checks for transformation fidelity and protected-data exclusion."""
import csv
from pathlib import Path
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np
from scipy.signal import periodogram
import torch

from robustness import development_rows, normalized, transform


class RobustnessChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.audio = np.sin(2*np.pi*440*np.arange(160000)/16000).astype(np.float32)
        cls.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    def test_noise_has_requested_snr_and_is_repeatable(self):
        for snr in [20, 30]:
            output = transform(self.audio, f"noise_snr{snr}", "same-recording")
            noise = output-normalized(self.audio)
            actual = 10*np.log10(np.mean(normalized(self.audio)**2)/np.mean(noise**2))
            self.assertAlmostEqual(float(actual), snr, places=3)
            np.testing.assert_array_equal(output, transform(self.audio, f"noise_snr{snr}", "same-recording"))
            self.assertFalse(np.array_equal(output, transform(self.audio, f"noise_snr{snr}", "other-recording")))

    def test_pitch_and_codecs_preserve_length_and_finite_audio(self):
        for condition in ["pitch_minus2", "pitch_plus2", "mp3_64", "mp3_128"]:
            output = transform(self.audio, condition, "test", self.ffmpeg)
            self.assertEqual(output.shape, (160000,))
            self.assertTrue(np.isfinite(output).all())
            frequencies, power = periodogram(output, fs=16000)
            peak = frequencies[np.argmax(power)]
            factor = 2**((-2 if condition == "pitch_minus2" else 2)/12) if condition.startswith("pitch") else 1
            self.assertAlmostEqual(float(peak), 440*factor, delta=1)

    def test_new_notch_suppresses_only_its_band(self):
        times = np.arange(160000)/16000
        for frequency, should_suppress in [(2250, True), (1000, False)]:
            audio = np.sin(2*np.pi*frequency*times).astype(np.float32)
            output = transform(audio, "notch_2000_2500", "test")
            ratio = np.mean(output**2)/np.mean(normalized(audio)**2)
            self.assertLess(ratio, .001) if should_suppress else self.assertGreater(ratio, .95)

    def test_protected_sources_rejected_before_audio_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"manifest.csv"
            for role in ["final_test", "external_test"]:
                with path.open("w", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=["group_id", "role", "split"])
                    writer.writeheader()
                    writer.writerow({"group_id": "protected", "role": role, "split": "test"})
                with self.assertRaisesRegex(ValueError, "development sources"):
                    development_rows(path)


if __name__ == "__main__":
    unittest.main()

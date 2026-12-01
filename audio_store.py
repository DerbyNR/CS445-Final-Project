"""Load fixed-length audio a batch at a time for larger experiments."""

from pathlib import Path

import numpy as np
import torch


class AudioStore:
    def __init__(self, paths, samples):
        self.paths = [Path(path) for path in paths]
        self.samples = samples

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, indices):
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        arrays = []
        for index in indices:
            array = np.load(self.paths[index], allow_pickle=False)
            if array.shape != (self.samples,) or not np.isfinite(array).all():
                raise ValueError(f"Invalid processed audio: {self.paths[index]}")
            arrays.append(array.astype(np.float32, copy=False))
        if not arrays:
            return torch.empty((0, self.samples), dtype=torch.float32)
        return torch.from_numpy(np.stack(arrays))

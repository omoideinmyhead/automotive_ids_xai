import bisect
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class NpzWindowDataset(Dataset):
    """
    Dataset for a directory containing many npz files.

    Supported input:
        processed/train/
            benign/*.npz
            dos/*.npz
            ...
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

        if self.path.is_dir():
            self.files = sorted(self.path.glob("*/*.npz"))
            if len(self.files) == 0:
                self.files = sorted(self.path.glob("*.npz"))
        else:
            raise FileNotFoundError(f"Path does not exist: {self.path}")
        

        self.lengths = []
        self.cumulative_lengths = []

        total = 0
        for file_path in self.files:
            with np.load(file_path) as data:
                y = data["y"]
                n = len(y)

            self.lengths.append(n)
            total += n
            self.cumulative_lengths.append(total)

        self.total_len = total

        # cache one currently loaded npz file
        self._cached_file_idx = None
        self._cached_X = None
        self._cached_y = None

        print(f"Loaded dataset index from: {self.path}")
        print(f"Number of npz files: {len(self.files)}")
        print(f"Total windows: {self.total_len}")

    def __len__(self):
        return self.total_len

    def _load_file(self, file_idx: int):
        if self._cached_file_idx == file_idx:
            return

        file_path = self.files[file_idx]

        with np.load(file_path) as data:
            self._cached_X = data["X"].astype(np.float32)
            self._cached_y = data["y"].astype(np.float32)

        if self._cached_X.ndim != 3:
            raise ValueError(f"Expected X shape (N, 73, 64), got {self._cached_X.shape} in {file_path}")

        if self._cached_y.ndim != 1:
            raise ValueError(f"Expected y shape (N,), got {self._cached_y.shape} in {file_path}")

        if len(self._cached_X) != len(self._cached_y):
            raise ValueError(f"X/y length mismatch in {file_path}")

        self._cached_file_idx = file_idx

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.total_len:
            raise IndexError(idx)

        file_idx = bisect.bisect_right(self.cumulative_lengths, idx)

        if file_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_lengths[file_idx - 1]

        self._load_file(file_idx)

        x = torch.from_numpy(self._cached_X[local_idx])
        y = torch.tensor(self._cached_y[local_idx], dtype=torch.float32)

        return x, y

    def get_label_counts(self):
        counts = np.array([0, 0], dtype=np.int64)

        for file_path in self.files:
            with np.load(file_path) as data:
                y = data["y"].astype(int)
                counts += np.bincount(y, minlength=2)

        return counts
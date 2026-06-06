from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class NpzWindowDataset(Dataset):
    """
    Load many npz files under a split directory into memory.

    Expected structure:
        processed/train/category/*.npz
        processed/val/category/*.npz
        processed/test/category/*.npz

    Expected npz format:
        X: (num_windows, 73, 64)
        y: (num_windows,)
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

        if self.path.is_dir():
            self.files = sorted(self.path.glob("*/*.npz"))
            if len(self.files) == 0:
                self.files = sorted(self.path.glob("*.npz"))
        else:
            raise FileNotFoundError(f"Path does not exist: {self.path}")

        if len(self.files) == 0:
            raise FileNotFoundError(f"No npz files found under: {self.path}")

        print(f"Loading dataset from: {self.path}")
        print(f"Number of npz files: {len(self.files)}")

        # First pass: count total windows
        total_len = 0
        sample_shape = None

        for file_path in self.files:
            with np.load(file_path) as data:
                X = data["X"]
                y = data["y"]

                if sample_shape is None:
                    sample_shape = X.shape[1:]

                total_len += len(y)

        self.total_len = total_len
        self.sample_shape = sample_shape

        print(f"Total windows: {self.total_len}")
        print(f"Sample shape: {self.sample_shape}")

        # Pre-allocate arrays to avoid np.concatenate memory explosion
        self.X = np.empty((self.total_len, *self.sample_shape), dtype=np.float32)
        self.y = np.empty((self.total_len,), dtype=np.float32)

        # Second pass: copy data
        offset = 0
        for file_path in self.files:
            with np.load(file_path) as data:
                X_file = data["X"].astype(np.float32)
                y_file = data["y"].astype(np.float32)

            n = len(y_file)

            self.X[offset:offset + n] = X_file
            self.y[offset:offset + n] = y_file

            offset += n

            print(f"Loaded {file_path.name}: {n} windows")

        assert offset == self.total_len

        print(f"Finished loading dataset: X={self.X.shape}, y={self.y.shape}")

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])
        y = torch.tensor(self.y[idx], dtype=torch.float32)
        return x, y

    def get_label_counts(self):
        y_int = self.y.astype(int)
        return np.bincount(y_int, minlength=2)
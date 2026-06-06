import numpy as np
import torch
from torch.utils.data import Dataset


class NpzWindowDataset(Dataset):
    """
    Dataset for preprocessed CAN window data.

    Expected npz format:
        X: shape (num_windows, 73, 64)
        y: shape (num_windows,)
    """

    def __init__(self, npz_path: str):
        data = np.load(npz_path)

        self.X = data["X"].astype(np.float32)
        self.y = data["y"].astype(np.float32)

        assert self.X.ndim == 3, f"Expected X shape (N, 73, 64), got {self.X.shape}"
        assert self.y.ndim == 1, f"Expected y shape (N,), got {self.y.shape}"
        assert len(self.X) == len(self.y), "X and y length mismatch"

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])       # (73, 64)
        y = torch.tensor(self.y[idx])           # scalar
        return x, y
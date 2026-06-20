from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class NpyMmapWindowDataset(Dataset):
    """
    Access large NPY arrays through memory mapping.

    Expected structure:

        processed_npy/train/category/name_X.npy
        processed_npy/train/category/name_y.npy

        processed_npy/val/category/name_X.npy
        processed_npy/val/category/name_y.npy

        processed_npy/test/category/name_X.npy
        processed_npy/test/category/name_y.npy

    Expected shapes:

        X: (num_windows, 73, 64)
        y: (num_windows,)
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

        if not self.path.is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {self.path}"
            )

        self.x_files = sorted(self.path.rglob("*_X.npy"))

        if not self.x_files:
            raise FileNotFoundError(
                f"No *_X.npy files found under: {self.path}"
            )

        self.y_files = []
        self.file_lengths = []
        self.cumulative_ends = []

        self.total_len = 0
        self.sample_shape = None

        # Compatibility with the existing training script.
        self.files = self.x_files

        # Memmaps are opened lazily inside each process/worker.
        self._x_cache = {}
        self._y_cache = {}

        print(f"Reading mmap dataset metadata from: {self.path}")
        print(f"Number of X files: {len(self.x_files)}")

        for x_path in self.x_files:
            prefix = x_path.name.removesuffix("_X.npy")
            y_path = x_path.with_name(f"{prefix}_y.npy")

            if not y_path.exists():
                raise FileNotFoundError(
                    f"Missing label file for {x_path}: {y_path}"
                )

            X = np.load(
                x_path,
                mmap_mode="r",
                allow_pickle=False,
            )
            y = np.load(
                y_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            if X.ndim != 3:
                raise ValueError(
                    f"Expected X to have 3 dimensions in {x_path}, "
                    f"but got shape {X.shape}"
                )

            if y.ndim != 1:
                raise ValueError(
                    f"Expected y to have 1 dimension in {y_path}, "
                    f"but got shape {y.shape}"
                )

            if len(X) != len(y):
                raise ValueError(
                    f"X/y length mismatch: "
                    f"{x_path} has {len(X)}, "
                    f"{y_path} has {len(y)}"
                )

            current_shape = tuple(X.shape[1:])

            if self.sample_shape is None:
                self.sample_shape = current_shape
            elif current_shape != self.sample_shape:
                raise ValueError(
                    f"Inconsistent sample shape in {x_path}: "
                    f"{current_shape}, expected {self.sample_shape}"
                )

            file_length = len(y)

            self.y_files.append(y_path)
            self.file_lengths.append(file_length)

            self.total_len += file_length
            self.cumulative_ends.append(self.total_len)

            print(
                f"Found {x_path.name}: "
                f"{file_length} windows, "
                f"shape={X.shape}, dtype={X.dtype}"
            )

            self._close_array(X)
            self._close_array(y)

        print(f"Total windows: {self.total_len}")
        print(f"Sample shape: {self.sample_shape}")

    @staticmethod
    def _close_array(array):
        mmap_object = getattr(array, "_mmap", None)

        if mmap_object is not None:
            mmap_object.close()

    def __len__(self):
        return self.total_len

    def _get_arrays(self, file_index):
        """
        Lazily open the mmap files for the current DataLoader process.
        """

        if file_index not in self._x_cache:
            self._x_cache[file_index] = np.load(
                self.x_files[file_index],
                mmap_mode="r",
                allow_pickle=False,
            )

        if file_index not in self._y_cache:
            self._y_cache[file_index] = np.load(
                self.y_files[file_index],
                mmap_mode="r",
                allow_pickle=False,
            )

        return (
            self._x_cache[file_index],
            self._y_cache[file_index],
        )

    def __getitem__(self, idx):
        if idx < 0:
            idx += self.total_len

        if idx < 0 or idx >= self.total_len:
            raise IndexError(
                f"Dataset index out of range: {idx}"
            )

        # Find which NPY file contains this global index.
        file_index = bisect_right(
            self.cumulative_ends,
            idx,
        )

        if file_index == 0:
            file_start = 0
        else:
            file_start = self.cumulative_ends[file_index - 1]

        local_index = idx - file_start

        X, y = self._get_arrays(file_index)

        # Copy only one sample out of the read-only mmap.
        # This avoids loading or copying the complete file.
        x_numpy = np.array(
            X[local_index],
            dtype=np.float32,
            order="C",
            copy=True,
        )

        y_value = float(y[local_index])

        x_tensor = torch.from_numpy(x_numpy)
        y_tensor = torch.tensor(
            y_value,
            dtype=torch.float32,
        )

        return x_tensor, y_tensor

    def get_label_counts(self):
        counts = np.zeros(2, dtype=np.int64)

        # Labels are scanned in chunks to keep memory usage low.
        chunk_size = 1_000_000

        for y_path in self.y_files:
            y = np.load(
                y_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            for start in range(0, len(y), chunk_size):
                end = min(start + chunk_size, len(y))

                labels = np.asarray(
                    y[start:end],
                    dtype=np.int64,
                )

                chunk_counts = np.bincount(
                    labels,
                    minlength=2,
                )

                if len(chunk_counts) > 2:
                    raise ValueError(
                        f"Unexpected labels found in {y_path}: "
                        f"{np.unique(labels)}"
                    )

                counts += chunk_counts[:2]

            self._close_array(y)

        return counts

    def __getstate__(self):
        """
        Prevent already opened mmap objects from being serialized
        into DataLoader worker processes.
        """
        state = self.__dict__.copy()
        state["_x_cache"] = {}
        state["_y_cache"] = {}
        return state

    def close(self):
        for array in self._x_cache.values():
            self._close_array(array)

        for array in self._y_cache.values():
            self._close_array(array)

        self._x_cache.clear()
        self._y_cache.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
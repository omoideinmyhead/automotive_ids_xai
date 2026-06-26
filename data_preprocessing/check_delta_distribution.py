from pathlib import Path
import numpy as np


DELTA_FEATURE_INDICES = [80, 81]


def summarize_normalized_delta(
    split_dir: str | Path,
    chunk_size: int = 4096,
):
    split_dir = Path(split_dir)

    x_paths = sorted(
        split_dir.rglob("*_X.npy")
    )

    count = 0
    value_sum = np.zeros(2, dtype=np.float64)
    squared_sum = np.zeros(2, dtype=np.float64)

    minimum = np.full(
        2,
        np.inf,
        dtype=np.float64,
    )

    maximum = np.full(
        2,
        -np.inf,
        dtype=np.float64,
    )

    above_3 = np.zeros(2, dtype=np.int64)
    above_5 = np.zeros(2, dtype=np.int64)
    above_10 = np.zeros(2, dtype=np.int64)

    for x_path in x_paths:
        X = np.load(
            x_path,
            mmap_mode="r",
        )

        for start in range(
            0,
            len(X),
            chunk_size,
        ):
            end = min(
                start + chunk_size,
                len(X),
            )

            delta = np.asarray(
                X[
                    start:end,
                    DELTA_FEATURE_INDICES,
                    :,
                ],
                dtype=np.float64,
            )

            values = (
                delta
                .transpose(1, 0, 2)
                .reshape(2, -1)
            )

            num_values = values.shape[1]

            count += num_values
            value_sum += values.sum(axis=1)
            squared_sum += np.square(
                values
            ).sum(axis=1)

            minimum = np.minimum(
                minimum,
                values.min(axis=1),
            )

            maximum = np.maximum(
                maximum,
                values.max(axis=1),
            )

            absolute_values = np.abs(values)

            above_3 += (
                absolute_values > 3
            ).sum(axis=1)

            above_5 += (
                absolute_values > 5
            ).sum(axis=1)

            above_10 += (
                absolute_values > 10
            ).sum(axis=1)

    if count == 0:
        raise RuntimeError(
            f"No values found under {split_dir}"
        )

    mean = value_sum / count

    variance = (
        squared_sum / count
        - np.square(mean)
    )

    variance = np.maximum(
        variance,
        0.0,
    )

    std = np.sqrt(variance)

    print(f"\nSplit: {split_dir}")
    print(f"Number of values: {count}")
    print(f"Mean: {mean}")
    print(f"Std:  {std}")
    print(f"Min:  {minimum}")
    print(f"Max:  {maximum}")
    print(f"|z| > 3:  {above_3 / count}")
    print(f"|z| > 5:  {above_5 / count}")
    print(f"|z| > 10: {above_10 / count}")


root = Path(
    "/opt/dlami/nvme/ubuntu/thesis-data/processed_npy"
)

summarize_normalized_delta(
    root / "train"
)

summarize_normalized_delta(
    root / "val"
)

summarize_normalized_delta(
    root / "test"
)
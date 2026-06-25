import numpy as np
from pathlib import Path

from parser import parse_can_log
from feature_engineering import build_windows


# ============================================================
# Configuration
# ============================================================

WINDOW_SIZE = 64
STEP_SIZE = 64

VAL_RATIO = 0.20
RANDOM_SEED = 42

# Updated feature layout:
#
# 0:4     CAN ID bytes / 255
# 4:68    payload bytes / 255
# 68:78   interface one-hot
# 78      protocol
# 79      payload length / 64
# 80      delta_same_interface
# 81      delta_same_id_interface
NUM_MESSAGE_FEATURES = 82
DELTA_FEATURE_INDICES = [80, 81]


# ============================================================
# Process one trace file
# ============================================================

def preprocess_trace_file(
    file_path: Path,
    category: str,
    window_size: int = WINDOW_SIZE,
    step_size: int = STEP_SIZE,
    max_lines: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse one CAN trace and convert it into windows.

    Returns:
        X_windows:
            shape (num_windows, 82, window_size)

        y_windows:
            shape (num_windows,)
    """

    df = parse_can_log(
        file_path,
        max_lines=max_lines,
    )

    df["category"] = category

    X_windows, y_windows = build_windows(
        df,
        window_size=window_size,
        step_size=step_size,
    )

    return X_windows, y_windows

def safe_stem(file_path: Path) -> str:
    """
    Create a safe filename without the extension.
    """
    return file_path.stem.replace("/", "_").replace(" ", "_")

def preprocess_and_save_test_files(
    files_by_class: dict[str, list[Path]],
    output_dir: str | Path,
    window_size: int = 64,
    step_size: int = 64,
    max_lines: int | None = None,
) -> None:
    """
    Process official test files without splitting them.
    """

    output_dir = Path(output_dir)
    test_raw_dir = output_dir / "test_raw"

    total_windows = 0
    label_counts = np.zeros(2, dtype=np.int64)

    for category, files in files_by_class.items():
        category_dir = test_raw_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\nProcessing test category={category}, "
            f"files={len(files)}"
        )

        for file_path in files:
            print(f"  Processing: {file_path.name}")

            X_file, y_file = preprocess_trace_file(
                file_path=file_path,
                category=category,
                window_size=window_size,
                step_size=step_size,
                max_lines=max_lines,
            )

            if len(y_file) == 0:
                print("    No complete windows, skipped.")
                continue

            output_path = (
                category_dir
                / f"{safe_stem(file_path)}.npz"
            )

            np.savez_compressed(
                output_path,
                X=X_file.astype(np.float32),
                y=y_file.astype(np.int64),
            )

            current_counts = np.bincount(
                y_file,
                minlength=2,
            )

            total_windows += len(y_file)
            label_counts += current_counts

            print(
                f"    Saved: X={X_file.shape}, "
                f"labels={current_counts}"
            )

            del X_file
            del y_file

    print("\nFinished test preprocessing")
    print(f"Test windows: {total_windows}")
    print(f"Test labels:  {label_counts}")


def preprocess_and_split_train_files(
    files_by_class: dict[str, list[Path]],
    output_dir: str | Path,
    val_ratio: float = 0.2,
    random_seed: int = 42,
    window_size: int = 64,
    step_size: int = 64,
    max_lines: int | None = None,
) -> None:
    """
    Process each training log file separately.

    For each log file:
        1. Convert messages into windows.
        2. Randomly shuffle the windows.
        3. Save 80% to train_raw.
        4. Save 20% to val_raw.
    """

    output_dir = Path(output_dir)

    train_raw_dir = output_dir / "train_raw"
    val_raw_dir = output_dir / "val_raw"

    rng = np.random.default_rng(random_seed)

    total_train_windows = 0
    total_val_windows = 0

    train_label_counts = np.zeros(2, dtype=np.int64)
    val_label_counts = np.zeros(2, dtype=np.int64)

    for category, files in files_by_class.items():
        train_category_dir = train_raw_dir / category
        val_category_dir = val_raw_dir / category

        train_category_dir.mkdir(parents=True, exist_ok=True)
        val_category_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\nProcessing training category={category}, "
            f"files={len(files)}"
        )

        for file_path in files:
            print(f"  Processing: {file_path.name}")

            X_file, y_file = preprocess_trace_file(
                file_path=file_path,
                category=category,
                window_size=window_size,
                step_size=step_size,
                max_lines=max_lines,
            )

            num_windows = len(y_file)

            if num_windows == 0:
                print("    No complete windows, skipped.")
                continue

            # Randomly shuffle the window indices.
            indices = rng.permutation(num_windows)

            # 80% train, 20% validation.
            split_index = int(
                num_windows * (1.0 - val_ratio)
            )

            train_indices = indices[:split_index]
            val_indices = indices[split_index:]

            X_train = X_file[train_indices]
            y_train = y_file[train_indices]

            X_val = X_file[val_indices]
            y_val = y_file[val_indices]

            filename = f"{safe_stem(file_path)}.npz"

            np.savez_compressed(
                train_category_dir / filename,
                X=X_train.astype(np.float32),
                y=y_train.astype(np.int64),
            )

            np.savez_compressed(
                val_category_dir / filename,
                X=X_val.astype(np.float32),
                y=y_val.astype(np.int64),
            )

            train_counts = np.bincount(
                y_train,
                minlength=2,
            )

            val_counts = np.bincount(
                y_val,
                minlength=2,
            )

            total_train_windows += len(y_train)
            total_val_windows += len(y_val)

            train_label_counts += train_counts
            val_label_counts += val_counts

            print(
                f"    Train: {X_train.shape}, "
                f"labels={train_counts}"
            )

            print(
                f"    Val:   {X_val.shape}, "
                f"labels={val_counts}"
            )

            del X_file
            del y_file
            del X_train
            del y_train
            del X_val
            del y_val

    print("\nFinished train-validation split")
    print(f"Train windows: {total_train_windows}")
    print(f"Train labels:  {train_label_counts}")
    print(f"Val windows:   {total_val_windows}")
    print(f"Val labels:    {val_label_counts}")


def collect_all_files_by_class(
    base_dir: str | Path,
    categories: list[str],
    ) -> dict[str, list[Path]]:
    """
    Collect all .log files under each category directory.
    """

    base_dir = Path(base_dir)

    files_by_class = {}

    for category in categories:
        category_dir = base_dir / category

        files_by_class[category] = sorted(
            category_dir.glob("*.log")
        )

    return files_by_class


# ============================================================
# Fit time-difference scaler using training windows only
# ============================================================

def fit_delta_scaler_from_saved_npz(
    train_raw_dir: str | Path,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit mean and std for the two time-difference features.

    Only training windows are used.

    Transformation:
        original delta
        -> max(delta, 0)
        -> log1p(delta)
        -> calculate training mean and std

    Returns:
        mean shape: (1, 2, 1)
        std shape:  (1, 2, 1)
    """

    train_raw_dir = Path(train_raw_dir)

    npz_paths = sorted(
        train_raw_dir.glob("*/*.npz")
    )

    if not npz_paths:
        raise RuntimeError(
            f"No training NPZ files found under "
            f"{train_raw_dir}"
        )

    count = 0

    value_sum = np.zeros(
        2,
        dtype=np.float64,
    )

    squared_value_sum = np.zeros(
        2,
        dtype=np.float64,
    )

    for npz_path in npz_paths:
        with np.load(npz_path) as data:
            X = data["X"]

            if (
                X.ndim != 3
                or X.shape[1] != NUM_MESSAGE_FEATURES
            ):
                raise ValueError(
                    f"Unexpected X shape in {npz_path}: "
                    f"{X.shape}"
                )

            # Shape:
            # (num_windows, 2, window_size)
            delta = X[
                :,
                DELTA_FEATURE_INDICES,
                :,
            ].astype(
                np.float64,
                copy=False,
            )

        delta = np.maximum(
            delta,
            0.0,
        )

        delta_log = np.log1p(delta)

        # Convert:
        #
        # (num_windows, 2, window_size)
        #
        # into:
        #
        # (2, num_windows * window_size)
        #
        # This keeps the two delta features separate.
        values = (
            delta_log
            .transpose(1, 0, 2)
            .reshape(2, -1)
        )

        num_values = values.shape[1]

        count += num_values
        value_sum += values.sum(axis=1)

        squared_value_sum += np.square(
            values
        ).sum(axis=1)

    if count == 0:
        raise RuntimeError(
            "No delta values were found."
        )

    mean_1d = value_sum / count

    variance_1d = (
        squared_value_sum / count
        - np.square(mean_1d)
    )

    # Floating-point rounding can create tiny
    # negative variance values.
    variance_1d = np.maximum(
        variance_1d,
        0.0,
    )

    std_1d = np.sqrt(variance_1d)

    # Avoid division by zero or an extremely small std.
    std_1d = np.where(
        std_1d < 1e-8,
        1.0,
        std_1d,
    )

    delta_mean = mean_1d.reshape(1, 2, 1)
    delta_std = std_1d.reshape(1, 2, 1)

    print()
    print("Delta scaler fitted using training windows only")
    print(f"Mean: {mean_1d}")
    print(f"Std:  {std_1d}")
    print(f"Values per delta feature: {count}")

    return (
        delta_mean.astype(np.float32),
        delta_std.astype(np.float32),
    )


# ============================================================
# Normalize one saved split
# ============================================================

def normalize_saved_npz(
    input_split_dir: str | Path,
    output_split_dir: str | Path,
    delta_mean: np.ndarray,
    delta_std: np.ndarray,
) -> None:
    """
    Normalize delta features using the mean and std
    fitted from training windows.

    The same training statistics must be used for:
        train
        validation
        test
    """

    input_split_dir = Path(input_split_dir)
    output_split_dir = Path(output_split_dir)

    output_split_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    npz_paths = sorted(
        input_split_dir.glob("*/*.npz")
    )

    if not npz_paths:
        raise RuntimeError(
            f"No NPZ files found under "
            f"{input_split_dir}"
        )

    total_windows = 0
    label_counts = np.zeros(2, dtype=np.int64)

    for npz_path in npz_paths:
        category = npz_path.parent.name

        category_output_dir = (
            output_split_dir / category
        )

        category_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            category_output_dir / npz_path.name
        )

        with np.load(npz_path) as data:
            # copy=True because this array will be modified.
            X = data["X"].astype(
                np.float32,
                copy=True,
            )

            y = data["y"].astype(
                np.int64,
                copy=False,
            )

        if (
            X.ndim != 3
            or X.shape[1] != NUM_MESSAGE_FEATURES
        ):
            raise ValueError(
                f"Unexpected X shape in {npz_path}: "
                f"{X.shape}"
            )

        delta = X[
            :,
            DELTA_FEATURE_INDICES,
            :,
        ]

        delta = np.maximum(
            delta,
            0.0,
        )

        delta_log = np.log1p(delta)

        X[
            :,
            DELTA_FEATURE_INDICES,
            :,
        ] = (
            delta_log - delta_mean
        ) / delta_std

        if not np.isfinite(X).all():
            raise ValueError(
                f"NaN or infinity found after "
                f"normalization: {npz_path}"
            )

        # Overwrite existing output so that stale
        # normalized files cannot remain.
        np.savez_compressed(
            output_path,
            X=X,
            y=y,
        )

        current_label_counts = np.bincount(
            y,
            minlength=2,
        )

        total_windows += len(y)
        label_counts += current_label_counts

        print(
            f"Saved normalized: {output_path} | "
            f"X={X.shape}, "
            f"labels={current_label_counts}"
        )

        del X
        del y

    print()
    print(
        f"Finished normalization for "
        f"{input_split_dir.name}: "
        f"windows={total_windows}, "
        f"labels={label_counts}"
    )


# ============================================================
# Main preprocessing workflow
# ============================================================

raw_dir = Path(
    "/local/s3446778/thesis-data/raw"
)

# Complete original training set
train_data_dir = (
    raw_dir
    / "CAN_train"
    / "CAN"
)

# Official test set
test_data_dir = (
    raw_dir
    / "CAN_test"
    / "CAN"
)


# Use a completely new output directory.
# Do not mix it with old file-level split or 73-feature outputs.
output_dir = Path(
    "/local/s3446778/thesis-data/"
    "processed"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


categories = [
    "advanced",
    "benign",
    "dos",
    "ethernet",
    "fuzzing",
    "replay",
    "spoofing",
    "uds",
    "v_mode",
]


# Collect all files from the complete training set.
train_files_by_class = collect_all_files_by_class(
    base_dir=train_data_dir,
    categories=categories,
)


# Collect files from the official test set.
test_files_by_class = collect_all_files_by_class(
    base_dir=test_data_dir,
    categories=categories,
)


print()
print("File counts")
print("=" * 60)

for category in categories:
    print(
        f"{category:10s} | "
        f"train={len(train_files_by_class[category]):2d} | "
        f"test={len(test_files_by_class[category]):2d}"
    )

print("=" * 60)


# Each training log is windowed and then independently
# split into 80% train and 20% validation.
preprocess_and_split_train_files(
    files_by_class=train_files_by_class,
    output_dir=output_dir,
    val_ratio=0.2,
    random_seed=42,
    window_size=64,
    step_size=64,
    max_lines=None,
)


# Window every file in the official test set.
preprocess_and_save_test_files(
    files_by_class=test_files_by_class,
    output_dir=output_dir,
    window_size=64,
    step_size=64,
    max_lines=None,
)


# Calculate delta mean and std from train_raw only.
# Validation and test must not be used to calculate
# preprocessing statistics.
delta_mean, delta_std = (
    fit_delta_scaler_from_saved_npz(
        output_dir / "train_raw"
    )
)


np.save(
    output_dir / "delta_mean.npy",
    delta_mean,
)

np.save(
    output_dir / "delta_std.npy",
    delta_std,
)


# Normalize train, validation and test using the SAME
# mean and std calculated from train_raw.
normalize_saved_npz(
    input_split_dir=output_dir / "train_raw",
    output_split_dir=output_dir / "train",
    delta_mean=delta_mean,
    delta_std=delta_std,
)


normalize_saved_npz(
    input_split_dir=output_dir / "val_raw",
    output_split_dir=output_dir / "val",
    delta_mean=delta_mean,
    delta_std=delta_std,
)


normalize_saved_npz(
    input_split_dir=output_dir / "test_raw",
    output_split_dir=output_dir / "test",
    delta_mean=delta_mean,
    delta_std=delta_std,
)
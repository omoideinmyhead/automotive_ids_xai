import numpy as np
import pandas as pd
from pathlib import Path
from parser import parse_can_log
from feature_engineering import build_windows
import random


def preprocess_trace_file(
    file_path: Path,
    category: str,
    window_size: int = 64,
    step_size: int = 64,
    max_lines: int | None = None
) -> tuple[np.ndarray, np.ndarray]:

    df = parse_can_log(file_path, max_lines=max_lines)

    if df.empty:
        return np.empty((0, 82, window_size)), np.empty((0,), dtype=np.int64)

    df["category"] = category

    X_windows, y_windows = build_windows(
        df,
        window_size=window_size,
        step_size=step_size
    )

    return X_windows, y_windows


def preprocess_train_with_message_level_split(
    train_files_by_class: dict[str, list[Path]],
    output_dir: str | Path,
    val_ratio: float = 0.2,
    window_size: int = 64,
    step_size: int = 64,
    max_lines: int | None = None
):
    output_dir = Path(output_dir)

    train_raw_dir = output_dir / "train_raw"
    val_raw_dir = output_dir / "val_raw"

    for category, files in train_files_by_class.items():
        print(f"\nProcessing class={category}, files={len(files)}")

        X_train_list = []
        y_train_list = []
        X_val_list = []
        y_val_list = []

        for file_path in files:
            print(f"  Parsing and splitting trace: {file_path.name}")

            df = parse_can_log(file_path, max_lines=max_lines)

            if df.empty:
                print("    Empty, skipped.")
                continue

            df["category"] = category
            df = df.sort_values("timestamp").reset_index(drop=True)

            n_total = len(df)
            n_train = int(n_total * (1 - val_ratio))

            df_train = df.iloc[:n_train].copy()
            df_val = df.iloc[n_train:].copy()

            X_train_file, y_train_file = build_windows(
                df_train,
                window_size=window_size,
                step_size=step_size
            )

            X_val_file, y_val_file = build_windows(
                df_val,
                window_size=window_size,
                step_size=step_size
            )

            if len(X_train_file) > 0:
                X_train_list.append(X_train_file)
                y_train_list.append(y_train_file)

            if len(X_val_file) > 0:
                X_val_list.append(X_val_file)
                y_val_list.append(y_val_file)

            print(
                f"    trace train={X_train_file.shape}, "
                f"val={X_val_file.shape}, "
                f"train_labels={np.bincount(y_train_file, minlength=2)}, "
                f"val_labels={np.bincount(y_val_file, minlength=2)}"
            )

            del df, df_train, df_val
            del X_train_file, y_train_file
            del X_val_file, y_val_file

        if not X_train_list or not X_val_list:
            print(f"  No train/val windows for class={category}")
            continue

        X_train = np.concatenate(X_train_list, axis=0)
        y_train = np.concatenate(y_train_list, axis=0)

        X_val = np.concatenate(X_val_list, axis=0)
        y_val = np.concatenate(y_val_list, axis=0)

        train_class_dir = train_raw_dir / category
        val_class_dir = val_raw_dir / category

        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            train_class_dir / f"{category}_train_raw.npz",
            X=X_train.astype(np.float32),
            y=y_train.astype(np.int64)
        )

        np.savez_compressed(
            val_class_dir / f"{category}_val_raw.npz",
            X=X_val.astype(np.float32),
            y=y_val.astype(np.int64)
        )

        print(
            f"  Saved {category}: "
            f"train={X_train.shape}, val={X_val.shape}, "
            f"train_labels={np.bincount(y_train, minlength=2)}, "
            f"val_labels={np.bincount(y_val, minlength=2)}"
        )

        del X_train, y_train, X_val, y_val
        del X_train_list, y_train_list
        del X_val_list, y_val_list


def safe_stem(file_path: Path) -> str:
    return file_path.stem.replace("/", "_").replace(" ", "_")

def preprocess_and_save_file_list_by_class(
    files_by_class: dict[str, list[Path]],
    split_name: str,
    output_dir: str | Path,
    window_size: int = 64,
    step_size: int = 64,
    max_lines: int | None = None
):
    """
    Process each trace file and save immediately.

    Output structure:
        processed/
            train/
                benign/
                    xxx.npz
                dos/
                    xxx.npz
            val/
            test/
    """

    output_dir = Path(output_dir)
    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    total_windows = 0
    label_counts = np.array([0, 0], dtype=np.int64)

    for category, files in files_by_class.items():
        category_dir = split_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing split={split_name}, category={category}, files={len(files)}")

        for file_path in files:
            output_path = category_dir / f"{safe_stem(file_path)}.npz"

            # 如果已经处理过，就跳过，避免崩了以后重跑全部
            if output_path.exists():
                print(f"  Skip existing: {output_path.name}")
                continue

            print(f"  Processing: {file_path.name}")

            X_file, y_file = preprocess_trace_file(
                file_path=file_path,
                category=category,
                window_size=window_size,
                step_size=step_size,
                max_lines=max_lines
            )

            if len(X_file) == 0:
                print("    Empty, skipped.")
                continue

            np.savez_compressed(
                output_path,
                X=X_file.astype(np.float32),
                y=y_file.astype(np.int64)
            )

            total_windows += len(y_file)
            label_counts += np.bincount(y_file, minlength=2)

            print(
                f"    Saved: {output_path} | "
                f"X={X_file.shape}, y={y_file.shape}, labels={np.bincount(y_file, minlength=2)}"
            )

            del X_file, y_file

    print(f"\nFinished {split_name}: total_windows={total_windows}, labels={label_counts}")


def collect_all_files_by_class(
    base_dir: str | Path,
    categories: list[str]
):
    base_dir = Path(base_dir)
    files_by_class = {}

    for category in categories:
        files_by_class[category] = sorted((base_dir / category).glob("*.log"))

    return files_by_class


output_dir = Path("/local/s3446778/thesis-data/processed")
output_dir.mkdir(exist_ok=True)

categories = [
    "advanced",
    "benign",
    "dos",
    "ethernet",
    "fuzzing",
    "replay",
    "spoofing",
    "uds",
    "v_mode"
]

train_files_by_class = collect_all_files_by_class(
    base_dir="/local/s3446778/thesis-data/raw/CAN_train",
    categories=categories
)

preprocess_train_with_message_level_split(
    train_files_by_class=train_files_by_class,
    output_dir=output_dir,
    val_ratio=0.2,
    window_size=64,
    step_size=64,
    max_lines=None
)

test_files_by_class = collect_all_files_by_class(
    base_dir="/local/s3446778/thesis-data/raw/CAN_test/CAN",
    categories=categories
)

preprocess_and_save_file_list_by_class(
    files_by_class=test_files_by_class,
    split_name="test_raw",
    output_dir=output_dir,
    window_size=64,
    step_size=64,
    max_lines=None
)


def fit_delta_scaler_from_saved_npz(
    train_raw_dir: str | Path
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate mean and std of log1p-transformed delta features
    using only the raw training split.

    Returns:
        mean: shape (1, 2, 1)
        std:  shape (1, 2, 1)
    """
    train_raw_dir = Path(train_raw_dir)

    values = []

    npz_paths = sorted(train_raw_dir.glob("*/*.npz"))

    for npz_path in npz_paths:
        with np.load(npz_path, allow_pickle=False) as data:
            X = data["X"]

            if X.ndim != 3 or X.shape[1] <= 81:
                raise ValueError(
                    f"Unexpected X shape in {npz_path}: {X.shape}"
                )

            delta = X[:, [80, 81], :].astype(np.float64, copy=False)

            delta = np.maximum(delta, 0.0)
            delta_log = np.log1p(delta)

            # (windows, 2, time)
            # -> (2, windows, time)
            # -> (2, all_values)
            delta_flat = (delta_log.transpose(1, 0, 2).reshape(2, -1))

            values.append(delta_flat)

    values = np.concatenate(values, axis=1)

    mean = values.mean(axis=1, dtype=np.float64).reshape(1, 2, 1)

    std = values.std(axis=1, dtype=np.float64).reshape(1, 2, 1)

    std = np.where(std < 1e-8, 1.0, std)

    return mean.astype(np.float32), std.astype(np.float32)


delta_mean, delta_std = fit_delta_scaler_from_saved_npz(
    output_dir / "train_raw"
)

np.save(output_dir / "delta_mean.npy", delta_mean)
np.save(output_dir / "delta_std.npy", delta_std)


def normalize_saved_npz(
    input_split_dir: str | Path,
    output_split_dir: str | Path,
    delta_mean: np.ndarray,
    delta_std: np.ndarray
):
    input_split_dir = Path(input_split_dir)
    output_split_dir = Path(output_split_dir)
    output_split_dir.mkdir(parents=True, exist_ok=True)

    for npz_path in input_split_dir.glob("*/*.npz"):
        category = npz_path.parent.name
        category_out_dir = output_split_dir / category
        category_out_dir.mkdir(parents=True, exist_ok=True)

        output_path = category_out_dir / npz_path.name

        if output_path.exists():
            print(f"Skip existing normalized: {output_path.name}")
            continue

        data = np.load(npz_path)
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

        delta = X[:, [80, 81], :]
        delta = np.maximum(delta, 0)
        delta_log = np.log1p(delta)

        X[:, [80, 81], :] = (delta_log - delta_mean) / delta_std

        np.savez_compressed(output_path, X=X, y=y)

        print(f"Saved normalized: {output_path}")


normalize_saved_npz(
    input_split_dir=output_dir / "train_raw",
    output_split_dir=output_dir / "train",
    delta_mean=delta_mean,
    delta_std=delta_std
)

normalize_saved_npz(
    input_split_dir=output_dir / "val_raw",
    output_split_dir=output_dir / "val",
    delta_mean=delta_mean,
    delta_std=delta_std
)

normalize_saved_npz(
    input_split_dir=output_dir / "test_raw",
    output_split_dir=output_dir / "test",
    delta_mean=delta_mean,
    delta_std=delta_std
)
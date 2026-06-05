import numpy as np
from pathlib import Path
from parser import parse_can_log
from feature_engineering import build_train_ready_windows
import random

def split_trace_files_by_class(
    train_base_dir: str | Path,
    categories: list[str],
    val_ratio: float = 0.2,
    seed: int = 42
):
    train_base_dir = Path(train_base_dir)
    rng = random.Random(seed)

    train_files_by_class = {}
    val_files_by_class = {}

    for category in categories:
        folder = train_base_dir / category
        files = sorted(folder.glob("*.log"))

        rng.shuffle(files)

        n_total = len(files)
        n_val = max(1, int(n_total * val_ratio)) if n_total > 1 else 0

        val_files = files[:n_val]
        train_files = files[n_val:]

        train_files_by_class[category] = train_files
        val_files_by_class[category] = val_files

        print(
            f"{category}: total={n_total}, "
            f"train={len(train_files)}, val={len(val_files)}"
        )

    return train_files_by_class, val_files_by_class


def preprocess_trace_file(
    file_path: Path,
    category: str,
    window_size: int = 64,
    step_size: int = 64,
    max_lines: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    One trace file -> X_windows, y_windows
    """

    df = parse_can_log(file_path, max_lines=max_lines)

    if df.empty:
        return np.empty((0, 73, window_size)), np.empty((0,), dtype=np.int64)

    df["category"] = category

    X_windows, y_windows = build_train_ready_windows(
        df,
        window_size=window_size,
        step_size=step_size
    )

    return X_windows, y_windows


attack_categories = [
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

train_files_by_class, val_files_by_class = split_trace_files_by_class(
    train_base_dir="CAN_train/CAN",
    categories=attack_categories,
    val_ratio=0.2,
    seed=42
)

for category in attack_categories:
    print("\n", category)
    print("TRAIN:")
    for f in train_files_by_class[category]:
        print(" ", f.name)

    print("VAL:")
    for f in val_files_by_class[category]:
        print(" ", f.name)


def safe_stem(file_path: Path) -> str:
    return file_path.stem.replace("/", "_").replace(" ", "_")

def preprocess_and_save_file_list_by_class(
    files_by_class: dict[str, list[Path]],
    split_name: str,
    output_base_dir: str | Path,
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

    output_base_dir = Path(output_base_dir)
    split_dir = output_base_dir / split_name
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


output_dir = Path("processed")
output_dir.mkdir(exist_ok=True)


preprocess_and_save_file_list_by_class(
    train_files_by_class,
    split_name="train_raw",
    output_base_dir=output_dir,
    window_size=64,
    step_size=64,
    max_lines=None
)

preprocess_and_save_file_list_by_class(
    val_files_by_class,
    split_name="val_raw",
    output_base_dir=output_dir,
    window_size=64,
    step_size=64,
    max_lines=None
)

test_files_by_class = collect_all_files_by_class(
    base_dir="CAN_test/CAN",
    categories=attack_categories
)

preprocess_and_save_file_list_by_class(
    test_files_by_class,
    split_name="test_raw",
    output_base_dir=output_dir,
    window_size=64,
    step_size=64,
    max_lines=None
)


def fit_delta_scaler_from_saved_npz(train_raw_dir: str | Path):
    train_raw_dir = Path(train_raw_dir)

    values = []

    for npz_path in train_raw_dir.glob("*/*.npz"):
        data = np.load(npz_path)
        X = data["X"]

        delta = X[:, [71, 72], :]
        delta = np.maximum(delta, 0)
        delta_log = np.log1p(delta)

        values.append(delta_log.reshape(2, -1))

    values = np.concatenate(values, axis=1)

    mean = values.mean(axis=1).reshape(1, 2, 1)
    std = values.std(axis=1).reshape(1, 2, 1)

    std = np.where(std == 0, 1.0, std)

    return mean.astype(np.float32), std.astype(np.float32)


delta_mean, delta_std = fit_delta_scaler_from_saved_npz(
    output_dir / "train_raw"
)

np.save(output_dir / "delta_mean.npy", delta_mean)
np.save(output_dir / "delta_std.npy", delta_std)


def normalize_saved_npz_split(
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

        delta = X[:, [71, 72], :]
        delta = np.maximum(delta, 0)
        delta_log = np.log1p(delta)

        X[:, [71, 72], :] = (delta_log - delta_mean) / delta_std

        np.savez_compressed(output_path, X=X, y=y)

        print(f"Saved normalized: {output_path}")


normalize_saved_npz_split(
    input_split_dir=output_dir / "train_raw",
    output_split_dir=output_dir / "train",
    delta_mean=delta_mean,
    delta_std=delta_std
)

normalize_saved_npz_split(
    input_split_dir=output_dir / "val_raw",
    output_split_dir=output_dir / "val",
    delta_mean=delta_mean,
    delta_std=delta_std
)

normalize_saved_npz_split(
    input_split_dir=output_dir / "test_raw",
    output_split_dir=output_dir / "test",
    delta_mean=delta_mean,
    delta_std=delta_std
)
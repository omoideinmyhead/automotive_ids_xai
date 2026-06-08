import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from parser import parse_can_log


def count_t_per_window_in_file(
    file_path: Path,
    window_size: int = 64,
    step_size: int = 64,
):
    """
    Count number of T messages in each window of one log file.

    Returns:
        t_counts: list[int]
            Number of T messages in each window.
    """

    df = parse_can_log(file_path)

    if df.empty:
        return []

    df = df.sort_values("timestamp").reset_index(drop=True)

    # R -> 0, T -> 1
    message_labels = (df["label"] == "T").astype(int).to_numpy()

    t_counts = []

    num_messages = len(message_labels)

    for start in range(0, num_messages - window_size + 1, step_size):
        end = start + window_size

        t_count = int(message_labels[start:end].sum())
        t_counts.append(t_count)

    return t_counts


def collect_log_files(base_dir: Path):
    """
    Collect all .log files under category folders.
    Example:
        CAN_train/CAN/benign/*.log
        CAN_train/CAN/dos/*.log
    """
    return sorted(base_dir.glob("*/*.log"))


def summarize_counts(all_counts):
    all_counts = np.array(all_counts, dtype=np.int64)

    total_windows = len(all_counts)
    benign_windows = int((all_counts == 0).sum())
    attack_windows = int((all_counts > 0).sum())

    print("\nOverall summary")
    print("=" * 60)
    print(f"Total windows:  {total_windows}")
    print(f"Benign windows: {benign_windows}")
    print(f"Attack windows: {attack_windows}")

    if total_windows > 0:
        print(f"Attack window ratio: {attack_windows / total_windows:.4f}")

    if attack_windows > 0:
        attack_counts = all_counts[all_counts > 0]

        print("\nAttack-window T-count statistics")
        print("=" * 60)
        print(f"Min T count:    {attack_counts.min()}")
        print(f"Max T count:    {attack_counts.max()}")
        print(f"Mean T count:   {attack_counts.mean():.2f}")
        print(f"Median T count: {np.median(attack_counts):.2f}")

        for q in [0.25, 0.5, 0.75, 0.9, 0.95]:
            print(f"Quantile {q:.2f}: {np.quantile(attack_counts, q):.2f}")

        print("\nAttack windows by T-count range")
        print("=" * 60)

        ranges = [
            ("1", attack_counts == 1),
            ("2-5", (attack_counts >= 2) & (attack_counts <= 5)),
            ("6-10", (attack_counts >= 6) & (attack_counts <= 10)),
            ("11-20", (attack_counts >= 11) & (attack_counts <= 20)),
            ("21-40", (attack_counts >= 21) & (attack_counts <= 40)),
            ("41-64", (attack_counts >= 41) & (attack_counts <= 64)),
        ]

        for name, mask in ranges:
            count = int(mask.sum())
            ratio = count / attack_windows
            print(f"{name:>5}: {count:>8} windows  ({ratio:.4f})")

        print("\nExact T-count distribution for attack windows")
        print("=" * 60)
        counter = Counter(attack_counts.tolist())

        for t_count in sorted(counter):
            count = counter[t_count]
            ratio = count / attack_windows
            print(f"T_count={t_count:>2}: {count:>8} windows  ({ratio:.4f})")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base_dir", type=str, required=True)
    parser.add_argument("--window_size", type=int, default=64)
    parser.add_argument("--step_size", type=int, default=64)
    parser.add_argument("--output_csv", type=str, default=None)

    args = parser.parse_args()

    base_dir = Path(args.base_dir)

    log_files = collect_log_files(base_dir)

    if len(log_files) == 0:
        raise FileNotFoundError(f"No .log files found under {base_dir}")

    print(f"Base dir: {base_dir}")
    print(f"Number of log files: {len(log_files)}")
    print(f"Window size: {args.window_size}")
    print(f"Step size: {args.step_size}")

    all_rows = []
    all_counts = []

    category_counts = defaultdict(list)

    for file_path in log_files:
        category = file_path.parent.name

        print(f"Processing: category={category}, file={file_path.name}")

        t_counts = count_t_per_window_in_file(
            file_path=file_path,
            window_size=args.window_size,
            step_size=args.step_size,
        )

        all_counts.extend(t_counts)
        category_counts[category].extend(t_counts)

        for window_idx, t_count in enumerate(t_counts):
            all_rows.append(
                {
                    "category": category,
                    "file": file_path.name,
                    "window_idx": window_idx,
                    "t_count": t_count,
                    "window_label": int(t_count > 0),
                }
            )

    summarize_counts(all_counts)

    print("\nPer-category summary")
    print("=" * 60)

    for category, counts in sorted(category_counts.items()):
        counts = np.array(counts, dtype=np.int64)

        total = len(counts)
        attack = int((counts > 0).sum())
        benign = int((counts == 0).sum())

        print(
            f"{category:>10}: "
            f"total={total:>8}, benign={benign:>8}, attack={attack:>8}, "
            f"attack_ratio={attack / total if total > 0 else 0:.4f}"
        )

        if attack > 0:
            attack_counts = counts[counts > 0]
            print(
                f"{'':>10}  "
                f"T_count mean={attack_counts.mean():.2f}, "
                f"median={np.median(attack_counts):.2f}, "
                f"min={attack_counts.min()}, "
                f"max={attack_counts.max()}"
            )

    if args.output_csv is not None:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df_out = pd.DataFrame(all_rows)
        df_out.to_csv(output_path, index=False)

        print(f"\nSaved window T-count details to: {output_path}")


if __name__ == "__main__":
    main()
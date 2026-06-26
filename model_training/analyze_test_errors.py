import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def safe_div(numerator, denominator):
    if denominator == 0:
        return None
    return float(numerator / denominator)


def calculate_metrics(labels, probabilities, threshold):
    predictions = probabilities >= threshold

    positives = labels == 1
    negatives = labels == 0

    tp = int(np.sum(predictions & positives))
    fp = int(np.sum(predictions & negatives))
    fn = int(np.sum((~predictions) & positives))
    tn = int(np.sum((~predictions) & negatives))

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    if precision is None or recall is None:
        attack_f1 = None
    elif precision + recall == 0:
        attack_f1 = 0.0
    else:
        attack_f1 = 2 * precision * recall / (precision + recall)

    return {
        "num_samples": int(len(labels)),
        "num_benign": int(np.sum(negatives)),
        "num_attack": int(np.sum(positives)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "attack_precision": precision,
        "attack_recall": recall,
        "attack_f1": attack_f1,
        "fpr": safe_div(fp, fp + tn),
        "fnr": safe_div(fn, fn + tp),
    }


def probability_summary(values):
    values = np.asarray(values)

    if len(values) == 0:
        return {"count": 0}

    quantiles = np.quantile(
        values,
        [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
    )

    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "q01": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "q10": float(quantiles[2]),
        "q25": float(quantiles[3]),
        "median": float(quantiles[4]),
        "q75": float(quantiles[5]),
        "q90": float(quantiles[6]),
        "q95": float(quantiles[7]),
        "q99": float(quantiles[8]),
        "max": float(np.max(values)),
    }


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: "" if value is None else value
                    for key, value in row.items()
                }
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test_npy",
        required=True,
    )
    parser.add_argument(
        "--predictions",
        required=True,
    )
    parser.add_argument(
        "--threshold",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--output_dir",
        required=True,
    )

    args = parser.parse_args()

    test_root = Path(args.test_npy)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_data = np.load(
        args.predictions,
        allow_pickle=False,
    )

    probabilities = (
        prediction_data["probabilities"]
        .astype(np.float32)
        .reshape(-1)
    )
    labels = (
        prediction_data["labels"]
        .astype(np.int64)
        .reshape(-1)
    )

    if len(probabilities) != len(labels):
        raise RuntimeError(
            "Probability/label length mismatch: "
            f"{len(probabilities)} vs {len(labels)}"
        )

    x_files = sorted(test_root.rglob("*_X.npy"))

    if not x_files:
        raise FileNotFoundError(
            f"No *_X.npy files found under {test_root}"
        )

    per_log_rows = []

    category_counts = defaultdict(
        lambda: {
            "num_samples": 0,
            "num_benign": 0,
            "num_attack": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }
    )

    category_attack_probabilities = defaultdict(list)
    category_benign_probabilities = defaultdict(list)

    offset = 0

    for x_path in x_files:
        prefix = x_path.name.removesuffix("_X.npy")
        y_path = x_path.with_name(f"{prefix}_y.npy")

        if not y_path.exists():
            raise FileNotFoundError(
                f"Missing label file: {y_path}"
            )

        y_file = np.load(
            y_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        file_length = len(y_file)
        end = offset + file_length

        if end > len(labels):
            raise RuntimeError(
                f"Prediction data ended before {x_path}"
            )

        file_probabilities = probabilities[offset:end]
        file_labels = labels[offset:end]

        expected_labels = np.asarray(
            y_file,
            dtype=np.int64,
        )

        if not np.array_equal(
            file_labels,
            expected_labels,
        ):
            raise RuntimeError(
                "Prediction ordering does not match dataset "
                f"ordering at: {x_path}"
            )

        relative_path = x_path.relative_to(test_root)
        category = relative_path.parts[0]

        metrics = calculate_metrics(
            file_labels,
            file_probabilities,
            args.threshold,
        )

        per_log_rows.append(
            {
                "category": category,
                "log": str(
                    relative_path.with_name(prefix)
                ),
                **metrics,
                "attack_probability_mean": (
                    float(
                        np.mean(
                            file_probabilities[
                                file_labels == 1
                            ]
                        )
                    )
                    if np.any(file_labels == 1)
                    else None
                ),
                "attack_probability_median": (
                    float(
                        np.median(
                            file_probabilities[
                                file_labels == 1
                            ]
                        )
                    )
                    if np.any(file_labels == 1)
                    else None
                ),
            }
        )

        for key in category_counts[category]:
            category_counts[category][key] += metrics[key]

        attack_mask = file_labels == 1
        benign_mask = file_labels == 0

        if np.any(attack_mask):
            category_attack_probabilities[category].append(
                file_probabilities[attack_mask]
            )

        if np.any(benign_mask):
            category_benign_probabilities[category].append(
                file_probabilities[benign_mask]
            )

        offset = end

    if offset != len(labels):
        raise RuntimeError(
            f"Only mapped {offset} of {len(labels)} predictions"
        )

    total_fn = sum(
        values["fn"]
        for values in category_counts.values()
    )

    per_category_rows = []

    for category, counts in category_counts.items():
        attack_precision = safe_div(
            counts["tp"],
            counts["tp"] + counts["fp"],
        )
        attack_recall = safe_div(
            counts["tp"],
            counts["tp"] + counts["fn"],
        )

        if (
            attack_precision is None
            or attack_recall is None
        ):
            attack_f1 = None
        elif attack_precision + attack_recall == 0:
            attack_f1 = 0.0
        else:
            attack_f1 = (
                2
                * attack_precision
                * attack_recall
                / (attack_precision + attack_recall)
            )

        attack_arrays = category_attack_probabilities[
            category
        ]

        if attack_arrays:
            attack_probabilities = np.concatenate(
                attack_arrays
            )
            attack_summary = probability_summary(
                attack_probabilities
            )
        else:
            attack_summary = {"count": 0}

        per_category_rows.append(
            {
                "category": category,
                **counts,
                "attack_precision": attack_precision,
                "attack_recall": attack_recall,
                "attack_f1": attack_f1,
                "fpr": safe_div(
                    counts["fp"],
                    counts["fp"] + counts["tn"],
                ),
                "fnr": safe_div(
                    counts["fn"],
                    counts["fn"] + counts["tp"],
                ),
                "fn_share_of_all_test_fn": safe_div(
                    counts["fn"],
                    total_fn,
                ),
                "attack_probability_mean": (
                    attack_summary.get("mean")
                ),
                "attack_probability_q10": (
                    attack_summary.get("q10")
                ),
                "attack_probability_q25": (
                    attack_summary.get("q25")
                ),
                "attack_probability_median": (
                    attack_summary.get("median")
                ),
                "attack_probability_q75": (
                    attack_summary.get("q75")
                ),
                "attack_probability_q90": (
                    attack_summary.get("q90")
                ),
            }
        )

    # 类别表按 FN 数量从大到小排列。
    per_category_rows.sort(
        key=lambda row: row["fn"],
        reverse=True,
    )

    cumulative_fn = 0

    for row in per_category_rows:
        cumulative_fn += row["fn"]
        row["cumulative_fn_share"] = safe_div(
            cumulative_fn,
            total_fn,
        )

    # Log 表按 FN 数量从大到小排列。
    per_log_rows_by_fn = sorted(
        per_log_rows,
        key=lambda row: row["fn"],
        reverse=True,
    )

    # 只保留真正含攻击窗口的日志，按 recall 从低到高排列。
    attack_log_rows_by_recall = sorted(
        (
            row
            for row in per_log_rows
            if row["num_attack"] > 0
        ),
        key=lambda row: (
            row["attack_recall"],
            -row["num_attack"],
        ),
    )

    write_csv(
        output_dir / "per_category_metrics.csv",
        per_category_rows,
    )
    write_csv(
        output_dir / "per_log_metrics_by_fn.csv",
        per_log_rows_by_fn,
    )
    write_csv(
        output_dir / "attack_logs_by_recall.csv",
        attack_log_rows_by_recall,
    )

    benign_probabilities = probabilities[labels == 0]
    attack_probabilities = probabilities[labels == 1]

    distribution_summary = {
        "threshold": args.threshold,
        "benign": probability_summary(
            benign_probabilities
        ),
        "attack": probability_summary(
            attack_probabilities
        ),
    }

    with (
        output_dir / "probability_summary.json"
    ).open("w") as file:
        json.dump(
            distribution_summary,
            file,
            indent=2,
        )

    # Benign 和 attack 概率分布。
    plt.figure(figsize=(9, 6))
    plt.hist(
        benign_probabilities,
        bins=100,
        density=True,
        alpha=0.5,
        label="Benign",
    )
    plt.hist(
        attack_probabilities,
        bins=100,
        density=True,
        alpha=0.5,
        label="Attack",
    )
    plt.axvline(
        args.threshold,
        linestyle="--",
        label=f"Threshold = {args.threshold:.2f}",
    )
    plt.xlim(0.0, 1.0)
    plt.xlabel("Predicted attack probability")
    plt.ylabel("Density")
    plt.title("Test probability distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / "probability_distribution.png",
        dpi=200,
    )
    plt.close()

    attack_category_rows = [
        row
        for row in per_category_rows
        if row["num_attack"] > 0
    ]

    # 每个类别贡献的 FN 数量。
    plt.figure(figsize=(10, 6))
    plt.bar(
        [row["category"] for row in attack_category_rows],
        [row["fn"] for row in attack_category_rows],
    )
    plt.xlabel("Attack category")
    plt.ylabel("False negatives")
    plt.title("False negatives by attack category")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(
        output_dir / "false_negatives_by_category.png",
        dpi=200,
    )
    plt.close()

    # 每个攻击类别的 recall。
    recall_rows = sorted(
        attack_category_rows,
        key=lambda row: row["attack_recall"],
    )

    plt.figure(figsize=(10, 6))
    plt.bar(
        [row["category"] for row in recall_rows],
        [row["attack_recall"] for row in recall_rows],
    )
    plt.ylim(0.0, 1.0)
    plt.xlabel("Attack category")
    plt.ylabel("Attack recall")
    plt.title("Recall by attack category")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(
        output_dir / "recall_by_category.png",
        dpi=200,
    )
    plt.close()

    print("\nAttack categories ranked by FN contribution")
    print("=" * 90)

    for row in attack_category_rows:
        print(
            f"{row['category']:12s} "
            f"attacks={row['num_attack']:7d} "
            f"TP={row['tp']:7d} "
            f"FN={row['fn']:7d} "
            f"recall={row['attack_recall']:.4f} "
            f"FN share={row['fn_share_of_all_test_fn']:.2%}"
        )

    print("\nWorst attack logs by recall")
    print("=" * 90)

    for row in attack_log_rows_by_recall[:15]:
        print(
            f"recall={row['attack_recall']:.4f} "
            f"FN={row['fn']:6d}/{row['num_attack']:6d} "
            f"{row['log']}"
        )

    print(f"\nAnalysis saved to: {output_dir}")


if __name__ == "__main__":
    main()
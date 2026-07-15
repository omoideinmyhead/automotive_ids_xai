#!/usr/bin/env python3
"""Break down fidelity false negatives (CNN=attack, tree=benign) by category.

Usage:
    python analyze_fidelity_fn.py /path/to/trustee_output_dir
    (expects evaluation_predictions.csv inside; writes fn_breakdown_*.csv there)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(output_dir: Path) -> None:
    df = pd.read_csv(output_dir / "evaluation_predictions.csv")
    df["category"] = df["source"].str.split("/").str[0]

    # Fidelity FN: CNN says attack, tree says benign.
    df["fn_pruned"] = (df["cnn_prediction"] == 1) & (df["pruned_tree_prediction"] == 0)
    df["fn_full"] = (df["cnn_prediction"] == 1) & (df["full_tree_prediction"] == 0)

    # ---- per-category breakdown -------------------------------------------
    rows = []
    for category, g in df.groupby("category"):
        n_cnn_attack = int((g["cnn_prediction"] == 1).sum())
        n_fn_pruned = int(g["fn_pruned"].sum())
        n_fn_full = int(g["fn_full"].sum())
        fn_g = g[g["fn_pruned"]]
        rows.append(
            {
                "category": category,
                "n_windows": len(g),
                "n_cnn_attack": n_cnn_attack,
                "n_fn_pruned": n_fn_pruned,
                "pruned_miss_rate": n_fn_pruned / n_cnn_attack if n_cnn_attack else np.nan,
                "n_fn_full": n_fn_full,
                "full_miss_rate": n_fn_full / n_cnn_attack if n_cnn_attack else np.nan,
                # Is the tree missing confident CNN calls or borderline ones?
                "fn_mean_cnn_prob": fn_g["cnn_probability_attack"].mean(),
                "fn_frac_cnn_prob_gt_0.95": (
                    (fn_g["cnn_probability_attack"] > 0.95).mean() if len(fn_g) else np.nan
                ),
                # Ground-truth composition of the FNs: how many are real attacks
                # (tree truly missing signal) vs CNN false positives (tree
                # "accidentally right" vs ground truth).
                "fn_frac_true_attack": fn_g["y_true"].mean() if len(fn_g) else np.nan,
            }
        )

    cat = (
        pd.DataFrame(rows)
        .sort_values("n_fn_pruned", ascending=False)
        .reset_index(drop=True)
    )
    cat.to_csv(output_dir / "fn_breakdown_by_category.csv", index=False)

    total_fn = int(df["fn_pruned"].sum())
    print(f"Total pruned-tree fidelity FN: {total_fn}\n")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("=== Per-category breakdown (sorted by FN count) ===")
        print(cat.round(3).to_string(index=False))

    # ---- per-source breakdown (top files) ---------------------------------
    src = (
        df.groupby("source")
        .agg(
            category=("category", "first"),
            n_windows=("source", "size"),
            n_cnn_attack=("cnn_prediction", "sum"),
            n_fn_pruned=("fn_pruned", "sum"),
        )
        .assign(
            pruned_miss_rate=lambda t: t["n_fn_pruned"] / t["n_cnn_attack"].replace(0, np.nan)
        )
        .sort_values("n_fn_pruned", ascending=False)
        .reset_index()
    )
    src.to_csv(output_dir / "fn_breakdown_by_source.csv", index=False)

    print("\n=== Top-10 source files by FN count ===")
    print(src.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def get_feature_names():
    return (
        [f"can_id_byte_{i}" for i in range(4)]
        + [f"payload_byte_{i}" for i in range(64)]
        + [f"interface_can{i}" for i in range(10)]
        + [
            "protocol",
            "payload_length",
            "delta_same_interface",
            "delta_same_id_interface",
        ]
    )


FEATURE_GROUPS = {
    "can_id_bytes": list(range(0, 4)),
    "payload_bytes": list(range(4, 68)),
    "interface_one_hot": list(range(68, 78)),
    "protocol": [78],
    "payload_length": [79],
    "timing_deltas": [80, 81],
}


def signed_feature_summary(shap_values, feature_names):
    """
    shap_values shape: (N, 82, 64)

    Output:
        one row per feature.

    Important columns:
        mean_shap:
            signed average contribution.
            > 0 pushes toward attack.
            < 0 pushes toward benign.

        mean_abs_shap:
            magnitude of contribution, same idea as global importance.

        signed_over_abs:
            direction consistency score in [-1, 1].
            close to +1: mostly positive attack-pushing.
            close to -1: mostly negative benign-pushing.
            close to 0: mixed directions / cancellation.

        positive_fraction:
            fraction of cells where SHAP > 0.

        negative_fraction:
            fraction of cells where SHAP < 0.
    """
    eps = 1e-12

    mean_shap = shap_values.mean(axis=(0, 2))
    mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2))

    positive_fraction = (shap_values > 0).mean(axis=(0, 2))
    negative_fraction = (shap_values < 0).mean(axis=(0, 2))
    zero_fraction = (shap_values == 0).mean(axis=(0, 2))

    signed_over_abs = mean_shap / (mean_abs_shap + eps)

    # Average positive contribution only over positive cells.
    positive_sum = np.where(shap_values > 0, shap_values, 0.0).sum(axis=(0, 2))
    positive_count = (shap_values > 0).sum(axis=(0, 2))
    mean_positive_shap = positive_sum / np.maximum(positive_count, 1)

    # Average negative contribution only over negative cells.
    negative_sum = np.where(shap_values < 0, shap_values, 0.0).sum(axis=(0, 2))
    negative_count = (shap_values < 0).sum(axis=(0, 2))
    mean_negative_shap = negative_sum / np.maximum(negative_count, 1)

    df = pd.DataFrame(
        {
            "feature_index": np.arange(len(feature_names)),
            "feature_name": feature_names,
            "mean_shap": mean_shap,
            "mean_abs_shap": mean_abs_shap,
            "signed_over_abs": signed_over_abs,
            "positive_fraction": positive_fraction,
            "negative_fraction": negative_fraction,
            "zero_fraction": zero_fraction,
            "mean_positive_shap": mean_positive_shap,
            "mean_negative_shap": mean_negative_shap,
        }
    )

    df["abs_rank"] = df["mean_abs_shap"].rank(
        ascending=False,
        method="min",
    ).astype(int)

    df["attack_push_rank"] = df["mean_shap"].rank(
        ascending=False,
        method="min",
    ).astype(int)

    df["benign_push_rank"] = (-df["mean_shap"]).rank(
        ascending=False,
        method="min",
    ).astype(int)

    return df


def signed_group_summary(shap_values):
    rows = []
    eps = 1e-12

    for group_name, indices in FEATURE_GROUPS.items():
        group_values = shap_values[:, indices, :]

        mean_shap = group_values.mean()
        mean_abs_shap_per_cell = np.abs(group_values).mean()
        signed_over_abs = mean_shap / (mean_abs_shap_per_cell + eps)

        positive_fraction = (group_values > 0).mean()
        negative_fraction = (group_values < 0).mean()
        zero_fraction = (group_values == 0).mean()

        # Same style as your existing grouped importance:
        # mean abs over samples and timesteps per feature, then sum features.
        per_feature_abs = np.abs(group_values).mean(axis=(0, 2))
        sum_feature_importance = per_feature_abs.sum()

        rows.append(
            {
                "group": group_name,
                "num_features": len(indices),
                "mean_shap": float(mean_shap),
                "mean_abs_shap_per_cell": float(mean_abs_shap_per_cell),
                "signed_over_abs": float(signed_over_abs),
                "positive_fraction": float(positive_fraction),
                "negative_fraction": float(negative_fraction),
                "zero_fraction": float(zero_fraction),
                "sum_feature_importance": float(sum_feature_importance),
            }
        )

    return pd.DataFrame(rows).sort_values(
        "sum_feature_importance",
        ascending=False,
    ).reset_index(drop=True)


def signed_timestep_summary(shap_values):
    """
    Output one row per timestep.
    Useful for seeing whether certain window positions push attack or benign.
    """
    eps = 1e-12

    mean_shap = shap_values.mean(axis=(0, 1))
    mean_abs_shap = np.abs(shap_values).mean(axis=(0, 1))
    signed_over_abs = mean_shap / (mean_abs_shap + eps)

    positive_fraction = (shap_values > 0).mean(axis=(0, 1))
    negative_fraction = (shap_values < 0).mean(axis=(0, 1))

    return pd.DataFrame(
        {
            "timestep": np.arange(shap_values.shape[2]),
            "mean_shap": mean_shap,
            "mean_abs_shap": mean_abs_shap,
            "signed_over_abs": signed_over_abs,
            "positive_fraction": positive_fraction,
            "negative_fraction": negative_fraction,
        }
    )


def signed_tp_fn_difference(shap_values, metadata, feature_names):
    """
    Only works when explained_sample_metadata.csv contains both TP and FN.
    For example, your attack_all_categories run has both TP and FN.
    """
    if "outcome" not in metadata.columns:
        return None

    metadata = metadata.reset_index(drop=True)

    tp_mask = metadata["outcome"].to_numpy() == "TP"
    fn_mask = metadata["outcome"].to_numpy() == "FN"

    if tp_mask.sum() == 0 or fn_mask.sum() == 0:
        return None

    tp_values = shap_values[tp_mask]
    fn_values = shap_values[fn_mask]

    tp_mean_shap = tp_values.mean(axis=(0, 2))
    fn_mean_shap = fn_values.mean(axis=(0, 2))

    tp_mean_abs = np.abs(tp_values).mean(axis=(0, 2))
    fn_mean_abs = np.abs(fn_values).mean(axis=(0, 2))

    df = pd.DataFrame(
        {
            "feature_index": np.arange(len(feature_names)),
            "feature_name": feature_names,
            "tp_mean_shap": tp_mean_shap,
            "fn_mean_shap": fn_mean_shap,
            "fn_minus_tp_mean_shap": fn_mean_shap - tp_mean_shap,
            "tp_mean_abs_shap": tp_mean_abs,
            "fn_mean_abs_shap": fn_mean_abs,
            "fn_minus_tp_mean_abs_shap": fn_mean_abs - tp_mean_abs,
        }
    )

    # Useful interpretation helpers.
    df["fn_pushes_benign"] = df["fn_mean_shap"] < 0
    df["tp_pushes_attack"] = df["tp_mean_shap"] > 0

    # Strong candidates: positive in TP but negative in FN.
    df["direction_flip_tp_attack_fn_benign"] = (
        (df["tp_mean_shap"] > 0)
        & (df["fn_mean_shap"] < 0)
    )

    return df.sort_values(
        "fn_minus_tp_mean_shap",
        ascending=True,
    ).reset_index(drop=True)


def maybe_grouped_by_category(shap_values, metadata, feature_names):
    if "category" not in metadata.columns:
        return None

    rows = []

    for category, sub_df in metadata.groupby("category"):
        idx = sub_df.index.to_numpy()
        sub_shap = shap_values[idx]

        summary = signed_feature_summary(sub_shap, feature_names)
        summary.insert(0, "category", category)
        rows.append(summary)

    if not rows:
        return None

    return pd.concat(rows, axis=0).reset_index(drop=True)


def maybe_grouped_by_outcome(shap_values, metadata, feature_names):
    if "outcome" not in metadata.columns:
        return None

    rows = []

    for outcome, sub_df in metadata.groupby("outcome"):
        idx = sub_df.index.to_numpy()
        sub_shap = shap_values[idx]

        summary = signed_feature_summary(sub_shap, feature_names)
        summary.insert(0, "outcome", outcome)
        rows.append(summary)

    if not rows:
        return None

    return pd.concat(rows, axis=0).reset_index(drop=True)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--shap_dir",
        type=str,
        required=True,
        help="Directory containing shap_values.npy and explained_sample_metadata.csv",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    shap_dir = Path(args.shap_dir).expanduser()
    shap_path = shap_dir / "shap_values.npy"
    metadata_path = shap_dir / "explained_sample_metadata.csv"

    if not shap_path.exists():
        raise FileNotFoundError(f"Missing {shap_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing {metadata_path}")

    shap_values = np.load(shap_path, allow_pickle=False)
    metadata = pd.read_csv(metadata_path)

    if shap_values.ndim != 3:
        raise ValueError(f"Expected shap_values shape (N, 82, 64), got {shap_values.shape}")

    if len(metadata) != shap_values.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(metadata)}) do not match SHAP samples ({shap_values.shape[0]})"
        )

    feature_names = get_feature_names()

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} features, got {shap_values.shape[1]}"
        )

    print(f"Loaded SHAP values: {shap_values.shape}")
    print(f"Loaded metadata rows: {len(metadata)}")
    print(f"Output directory: {shap_dir}")

    feature_df = signed_feature_summary(shap_values, feature_names)
    group_df = signed_group_summary(shap_values)
    timestep_df = signed_timestep_summary(shap_values)

    feature_df.to_csv(shap_dir / "signed_feature_summary.csv", index=False)
    group_df.to_csv(shap_dir / "signed_group_summary.csv", index=False)
    timestep_df.to_csv(shap_dir / "signed_timestep_summary.csv", index=False)

    # Most attack-pushing features.
    feature_df.sort_values(
        "mean_shap",
        ascending=False,
    ).head(30).to_csv(
        shap_dir / "top_attack_pushing_features.csv",
        index=False,
    )

    # Most benign-pushing features.
    feature_df.sort_values(
        "mean_shap",
        ascending=True,
    ).head(30).to_csv(
        shap_dir / "top_benign_pushing_features.csv",
        index=False,
    )

    # Most consistently signed features.
    feature_df.reindex(
        feature_df["signed_over_abs"].abs().sort_values(ascending=False).index
    ).head(30).to_csv(
        shap_dir / "top_directionally_consistent_features.csv",
        index=False,
    )

    # TP/FN signed comparison, only if both TP and FN exist.
    tp_fn_df = signed_tp_fn_difference(shap_values, metadata, feature_names)
    if tp_fn_df is not None:
        tp_fn_df.to_csv(
            shap_dir / "signed_tp_vs_fn_difference.csv",
            index=False,
        )

        tp_fn_df[
            tp_fn_df["direction_flip_tp_attack_fn_benign"]
        ].to_csv(
            shap_dir / "features_positive_in_tp_negative_in_fn.csv",
            index=False,
        )

    category_df = maybe_grouped_by_category(shap_values, metadata, feature_names)
    if category_df is not None:
        category_df.to_csv(
            shap_dir / "signed_feature_summary_by_category.csv",
            index=False,
        )

    outcome_df = maybe_grouped_by_outcome(shap_values, metadata, feature_names)
    if outcome_df is not None:
        outcome_df.to_csv(
            shap_dir / "signed_feature_summary_by_outcome.csv",
            index=False,
        )

    print("\nTop 15 attack-pushing features:")
    print(
        feature_df.sort_values("mean_shap", ascending=False)
        .head(15)
        .to_string(index=False)
    )

    print("\nTop 15 benign-pushing features:")
    print(
        feature_df.sort_values("mean_shap", ascending=True)
        .head(15)
        .to_string(index=False)
    )

    print("\nSigned group summary:")
    print(group_df.to_string(index=False))

    if tp_fn_df is not None:
        print("\nTop 15 features more benign-pushing in FN than TP:")
        print(
            tp_fn_df.sort_values("fn_minus_tp_mean_shap", ascending=True)
            .head(15)
            .to_string(index=False)
        )

    print("\nSaved signed SHAP summaries.")


if __name__ == "__main__":
    main()
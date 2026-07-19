import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt
from model_training.CNN_model import DilatedCAN1DCNN


class ShapModel(nn.Module):
    """
    SHAP 的 PyTorch explainer 更喜欢输出 shape = (batch, output_dim)。
    原模型输出 (batch,)，所以这里包装成 (batch, 1)。
    """
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        logits = self.base_model(x)
        return logits.unsqueeze(1)


# ============================================================
# Feature names
# ============================================================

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


# ============================================================
# Data utilities
# ============================================================

def find_x_y_pairs(root):
    root = Path(root).expanduser()
    x_files = sorted(root.rglob("*_X.npy"))

    pairs = []

    for x_path in x_files:
        prefix = x_path.name.removesuffix("_X.npy")
        y_path = x_path.with_name(f"{prefix}_y.npy")

        if not y_path.exists():
            raise FileNotFoundError(f"Missing y file for {x_path}")

        category = x_path.parent.name

        pairs.append(
            {
                "x_path": x_path,
                "y_path": y_path,
                "category": category,
            }
        )

    if not pairs:
        raise FileNotFoundError(f"No *_X.npy files found under {root}")

    return pairs


def close_mmap(array):
    mmap_object = getattr(array, "_mmap", None)
    if mmap_object is not None:
        mmap_object.close()


def scan_labels_only(data_root):
    rows = []
    pairs = find_x_y_pairs(data_root)

    for pair in pairs:
        y = np.load(pair["y_path"], mmap_mode="r", allow_pickle=False)

        for local_idx in range(len(y)):
            rows.append(
                {
                    "x_path": str(pair["x_path"]),
                    "y_path": str(pair["y_path"]),
                    "category": pair["category"],
                    "local_idx": local_idx,
                    "label": int(y[local_idx]),
                }
            )

        close_mmap(y)

    return pd.DataFrame(rows)


@torch.no_grad()
def scan_predictions(data_root, model, device, threshold, batch_size):
    rows = []
    pairs = find_x_y_pairs(data_root)

    model.eval()

    for pair in pairs:
        print(f"Predicting: {pair['x_path']}")

        X = np.load(pair["x_path"], mmap_mode="r", allow_pickle=False)
        y = np.load(pair["y_path"], mmap_mode="r", allow_pickle=False)

        if X.ndim != 3:
            raise ValueError(f"Expected X to be 3D, got {X.shape} in {pair['x_path']}")

        if X.shape[1:] != (82, 64):
            raise ValueError(
                f"Expected sample shape (82, 64), got {X.shape[1:]} in {pair['x_path']}"
            )

        for start in range(0, len(y), batch_size):
            end = min(start + batch_size, len(y))

            xb = np.array(X[start:end], dtype=np.float32, order="C", copy=True,)
            xb = torch.from_numpy(xb).to(device)

            logits = model(xb)
            probs = torch.sigmoid(logits).detach().cpu().numpy()

            labels = np.asarray(y[start:end], dtype=np.int64)
            preds = (probs >= threshold).astype(np.int64)

            for offset, label, prob, pred in zip(
                range(start, end),
                labels,
                probs,
                preds,
            ):
                if label == 1 and pred == 1:
                    outcome = "TP"
                elif label == 1 and pred == 0:
                    outcome = "FN"
                elif label == 0 and pred == 1:
                    outcome = "FP"
                else:
                    outcome = "TN"

                rows.append(
                    {
                        "x_path": str(pair["x_path"]),
                        "y_path": str(pair["y_path"]),
                        "category": pair["category"],
                        "local_idx": int(offset),
                        "label": int(label),
                        "prob_attack": float(prob),
                        "pred": int(pred),
                        "outcome": outcome,
                    }
                )

        close_mmap(X)
        close_mmap(y)

    return pd.DataFrame(rows)


def sample_rows(df, n, seed):
    if len(df) == 0:
        raise ValueError("No samples available after filtering.")

    rng = np.random.default_rng(seed)
    n = min(n, len(df))
    sampled_indices = rng.choice(df.index.to_numpy(), size=n, replace=False)
    return df.loc[sampled_indices].reset_index(drop=True)


def stratified_background_sample(df, n, seed):
    """
    Background 尽量包含 benign 和 attack。
    """
    rng = np.random.default_rng(seed)

    benign = df[df["label"] == 0]
    attack = df[df["label"] == 1]

    if len(benign) == 0 or len(attack) == 0:
        return sample_rows(df, n, seed)

    n_benign = n // 2
    n_attack = n - n_benign

    n_benign = min(n_benign, len(benign))
    n_attack = min(n_attack, len(attack))

    benign_idx = rng.choice(benign.index.to_numpy(), size=n_benign, replace=False)
    attack_idx = rng.choice(attack.index.to_numpy(), size=n_attack, replace=False)

    sampled = pd.concat(
        [
            benign.loc[benign_idx],
            attack.loc[attack_idx],
        ],
        axis=0,
    )

    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled


def load_samples(df):
    """
    根据 x_path + local_idx 读取具体 window。
    输出 shape: (num_samples, 82, 64)

    Important:
        Each sample must be copied from the mmap before closing the mmap file.
        Otherwise arrays may point to closed mmap memory and cause segmentation faults.
    """
    arrays = []
    cache = {}

    try:
        for row in df.itertuples(index=False):
            x_path = row.x_path
            local_idx = int(row.local_idx)

            if x_path not in cache:
                cache[x_path] = np.load(
                    x_path,
                    mmap_mode="r",
                    allow_pickle=False,
                )

            X = cache[x_path]

            # Force a real writable copy detached from the mmap.
            x = np.array(
                X[local_idx],
                dtype=np.float32,
                order="C",
                copy=True,
            )

            arrays.append(x)

        # Stack before closing mmap is also safe, but each x is already copied.
        stacked = np.stack(arrays, axis=0).astype(
            np.float32,
            copy=False,
        )

    finally:
        for array in cache.values():
            close_mmap(array)

    return stacked


# ============================================================
# SHAP utilities
# ============================================================

def normalize_shap_values(raw_shap_values):
    """
    Different SHAP versions return slightly different shapes.
    We convert to shape: (N, 82, 64).
    """
    shap_values = raw_shap_values

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    # Possible shape: (N, 82, 64, 1)
    if shap_values.ndim == 4 and shap_values.shape[-1] == 1:
        shap_values = shap_values[..., 0]

    if shap_values.ndim != 3:
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")

    return shap_values.astype(np.float32)


def compute_feature_importance(shap_values, feature_names):
    abs_shap = np.abs(shap_values)

    # mean over samples and timesteps
    importance = abs_shap.mean(axis=(0, 2))

    df = pd.DataFrame(
        {
            "feature_index": np.arange(len(feature_names)),
            "feature_name": feature_names,
            "mean_abs_shap": importance,
        }
    )

    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return df


def compute_timestep_importance(shap_values):
    abs_shap = np.abs(shap_values)

    # mean over samples and features
    importance = abs_shap.mean(axis=(0, 1))

    df = pd.DataFrame(
        {
            "timestep": np.arange(shap_values.shape[2]),
            "mean_abs_shap": importance,
        }
    )

    return df


def compute_group_importance(shap_values):
    abs_shap = np.abs(shap_values)

    rows = []

    for group_name, indices in FEATURE_GROUPS.items():
        group_values = abs_shap[:, indices, :]

        # mean_abs_shap_per_cell 不会因为 group 大小自动变大
        mean_per_cell = group_values.mean()

        # sum_feature_importance 会体现整个 group 的总贡献
        per_feature_importance = group_values.mean(axis=(0, 2))
        sum_feature_importance = per_feature_importance.sum()

        rows.append(
            {
                "group": group_name,
                "num_features": len(indices),
                "mean_abs_shap_per_cell": float(mean_per_cell),
                "sum_feature_importance": float(sum_feature_importance),
            }
        )

    return pd.DataFrame(rows).sort_values(
        "sum_feature_importance",
        ascending=False,
    ).reset_index(drop=True)


def compute_tp_fn_difference(shap_values, metadata, feature_names):
    metadata = metadata.reset_index(drop=True)

    tp_mask = metadata["outcome"].to_numpy() == "TP"
    fn_mask = metadata["outcome"].to_numpy() == "FN"

    if tp_mask.sum() == 0 or fn_mask.sum() == 0:
        return None

    abs_shap = np.abs(shap_values)

    tp_importance = abs_shap[tp_mask].mean(axis=(0, 2))
    fn_importance = abs_shap[fn_mask].mean(axis=(0, 2))

    df = pd.DataFrame(
        {
            "feature_index": np.arange(len(feature_names)),
            "feature_name": feature_names,
            "tp_mean_abs_shap": tp_importance,
            "fn_mean_abs_shap": fn_importance,
            "fn_minus_tp": fn_importance - tp_importance,
        }
    )

    df = df.sort_values("fn_minus_tp", ascending=False).reset_index(drop=True)
    return df


# ============================================================
# Plotting
# ============================================================

def plot_top_features(feature_df, output_path, top_k=30):
    top_df = feature_df.head(top_k).iloc[::-1]

    plt.figure(figsize=(10, 8))
    plt.barh(top_df["feature_name"], top_df["mean_abs_shap"])
    plt.xlabel("Mean |SHAP value|")
    plt.ylabel("Feature")
    plt.title(f"Top {top_k} CNN SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_group_importance(group_df, output_path):
    plot_df = group_df.sort_values("sum_feature_importance", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(plot_df["group"], plot_df["sum_feature_importance"])
    plt.xlabel("Sum of feature mean |SHAP value|")
    plt.ylabel("Feature group")
    plt.title("Grouped SHAP Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_heatmap(shap_values, output_path):
    heatmap = np.abs(shap_values).mean(axis=0)  # (82, 64)

    plt.figure(figsize=(12, 10))
    plt.imshow(heatmap, aspect="auto")
    plt.colorbar(label="Mean |SHAP value|")
    plt.xlabel("Timestep within 64-message window")
    plt.ylabel("Feature index")
    plt.title("Feature × Timestep SHAP Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_tp_fn_difference(diff_df, output_path, top_k=30):
    if diff_df is None:
        return

    plot_df = diff_df.reindex(
        diff_df["fn_minus_tp"].abs().sort_values(ascending=False).index
    ).head(top_k)

    plot_df = plot_df.iloc[::-1]

    plt.figure(figsize=(10, 8))
    plt.barh(plot_df["feature_name"], plot_df["fn_minus_tp"])
    plt.axvline(0.0, linewidth=1)
    plt.xlabel("FN mean |SHAP| - TP mean |SHAP|")
    plt.ylabel("Feature")
    plt.title("SHAP Difference: FN vs TP")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--background_labels",
        type=str,
        default="stratified",
        choices=["stratified", "benign", "attack"],
        help="Background composition: stratified (50/50), benign only, or attack only.",
    )

    parser.add_argument(
        "--test_npy",
        type=str,
        required=True,
        help="Path to processed_npy/test",
    )

    parser.add_argument(
        "--background_npy",
        type=str,
        default=None,
        help="Path used for SHAP background samples. Recommended: processed_npy/train or val. If omitted, test_npy is used.",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="~/outputs/best_dilated_cnn.pt",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="~/outputs/cnn_shap_analysis",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.78,
        help="Probability threshold for attack prediction.",
    )

    parser.add_argument(
        "--background_size",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--explain_size",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--target",
        type=str,
        default="attack",
        choices=["attack", "fn", "tp", "fp", "tn", "all"],
        help="Which samples to explain.",
    )

    parser.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional category filter, e.g. replay v_mode fuzzing",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir).expanduser()
    plot_dir = output_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    print(f"Using device: {device}")
    print(f"Output directory: {output_dir}")

    # ----------------------------
    # Load checkpoint
    # ----------------------------
    checkpoint_path = Path(args.checkpoint).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False,)

    ckpt_args = checkpoint.get("args", {})

    hidden_channels = int(ckpt_args.get("hidden_channels", 64))
    dropout = float(ckpt_args.get("dropout", 0.3))

    model = DilatedCAN1DCNN(
        in_channels=82,
        hidden_channels=hidden_channels,
        dropout=dropout,
    )

    state_dict = checkpoint["model_state_dict"]

    # Handle possible DataParallel prefix.
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            k.removeprefix("module."): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print("Loaded checkpoint:")
    print(f"  path: {checkpoint_path}")
    print(f"  epoch: {checkpoint.get('epoch')}")
    print(f"  best_val_score: {checkpoint.get('best_val_score')}")
    print(f"  monitor: {checkpoint.get('monitor')}")

    # ----------------------------
    # Scan test predictions
    # ----------------------------
    metadata = scan_predictions(
        data_root=args.test_npy,
        model=model,
        device=device,
        threshold=args.threshold,
        batch_size=args.batch_size,
    )

    metadata_path = output_dir / "test_prediction_metadata.csv"
    metadata.to_csv(metadata_path, index=False)

    print("\nPrediction outcome counts:")
    print(metadata["outcome"].value_counts())

    print("\nCategory × outcome counts:")
    print(pd.crosstab(metadata["category"], metadata["outcome"]))

    # ----------------------------
    # Select samples to explain
    # ----------------------------
    selected = metadata.copy()

    if args.categories is not None and len(args.categories) > 0:
        selected = selected[selected["category"].isin(args.categories)]

    if args.target == "attack":
        selected = selected[selected["label"] == 1]
    elif args.target == "fn":
        selected = selected[selected["outcome"] == "FN"]
    elif args.target == "tp":
        selected = selected[selected["outcome"] == "TP"]
    elif args.target == "fp":
        selected = selected[selected["outcome"] == "FP"]
    elif args.target == "tn":
        selected = selected[selected["outcome"] == "TN"]
    elif args.target == "all":
        pass
    else:
        raise ValueError(f"Unknown target: {args.target}")

    selected = sample_rows(
        selected,
        n=args.explain_size,
        seed=args.seed,
    )

    selected_path = output_dir / "explained_sample_metadata.csv"
    selected.to_csv(selected_path, index=False)

    print(f"\nSelected {len(selected)} samples for SHAP.")
    print(selected["outcome"].value_counts())

    # ----------------------------
    # Background samples
    # ----------------------------
    background_root = args.background_npy
    if background_root is None:
        background_root = args.test_npy

    print(f"\nScanning background labels from: {background_root}")
    background_metadata = scan_labels_only(background_root)

    if args.background_labels == "benign":
        background_pool = background_metadata[background_metadata["label"] == 0]
        background_selected = sample_rows(background_pool, n=args.background_size, seed=args.seed)
    elif args.background_labels == "attack":
        background_pool = background_metadata[background_metadata["label"] == 1]
        background_selected = sample_rows(background_pool, n=args.background_size, seed=args.seed)
    else:
        background_selected = stratified_background_sample(
            background_metadata,
            n=args.background_size,
            seed=args.seed,
        )
    background_selected_path = output_dir / "background_sample_metadata.csv"
    background_selected.to_csv(background_selected_path, index=False)

    print(f"Selected {len(background_selected)} background samples.")
    print(background_selected["label"].value_counts())

    # ----------------------------
    # Load actual tensors
    # ----------------------------
    X_background = load_samples(background_selected)
    X_explain = load_samples(selected)

    np.save(output_dir / "explained_inputs.npy", X_explain)

    background_tensor = torch.from_numpy(X_background).to(device)
    explain_tensor = torch.from_numpy(X_explain).to(device)

    with torch.no_grad():
        base_value = model(background_tensor).mean().item()
    np.save(output_dir / "base_value.npy", base_value)

    print(f"\nBackground tensor: {tuple(background_tensor.shape)}")
    print(f"Explain tensor: {tuple(explain_tensor.shape)}")

    # ----------------------------
    # SHAP
    # ----------------------------
    shap_model = ShapModel(model)
    shap_model.eval()

    print("\nRunning SHAP GradientExplainer...")
    print("This explains the attack logit, not the sigmoid probability.")

    explainer = shap.GradientExplainer(
        shap_model,
        background_tensor,
    )

    raw_shap_values = explainer.shap_values(explain_tensor)
    shap_values = normalize_shap_values(raw_shap_values)

    print(f"SHAP values shape: {shap_values.shape}")

    np.save(output_dir / "shap_values.npy", shap_values)

    # ----------------------------
    # Importance tables
    # ----------------------------
    feature_names = get_feature_names()

    feature_importance = compute_feature_importance(
        shap_values,
        feature_names,
    )

    timestep_importance = compute_timestep_importance(shap_values)
    group_importance = compute_group_importance(shap_values)

    feature_importance.to_csv(
        output_dir / "global_feature_importance.csv",
        index=False,
    )

    timestep_importance.to_csv(
        output_dir / "timestep_importance.csv",
        index=False,
    )

    group_importance.to_csv(
        output_dir / "grouped_feature_importance.csv",
        index=False,
    )

    diff_df = compute_tp_fn_difference(
        shap_values,
        selected,
        feature_names,
    )

    if diff_df is not None:
        diff_df.to_csv(
            output_dir / "tp_vs_fn_feature_difference.csv",
            index=False,
        )

    # ----------------------------
    # Plots
    # ----------------------------
    plot_top_features(
        feature_importance,
        plot_dir / "global_feature_importance_top30.png",
        top_k=30,
    )

    plot_group_importance(
        group_importance,
        plot_dir / "grouped_feature_importance.png",
    )

    plot_heatmap(
        shap_values,
        plot_dir / "feature_timestep_heatmap.png",
    )

    plot_tp_fn_difference(
        diff_df,
        plot_dir / "tp_vs_fn_difference_top30.png",
        top_k=30,
    )

    print("\nDone.")
    print(f"Saved results to: {output_dir}")

    print("\nTop 20 global features:")
    print(feature_importance.head(20).to_string(index=False))

    print("\nGrouped importance:")
    print(group_importance.to_string(index=False))


if __name__ == "__main__":
    main()
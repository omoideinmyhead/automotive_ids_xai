#!/usr/bin/env python3
"""Extract a global Trustee decision-tree explanation from DilatedCAN1DCNN.

Expected data layout
--------------------
DATA_DIR/
    anything_X.npy   # shape (N, 82, 64)
    anything_y.npy   # shape (N,), labels 0=benign, 1=attack

The script:
1. Loads the PyTorch checkpoint.
2. Samples windows from NPY files without loading the entire dataset into RAM.
3. Flattens each (82, 64) window to 5,248 features for Trustee.
4. Fits Trustee to imitate the CNN's thresholded predictions.
5. Evaluates full and pruned trees against both CNN predictions (fidelity)
   and ground-truth labels (predictive performance).
6. Saves models, reports, tree text/DOT files, feature importances, and
   reproducible sample manifests.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn import tree
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from trustee import ClassificationTrustee
from model_training.CNN_model import DilatedCAN1DCNN


# -----------------------------------------------------------------------------
# Checkpoint loading
# -----------------------------------------------------------------------------
def load_cnn(
    checkpoint_path: Path,
    device: torch.device,
    in_channels: int = 82,
    hidden_channels: int = 64,
    dropout: float = 0.3,
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Load a DilatedCAN1DCNN checkpoint saved in the format:

        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "positive_weight": ...,
            "best_val_score": ...,
            "monitor": ...,
            "epoch": ...,
            "val_metrics": {...},
        }
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = DilatedCAN1DCNN(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        dropout=dropout,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    metadata = {
        "epoch": checkpoint.get("epoch"),
        "best_val_score": checkpoint.get("best_val_score"),
        "monitor": checkpoint.get("monitor"),
        "positive_weight": checkpoint.get("positive_weight"),
        "training_args": checkpoint.get("args", {}),
        "val_metrics": checkpoint.get("val_metrics", {}),
    }

    return model, metadata


# -----------------------------------------------------------------------------
# sklearn-style wrapper queried by Trustee
# -----------------------------------------------------------------------------
class TorchCNNExpert(ClassifierMixin, BaseEstimator):
    """Expose the PyTorch CNN through a sklearn-like predict interface.

    Trustee supplies a 2D array/DataFrame of shape (N, 82*64). This wrapper
    restores (N, 82, 64), obtains logits, applies sigmoid and the deployed
    classification threshold, and returns integer class labels.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        threshold: float,
        in_channels: int = 82,
        window_size: int = 64,
        inference_batch_size: int = 1024,
    ) -> None:
        self.model = model
        self.device = device
        self.threshold = threshold
        self.in_channels = in_channels
        self.window_size = window_size
        self.inference_batch_size = inference_batch_size
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def fit(self, X: Any, y: Any = None) -> "TorchCNNExpert":
        return self

    def _prob_attack(self, X: Any) -> np.ndarray:
        array = np.asarray(X, dtype=np.float32)
        if array.ndim == 3:
            expected = (self.in_channels, self.window_size)
            if tuple(array.shape[1:]) != expected:
                raise ValueError(f"Expected 3D input (*, {expected[0]}, {expected[1]}), got {array.shape}.")
            windows = array
        elif array.ndim == 2:
            expected_features = self.in_channels * self.window_size
            if array.shape[1] != expected_features:
                raise ValueError(
                    f"Expected {expected_features} flattened features, got {array.shape[1]}."
                )
            windows = array.reshape(-1, self.in_channels, self.window_size)
        else:
            raise ValueError(f"Expected 2D or 3D input, got shape {array.shape}.")

        probabilities: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(windows), self.inference_batch_size):
                batch_np = np.ascontiguousarray(
                    windows[start : start + self.inference_batch_size], dtype=np.float32
                )
                batch = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
                logits = self.model(batch).reshape(-1)
                probabilities.append(torch.sigmoid(logits).cpu().numpy())

        if not probabilities:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(probabilities).astype(np.float32, copy=False)

    def predict(self, X: Any) -> np.ndarray:
        return (self._prob_attack(X) >= self.threshold).astype(np.int64)

    def predict_proba(self, X: Any) -> np.ndarray:
        attack = self._prob_attack(X)
        return np.column_stack((1.0 - attack, attack))


# -----------------------------------------------------------------------------
# Memory-conscious NPY sampling
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class NpyPair:
    x_path: Path
    y_path: Path
    source: str
    n_samples: int
    n_benign: int
    n_attack: int


def discover_npy_pairs(data_dir: Path, in_channels: int, window_size: int) -> list[NpyPair]:
    pairs: list[NpyPair] = []
    x_paths = sorted(data_dir.rglob("*_X.npy"))
    if not x_paths:
        raise FileNotFoundError(f"No *_X.npy files found under {data_dir}")

    for x_path in x_paths:
        y_path = x_path.with_name(x_path.name.replace("_X.npy", "_y.npy"))
        if not y_path.exists():
            raise FileNotFoundError(f"Missing matching label file for {x_path}: {y_path}")

        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        if X.ndim != 3 or tuple(X.shape[1:]) != (in_channels, window_size):
            raise ValueError(
                f"Unexpected X shape in {x_path}: {X.shape}; "
                f"expected (N, {in_channels}, {window_size})."
            )
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(f"X/y length mismatch: {x_path} {X.shape}, {y_path} {y.shape}")

        y_int = np.asarray(y, dtype=np.int64)
        unique = np.unique(y_int)
        if not set(unique.tolist()).issubset({0, 1}):
            raise ValueError(f"Labels must be binary 0/1 in {y_path}; found {unique.tolist()}")

        source = str(x_path.relative_to(data_dir)).removesuffix("_X.npy")
        n_attack = int(np.count_nonzero(y_int == 1))
        pairs.append(
            NpyPair(
                x_path=x_path,
                y_path=y_path,
                source=source,
                n_samples=len(y_int),
                n_benign=len(y_int) - n_attack,
                n_attack=n_attack,
            )
        )
    return pairs


def allocate_proportionally(capacities: list[int], quota: int) -> list[int]:
    """Allocate a quota proportionally without exceeding per-item capacities."""
    capacities_arr = np.asarray(capacities, dtype=np.int64)
    quota = int(min(max(quota, 0), capacities_arr.sum()))
    if quota == 0 or capacities_arr.sum() == 0:
        return [0] * len(capacities)

    raw = quota * capacities_arr / capacities_arr.sum()
    allocation = np.minimum(np.floor(raw).astype(np.int64), capacities_arr)
    remaining = quota - int(allocation.sum())

    # Largest-remainder allocation, repeated if capacity clipping occurred.
    fractional_order = np.argsort(-(raw - np.floor(raw)))
    while remaining > 0:
        progressed = False
        for idx in fractional_order:
            if allocation[idx] < capacities_arr[idx]:
                allocation[idx] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return allocation.tolist()


def balanced_class_quotas(total_requested: int, total_benign: int, total_attack: int) -> tuple[int, int]:
    total_requested = min(total_requested, total_benign + total_attack)
    q0 = min(total_benign, total_requested // 2)
    q1 = min(total_attack, total_requested - q0)

    remaining = total_requested - q0 - q1
    if remaining > 0:
        add0 = min(remaining, total_benign - q0)
        q0 += add0
        remaining -= add0
    if remaining > 0:
        add1 = min(remaining, total_attack - q1)
        q1 += add1
    return q0, q1


def sample_npy_directory(
    data_dir: Path,
    max_samples: int,
    seed: int,
    in_channels: int,
    window_size: int,
    balance_binary: bool,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[NpyPair]]:
    pairs = discover_npy_pairs(data_dir, in_channels, window_size)
    rng = np.random.default_rng(seed)
    total_available = sum(pair.n_samples for pair in pairs)
    requested = min(max_samples, total_available)
    if requested <= 0:
        raise ValueError("max_samples must be positive and data directory must be non-empty.")

    selections: list[tuple[int, np.ndarray]] = []

    if balance_binary:
        total_benign = sum(pair.n_benign for pair in pairs)
        total_attack = sum(pair.n_attack for pair in pairs)
        q0, q1 = balanced_class_quotas(requested, total_benign, total_attack)

        per_file_q0 = allocate_proportionally([p.n_benign for p in pairs], q0)
        per_file_q1 = allocate_proportionally([p.n_attack for p in pairs], q1)

        for file_idx, (pair, file_q0, file_q1) in enumerate(zip(pairs, per_file_q0, per_file_q1)):
            y = np.load(pair.y_path, mmap_mode="r")
            chosen_parts: list[np.ndarray] = []
            if file_q0:
                candidates0 = np.flatnonzero(np.asarray(y) == 0)
                chosen_parts.append(rng.choice(candidates0, size=file_q0, replace=False))
            if file_q1:
                candidates1 = np.flatnonzero(np.asarray(y) == 1)
                chosen_parts.append(rng.choice(candidates1, size=file_q1, replace=False))
            if chosen_parts:
                selections.append((file_idx, np.concatenate(chosen_parts).astype(np.int64)))
    else:
        per_file_quota = allocate_proportionally([p.n_samples for p in pairs], requested)
        for file_idx, (pair, file_quota) in enumerate(zip(pairs, per_file_quota)):
            if file_quota:
                chosen = rng.choice(pair.n_samples, size=file_quota, replace=False).astype(np.int64)
                selections.append((file_idx, chosen))

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    manifest_parts: list[pd.DataFrame] = []

    for file_idx, local_indices in selections:
        pair = pairs[file_idx]
        X_mmap = np.load(pair.x_path, mmap_mode="r")
        y_mmap = np.load(pair.y_path, mmap_mode="r")

        X_selected = np.asarray(X_mmap[local_indices], dtype=np.float32)
        y_selected = np.asarray(y_mmap[local_indices], dtype=np.int64)
        X_parts.append(X_selected)
        y_parts.append(y_selected)
        manifest_parts.append(
            pd.DataFrame(
                {
                    "source": pair.source,
                    "local_index": local_indices,
                    "y_true": y_selected,
                }
            )
        )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    manifest = pd.concat(manifest_parts, ignore_index=True)

    permutation = rng.permutation(len(y))
    X = X[permutation]
    y = y[permutation]
    manifest = manifest.iloc[permutation].reset_index(drop=True)
    return X, y, manifest, pairs


# -----------------------------------------------------------------------------
# Feature names and reporting
# -----------------------------------------------------------------------------
def default_can_feature_names(in_channels: int) -> list[str]:
    """Return names matching dataframe_to_message_features() exactly.

    Channel order:
        0:4    CAN-ID bytes, most-significant to least-significant
        4:68   payload bytes 0..63
        68:78  interface can0..can9 one-hot indicators
        78     protocol indicator: 0=CAN_CC, 1=CAN_FD
        79     payload length divided by 64
        80     delta to previous message on the same interface
        81     delta to previous message with the same interface and CAN ID
    """
    if in_channels != 82:
        return [f"feature_{idx:02d}" for idx in range(in_channels)]

    return (
        [
            "can_id_byte_0_msb",
            "can_id_byte_1",
            "can_id_byte_2",
            "can_id_byte_3_lsb",
        ]
        + [f"payload_byte_{idx:02d}" for idx in range(64)]
        + [f"interface_is_can{idx}" for idx in range(10)]
        + [
            "protocol_is_CAN_FD",
            "payload_length_div_64",
            "delta_same_interface",
            "delta_same_id_interface",
        ]
    )


def load_base_feature_names(path: Optional[Path], in_channels: int) -> list[str]:
    if path is None:
        return default_can_feature_names(in_channels)

    with path.open("r", encoding="utf-8") as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        raise ValueError("Feature-name JSON must contain a list of strings.")
    if len(names) != in_channels:
        raise ValueError(f"Expected {in_channels} base feature names, found {len(names)}.")
    return names


def channel_feature_group(channel_index: int) -> str:
    """Map one of the 82 channels to a human-readable feature group."""
    if 0 <= channel_index < 4:
        return "can_id"
    if 4 <= channel_index < 68:
        return "payload"
    if 68 <= channel_index < 78:
        return "interface"
    if channel_index == 78:
        return "protocol"
    if channel_index == 79:
        return "payload_length"
    if 80 <= channel_index < 82:
        return "timing"
    return "other"


def flatten_feature_names(base_names: list[str], window_size: int) -> list[str]:
    # C-order flattening of (channel, message_position): channel varies slowly.
    return [
        f"{base_name}__message_{position:02d}"
        for base_name in base_names
        for position in range(window_size)
    ]


def to_builtin(value: Any) -> Any:
    """Recursively convert numpy/path objects and non-string dict keys for JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [to_builtin(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(to_builtin(key)): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_builtin(item) for item in value]
    return value


def json_default(value: Any) -> Any:
    converted = to_builtin(value)
    if converted is value:
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    return converted


def binary_metrics(y_reference: np.ndarray, y_prediction: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_reference, y_prediction, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_reference, y_prediction)),
        "macro_f1": float(f1_score(y_reference, y_prediction, average="macro", zero_division=0)),
        "attack_precision": float(precision_score(y_reference, y_prediction, pos_label=1, zero_division=0)),
        "attack_recall": float(recall_score(y_reference, y_prediction, pos_label=1, zero_division=0)),
        "attack_f1": float(f1_score(y_reference, y_prediction, pos_label=1, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }


def classification_report_dict(y_reference: np.ndarray, y_prediction: np.ndarray) -> dict[str, Any]:
    return classification_report(
        y_reference,
        y_prediction,
        labels=[0, 1],
        target_names=["benign", "attack"],
        zero_division=0,
        output_dict=True,
    )


def save_tree_importances(
    estimator: Any,
    prefix: str,
    output_dir: Path,
    flat_names: list[str],
    base_names: list[str],
    window_size: int,
) -> None:
    importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
    order = np.argsort(-importances)
    ordered_channels = order // window_size
    flat_df = pd.DataFrame(
        {
            "flat_index": order,
            "feature": [flat_names[idx] for idx in order],
            "importance": importances[order],
            "channel_index": ordered_channels,
            "feature_group": [channel_feature_group(int(idx)) for idx in ordered_channels],
            "message_position": order % window_size,
        }
    )
    flat_df.to_csv(output_dir / f"{prefix}_flat_feature_importance.csv", index=False)

    matrix = importances.reshape(len(base_names), window_size)
    channel_indices = np.arange(len(base_names))
    channel_df = pd.DataFrame(
        {
            "channel_index": channel_indices,
            "channel": base_names,
            "feature_group": [channel_feature_group(int(idx)) for idx in channel_indices],
            "importance_sum": matrix.sum(axis=1),
        }
    ).sort_values("importance_sum", ascending=False)
    channel_df.to_csv(output_dir / f"{prefix}_channel_importance.csv", index=False)

    group_df = (
        channel_df.groupby("feature_group", as_index=False)["importance_sum"]
        .sum()
        .sort_values("importance_sum", ascending=False)
    )
    total_importance = float(group_df["importance_sum"].sum())
    group_df["importance_fraction"] = (
        group_df["importance_sum"] / total_importance if total_importance > 0 else 0.0
    )
    group_df.to_csv(output_dir / f"{prefix}_feature_group_importance.csv", index=False)

    position_df = pd.DataFrame(
        {
            "message_position": np.arange(window_size),
            "importance_sum": matrix.sum(axis=0),
        }
    ).sort_values("importance_sum", ascending=False)
    position_df.to_csv(output_dir / f"{prefix}_position_importance.csv", index=False)


def save_tree_files(
    estimator: Any,
    prefix: str,
    output_dir: Path,
    feature_names: list[str],
    export_text_depth: int,
) -> None:
    joblib.dump(estimator, output_dir / f"{prefix}.joblib")

    text = tree.export_text(
        estimator,
        feature_names=feature_names,
        max_depth=export_text_depth,
        show_weights=True,
    )
    (output_dir / f"{prefix}.txt").write_text(text, encoding="utf-8")

    dot_path = output_dir / f"{prefix}.dot"
    tree.export_graphviz(
        estimator,
        out_file=str(dot_path),
        feature_names=feature_names,
        class_names=["benign", "attack"],
        filled=True,
        rounded=True,
        special_characters=True,
        proportion=True,
        precision=5,
    )

    dot_binary = shutil.which("dot")
    if dot_binary:
        subprocess.run(
            [dot_binary, "-Tpdf", str(dot_path), "-o", str(output_dir / f"{prefix}.pdf")],
            check=False,
        )


def per_source_evaluation(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source, group in predictions.groupby("source", sort=True):
        y_true = group["y_true"].to_numpy(dtype=np.int64)
        expert = group["cnn_prediction"].to_numpy(dtype=np.int64)
        full = group["full_tree_prediction"].to_numpy(dtype=np.int64)
        pruned = group["pruned_tree_prediction"].to_numpy(dtype=np.int64)

        row: dict[str, Any] = {
            "source": source,
            "n": len(group),
            "n_true_attack": int(y_true.sum()),
            "n_cnn_attack": int(expert.sum()),
            "full_tree_fidelity_accuracy": accuracy_score(expert, full),
            "full_tree_fidelity_macro_f1": f1_score(expert, full, average="macro", zero_division=0),
            "pruned_tree_fidelity_accuracy": accuracy_score(expert, pruned),
            "pruned_tree_fidelity_macro_f1": f1_score(expert, pruned, average="macro", zero_division=0),
            "cnn_truth_macro_f1": f1_score(y_true, expert, average="macro", zero_division=0),
            "full_tree_truth_macro_f1": f1_score(y_true, full, average="macro", zero_division=0),
            "pruned_tree_truth_macro_f1": f1_score(y_true, pruned, average="macro", zero_division=0),
        }
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fit-data-dir", type=Path, required=True)
    parser.add_argument("--eval-data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)

    parser.add_argument("--in-channels", type=int, default=82)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--inference-batch-size", type=int, default=1024)

    parser.add_argument("--fit-samples", type=int, default=10000)
    parser.add_argument("--eval-samples", type=int, default=20000)
    parser.add_argument(
        "--balance-fit",
        action="store_true",
        help="Sample approximately equal benign/attack counts for Trustee fitting.",
    )
    parser.add_argument(
        "--balance-eval",
        action="store_true",
        help="Balance evaluation sample. Normally leave this off to preserve natural prevalence.",
    )
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--num-iter", type=int, default=10)
    parser.add_argument("--num-stability-iter", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--trustee-train-size", type=float, default=0.7)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--max-leaf-nodes", type=int, default=None)
    parser.add_argument("--ccp-alpha", type=float, default=0.0)
    parser.add_argument("--export-text-depth", type=int, default=20)
    parser.add_argument(
        "--feature-names-json",
        type=Path,
        default=None,
        help=("Optional JSON list containing exactly 82 channel names. "
              "If omitted, the built-in names matching the supplied CAN preprocessing are used."),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. This script requires a GPU."
    )
    device = torch.device("cuda")

    model, checkpoint_metadata = load_cnn(
        checkpoint_path=args.checkpoint,
        device=device,
        in_channels=args.in_channels,
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
    )
    expert = TorchCNNExpert(
        model=model,
        device=device,
        threshold=args.threshold,
        in_channels=args.in_channels,
        window_size=args.window_size,
        inference_batch_size=args.inference_batch_size,
    )

    print("Sampling Trustee fit data...")
    X_fit_3d, y_fit, fit_manifest, fit_pairs = sample_npy_directory(
        data_dir=args.fit_data_dir,
        max_samples=args.fit_samples,
        seed=args.seed,
        in_channels=args.in_channels,
        window_size=args.window_size,
        balance_binary=args.balance_fit,
    )
    print("Sampling independent evaluation data...")
    X_eval_3d, y_eval, eval_manifest, eval_pairs = sample_npy_directory(
        data_dir=args.eval_data_dir,
        max_samples=args.eval_samples,
        seed=args.seed + 1,
        in_channels=args.in_channels,
        window_size=args.window_size,
        balance_binary=args.balance_eval,
    )

    X_fit = np.ascontiguousarray(X_fit_3d.reshape(len(X_fit_3d), -1), dtype=np.float32)
    X_eval = np.ascontiguousarray(X_eval_3d.reshape(len(X_eval_3d), -1), dtype=np.float32)
    del X_fit_3d, X_eval_3d

    base_feature_names = load_base_feature_names(args.feature_names_json, args.in_channels)
    flat_feature_names = flatten_feature_names(base_feature_names, args.window_size)

    fit_manifest.to_csv(args.output_dir / "fit_sample_manifest.csv", index=False)
    eval_manifest.to_csv(args.output_dir / "eval_sample_manifest.csv", index=False)

    print(
        f"Fit sample: X={X_fit.shape}, benign={(y_fit == 0).sum()}, attack={(y_fit == 1).sum()}"
    )
    print(
        f"Eval sample: X={X_eval.shape}, benign={(y_eval == 0).sum()}, attack={(y_eval == 1).sum()}"
    )

    # Sanity check: wrapper predictions on 3D and flattened inputs must match.
    sanity_n = min(64, len(X_fit))
    flat_predictions = expert.predict(X_fit[:sanity_n])
    reshaped_predictions = expert.predict(
        X_fit[:sanity_n].reshape(-1, args.in_channels, args.window_size)
    )
    if not np.array_equal(flat_predictions, reshaped_predictions):
        raise RuntimeError("Flatten/reshape sanity check failed.")

    print("Fitting Trustee...")
    trustee = ClassificationTrustee(expert=expert)
    trustee.fit(
        X_fit,
        y_fit,
        top_k=args.top_k,
        max_leaf_nodes=args.max_leaf_nodes,
        max_depth=args.max_depth,
        ccp_alpha=args.ccp_alpha,
        train_size=args.trustee_train_size,
        num_iter=args.num_iter,
        num_stability_iter=args.num_stability_iter,
        num_samples=args.num_samples,
        predict_method_name="predict",
        optimization="fidelity",
        aggregate=True,
        verbose=True,
    )
    full_tree, pruned_tree, agreement, reward = trustee.explain(top_k=args.top_k)

    print("Evaluating CNN and Trustee trees...")
    cnn_prediction = expert.predict(X_eval)
    cnn_probability = expert.predict_proba(X_eval)[:, 1]
    full_prediction = full_tree.predict(X_eval).astype(np.int64)
    pruned_prediction = pruned_tree.predict(X_eval).astype(np.int64)

    reports = {
        "trustee_training_summary": {
            "agreement": float(agreement),
            "reward": float(reward),
            "full_tree_nodes": int(full_tree.tree_.node_count),
            "full_tree_depth": int(full_tree.tree_.max_depth),
            "pruned_tree_nodes": int(pruned_tree.tree_.node_count),
            "pruned_tree_depth": int(pruned_tree.tree_.max_depth),
        },
        "held_out_fidelity": {
            "full_tree_vs_cnn": binary_metrics(cnn_prediction, full_prediction),
            "pruned_tree_vs_cnn": binary_metrics(cnn_prediction, pruned_prediction),
            "full_tree_classification_report_vs_cnn": classification_report_dict(
                cnn_prediction, full_prediction
            ),
            "pruned_tree_classification_report_vs_cnn": classification_report_dict(
                cnn_prediction, pruned_prediction
            ),
        },
        "held_out_predictive_performance": {
            "cnn_vs_truth": binary_metrics(y_eval, cnn_prediction),
            "full_tree_vs_truth": binary_metrics(y_eval, full_prediction),
            "pruned_tree_vs_truth": binary_metrics(y_eval, pruned_prediction),
            "cnn_classification_report_vs_truth": classification_report_dict(
                y_eval, cnn_prediction
            ),
            "full_tree_classification_report_vs_truth": classification_report_dict(
                y_eval, full_prediction
            ),
            "pruned_tree_classification_report_vs_truth": classification_report_dict(
                y_eval, pruned_prediction
            ),
        },
    }

    predictions_df = eval_manifest.copy()
    predictions_df["cnn_probability_attack"] = cnn_probability
    predictions_df["cnn_prediction"] = cnn_prediction
    predictions_df["full_tree_prediction"] = full_prediction
    predictions_df["pruned_tree_prediction"] = pruned_prediction
    predictions_df.to_csv(args.output_dir / "evaluation_predictions.csv", index=False)
    per_source_evaluation(predictions_df).to_csv(
        args.output_dir / "per_source_evaluation.csv", index=False
    )

    save_tree_files(
        full_tree,
        "full_tree",
        args.output_dir,
        flat_feature_names,
        args.export_text_depth,
    )
    save_tree_files(
        pruned_tree,
        "pruned_tree",
        args.output_dir,
        flat_feature_names,
        args.export_text_depth,
    )
    save_tree_importances(
        full_tree,
        "full_tree",
        args.output_dir,
        flat_feature_names,
        base_feature_names,
        args.window_size,
    )
    save_tree_importances(
        pruned_tree,
        "pruned_tree",
        args.output_dir,
        flat_feature_names,
        base_feature_names,
        args.window_size,
    )

    trustee_details = {
        "top_features": trustee.get_top_features(top_k=args.top_k),
        "top_nodes": trustee.get_top_nodes(top_k=args.top_k),
        "top_branches": trustee.get_top_branches(top_k=args.top_k),
        "leaves_by_level": trustee.get_leaves_by_level(),
        "samples_by_level": trustee.get_samples_by_level(),
    }
    with (args.output_dir / "trustee_details.json").open("w", encoding="utf-8") as handle:
        json.dump(to_builtin(trustee_details), handle, indent=2, default=json_default)

    config = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "fit_data_dir": str(args.fit_data_dir),
        "eval_data_dir": str(args.eval_data_dir),
        "threshold": args.threshold,
        "in_channels": args.in_channels,
        "window_size": args.window_size,
        "hidden_channels": args.hidden_channels,
        "dropout": args.dropout,
        "fit_samples": len(X_fit),
        "eval_samples": len(X_eval),
        "balance_fit": args.balance_fit,
        "balance_eval": args.balance_eval,
        "seed": args.seed,
        "top_k": args.top_k,
        "num_iter": args.num_iter,
        "num_stability_iter": args.num_stability_iter,
        "num_samples": args.num_samples,
        "trustee_train_size": args.trustee_train_size,
        "max_depth": args.max_depth,
        "max_leaf_nodes": args.max_leaf_nodes,
        "ccp_alpha": args.ccp_alpha,
        "base_feature_names": base_feature_names,
        "feature_groups": {
            name: channel_feature_group(idx) for idx, name in enumerate(base_feature_names)
        },
        "fit_files": [pair.__dict__ for pair in fit_pairs],
        "eval_files": [pair.__dict__ for pair in eval_pairs],
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, default=json_default)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(reports, handle, indent=2, default=json_default)

    print(json.dumps(reports["trustee_training_summary"], indent=2))
    print("Held-out pruned-tree fidelity vs CNN:")
    print(json.dumps(reports["held_out_fidelity"]["pruned_tree_vs_cnn"], indent=2))
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

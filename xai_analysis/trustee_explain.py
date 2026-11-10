#!/usr/bin/env python3
"""Extract a global Trustee decision-tree explanation from DilatedCAN1DCNN.

Supports two feature representations for the surrogate tree:

  --feature-mode raw         (default) Flatten each (82, 64) window to 5,248
                             position-bound features. Original behaviour.

  --feature-mode aggregated  Compute per-channel statistics over the 64
                             message positions (default: max,mean,std,min),
                             yielding 82*4 = 328 position-invariant features.
                             Designed to match the CNN's global-max-pooling
                             structure, so the tree operates in a space
                             aligned with the CNN's position-invariant logic.

In aggregated mode the CNN cannot be queried on aggregated rows (aggregation
is lossy), so CNN predictions are precomputed on the original 3D windows and
served to Trustee through an exact lookup expert keyed on the byte content
of each aggregated row. Identical windows that collide onto the same
aggregated row with conflicting CNN labels are resolved by majority vote and
reported as the "representation ambiguity rate" (a lower bound on the
infidelity attributable to the aggregation itself).

Expected data layout
--------------------
DATA_DIR/
    anything_X.npy   # shape (N, 82, 64)
    anything_y.npy   # shape (N,), labels 0=benign, 1=attack
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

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


# =============================================================================
# NEW: per-channel aggregation over the window (position) axis
# =============================================================================
AGG_STAT_FUNCS = {
    "max": np.max,
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "median": np.median,
}


def parse_agg_stats(spec: str) -> list[str]:
    stats = [s.strip().lower() for s in spec.split(",") if s.strip()]
    unknown = [s for s in stats if s not in AGG_STAT_FUNCS]
    if unknown:
        raise ValueError(
            f"Unknown aggregation stats: {unknown}. "
            f"Available: {sorted(AGG_STAT_FUNCS)}"
        )
    if not stats:
        raise ValueError("At least one aggregation stat is required.")
    return stats


def aggregate_windows(X_3d: np.ndarray, stat_names: list[str]) -> np.ndarray:
    """(N, C, W) -> (N, C * S) with channel-major layout.

    Flat index layout: flat_idx = channel * S + stat_idx, i.e. for each
    channel its S statistics are contiguous. Verified to match
    aggregated_feature_names() ordering.
    """
    parts = [AGG_STAT_FUNCS[s](X_3d, axis=2) for s in stat_names]  # each (N, C)
    stacked = np.stack(parts, axis=2)                              # (N, C, S)
    return np.ascontiguousarray(
        stacked.reshape(len(X_3d), -1), dtype=np.float32
    )


def aggregated_feature_names(
    base_names: list[str], stat_names: list[str]
) -> list[str]:
    # Must mirror aggregate_windows layout: channel-major, stat-minor.
    return [
        f"{base_name}__{stat}"
        for base_name in base_names
        for stat in stat_names
    ]

BINARY_CHANNELS_DEFAULT = frozenset(range(68, 79))  # interface can0-9 (68-77) + protocol (78)


def typed_selection(
    in_channels: int,
    agg_stats: list[str],
    binary_channels: frozenset[int],
    binary_stats: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Column selection for typed aggregation over the uniform layout.

    Binary channels (one-hot / indicator) keep only `binary_stats`;
    continuous channels keep all `agg_stats`. Returns:
        keep_indices : columns to select from the uniform (C*S) aggregation
        channel_of   : base-channel index of each kept column
        stat_of      : stat name of each kept column
    Derived jointly so features, names, and importances stay aligned
    by construction.
    """
    missing = [s for s in binary_stats if s not in agg_stats]
    if missing:
        raise ValueError(
            f"binary agg stats {missing} must be a subset of --agg-stats {agg_stats}"
        )
    n_stats = len(agg_stats)
    keep, channel_of, stat_of = [], [], []
    for channel in range(in_channels):
        allowed = binary_stats if channel in binary_channels else agg_stats
        for stat_index, stat in enumerate(agg_stats):
            if stat in allowed:
                keep.append(channel * n_stats + stat_index)
                channel_of.append(channel)
                stat_of.append(stat)
    return (
        np.asarray(keep, dtype=np.int64),
        np.asarray(channel_of, dtype=np.int64),
        stat_of,
    )


def save_tree_importances_mapped(
    estimator: Any,
    prefix: str,
    output_dir: Path,
    flat_names: list[str],
    base_names: list[str],
    channel_of: np.ndarray,
    stat_of: list[str],
) -> None:
    """Ragged-layout importance export (typed aggregation).

    Same outputs as save_tree_importances, but the flat->(channel, stat)
    mapping is given explicitly instead of assumed uniform.
    """
    importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
    if len(importances) != len(flat_names):
        raise ValueError(
            f"Importance length {len(importances)} != {len(flat_names)} features."
        )

    df = pd.DataFrame(
        {
            "flat_index": np.arange(len(flat_names)),
            "feature": flat_names,
            "importance": importances,
            "channel_index": channel_of,
            "channel": [base_names[c] for c in channel_of],
            "feature_group": [channel_feature_group(int(c)) for c in channel_of],
            "stat": stat_of,
        }
    ).sort_values("importance", ascending=False)
    df.to_csv(output_dir / f"{prefix}_flat_feature_importance.csv", index=False)

    channel_df = (
        df.groupby(["channel_index", "channel", "feature_group"], as_index=False)[
            "importance"
        ]
        .sum()
        .rename(columns={"importance": "importance_sum"})
        .sort_values("importance_sum", ascending=False)
    )
    channel_df.to_csv(output_dir / f"{prefix}_channel_importance.csv", index=False)

    group_df = (
        channel_df.groupby("feature_group", as_index=False)["importance_sum"]
        .sum()
        .sort_values("importance_sum", ascending=False)
    )
    total = float(group_df["importance_sum"].sum())
    group_df["importance_fraction"] = (
        group_df["importance_sum"] / total if total > 0 else 0.0
    )
    group_df.to_csv(output_dir / f"{prefix}_feature_group_importance.csv", index=False)

    stat_df = (
        df.groupby("stat", as_index=False)["importance"]
        .sum()
        .rename(columns={"importance": "importance_sum"})
        .sort_values("importance_sum", ascending=False)
    )
    stat_df.to_csv(output_dir / f"{prefix}_stat_importance.csv", index=False)


# =============================================================================
# NEW: exact-lookup expert serving precomputed CNN predictions
# =============================================================================
class PrecomputedLookupExpert(ClassifierMixin, BaseEstimator):
    """Serve precomputed CNN labels for known (aggregated) feature rows.

    Aggregation is lossy, so the CNN cannot be run on aggregated rows.
    Instead, CNN predictions are computed once on the original 3D windows,
    and this expert answers Trustee's queries by exact byte-level lookup of
    each float32 row. Trustee only ever queries rows drawn from the fitted
    dataset, so every query must hit; a miss raises immediately (fail loud).

    Rows that collide (identical aggregated features) with conflicting CNN
    labels are resolved by majority vote (ties -> attack=1, the conservative
    choice for an IDS). Conflict statistics are exposed via .ambiguity_stats.
    """

    def __init__(self) -> None:
        self._table: dict[bytes, np.int64] = {}
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.ambiguity_stats: dict[str, Any] = {}

    @classmethod
    def build(
        cls, X_rows: np.ndarray, cnn_labels: np.ndarray
    ) -> tuple["PrecomputedLookupExpert", np.ndarray]:
        """Build the lookup table; return (expert, resolved_labels).

        resolved_labels[i] is the label the expert will actually return for
        row i (equal to cnn_labels[i] except on conflicting collisions).
        """
        if X_rows.dtype != np.float32 or not X_rows.flags["C_CONTIGUOUS"]:
            X_rows = np.ascontiguousarray(X_rows, dtype=np.float32)

        groups: dict[bytes, list[int]] = defaultdict(list)
        for index in range(len(X_rows)):
            groups[X_rows[index].tobytes()].append(index)

        expert = cls()
        n_collision_rows = 0
        n_conflict_groups = 0
        n_conflict_rows = 0

        for key, indices in groups.items():
            labels = cnn_labels[indices]
            if len(indices) > 1:
                n_collision_rows += len(indices)
            if labels.min() != labels.max():
                n_conflict_groups += 1
                n_conflict_rows += len(indices)
                n_attack = int((labels == 1).sum())
                # Majority vote; ties resolved towards attack.
                resolved = np.int64(1 if 2 * n_attack >= len(labels) else 0)
            else:
                resolved = np.int64(labels[0])
            expert._table[key] = resolved

        resolved_labels = np.empty(len(X_rows), dtype=np.int64)
        for index in range(len(X_rows)):
            resolved_labels[index] = expert._table[X_rows[index].tobytes()]

        expert.ambiguity_stats = {
            "n_rows": int(len(X_rows)),
            "n_unique_rows": int(len(groups)),
            "n_rows_in_collisions": int(n_collision_rows),
            "n_conflict_groups": int(n_conflict_groups),
            "n_rows_with_label_conflict": int(n_conflict_rows),
            "ambiguity_rate": float(n_conflict_rows / max(len(X_rows), 1)),
            "n_labels_changed_by_resolution": int(
                (resolved_labels != np.asarray(cnn_labels, dtype=np.int64)).sum()
            ),
        }
        return expert, resolved_labels

    def fit(self, X: Any, y: Any = None) -> "PrecomputedLookupExpert":
        return self

    def predict(self, X: Any) -> np.ndarray:
        rows = np.ascontiguousarray(np.asarray(X), dtype=np.float32)
        if rows.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {rows.shape}.")

        out = np.empty(len(rows), dtype=np.int64)
        for index in range(len(rows)):
            key = rows[index].tobytes()
            label = self._table.get(key)
            if label is None:
                raise KeyError(
                    "Lookup expert received a row that was not part of the "
                    "fitted dataset. Trustee should only query rows from the "
                    "data passed to fit(); check for dtype or feature-order "
                    "changes upstream."
                )
            out[index] = label
        return out

    def predict_proba(self, X: Any) -> np.ndarray:
        attack = self.predict(X).astype(np.float64)
        return np.column_stack((1.0 - attack, attack))


# =============================================================================
# Checkpoint loading (unchanged)
# =============================================================================
def load_cnn(
    checkpoint_path: Path,
    device: torch.device,
    in_channels: int = 82,
    hidden_channels: int = 64,
    dropout: float = 0.3,
) -> tuple[nn.Module, dict[str, Any]]:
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
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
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


# =============================================================================
# sklearn-style CNN wrapper (unchanged; used to precompute/evaluate CNN)
# =============================================================================
class TorchCNNExpert(ClassifierMixin, BaseEstimator):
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
                raise ValueError(
                    f"Expected 3D input (*, {expected[0]}, {expected[1]}), "
                    f"got {array.shape}."
                )
            windows = array
        elif array.ndim == 2:
            expected_features = self.in_channels * self.window_size
            if array.shape[1] != expected_features:
                raise ValueError(
                    f"Expected {expected_features} flattened features, "
                    f"got {array.shape[1]}."
                )
            windows = array.reshape(-1, self.in_channels, self.window_size)
        else:
            raise ValueError(f"Expected 2D or 3D input, got shape {array.shape}.")

        probabilities: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(windows), self.inference_batch_size):
                batch_np = np.ascontiguousarray(
                    windows[start : start + self.inference_batch_size],
                    dtype=np.float32,
                )
                batch = torch.from_numpy(batch_np).to(
                    self.device, non_blocking=True
                )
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


# =============================================================================
# Memory-conscious NPY sampling (unchanged)
# =============================================================================
@dataclass(frozen=True)
class NpyPair:
    x_path: Path
    y_path: Path
    source: str
    n_samples: int
    n_benign: int
    n_attack: int


def discover_npy_pairs(
    data_dir: Path, in_channels: int, window_size: int
) -> list[NpyPair]:
    pairs: list[NpyPair] = []
    x_paths = sorted(data_dir.rglob("*_X.npy"))
    if not x_paths:
        raise FileNotFoundError(f"No *_X.npy files found under {data_dir}")

    for x_path in x_paths:
        y_path = x_path.with_name(x_path.name.replace("_X.npy", "_y.npy"))
        if not y_path.exists():
            raise FileNotFoundError(
                f"Missing matching label file for {x_path}: {y_path}"
            )

        X = np.load(x_path, mmap_mode="r")
        y = np.load(y_path, mmap_mode="r")
        if X.ndim != 3 or tuple(X.shape[1:]) != (in_channels, window_size):
            raise ValueError(
                f"Unexpected X shape in {x_path}: {X.shape}; "
                f"expected (N, {in_channels}, {window_size})."
            )
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(
                f"X/y length mismatch: {x_path} {X.shape}, {y_path} {y.shape}"
            )

        y_int = np.asarray(y, dtype=np.int64)
        unique = np.unique(y_int)
        if not set(unique.tolist()).issubset({0, 1}):
            raise ValueError(
                f"Labels must be binary 0/1 in {y_path}; found {unique.tolist()}"
            )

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
    capacities_arr = np.asarray(capacities, dtype=np.int64)
    quota = int(min(max(quota, 0), capacities_arr.sum()))
    if quota == 0 or capacities_arr.sum() == 0:
        return [0] * len(capacities)

    raw = quota * capacities_arr / capacities_arr.sum()
    allocation = np.minimum(np.floor(raw).astype(np.int64), capacities_arr)
    remaining = quota - int(allocation.sum())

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


def balanced_class_quotas(
    total_requested: int, total_benign: int, total_attack: int
) -> tuple[int, int]:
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
        raise ValueError(
            "max_samples must be positive and data directory must be non-empty."
        )

    selections: list[tuple[int, np.ndarray]] = []

    if balance_binary:
        total_benign = sum(pair.n_benign for pair in pairs)
        total_attack = sum(pair.n_attack for pair in pairs)
        q0, q1 = balanced_class_quotas(requested, total_benign, total_attack)

        per_file_q0 = allocate_proportionally([p.n_benign for p in pairs], q0)
        per_file_q1 = allocate_proportionally([p.n_attack for p in pairs], q1)

        for file_idx, (pair, file_q0, file_q1) in enumerate(
            zip(pairs, per_file_q0, per_file_q1)
        ):
            y = np.load(pair.y_path, mmap_mode="r")
            chosen_parts: list[np.ndarray] = []
            if file_q0:
                candidates0 = np.flatnonzero(np.asarray(y) == 0)
                chosen_parts.append(
                    rng.choice(candidates0, size=file_q0, replace=False)
                )
            if file_q1:
                candidates1 = np.flatnonzero(np.asarray(y) == 1)
                chosen_parts.append(
                    rng.choice(candidates1, size=file_q1, replace=False)
                )
            if chosen_parts:
                selections.append(
                    (file_idx, np.concatenate(chosen_parts).astype(np.int64))
                )
    else:
        per_file_quota = allocate_proportionally(
            [p.n_samples for p in pairs], requested
        )
        for file_idx, (pair, file_quota) in enumerate(zip(pairs, per_file_quota)):
            if file_quota:
                chosen = rng.choice(
                    pair.n_samples, size=file_quota, replace=False
                ).astype(np.int64)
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


# =============================================================================
# Feature names and reporting
# =============================================================================
def default_can_feature_names(in_channels: int) -> list[str]:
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


def load_base_feature_names(
    path: Optional[Path], in_channels: int
) -> list[str]:
    if path is None:
        return default_can_feature_names(in_channels)

    with path.open("r", encoding="utf-8") as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        raise ValueError("Feature-name JSON must contain a list of strings.")
    if len(names) != in_channels:
        raise ValueError(
            f"Expected {in_channels} base feature names, found {len(names)}."
        )
    return names


def channel_feature_group(channel_index: int) -> str:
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
        raise TypeError(
            f"Object of type {type(value).__name__} is not JSON serializable"
        )
    return converted


def binary_metrics(
    y_reference: np.ndarray, y_prediction: np.ndarray
) -> dict[str, Any]:
    cm = confusion_matrix(y_reference, y_prediction, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_reference, y_prediction)),
        "macro_f1": float(
            f1_score(y_reference, y_prediction, average="macro", zero_division=0)
        ),
        "attack_precision": float(
            precision_score(y_reference, y_prediction, pos_label=1, zero_division=0)
        ),
        "attack_recall": float(
            recall_score(y_reference, y_prediction, pos_label=1, zero_division=0)
        ),
        "attack_f1": float(
            f1_score(y_reference, y_prediction, pos_label=1, zero_division=0)
        ),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }


def classification_report_dict(
    y_reference: np.ndarray, y_prediction: np.ndarray
) -> dict[str, Any]:
    return classification_report(
        y_reference,
        y_prediction,
        labels=[0, 1],
        target_names=["benign", "attack"],
        zero_division=0,
        output_dict=True,
    )


# =============================================================================
# CHANGED: generalized importance export for both feature layouts
# =============================================================================
def save_tree_importances(
    estimator: Any,
    prefix: str,
    output_dir: Path,
    flat_names: list[str],
    base_names: list[str],
    values_per_channel: int,
    value_axis_name: str,
    value_labels: list[str],
) -> None:
    """Export importances for a flat layout of (channel, value) pairs.

    raw mode:        values_per_channel=window_size, value_axis_name=
                     "message_position", value_labels=["00", "01", ...]
    aggregated mode: values_per_channel=len(stats), value_axis_name="stat",
                     value_labels=["max", "mean", ...]
    Both layouts are channel-major: flat_idx = channel * values_per_channel + v.
    """
    importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
    if len(importances) != len(base_names) * values_per_channel:
        raise ValueError(
            f"Importance length {len(importances)} does not match "
            f"{len(base_names)} channels x {values_per_channel} values."
        )

    order = np.argsort(-importances)
    ordered_channels = order // values_per_channel
    flat_df = pd.DataFrame(
        {
            "flat_index": order,
            "feature": [flat_names[idx] for idx in order],
            "importance": importances[order],
            "channel_index": ordered_channels,
            "feature_group": [
                channel_feature_group(int(idx)) for idx in ordered_channels
            ],
            value_axis_name: [
                value_labels[idx % values_per_channel] for idx in order
            ],
        }
    )
    flat_df.to_csv(
        output_dir / f"{prefix}_flat_feature_importance.csv", index=False
    )

    matrix = importances.reshape(len(base_names), values_per_channel)
    channel_indices = np.arange(len(base_names))
    channel_df = pd.DataFrame(
        {
            "channel_index": channel_indices,
            "channel": base_names,
            "feature_group": [
                channel_feature_group(int(idx)) for idx in channel_indices
            ],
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
    group_df.to_csv(
        output_dir / f"{prefix}_feature_group_importance.csv", index=False
    )

    value_df = pd.DataFrame(
        {
            value_axis_name: value_labels,
            "importance_sum": matrix.sum(axis=0),
        }
    ).sort_values("importance_sum", ascending=False)
    value_df.to_csv(
        output_dir / f"{prefix}_{value_axis_name}_importance.csv", index=False
    )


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
            "full_tree_fidelity_macro_f1": f1_score(
                expert, full, average="macro", zero_division=0
            ),
            "pruned_tree_fidelity_accuracy": accuracy_score(expert, pruned),
            "pruned_tree_fidelity_macro_f1": f1_score(
                expert, pruned, average="macro", zero_division=0
            ),
            "cnn_truth_macro_f1": f1_score(
                y_true, expert, average="macro", zero_division=0
            ),
            "full_tree_truth_macro_f1": f1_score(
                y_true, full, average="macro", zero_division=0
            ),
            "pruned_tree_truth_macro_f1": f1_score(
                y_true, pruned, average="macro", zero_division=0
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Main
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fit-data-dir", type=Path, required=True)
    parser.add_argument("--eval-data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)

    # NEW: feature representation for the surrogate tree.
    parser.add_argument(
        "--feature-mode",
        choices=["raw", "aggregated"],
        default="raw",
        help=(
            "raw: flatten (82,64) to 5248 position-bound features "
            "(original behaviour). aggregated: per-channel statistics over "
            "the window axis, position-invariant."
        ),
    )
    parser.add_argument(
        "--agg-stats",
        type=str,
        default="max,mean,std,min",
        help=(
            "Comma-separated per-channel statistics for aggregated mode. "
            f"Available: {sorted(AGG_STAT_FUNCS)}."
        ),
    )

    parser.add_argument(
        "--binary-agg-stats",
        type=str,
        default=None,
        help=(
            "Typed aggregation: comma-separated stats to keep for BINARY "
            "channels (interface one-hot + protocol), e.g. 'mean' or "
            "'mean,max'. Must be a subset of --agg-stats. Continuous "
            "channels keep all --agg-stats. Default None = uniform "
            "aggregation (original behaviour)."
        ),
    )

    parser.add_argument("--in-channels", type=int, default=82)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--inference-batch-size", type=int, default=1024)

    parser.add_argument("--fit-samples", type=int, default=10000)
    parser.add_argument("--eval-samples", type=int, default=20000)
    parser.add_argument("--balance-fit", action="store_true")
    parser.add_argument("--balance-eval", action="store_true")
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
    parser.add_argument("--feature-names-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU.")
    device = torch.device("cuda")

    agg_stats = parse_agg_stats(args.agg_stats)

    model, checkpoint_metadata = load_cnn(
        checkpoint_path=args.checkpoint,
        device=device,
        in_channels=args.in_channels,
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
    )
    cnn_expert = TorchCNNExpert(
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

    base_feature_names = load_base_feature_names(
        args.feature_names_json, args.in_channels
    )

    ambiguity_stats: dict[str, Any] = {}

    # -------------------------------------------------------------------
    # CHANGED: build tree features + Trustee expert according to mode.
    # CNN predictions for evaluation are always computed on 3D windows.
    # -------------------------------------------------------------------
    if args.feature_mode == "raw":
        X_fit = np.ascontiguousarray(
            X_fit_3d.reshape(len(X_fit_3d), -1), dtype=np.float32
        )
        X_eval_tree = np.ascontiguousarray(
            X_eval_3d.reshape(len(X_eval_3d), -1), dtype=np.float32
        )
        flat_feature_names = flatten_feature_names(
            base_feature_names, args.window_size
        )
        values_per_channel = args.window_size
        value_axis_name = "message_position"
        value_labels = [f"{p:02d}" for p in range(args.window_size)]

        trustee_expert: Any = cnn_expert

        # Sanity check: wrapper predictions on 3D and flat inputs must match.
        sanity_n = min(64, len(X_fit))
        flat_predictions = cnn_expert.predict(X_fit[:sanity_n])
        reshaped_predictions = cnn_expert.predict(
            X_fit[:sanity_n].reshape(-1, args.in_channels, args.window_size)
        )
        if not np.array_equal(flat_predictions, reshaped_predictions):
            raise RuntimeError("Flatten/reshape sanity check failed.")

    else:  # aggregated
        print(
            f"Aggregating windows with per-channel stats {agg_stats} "
            f"-> {args.in_channels * len(agg_stats)} features..."
        )

        X_fit = aggregate_windows(X_fit_3d, agg_stats)
        X_eval_tree = aggregate_windows(X_eval_3d, agg_stats)

        if args.binary_agg_stats is not None:
            binary_stats = parse_agg_stats(args.binary_agg_stats)
            keep_idx, channel_of, stat_of = typed_selection(
                args.in_channels, agg_stats,
                BINARY_CHANNELS_DEFAULT, binary_stats,
            )
            X_fit = np.ascontiguousarray(X_fit[:, keep_idx])
            X_eval_tree = np.ascontiguousarray(X_eval_tree[:, keep_idx])
            flat_feature_names = [
                f"{base_feature_names[c]}__{s}"
                for c, s in zip(channel_of, stat_of)
            ]
            print(
                f"Typed aggregation: binary channels keep {binary_stats}, "
                f"features {args.in_channels * len(agg_stats)} -> {len(keep_idx)}"
            )
        else:
            keep_idx, channel_of, stat_of = None, None, None
            flat_feature_names = aggregated_feature_names(
                base_feature_names, agg_stats
            )

        values_per_channel = len(agg_stats)
        value_axis_name = "stat"
        value_labels = list(agg_stats)

        print("Precomputing CNN predictions on fit windows...")
        y_cnn_fit = cnn_expert.predict(X_fit_3d)

        trustee_expert, resolved_fit_labels = PrecomputedLookupExpert.build(
            X_fit, y_cnn_fit
        )
        ambiguity_stats = trustee_expert.ambiguity_stats
        print(
            "Aggregation ambiguity: "
            f"{ambiguity_stats['n_rows_with_label_conflict']} of "
            f"{ambiguity_stats['n_rows']} fit rows "
            f"({ambiguity_stats['ambiguity_rate']:.4%}) collide with a "
            "conflicting CNN label (resolved by majority vote)."
        )

        # Sanity check: full lookup coverage on the fit matrix.
        if not np.array_equal(
            trustee_expert.predict(X_fit), resolved_fit_labels
        ):
            raise RuntimeError("Lookup expert coverage check failed.")

    del X_fit_3d  # 3D fit windows no longer needed.

    fit_manifest.to_csv(args.output_dir / "fit_sample_manifest.csv", index=False)
    eval_manifest.to_csv(args.output_dir / "eval_sample_manifest.csv", index=False)

    print(
        f"Fit sample: X={X_fit.shape}, "
        f"benign={(y_fit == 0).sum()}, attack={(y_fit == 1).sum()}"
    )
    print(
        f"Eval sample: X_tree={X_eval_tree.shape}, "
        f"benign={(y_eval == 0).sum()}, attack={(y_eval == 1).sum()}"
    )

    print("Fitting Trustee...")
    trustee = ClassificationTrustee(expert=trustee_expert)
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
    # CHANGED: CNN is always evaluated on the original 3D windows.
    cnn_prediction = cnn_expert.predict(X_eval_3d)
    cnn_probability = cnn_expert.predict_proba(X_eval_3d)[:, 1]
    full_prediction = full_tree.predict(X_eval_tree).astype(np.int64)
    pruned_prediction = pruned_tree.predict(X_eval_tree).astype(np.int64)

    reports = {
        "feature_mode": args.feature_mode,
        "agg_stats": agg_stats if args.feature_mode == "aggregated" else None,
        "aggregation_ambiguity": ambiguity_stats or None,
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
    predictions_df.to_csv(
        args.output_dir / "evaluation_predictions.csv", index=False
    )
    per_source_evaluation(predictions_df).to_csv(
        args.output_dir / "per_source_evaluation.csv", index=False
    )

    for estimator, prefix in ((full_tree, "full_tree"), (pruned_tree, "pruned_tree")):
        save_tree_files(
            estimator, prefix, args.output_dir,
            flat_feature_names, args.export_text_depth,
        )
        if args.feature_mode == "aggregated" and args.binary_agg_stats is not None:
            save_tree_importances_mapped(
                estimator, prefix, args.output_dir,
                flat_feature_names, base_feature_names,
                channel_of, stat_of,
            )
        else:
            save_tree_importances(
                estimator, prefix, args.output_dir,
                flat_feature_names, base_feature_names,
                values_per_channel, value_axis_name, value_labels,
            )

    trustee_details = {
        "top_features": trustee.get_top_features(top_k=args.top_k),
        "top_nodes": trustee.get_top_nodes(top_k=args.top_k),
        "top_branches": trustee.get_top_branches(top_k=args.top_k),
        "leaves_by_level": trustee.get_leaves_by_level(),
        "samples_by_level": trustee.get_samples_by_level(),
    }
    with (args.output_dir / "trustee_details.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(to_builtin(trustee_details), handle, indent=2, default=json_default)

    config = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "fit_data_dir": str(args.fit_data_dir),
        "eval_data_dir": str(args.eval_data_dir),
        "threshold": args.threshold,
        "feature_mode": args.feature_mode,
        "agg_stats": agg_stats if args.feature_mode == "aggregated" else None,
        "aggregation_ambiguity": ambiguity_stats or None,
        "in_channels": args.in_channels,
        "window_size": args.window_size,
        "hidden_channels": args.hidden_channels,
        "dropout": args.dropout,
        "fit_samples": len(X_fit),
        "eval_samples": len(X_eval_tree),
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
        "tree_feature_count": len(flat_feature_names),
        "feature_groups": {
            name: channel_feature_group(idx)
            for idx, name in enumerate(base_feature_names)
        },
        "fit_files": [pair.__dict__ for pair in fit_pairs],
        "eval_files": [pair.__dict__ for pair in eval_pairs],
        "binary_agg_stats": (
            parse_agg_stats(args.binary_agg_stats)
            if args.binary_agg_stats else None
        ),
        "tree_feature_names": flat_feature_names,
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

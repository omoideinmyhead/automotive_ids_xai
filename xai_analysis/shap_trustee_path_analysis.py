#!/usr/bin/env python3
"""Systematic SHAP-Trustee agreement analysis (per-DT-path SHAP).

Implements the "systematic approach" for relating Trustee global explanations
to SHAP local explanations, adapted to the aggregated-feature Trustee setup:

For each root-to-leaf path P of the (pruned) Trustee tree:
    D  = evaluation windows routed to that leaf (via tree.apply)
    T  = set of BASE CHANNELS of the aggregated features tested along P
         (e.g. `delta_same_id_interface__min` -> `delta_same_id_interface`)
    S  = channel ranking by mean |SHAP| computed ONLY on D
         (GradientExplainer on the raw (82, 64) windows, marginalised
          over window positions -> per-channel scores)

Reported per leaf:
    - rank of every T-channel in S (leaf-conditional rank)
    - rank of every T-channel in the pooled ranking over all explained
      samples (global reference), and the rank shift
    - containment T subset-of S@k for k in --top-k-list

Notes / adaptations vs. the original protocol:
    - KernelSHAP is replaced by GradientExplainer (KernelSHAP is infeasible
      on 5248-dim raw inputs); aggregation of |SHAP| is identical.
    - The tree operates on (channel, stat) aggregated features while SHAP
      attributes raw (channel, position) cells, so the containment test is
      performed after projecting both sides onto the shared channel axis.

Usage:
    python shap_trustee_path_analysis.py \
        --trustee-output-dir trustee_outputs/natural_fit_10k_iter50_stab10_samples3000 \
        --checkpoint ~/outputs/best_dilated_cnn.pt \
        [--tree pruned] [--per-leaf-samples 300] [--background-size 200]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Aggregation (must match trustee_explain.py exactly)
# ---------------------------------------------------------------------------
AGG_STAT_FUNCS = {
    "max": np.max,
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "median": np.median,
}


def aggregate_windows(X_3d: np.ndarray, stat_names: list[str]) -> np.ndarray:
    parts = [AGG_STAT_FUNCS[s](X_3d, axis=2) for s in stat_names]
    stacked = np.stack(parts, axis=2)  # (N, C, S), channel-major flatten
    return np.ascontiguousarray(stacked.reshape(len(X_3d), -1), dtype=np.float32)


# ---------------------------------------------------------------------------
# Tree path utilities (verified against sklearn apply routing)
# ---------------------------------------------------------------------------
def extract_leaf_paths(tree_) -> dict[int, list[tuple[int, float, str]]]:
    """{leaf_node_id: [(flat_feature_idx, threshold, '<='|'>'), ...]}

    Leaf test uses CHILDREN (== -1), not `feature < 0`: Trustee's top-k
    pruning truncates internal nodes into leaves by setting children to -1
    while leaving stale feature/threshold values, so a feature-based test
    follows child index -1 (numpy negative indexing) into a cycle.
    Iterative traversal with a visited guard, safe for huge full trees too.
    """
    paths: dict[int, list[tuple[int, float, str]]] = {}
    stack: list[tuple[int, list]] = [(0, [])]
    visited: set[int] = set()
    while stack:
        node, path = stack.pop()
        if node in visited:
            raise ValueError(
                f"Cycle detected at node {node}: tree metadata inconsistent."
            )
        visited.add(node)
        left = int(tree_.children_left[node])
        right = int(tree_.children_right[node])
        if left == -1 or right == -1:      # sklearn TREE_LEAF / Trustee-pruned stub
            paths[node] = list(path)
            continue
        feature = int(tree_.feature[node])
        threshold = float(tree_.threshold[node])
        stack.append((left, path + [(feature, threshold, "<=")]))
        stack.append((right, path + [(feature, threshold, ">")]))
    return paths


# path_channels 替换为:
def path_channels_by_name(path, name_to_channel):
    seen = []
    for flat_idx, _, _ in path:
        c = name_to_channel[flat_idx]
        if c not in seen:
            seen.append(c)
    return seen

# path_to_readable 替换为直接用名字:
def path_to_readable_by_name(path, tree_feature_names):
    return "  AND  ".join(
        f"{tree_feature_names[f]} {op} {t:.4f}" for f, t, op in path
    )


# ---------------------------------------------------------------------------
# Window loading from the Trustee eval manifest
# ---------------------------------------------------------------------------
def load_windows_from_manifest(
    manifest: pd.DataFrame, data_dir: Path
) -> np.ndarray:
    arrays = []
    cache: dict[str, np.ndarray] = {}
    try:
        for row in manifest.itertuples(index=False):
            x_path = str(data_dir / f"{row.source}_X.npy")
            if x_path not in cache:
                cache[x_path] = np.load(x_path, mmap_mode="r", allow_pickle=False)
            arrays.append(
                np.array(
                    cache[x_path][int(row.local_index)],
                    dtype=np.float32,
                    order="C",
                    copy=True,
                )
            )
    finally:
        for arr in cache.values():
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
    return np.stack(arrays, axis=0)


# ---------------------------------------------------------------------------
# SHAP (lazy torch/shap imports so tree utilities stay importable/testable)
# ---------------------------------------------------------------------------
def compute_channel_shap(
    model,
    device,
    background: np.ndarray,
    explain: np.ndarray,
    batch_limit: int = 512,
):
    """Return (per_sample_channel_shap (N, C), raw shap (N, C, W))."""
    import torch
    import torch.nn as nn
    import shap

    class ShapModel(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            return self.base(x).unsqueeze(1)

    wrapped = ShapModel(model).to(device).eval()
    background_tensor = torch.from_numpy(background).to(device)
    explainer = shap.GradientExplainer(wrapped, background_tensor)

    chunks = []
    for start in range(0, len(explain), batch_limit):
        tensor = torch.from_numpy(explain[start : start + batch_limit]).to(device)
        raw = explainer.shap_values(tensor)
        if isinstance(raw, list):
            raw = raw[0]
        raw = np.asarray(raw)
        if raw.ndim == 4 and raw.shape[-1] == 1:
            raw = raw[..., 0]
        chunks.append(raw.astype(np.float32))
    shap_values = np.concatenate(chunks, axis=0)  # (N, C, W)

    per_sample_channel = np.abs(shap_values).mean(axis=2)  # (N, C)
    return per_sample_channel, shap_values


def rank_channels(channel_scores: np.ndarray) -> np.ndarray:
    """channel_scores (C,) -> rank per channel (1 = most important)."""
    order = np.argsort(-channel_scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trustee-output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--tree", choices=["pruned", "full"], default="pruned",
        help="Which saved Trustee tree to analyse.",
    )
    parser.add_argument("--per-leaf-samples", type=int, default=300)
    parser.add_argument("--background-size", type=int, default=200)
    parser.add_argument(
        "--top-k-list", type=int, nargs="+", default=[3, 5, 10],
        help="k values for the T subset-of S@k containment report.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.trustee_output_dir
    rng = np.random.default_rng(args.seed)

    # ---- config from the Trustee run (guarantees consistent metadata) ----
    config = json.loads((out_dir / "config.json").read_text())
    if config.get("feature_mode") != "aggregated":
        raise ValueError(
            "This analysis requires a Trustee run with --feature-mode aggregated."
        )
    

    base_names: list[str] = config["base_feature_names"]
    agg_stats: list[str] = config["agg_stats"]
    n_stats = len(agg_stats)
    eval_data_dir = Path(config["eval_data_dir"])
    fit_data_dir = Path(config["fit_data_dir"])

    # main() 里读 config 后:
    tree_feature_names = config["tree_feature_names"]  # 新 config 才有
    name_to_channel = {}
    for i, fname in enumerate(tree_feature_names):
        base = fname.rsplit("__", 1)[0]
        name_to_channel[i] = base_names.index(base)


    tree = joblib.load(out_dir / f"{args.tree}_tree.joblib")
    paths = extract_leaf_paths(tree.tree_)
    print(f"Loaded {args.tree} tree: {tree.tree_.node_count} nodes, "
          f"{len(paths)} leaves")

    # ---- eval windows: route through the tree --------------------------
    eval_manifest = pd.read_csv(out_dir / "eval_sample_manifest.csv")
    print(f"Loading {len(eval_manifest)} eval windows...")
    X_eval_3d = load_windows_from_manifest(eval_manifest, eval_data_dir)
    # Build the tree's exact feature layout from config (typed or uniform):
    # select the kept columns out of the uniform (C*S) aggregation.
    keep_idx = np.array(
        [
            base_names.index(fname.rsplit("__", 1)[0]) * n_stats
            + agg_stats.index(fname.rsplit("__", 1)[1])
            for fname in tree_feature_names
        ],
        dtype=np.int64,
    )
    X_eval_agg = np.ascontiguousarray(
        aggregate_windows(X_eval_3d, agg_stats)[:, keep_idx]
    )

    if tree.n_features_in_ != X_eval_agg.shape[1]:
        raise ValueError(
            f"Tree expects {tree.n_features_in_} features but layout from "
            f"config gives {X_eval_agg.shape[1]}; joblib and config.json in "
            "this output dir are from different runs."
        )

    leaf_ids = tree.apply(X_eval_agg)
    leaf_classes = tree.predict(X_eval_agg)

    # ---- model + background --------------------------------------------
    import torch
    from model_training.CNN_model import DilatedCAN1DCNN

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    checkpoint = torch.load(
        args.checkpoint.expanduser(), map_location=device, weights_only=False
    )
    model = DilatedCAN1DCNN(
        in_channels=len(base_names),
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    fit_manifest = pd.read_csv(out_dir / "fit_sample_manifest.csv")
    bg_rows = fit_manifest.sample(
        n=min(args.background_size, len(fit_manifest)), random_state=args.seed
    )
    background = load_windows_from_manifest(bg_rows, fit_data_dir)
    print(f"Background windows: {background.shape}")

    # ---- pooled explanation set: union of per-leaf subsamples ----------
    leaf_subsets: dict[int, np.ndarray] = {}
    for leaf in paths:
        members = np.flatnonzero(leaf_ids == leaf)
        if len(members) == 0:
            continue
        if len(members) > args.per_leaf_samples:
            members = rng.choice(members, size=args.per_leaf_samples, replace=False)
        leaf_subsets[leaf] = np.sort(members)

    pooled = np.concatenate(list(leaf_subsets.values()))
    print(f"Explaining {len(pooled)} windows across {len(leaf_subsets)} leaves...")
    per_sample_channel, shap_values = compute_channel_shap(
        model, device, background, X_eval_3d[pooled]
    )
    pos_of = {global_idx: i for i, global_idx in enumerate(pooled)}

    pooled_scores = per_sample_channel.mean(axis=0)
    pooled_ranks = rank_channels(pooled_scores)

    # ---- per-leaf report ------------------------------------------------
    summary_rows = []
    channel_rows = []
    for leaf, members in leaf_subsets.items():
        local = np.array([pos_of[m] for m in members])
        leaf_scores = per_sample_channel[local].mean(axis=0)
        leaf_ranks = rank_channels(leaf_scores)

        T = path_channels_by_name(paths[leaf], name_to_channel)
        readable = path_to_readable_by_name(paths[leaf], tree_feature_names)
        leaf_class = int(tree.tree_.value[leaf][0].argmax())
        n_leaf_total = int((leaf_ids == leaf).sum())

        worst_rank = max(int(leaf_ranks[c]) for c in T)
        row = {
            "leaf_id": int(leaf),
            "leaf_class": "attack" if leaf_class == 1 else "benign",
            "n_eval_in_leaf": n_leaf_total,
            "n_explained": len(members),
            "path": readable,
            "T_channels": ", ".join(base_names[c] for c in T),
            "worst_T_rank_in_leaf": worst_rank,
        }
        for k in args.top_k_list:
            row[f"T_subset_S@{k}"] = bool(worst_rank <= k)
        summary_rows.append(row)

        for c in T:
            channel_rows.append(
                {
                    "leaf_id": int(leaf),
                    "channel": base_names[c],
                    "leaf_rank": int(leaf_ranks[c]),
                    "pooled_rank": int(pooled_ranks[c]),
                    "rank_shift(pooled-leaf)": int(pooled_ranks[c])
                    - int(leaf_ranks[c]),
                    "leaf_mean_abs_shap": float(leaf_scores[c]),
                }
            )

        # full per-leaf channel ranking for the appendix
        pd.DataFrame(
            {
                "channel": base_names,
                "mean_abs_shap": leaf_scores,
                "rank": leaf_ranks,
            }
        ).sort_values("rank").to_csv(
            out_dir / f"path_shap_leaf{leaf}_channel_ranking.csv", index=False
        )

    summary = pd.DataFrame(summary_rows).sort_values("n_eval_in_leaf",
                                                     ascending=False)
    channels = pd.DataFrame(channel_rows)
    summary.to_csv(out_dir / "path_shap_agreement_summary.csv", index=False)
    channels.to_csv(out_dir / "path_shap_T_channel_ranks.csv", index=False)
    np.save(out_dir / "path_shap_values.npy", shap_values)
    np.save(out_dir / "path_shap_explained_indices.npy", pooled)

    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print("\n=== Per-leaf T-vs-S agreement ===")
        print(summary.to_string(index=False))
        print("\n=== T-channel ranks (leaf-conditional vs pooled) ===")
        print(channels.to_string(index=False))
    print(f"\nSaved results to: {out_dir}")


if __name__ == "__main__":
    main()

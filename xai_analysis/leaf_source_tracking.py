import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from shap_trustee_path_analysis import (
    aggregate_windows, load_windows_from_manifest
)

out_dir = Path.home() / "trustee_outputs" / "natural_fit_10k_iter50_stab10_samples3000"
config = json.loads((out_dir / "config.json").read_text())

base_names = config["base_feature_names"]
agg_stats = config["agg_stats"]
n_stats = len(agg_stats)
tree_feature_names = config["tree_feature_names"]


def load_labels_from_manifest(manifest: pd.DataFrame, data_dir: Path) -> np.ndarray:
    """Mirror of load_windows_from_manifest, but for the {source}_y.npy files."""
    labels = np.empty(len(manifest), dtype=np.int64)
    cache: dict[str, np.ndarray] = {}
    try:
        for i, row in enumerate(manifest.itertuples(index=False)):
            y_path = str(data_dir / f"{row.source}_y.npy")
            if y_path not in cache:
                cache[y_path] = np.load(y_path, mmap_mode="r", allow_pickle=False)
            labels[i] = int(cache[y_path][int(row.local_index)])
    finally:
        for arr in cache.values():
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
    return labels


# ---- 共享部分:窗口/标签加载和聚合只做一次 ----
manifest = pd.read_csv(out_dir / "eval_sample_manifest.csv")
eval_data_dir = Path(config["eval_data_dir"])

X_eval = load_windows_from_manifest(manifest, eval_data_dir)
manifest["y_true"] = load_labels_from_manifest(manifest, eval_data_dir)

keep_idx = np.array([
    base_names.index(f.rsplit("__", 1)[0]) * n_stats
    + agg_stats.index(f.rsplit("__", 1)[1])
    for f in tree_feature_names
])
X_agg = aggregate_windows(X_eval, agg_stats)[:, keep_idx]

manifest["category"] = manifest["source"].str.split("/").str[0]
manifest["y_label"] = manifest["y_true"].map({0: "benign", 1: "attack"})

# ---- 要溯源的目标:(树文件, 叶子号, 论文里的名字) ----
targets = [
    ("pruned_tree.joblib", 1,  "p1 / f1 (injection)"),
    ("full_tree.joblib",   94, "f3 (UDS)"),
]

for tree_file, leaf, name in targets:
    tree = joblib.load(out_dir / tree_file)
    leaf_ids = tree.apply(X_agg)
    sel = manifest[leaf_ids == leaf]

    n = len(sel)
    n_tp = int((sel["y_true"] == 1).sum())
    n_fp = n - n_tp

    print(f"\n{'=' * 60}")
    print(f"{name}  [{tree_file}, leaf {leaf}]: {n} windows")
    print(f"ground truth: {n_tp} attack (TP), {n_fp} benign (FP)  "
          f"-> precision {n_tp / n:.4f}")
    print(f"{'=' * 60}")

    print("--- category x true label ---")
    print(pd.crosstab(sel["category"], sel["y_label"]).to_string())

    print("--- per source file x true label ---")
    print(pd.crosstab(sel["source"], sel["y_label"]).to_string())

    fp = sel[sel["y_true"] == 0]
    if len(fp) > 0:
        print("--- false-positive windows by source ---")
        print(fp["source"].value_counts().to_string())
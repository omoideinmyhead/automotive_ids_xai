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

# ---- 共享部分:窗口加载和聚合只做一次 ----
manifest = pd.read_csv(out_dir / "eval_sample_manifest.csv")
X_eval = load_windows_from_manifest(manifest, Path(config["eval_data_dir"]))

keep_idx = np.array([
    base_names.index(f.rsplit("__", 1)[0]) * n_stats
    + agg_stats.index(f.rsplit("__", 1)[1])
    for f in tree_feature_names
])
X_agg = aggregate_windows(X_eval, agg_stats)[:, keep_idx]

manifest["category"] = manifest["source"].str.split("/").str[0]

# ---- 要溯源的目标:(树文件, 叶子号, 论文里的名字) ----
targets = [
    ("pruned_tree.joblib", 1,  "p1 / f1 (flooding)"),
    ("full_tree.joblib",   94, "f3 (UDS)"),
]

for tree_file, leaf, name in targets:
    tree = joblib.load(out_dir / tree_file)
    leaf_ids = tree.apply(X_agg)
    sel = manifest[leaf_ids == leaf]

    print(f"\n{'=' * 60}")
    print(f"{name}  [{tree_file}, leaf {leaf}]: {len(sel)} windows")
    print(f"{'=' * 60}")
    print("--- per category ---")
    print(sel["category"].value_counts().to_string())
    print("--- per source file ---")
    print(sel["source"].value_counts().to_string())
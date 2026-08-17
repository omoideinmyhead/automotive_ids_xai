import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# 按你的实际路径/模块名调整
from shap_trustee_path_analysis import (
    aggregate_windows, load_windows_from_manifest
)

SCRIPT_DIR = Path(__file__).resolve().parent          # .../xai_analysis
out_dir = SCRIPT_DIR.parent / "trustee_outputs_0808/natural_fit_10k_iter50_stab10_samples3000" 
config = json.loads((out_dir / "config.json").read_text())

base_names = config["base_feature_names"]
agg_stats = config["agg_stats"]
n_stats = len(agg_stats)
tree_feature_names = config["tree_feature_names"]

tree = joblib.load(out_dir / "full_tree.joblib")

manifest = pd.read_csv(out_dir / "eval_sample_manifest.csv")
X_eval = load_windows_from_manifest(manifest, Path(config["eval_data_dir"]))

keep_idx = np.array([
    base_names.index(f.rsplit("__", 1)[0]) * n_stats
    + agg_stats.index(f.rsplit("__", 1)[1])
    for f in tree_feature_names
])
X_agg = aggregate_windows(X_eval, agg_stats)[:, keep_idx]

manifest["leaf_id"] = tree.apply(X_agg)

leaf94 = manifest[manifest["leaf_id"] == 94]
print(f"leaf 94: {len(leaf94)} windows")   # 应该是 147
print(leaf94["source"].value_counts())

# 如果 manifest 里有真实标签列(label / y),顺便看标签构成:
# print(leaf94.groupby("source")["label"].value_counts())
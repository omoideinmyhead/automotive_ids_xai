"""
用真实 base value 画单样本 waterfall plot。

前提:主分析脚本里已保存
    np.save(output_dir / "base_value.npy", np.array(base_value))

用法:
    PYTHONPATH=. python xai_analysis/shap_plot_force.py \
        --output_dir ~/shap_outputs/attack_all_categories --sample_idx 145
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from shap_analysis import get_feature_names  # 按你的实际模块路径改


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", type=str, default="~/shap_outputs/attack_all_categories")
    p.add_argument("--sample_idx", type=int, default=0,
                   help="explained_sample_metadata.csv 里的行号 (0-based)")
    p.add_argument("--max_display", type=int, default=15)
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    i = args.sample_idx

    shap_values = np.load(output_dir / "shap_values.npy")        # (N, 82, 64)
    inputs = np.load(output_dir / "explained_inputs.npy")        # (N, 82, 64)
    base = float(np.load(output_dir / "base_value.npy"))
    meta = pd.read_csv(output_dir / "explained_sample_metadata.csv")

    phi = shap_values[i].sum(axis=1)      # timestep 上求和 -> (82,)
    x_display = inputs[i].mean(axis=1).round(3)

    # ---- sanity check:base + sum(phi) 应约等于该样本的真实 logit ----
    row = meta.iloc[i]
    reconstructed_prob = sigmoid(base + phi.sum())
    print(f"Sample {i}: outcome={row.outcome}, category={row.category}")
    print(f"  base value (mean background logit): {base:.4f}")
    print(f"  base + sum(phi) -> prob: {reconstructed_prob:.4f}")
    print(f"  model prob_attack from metadata:    {row.prob_attack:.4f}")
    print("  (GradientExplainer 是采样近似,两者相差 ~0.05 以内属正常)")

    exp = shap.Explanation(
        values=phi,
        base_values=base,
        data=x_display,
        feature_names=get_feature_names(),
    )

    shap.plots.waterfall(exp, max_display=args.max_display, show=False)
    plt.gcf().set_size_inches(10, 8)
    out_path = output_dir / f"waterfall_sample_{i}_{row.outcome}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

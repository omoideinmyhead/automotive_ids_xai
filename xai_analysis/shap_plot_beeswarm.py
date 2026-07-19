"""
从 shap_analysis 保存的结果生成 beeswarm summary plot(蜂群图)。

和 force plot 一样的处理:SHAP 值 (N, 82, 64) 在 timestep 维度上求和 -> (N, 82),
每个点 = 一个样本在一个 feature 上的总贡献。
点的颜色 = 该 feature 在窗口 64 条消息上的平均取值(仅用于着色展示)。

用法:
    python plot_beeswarm.py --output_dir ~/outputs/cnn_shap_analysis --top_k 20
"""

import argparse
from pathlib import Path

import numpy as np
import shap
import matplotlib.pyplot as plt

from cnn_shap_analysis import get_feature_names  # 你的分析脚本文件名


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", type=str, default="~/outputs/cnn_shap_analysis")
    p.add_argument("--top_k", type=int, default=20, help="显示前多少个 feature")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()

    shap_values = np.load(output_dir / "shap_values.npy")   # (N, 82, 64)
    inputs = np.load(output_dir / "explained_inputs.npy")   # (N, 82, 64)

    # timestep 维度求和 / 取均值 -> (N, 82)
    phi = shap_values.sum(axis=2)
    x_display = inputs.mean(axis=2)

    plt.figure()
    shap.summary_plot(
        phi,
        features=x_display,
        feature_names=get_feature_names(),
        max_display=args.top_k,   # 其余 feature 自动合并成 "Sum of N other features"
        show=False,
    )
    plt.xlabel("SHAP value (impact on attack logit)")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_dir / 'shap_beeswarm.png'}")


if __name__ == "__main__":
    main()

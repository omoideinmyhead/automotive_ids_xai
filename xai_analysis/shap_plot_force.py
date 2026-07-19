"""
从 shap_analysis 保存的结果生成单样本 force plot。

你那张图是 shap.force_plot:一个样本、每个 feature 一个箭头。
你的 SHAP 值是 (N, 82, 64),force plot 需要每个样本一个一维向量,
所以先把每个 feature 在 64 个 timestep 上的贡献 **求和**(SHAP 值可加),
得到 (N, 82) 再画。

用法:
    python plot_force.py --output_dir ~/outputs/cnn_shap_analysis --sample_idx 0
"""

import argparse
from pathlib import Path

import numpy as np
import shap
import matplotlib.pyplot as plt

from shap_analysis import get_feature_names  # 你的分析脚本文件名


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", type=str, default="~/outputs/cnn_shap_analysis")
    p.add_argument("--sample_idx", type=int, default=0, help="explained_inputs 里第几个样本")
    p.add_argument("--base_value", type=float, default=None,
                   help="背景样本的平均 logit。不填则用 0.0(见下方说明)")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()

    shap_values = np.load(output_dir / "shap_values.npy")        # (N, 82, 64)
    inputs = np.load(output_dir / "explained_inputs.npy")        # (N, 82, 64)

    i = args.sample_idx

    # 每个 feature 在 64 个 timestep 上的 SHAP 求和 -> (82,)
    phi = shap_values[i].sum(axis=1)

    # feature 的"显示值":对 one-hot / byte 特征取窗口内均值仅作展示用
    x_display = inputs[i].mean(axis=1).round(3)

    # base value = E[f(background)],即背景样本的平均 logit。
    # GradientExplainer 不直接给这个值,最准确的做法是把 background tensor
    # 过一遍模型取 logits.mean();这里允许从命令行传入。
    base = args.base_value if args.base_value is not None else 0.0

    shap.force_plot(
        base_value=base,
        shap_values=phi,
        features=x_display,
        feature_names=get_feature_names(),
        link="logit",          # 坐标轴显示为概率(和你那张图一样),内部仍是 logit
        matplotlib=True,
        show=False,
        contribution_threshold=0.05,  # 只标注贡献较大的 feature,不然 82 个会挤爆
    )
    plt.savefig(output_dir / f"force_plot_sample_{i}.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_dir / f'force_plot_sample_{i}.png'}")

    exp = shap.Explanation(
    values=phi,                       # (82,)
    base_values=base,
    data=x_display,
    feature_names=get_feature_names(),
    )
    
    shap.plots.waterfall(exp, max_display=15, show=False)
    plt.savefig(output_dir / f"waterfall_sample_{i}.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()




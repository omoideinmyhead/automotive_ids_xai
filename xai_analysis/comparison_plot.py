"""Side-by-side top-10 SHAP channel bar chart for full-tree leaf 2 and leaf 94.

Path (T) channels highlighted; non-path channels grey.
"""
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent          # .../xai_analysis
OUT_DIR = SCRIPT_DIR.parent / "trustee_outputs_0808/natural_fit_10k_iter50_stab10_samples3000"  # .../automotive_ids_xai/trustee_outputs_0808


leaf2 = pd.read_csv(f"{OUT_DIR}/path_shap_leaf2_channel_ranking.csv")
leaf94 = pd.read_csv(f"{OUT_DIR}/path_shap_leaf94_channel_ranking.csv")

# Path (T) channels per leaf, from the agreement summary
T2 = {"delta_same_id_interface", "payload_length_div_64"}
T94 = {"delta_same_id_interface", "interface_is_can9"}

HIGHLIGHT = "#d95f02"   # orange for T channels
NEUTRAL = "#b0b0b0"     # grey for the rest

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

panels = [
    (axes[0], leaf2, T2,
     "Leaf f1 — flooding (attack)\n671 windows"),
    (axes[1], leaf94, T94,
     "Leaf f3 — UDS / can9 (attack)\n147 windows"),
]

for ax, df, T, title in panels:
    top = df.head(10).iloc[::-1]  # reverse so rank 1 sits on top
    colors = [HIGHLIGHT if ch in T else NEUTRAL for ch in top["channel"]]
    ax.barh(top["channel"], top["mean_abs_shap"], color=colors,
            edgecolor="black", linewidth=0.4, height=0.65)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"mean $|$SHAP$|$", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.margins(x=0.02)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

# Leaf 2: second T channel (payload_length_div_64) is outside the top 10 -> annotate
pl_rank = int(leaf2.loc[leaf2["channel"] == "payload_length_div_64", "rank"].iloc[0])
axes[0].text(
    0.98, 0.03,
    f"2nd path channel payload_length_div_64:\nrank {pl_rank} (not shown)",
    transform=axes[0].transAxes, ha="right", va="bottom",
    fontsize=7.5, style="italic", color="#555555",
)

# Shared legend
handles = [
    plt.Rectangle((0, 0), 1, 1, color=HIGHLIGHT, ec="black", lw=0.4),
    plt.Rectangle((0, 0), 1, 1, color=NEUTRAL, ec="black", lw=0.4),
]
fig.legend(handles, ["tested on the tree path (T)", "other channels"],
           loc="lower center", ncol=2, fontsize=8.5, frameon=False,
           bbox_to_anchor=(0.5, -0.04))

fig.tight_layout()
fig.savefig(SCRIPT_DIR / "shap_leaf_comparison.png", dpi=200, bbox_inches="tight")
print("saved figure")
#!/usr/bin/env python3
"""Render Trustee trees with delta thresholds shown in physical units.

The saved joblib trees are NOT modified (their thresholds must stay in
z-score space for predict/apply to work). Instead, a fresh Graphviz DOT
export is generated and the labels of delta-channel split nodes are
rewritten:

  location stats (min/max/mean/median):
      "delta_same_id_interface__min <= -1.51403"
   -> "delta_same_id_interface__min <= 0.65 ms"          (via expm1(m + z*s))

  dispersion stat (std):
      "delta_same_id_interface__std <= 1.50346"
   -> "delta_same_id_interface__std <= x8.8 spread"      (via exp(z*s))

  values below the ~1 µs physical floor render as "~0 us (zero-gap)".

All non-delta features are left untouched. Optionally keep the original
z value in parentheses with --keep-z.

Usage:
  python render_tree_physical.py \
      --trustee-output-dir /path/to/trustee_run \
      --scaler-dir /path/to/processed \
      [--tree both] [--keep-z]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
from sklearn import tree as sktree

SCALER_INDEX = {"delta_same_interface": 0, "delta_same_id_interface": 1}
LOCATION_STATS = {"min", "max", "mean", "median"}
PHYSICAL_FLOOR_US = 1.0


def load_scaler(scaler_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    mean = np.load(scaler_dir / "delta_mean.npy").ravel()
    std = np.load(scaler_dir / "delta_std.npy").ravel()
    if not (2.0 < mean.min() and mean.max() < 20.0):
        raise ValueError(
            f"Scaler means {mean} look wrong for log1p(µs). Use the "
            "REGENERATED scaler (post reshape-bugfix, microsecond timestamps)."
        )
    return mean, std


def format_physical(
    channel: str, stat: str, z: float, mean: np.ndarray, std: np.ndarray
) -> str:
    idx = SCALER_INDEX[channel]
    if stat in LOCATION_STATS:
        value_us = float(np.expm1(mean[idx] + z * std[idx]))
        if value_us < PHYSICAL_FLOOR_US:
            return "~0 us (zero-gap)"
        if value_us < 1000.0:
            return f"{value_us:.0f} us"
        if value_us < 1_000_000.0:
            return f"{value_us / 1000.0:.2f} ms"
        return f"{value_us / 1_000_000.0:.2f} s"
    # dispersion: multiplicative spread factor
    return f"x{np.exp(z * std[idx]):.1f} spread"


def tree_feature_names_from_config(config: dict) -> list[str]:
    if "tree_feature_names" in config:
        return config["tree_feature_names"]
    return [
        f"{b}__{s}"
        for b in config["base_feature_names"]
        for s in config["agg_stats"]
    ]


def rewrite_dot(
    dot_text: str, mean: np.ndarray, std: np.ndarray, keep_z: bool
) -> tuple[str, int]:
    """Rewrite delta-split labels in a Graphviz export. Returns (text, count).

    Matches both HTML-style ('&le;') and plain ('<=') export label formats.
    """
    pattern = re.compile(
        r"(delta_same(?:_id)?_interface)__(\w+)\s*(&le;|<=)\s*(-?\d+(?:\.\d+)?)"
    )

    count = 0

    def repl(match: re.Match) -> str:
        nonlocal count
        channel, stat, op, z_text = match.groups()
        z = float(z_text)
        physical = format_physical(channel, stat, z, mean, std)
        count += 1
        suffix = f" (z={z:.2f})" if keep_z else ""
        return f"{channel}__{stat} {op} {physical}{suffix}"

    return pattern.sub(repl, dot_text), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trustee-output-dir", type=Path, required=True)
    parser.add_argument("--scaler-dir", type=Path, required=True)
    parser.add_argument(
        "--tree", choices=["pruned", "full", "both"], default="both"
    )
    parser.add_argument("--keep-z", action="store_true",
                        help="Append the original z value in parentheses.")
    parser.add_argument("--export-depth", type=int, default=None,
                        help="Optional max depth for the rendered tree.")
    args = parser.parse_args()

    mean, std = load_scaler(args.scaler_dir)
    config = json.loads(
        (args.trustee_output_dir / "config.json").read_text()
    )
    if config.get("feature_mode") != "aggregated":
        raise ValueError("Physical rendering assumes an aggregated-mode run.")
    feature_names = tree_feature_names_from_config(config)

    which = ["pruned_tree", "full_tree"] if args.tree == "both" else [
        f"{args.tree}_tree"
    ]
    dot_binary = shutil.which("dot")

    for name in which:
        joblib_path = args.trustee_output_dir / f"{name}.joblib"
        if not joblib_path.exists():
            print(f"Skip missing {joblib_path}")
            continue
        estimator = joblib.load(joblib_path)

        dot_text = sktree.export_graphviz(
            estimator,
            out_file=None,
            feature_names=feature_names,
            class_names=["benign", "attack"],
            filled=True,
            rounded=True,
            special_characters=True,
            proportion=True,
            precision=5,
            max_depth=args.export_depth,
        )
        dot_text, n_rewritten = rewrite_dot(dot_text, mean, std, args.keep_z)

        out_dot = args.trustee_output_dir / f"{name}_physical.dot"
        out_dot.write_text(dot_text, encoding="utf-8")
        print(f"{name}: rewrote {n_rewritten} delta split labels -> {out_dot}")

        if dot_binary:
            for fmt in ("pdf", "png"):
                out_render = args.trustee_output_dir / f"{name}_physical.{fmt}"
                subprocess.run(
                    [dot_binary, f"-T{fmt}", str(out_dot),
                     "-o", str(out_render)],
                    check=False,
                )
                print(f"  rendered {out_render}")
        else:
            print("  ('dot' binary not found; render the .dot manually)")


if __name__ == "__main__":
    main()

from pathlib import Path
import numpy as np
import pandas as pd
from parser import parse_can_log

def compute_delta_stats(log_dirs: list[str]) -> pd.DataFrame:
    records = []

    for log_dir in log_dirs:
        for path in sorted(Path(log_dir).rglob("*")):
            # 跳过目录、脚本、隐藏文件
            if not path.is_file():
                continue
            if path.suffix in {".py", ".json", ".md"}:
                continue
            if any(part.startswith(".") for part in path.parts):
                continue  # 跳过 .vscode 之类

            df = parse_can_log(path)
            if df.empty:
                continue  # 解析不出任何行的文件(可能不是日志)直接跳过

            df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
            df["timestamp_us"] = np.rint(
                df["timestamp"].to_numpy(dtype=np.float64) * 1_000_000
            ).astype(np.int64)

            delta_id = (
                df.groupby(["interface", "can_id"], sort=False)["timestamp_us"]
                .diff().dropna()
            )
            delta_iface = (
                df.groupby("interface", sort=False)["timestamp_us"]
                .diff().dropna()
            )

            records.append({
                "dataset": Path(log_dir).name,          # CAN_train / CAN_test 等
                "category": path.parent.name,           # dos / benign / fuzzing ...
                "file": path.name,
                "duration_s": (df["timestamp_us"].iloc[-1] - df["timestamp_us"].iloc[0]) / 1e6,
                "n_messages": len(df),
                "max_delta_id_s": delta_id.max() / 1e6 if len(delta_id) else np.nan,
                "p999_delta_id_s": delta_id.quantile(0.999) / 1e6 if len(delta_id) else np.nan,
                "max_delta_iface_s": delta_iface.max() / 1e6 if len(delta_iface) else np.nan,
            })

    stats = pd.DataFrame(records)

    print(f"文件数: {len(stats)}")
    print(f"全局最大 per-ID delta:        {stats['max_delta_id_s'].max():.3f} s")
    print(f"全局最大 per-interface delta:  {stats['max_delta_iface_s'].max():.3f} s")
    print(f"最长文件时长:                 {stats['duration_s'].max():.3f} s")
    print("\n按类别看 per-ID max delta:")
    print(stats.groupby("category")["max_delta_id_s"].max().sort_values(ascending=False))
    print("\nper-ID max delta 超过 10s 的文件:")
    print(stats[stats["max_delta_id_s"] > 10.0][["dataset", "category", "file", "max_delta_id_s", "duration_s"]])

    return stats

stats = compute_delta_stats([
    "CAN_test/CAN",
    "CAN_train",
])
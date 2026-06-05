import numpy as np
import pandas as pd
from parser import parse_can_log


def hex_to_padded_bytes(hex_str: str, target_len: int) -> list[int]:
    """
    Convert hex string to byte list and pad/truncate to target_len.
    """
    if pd.isna(hex_str):
        hex_str = ""

    hex_str = str(hex_str)

    # 如果长度是奇数，前面补一个 0，避免 bytes.fromhex 报错
    if len(hex_str) % 2 != 0:
        hex_str = "0" + hex_str

    byte_values = list(bytes.fromhex(hex_str))

    if len(byte_values) < target_len:
        byte_values += [0] * (target_len - len(byte_values))
    else:
        byte_values = byte_values[:target_len]

    return byte_values


def can_id_to_4bytes(can_id: str) -> list[int]:
    """
    Convert CAN ID hex string to 4 bytes.
    Example:
    '21B' -> [0, 0, 2, 27]
    """
    value = int(can_id, 16)

    return [
        (value >> 24) & 0xFF,
        (value >> 16) & 0xFF,
        (value >> 8) & 0xFF,
        value & 0xFF,
    ]

def dataframe_to_message_features(df: pd.DataFrame) -> np.ndarray:
    """
    Convert parsed CAN DataFrame to per-message feature matrix.

    Output shape:
        (num_messages, 73)
    """

    df = df.copy()

    # 确保按照时间顺序排列
    df = df.sort_values("timestamp").reset_index(drop=True)

    # interface 编码：can0 -> 0, can1 -> 1, can2 -> 2 ...
    df["interface_num"] = (
        df["interface"]
        .str.replace("can", "", regex=False)
        .astype(int)
    )

    # protocol 编码：CAN_CC = 0, CAN_FD = 1
    df["protocol_num"] = df["protocol"].map({
        "CAN_CC": 0,
        "CAN_FD": 1
    }).astype(int)

    # delta 1: 和同一个 interface 上一条 message 的时间差
    df["delta_same_interface"] = (
        df.groupby("interface_num")["timestamp"]
        .diff()
        .fillna(0.0)
    )

    # delta 2: 和同一个 interface + same CAN ID 上一条 message 的时间差
    df["delta_same_id_interface"] = (
        df.groupby(["interface_num", "can_id"])["timestamp"]
        .diff()
        .fillna(0.0)
    )

    feature_rows = []

    for _, row in df.iterrows():
        id_bytes = can_id_to_4bytes(row["can_id"])
        payload_bytes = hex_to_padded_bytes(row["data"], target_len=64)

        hand_features = [
            row["interface_num"],
            row["protocol_num"],
            row["payload_length"] / 64.0,
            row["delta_same_interface"],
            row["delta_same_id_interface"],
        ]

        features = id_bytes + payload_bytes + hand_features

        feature_rows.append(features)

    X_msg = np.array(feature_rows, dtype=np.float32)

    return X_msg


# df = parse_can_log(
#     #"CAN_train/CAN/benign/Benign-FastDriving-DrivingSchool-NA-NA.log",
#     "CAN_train/CAN/dos/DoS-FastDriving-DrivingSchool-IndicatorLeft-Flam.log",
#     max_lines=10000
# )

# X_msg = dataframe_to_message_features(df)

# print(X_msg.shape)
# print(X_msg[0])
# print(len(X_msg[0]))
# print(df.iloc[0])
# print(X_msg[0].shape)


def build_windows(
    X_msg: np.ndarray,
    window_size: int = 64,
    step_size: int = 64
) -> np.ndarray:
    """
    Convert per-message features to TCN input windows.

    Input:
        X_msg: shape (num_messages, num_features)

    Output:
        X_windows: shape (num_windows, num_features, window_size)
    """

    num_messages, num_features = X_msg.shape

    windows = []

    for start in range(0, num_messages - window_size + 1, step_size):
        end = start + window_size

        window = X_msg[start:end]          # shape: (64, 73)
        window = window.T                  # shape: (73, 64)

        windows.append(window)

    return np.array(windows, dtype=np.float32)

# X_windows = build_windows(
#     X_msg,
#     window_size=64,
#     step_size=64
# )

# print(X_windows.shape)
# print(X_windows[0].shape)


def add_message_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["message_label"] = (df["category"] != "benign").astype(int)

    return df

def build_train_ready_windows(
    df: pd.DataFrame,
    window_size: int = 64,
    step_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert parsed CAN DataFrame to train-ready TCN dataset.

    Output:
        X_windows: shape (num_windows, 73, 64)
        y_windows: shape (num_windows,)
    """

    df = df.copy()
    df = df.sort_values("timestamp").reset_index(drop=True)

    # message-level label
    df["message_label"] = (df["category"] != "benign").astype(int)

    # X_msg: (num_messages, 73)
    X_msg = dataframe_to_message_features(df)

    y_msg = df["message_label"].to_numpy()

    X_windows = []
    y_windows = []

    num_messages = len(df)

    for start in range(0, num_messages - window_size + 1, step_size):
        end = start + window_size

        # X window
        X_window = X_msg[start:end].T   # (64, 73) -> (73, 64)
        X_windows.append(X_window)

        # y window
        # 只要窗口里有一条 attack message，这个 window 就是 attack
        y_window = int(y_msg[start:end].max())
        y_windows.append(y_window)

    X_windows = np.array(X_windows, dtype=np.float32)
    y_windows = np.array(y_windows, dtype=np.int64)

    return X_windows, y_windows

# df["category"] = "dos"

# X_windows, y_windows = build_train_ready_windows(
#     df,
#     window_size=64,
#     step_size=64
# )

# print(X_windows.shape)
# print(y_windows.shape)
# print(y_windows[:10])
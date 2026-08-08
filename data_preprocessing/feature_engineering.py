import numpy as np
import pandas as pd


NUM_INTERFACES = 10

CAN_ID_START = 0
CAN_ID_END = 4

PAYLOAD_START = 4
PAYLOAD_END = 68

INTERFACE_START = 68
INTERFACE_END = 78

PROTOCOL_INDEX = 78
PAYLOAD_LENGTH_INDEX = 79
DELTA_SAME_INTERFACE_INDEX = 80
DELTA_SAME_ID_INTERFACE_INDEX = 81

DELTA_FEATURE_INDICES = [
    DELTA_SAME_INTERFACE_INDEX,
    DELTA_SAME_ID_INTERFACE_INDEX,
]

NUM_MESSAGE_FEATURES = 82


def hex_to_padded_bytes(
    hex_str: str,
    target_len: int
) -> list[int]:
    """
    Convert hex string to a byte list and pad/truncate
    it to target_len.
    """
    if pd.isna(hex_str):
        hex_str = ""

    hex_str = str(hex_str)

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
    Convert CAN ID hex string to four bytes.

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


def interface_to_one_hot(
    interface_num: int,
    num_interfaces: int = NUM_INTERFACES
) -> list[float]:
    """
    Convert can0-can9 interface number to a fixed
    10-dimensional one-hot vector.
    """
    interface_num = int(interface_num)

    if not 0 <= interface_num < num_interfaces:
        raise ValueError(
            f"Unexpected interface number {interface_num}. "
            f"Expected 0-{num_interfaces - 1}."
        )

    one_hot = [0.0] * num_interfaces
    one_hot[interface_num] = 1.0

    return one_hot


def dataframe_to_message_features(
    df: pd.DataFrame
) -> np.ndarray:
    """
    Convert parsed CAN DataFrame to per-message features.

    Feature layout:
        0:4    normalized CAN ID bytes
        4:68   normalized payload bytes
        68:78  interface one-hot
        78     protocol
        79     normalized payload length
        80     delta on same interface
        81     delta on same interface and CAN ID

    Output shape:
        (num_messages, 82)
    """
    df = df.copy()

    df = df.sort_values(
        "timestamp",
        kind="stable"
    ).reset_index(drop=True)

    # Convert Unix timestamp from seconds to integer microseconds.
    # Example:
    # 1739618157.628053 seconds
    # -> 1739618157628053 microseconds
    df["timestamp_us"] = np.rint(
        df["timestamp"].to_numpy(dtype=np.float64) * 1_000_000
    ).astype(np.int64)

    # can0 -> 0, can1 -> 1, ..., can9 -> 9
    df["interface_num"] = (
        df["interface"]
        .str.replace("can", "", regex=False)
        .astype(int)
    )

    # CAN_CC -> 0, CAN_FD -> 1
    df["protocol_num"] = df["protocol"].map({
        "CAN_CC": 0,
        "CAN_FD": 1,
    })

    df["protocol_num"] = df["protocol_num"].astype(int)


    # to fix: 每个 (interface, can_id) 组合在文件中第一次出现的报文，delta 被 fillna 成 0。
    # 而 0µs → log1p(0)=0 → z-score 大约是 -(mean/std)，一个极端负值——恰好落进 ≤ -5.8σ 这个区间。
    # 所以这个分支很可能在区分两种"极端短间隔"：
    # 文件开头的 warm-up 窗口：大量 ID 首次出现 → 很多 delta=0 的人工零值混杂正常间隔 → min 极低 且 std 大 → 实际是 benign；
    # 洪泛攻击：同 ID 高频轰炸 → 所有 delta 均匀地极小 → min 极低 且 std 小 → attack。
    df["delta_same_interface"] = (
        df.groupby("interface_num", sort=False)["timestamp_us"]
        .diff()
        .fillna(10_000_000_000)
    )

    df["delta_same_id_interface"] = (
        df.groupby(
            ["interface_num", "can_id"],
            sort=False
        )["timestamp_us"]
        .diff()
        .fillna(10_000_000_000)
    )

    feature_rows = []

    for row in df.itertuples(index=False):
        # Fixed-range Min-Max scaling:
        # byte value [0,255] -> [0,1]
        id_bytes = [
            byte / 255.0
            for byte in can_id_to_4bytes(row.can_id)
        ]

        payload_bytes = [
            byte / 255.0
            for byte in hex_to_padded_bytes(
                row.data,
                target_len=64
            )
        ]

        interface_one_hot = interface_to_one_hot(
            row.interface_num
        )

        remaining_features = [
            float(row.protocol_num),
            float(row.payload_length) / 64.0,
            float(row.delta_same_interface),
            float(row.delta_same_id_interface),
        ]

        features = (
            id_bytes
            + payload_bytes
            + interface_one_hot
            + remaining_features
        )

        if len(features) != NUM_MESSAGE_FEATURES:
            raise RuntimeError(
                f"Expected {NUM_MESSAGE_FEATURES} features, "
                f"got {len(features)}."
            )

        feature_rows.append(features)

    return np.asarray(
        feature_rows,
        dtype=np.float32
    ).reshape(-1, NUM_MESSAGE_FEATURES)


# df = parse_can_log(
#     "CAN_train/CAN/benign/Benign-FastDriving-DrivingSchool-NA-NA.log",
#     #"CAN_train/CAN/dos/DoS-FastDriving-DrivingSchool-IndicatorLeft-Flam.log",
#     max_lines=None
# )

# X_msg = dataframe_to_message_features(df)

# print(X_msg.shape)
# print(X_msg[0])
# print(len(X_msg[0]))
# print(df.iloc[0])
# print(X_msg[0].shape)


def build_windows(
    df: pd.DataFrame,
    window_size: int = 64,
    step_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert parsed CAN DataFrame to CNN/TCN windows.

    Output:
        X_windows: (num_windows, 82, window_size)
        y_windows: (num_windows,)
    """

    df = df.copy()

    df = df.sort_values(
        "timestamp",
        kind="stable"
    ).reset_index(drop=True)

    df["message_label"] = df["label"].map({
        "R": 0,
        "T": 1,
    })
    

    df["message_label"] = (
        df["message_label"].astype(np.int64)
    )

    # Shape: (num_messages, 82)
    X_msg = dataframe_to_message_features(df)

    y_msg = df["message_label"].to_numpy(
        dtype=np.int64
    )

    X_windows = []
    y_windows = []

    num_messages = len(df)

    for start in range(
        0,
        num_messages - window_size + 1,
        step_size
    ):
        end = start + window_size

        # (window_size, 82) -> (82, window_size)
        X_window = X_msg[start:end].T

        y_window = int(y_msg[start:end].max())

        X_windows.append(X_window)
        y_windows.append(y_window)

    X_windows = np.asarray(
        X_windows,
        dtype=np.float32
    ).reshape(
        -1,
        NUM_MESSAGE_FEATURES,
        window_size
    )

    y_windows = np.asarray(
        y_windows,
        dtype=np.int64
    )

    return X_windows, y_windows


# X_windows, y_windows = build_windows(
#     df,
#     window_size=64,
#     step_size=64
# )

# print(X_windows.shape)
# print(y_windows.shape)
# print("label counts:", np.bincount(y_windows))
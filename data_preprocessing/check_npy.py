from pathlib import Path
import numpy as np


for x_path in sorted(Path("processed_npy").rglob("*_X.npy")):
    y_path = x_path.with_name(
        x_path.name.removesuffix("_X.npy") + "_y.npy"
    )

    X = np.load(
        x_path,
        mmap_mode="r",
        allow_pickle=False,
    )
    y = np.load(
        y_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    print(
        x_path,
        f"X={X.shape} {X.dtype}",
        f"y={y.shape} {y.dtype}",
        f"type={type(X).__name__}",
    )

    if len(X) != len(y):
        raise ValueError(
            f"Different X/y lengths: {x_path}"
        )
    


x_path = next(
    Path("processed_npy/train").rglob("*_X.npy")
)

y_path = next(
    Path("processed_npy/train").rglob("*_y.npy")
)

X = np.load(
    x_path,
    mmap_mode="r",
    allow_pickle=False,
)

y = np.load(
    y_path,
    mmap_mode="r",
    allow_pickle=False,
)

print("X file:", x_path)
print("X shape:", X.shape)
print("X dtype:", X.dtype)
print("X type:", type(X))

print("y file:", y_path)
print("y shape:", y.shape)
print("y dtype:", y.dtype)
print("y type:", type(y))
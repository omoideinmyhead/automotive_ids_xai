from pathlib import Path
from zipfile import ZipFile
import shutil


SOURCE_ROOT = Path("processed")
DEST_ROOT = Path("processed_npy")

BUFFER_SIZE = 16 * 1024 * 1024  # 16 MiB


def extract_array(
    archive: ZipFile,
    member_name: str,
    output_path: Path,
) -> None:
    """
    Stream one .npy member out of the .npz archive.

    A temporary file is used so an interrupted conversion does not
    leave a seemingly valid but incomplete .npy file.
    """
    temporary_path = output_path.with_suffix(".npy.tmp")

    with archive.open(member_name, "r") as source:
        with temporary_path.open("wb") as destination:
            shutil.copyfileobj(
                source,
                destination,
                length=BUFFER_SIZE,
            )

    temporary_path.replace(output_path)


def convert_npz(npz_path: Path) -> None:
    relative_parent = npz_path.parent.relative_to(SOURCE_ROOT)
    output_directory = DEST_ROOT / relative_parent
    output_directory.mkdir(parents=True, exist_ok=True)

    prefix = npz_path.stem

    x_output = output_directory / f"{prefix}_X.npy"
    y_output = output_directory / f"{prefix}_y.npy"

    if x_output.exists() and y_output.exists():
        print(f"Skipping existing: {npz_path}")
        return

    print(f"Converting: {npz_path}")

    with ZipFile(npz_path, "r") as archive:
        # Usually these are exactly X.npy and y.npy.
        # Using basename also handles entries stored inside a subdirectory.
        members_by_basename = {
            Path(name).name: name
            for name in archive.namelist()
        }

        required = {"X.npy", "y.npy"}
        missing = required - members_by_basename.keys()

        if missing:
            raise KeyError(
                f"{npz_path} is missing members: {sorted(missing)}. "
                f"Available members: {archive.namelist()}"
            )

        if not x_output.exists():
            extract_array(
                archive,
                members_by_basename["X.npy"],
                x_output,
            )

        if not y_output.exists():
            extract_array(
                archive,
                members_by_basename["y.npy"],
                y_output,
            )

    print(f"  X -> {x_output}")
    print(f"  y -> {y_output}")


def main() -> None:
    npz_files = sorted(SOURCE_ROOT.rglob("*.npz"))

    if not npz_files:
        raise FileNotFoundError(
            f"No .npz files found under {SOURCE_ROOT.resolve()}"
        )

    print(f"Found {len(npz_files)} NPZ files")

    for npz_path in npz_files:
        convert_npz(npz_path)

    print("\nConversion completed.")


if __name__ == "__main__":
    main()
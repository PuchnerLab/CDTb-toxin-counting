"""Convert a DemixSMLM prediction CSV to an Insight3 BIN or text list."""

from __future__ import annotations
import argparse
from pathlib import Path
import struct
from typing import Sequence
import numpy as np
import pandas as pd


TEXT_COLUMNS = [
    "x",
    "y",
    "xc",
    "yc",
    "height",
    "area",
    "width",
    "phi",
    "ax",
    "bg",
    "intensity",
    "c",
    "valid",
    "frame",
    "length",
    "link",
    "z",
    "zc",
]

def _column(
    frame: pd.DataFrame,
    name: str,
    default: float | int | np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    if name in frame.columns:
        return frame[name].to_numpy(dtype=dtype, copy=False)
    if np.ndim(default):
        return np.asarray(default, dtype=dtype)
    return np.full(len(frame), default, dtype=dtype)


def build_record_dtype() -> np.dtype:
    
    return np.dtype(
        [
            ("x", "<f4"),  # 0
            ("y", "<f4"),  # 1
            ("xc", "<f4"),  # 2
            ("yc", "<f4"),  # 3
            ("height", "<f4"),  # 4
            ("area", "<f4"),  # 5
            ("width", "<f4"),  # 6
            ("phi", "<f4"),  # 7
            ("ax", "<f4"),  # 8
            ("bg", "<f4"),  # 9
            ("intensity", "<f4"),  # 10
            ("c", "<i4"),  # 11
            ("valid", "<i4"),  # 12
            ("frame", "<i4"),  # 13
            ("len", "<i4"),  # 14
            ("link", "<i4"),  # 15
            ("z", "<f4"),  # 16
            ("zc", "<f4"),  # 17
        ]
    )


def build_insight3_records(
    mlist: pd.DataFrame,
    ) -> np.ndarray:
    """Create Insight3 records while preserving available localization fields."""

    required = [column for column in ["x", "y", "frame"] if column not in mlist]
    if required:
        raise ValueError(f"Missing required localization columns: {required}")
    if mlist.empty:
        raise ValueError("MList contains no localizations")


    records = np.empty(len(mlist), dtype=build_record_dtype())
    records["x"] = _column(mlist, "x", 1.0, np.float32)
    records["y"] = _column(mlist, "y", 1.0, np.float32)
    records["xc"] = _column(mlist, "xc", records["x"], np.float64)
    records["yc"] = _column(mlist, "yc", records["y"], np.float64)
    records["height"] = _column(mlist, "height", 100.0, np.float32)
    records["area"] = _column(mlist, "area", 10000.0, np.float64)
    records["width"] = _column(mlist, "width", 300.0, np.float32)
    records["phi"] = _column(mlist, "phi", 0.0, np.float32)
    records["ax"] = _column(mlist, "ax", 1.0, np.float32)
    records["bg"] = _column(mlist, "bg", 0.0, np.float32)
    records["intensity"] = _column(mlist, "intensity", 10000.0, np.float32)
    records["c"] = _column(mlist, 'c', -1, np.int32)
    records["valid"] = _column(mlist, "valid", 1, np.int32)
    records["frame"] = _column(mlist, "frame", 1, np.int32)
    length_col = "length" if "length" in mlist.columns else "len"
    records["len"] = _column(mlist, length_col, 1, np.int32)
    records["link"] = _column(mlist, "link", -1, np.int32)
    records["z"] = _column(mlist, "z", 0.0, np.float32)
    records["zc"] = _column(mlist, "zc", records["z"], np.float32)
    if np.any(records["frame"] < 1) or np.any(records["len"] < 1):
        raise ValueError("Insight3 frame and length values must be at least 1")
    return records


def write_insight3_bin(
    records: np.ndarray,
    output_path: str | Path,
    *,
    n_frames: int | None = None,
) -> Path:
    """Write records using the Insight3 M425 binary layout."""
    output_path = Path(output_path)
    max_frame = int(records["frame"].max())
    n_frames = max_frame if n_frames is None else int(n_frames)
    if n_frames < max_frame:
        raise ValueError("n_frames cannot be smaller than the largest frame value")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        handle.write(struct.pack("<4siii", b"M425", n_frames, 6, len(records)))
        records.tofile(handle)
        np.zeros(n_frames, dtype="<i4").tofile(handle)
    return output_path


def convert_MList_to_bin(
    input_MList: pd.DataFrame,
    output_path: str | Path,
    *,
    n_frames: int | None = None,
    ) -> Path:
    """Convert blink-corrected mlist and save bin file"""

    output_path = Path(output_path)
    # TODO: check format is .bin
    records = build_insight3_records(input_MList)
    write_insight3_bin(records, output_path, n_frames=n_frames)

    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a prediction CSV to an Insight3 BIN or text list."
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=["bin", "text"], default=None)
    parser.add_argument("--class-col", default="pred_class_label")
    parser.add_argument("--class-index-col", default="pred_class_idx")
    parser.add_argument(
        "--class-map",
        nargs="*",
        metavar="LABEL=C",
        help="Optional explicit class mapping, for example JF669=1 BODIPY=2.",
    )
    parser.add_argument("--unclassified-c", type=int, default=0)
    parser.add_argument("--n-frames", type=int, default=None)
    parser.add_argument("--mapping-csv", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output_path = convert_MList_to_bin(
        args.input_csv,
        args.output,
        output_format=args.format,
        n_frames=args.n_frames,
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()

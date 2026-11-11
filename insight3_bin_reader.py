"""
Reader for Insight3 molecule list binary files.

Header (12 bytes, little-endian):
    - 4 bytes: version string (chars), e.g. b"M425"
    - 4 bytes: int32 number of frames
    - 4 bytes: int32 type code

Then the master molecule list:
    - 4 bytes: int32 n_molecules
    - followed by n_molecules records of 72 bytes each:
        * 13 float32 fields
        * 5 int32 fields

Record layout per molecule in order:
    x, y, xc, yc, height, area, width, phi, ax, bg, intensity, c, valid, frame, len, link, z, zc

Note:
    - x, y        : coordinates in pixels

You can run this file directly to convert your list.bin into a CSV:
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd


INSIGHT3_MAGIC_PREFIX = b"M425"


def _build_record_dtype() -> np.dtype:
    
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


def load_insight3_bin(path: str | Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load an Insight3 molecule list .bin file into a pandas DataFrame.

    Parameters
    ----------
    path : Path to the *_list.bin file.

    Returns
    -------
    mlist
    info : Parsed header information:
            - magic, version, n_header_locs
            - n_records, rec_size, file_size
    """
    path = Path(path)
    rec_dtype = _build_record_dtype()
    rec_size = rec_dtype.itemsize

    with path.open("rb") as f:

        version_bytes = f.read(4)
        if len(version_bytes) != 4:
            raise ValueError(f"{path} is too short to contain a valid header")
        version_str = version_bytes.decode("ascii", errors="replace")

        n_frames_bytes = f.read(4)
        type_bytes = f.read(4)
        if len(n_frames_bytes) != 4 or len(type_bytes) != 4:
            raise ValueError(f"{path} ended while reading header ints")

        n_frames = int.from_bytes(n_frames_bytes, "little", signed=True)
        type_code = int.from_bytes(type_bytes, "little", signed=True)

        n_mol_bytes = f.read(4)
        if len(n_mol_bytes) != 4:
            raise ValueError(f"{path} ended while reading n_molecules")
        n_molecules = int.from_bytes(n_mol_bytes, "little", signed=True)

        if n_molecules <= 0:
            raise ValueError(f"n_molecules={n_molecules} in {path}, nothing to read")

        data_bytes = f.read(n_molecules * rec_size)
        if len(data_bytes) < n_molecules * rec_size:
            raise ValueError(
                f"File {path} ended early while reading molecule records "
                f"(expected {n_molecules * rec_size} bytes, got {len(data_bytes)})"
            )

    data = np.frombuffer(data_bytes, dtype=rec_dtype)

    mlist = pd.DataFrame(
        {
            "x": data["x"],
            "y": data["y"],
            "xc": data["xc"],
            "yc": data["yc"],
            "frame": data["frame"],
            "length": data["len"],
            "link": data["link"],
            "height": data["height"],
            "area": data["area"],
            "width": data["width"],
            "phi": data["phi"],
            "ax": data["ax"],
            "bg": data["bg"],
            "intensity": data["intensity"],
            "c": data["c"],
            "valid": data["valid"],
            "z": data["z"],
            "zc": data["zc"],
        }
    )

    # Add a simple index referencing the original record order.
    mlist.insert(0, "index", np.arange(len(mlist), dtype=np.int64))

    file_size = path.stat().st_size
    info: Dict[str, Any] = {
        "version_str": version_str,
        "n_frames": n_frames,
        "type_code": type_code,
        "n_molecules": n_molecules,
        "rec_size": rec_size,
        "file_size": file_size,
    }
    return mlist, info


if __name__ == "__main__":
    bin_file = Path("testdata") / "movie_list.bin"
    out_csv = Path("testdata") / "movie_list.csv"
    mlist, _ = load_insight3_bin(bin_file)
    csv_path =  mlist.to_csv(out_csv, index=False)
    print(f"Wrote localizations to {csv_path}")

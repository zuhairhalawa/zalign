"""Read surface volumes and write model inputs in the community Zarr layout."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numcodecs
import numpy as np
import zarr


def open_level(path: str, level: str = "2"):
    """Open one level of a local or https OME-Zarr group, or a bare array."""
    node = zarr.open(path, mode="r")
    if isinstance(node, zarr.Array):
        return node
    if level not in node:
        raise KeyError(f"level {level!r} not in {path}; levels: {sorted(node.array_keys())}")
    return node[level]


def write_input_zarr(path: str | Path, data: np.ndarray, attrs: dict, *, overwrite: bool = False) -> Path:
    """Write a (Z, Y, X) uint8 array as group/0: Zarr v2, chunks (Z,128,128), blosc zstd.

    Same layout as villa's prepare_9um_isotropic_input output, so the official
    ink inference reads it unchanged. Written to a .partial folder first."""
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} exists (use --overwrite)")
        shutil.rmtree(path)
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    g = zarr.open_group(str(partial), mode="w", zarr_format=2)
    z, h, w = data.shape
    arr = g.create_array(
        "0", shape=data.shape, chunks=(z, min(128, h), min(128, w)), dtype=np.uint8, fill_value=0,
        compressors=numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE),
    )
    arr[:] = data
    g.attrs.update(json.loads(json.dumps(attrs)))
    os.replace(partial, path)
    return path

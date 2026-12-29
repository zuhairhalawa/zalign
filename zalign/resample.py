"""Shift each column of a surface volume in depth, then pool it for 9 µm ink models.

`shift_stack` moves the stack so the sheet sits at the same depth everywhere.
`pool_21` makes exactly the input the official ink_9um models expect
(villa `prepare_9um_isotropic_input`: 84 centred layers of a 2.4 µm stack,
rounded mean of 4 -> 21 layers). With a zero shift the output is identical,
byte for byte, to the official preparation.
"""
from __future__ import annotations

import math

import numpy as np

OUTPUT_Z = 21
POOL_Z = 4
INPUT_Z = OUTPUT_Z * POOL_Z


def centered_slice(length: int, requested: int) -> tuple[int, int]:
    """Same rule as villa: centred half-open slice, odd margin before it."""
    if requested > length:
        raise ValueError(f"Cannot take {requested} centred layers from {length}")
    start = math.ceil((length - requested) / 2)
    return start, start + requested


def sample_layers(block: np.ndarray, z_index: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Linear sampling of `block` (Z,Y,X) at depth z_index[k] + shift[y,x] for each output k.

    Depths outside the stack are clamped to the first or last layer."""
    Z = block.shape[0]
    out = np.empty((len(z_index),) + block.shape[1:], np.float32)
    rows, cols = np.indices(block.shape[1:])
    for k, z in enumerate(z_index):
        zz = np.clip(z + shift, 0, Z - 1)
        z0 = np.floor(zz).astype(np.int64)
        z1 = np.minimum(z0 + 1, Z - 1)
        t = (zz - z0).astype(np.float32)
        a = block[z0, rows, cols].astype(np.float32)
        b = block[z1, rows, cols].astype(np.float32)
        out[k] = a + t * (b - a)
    return out


def _pool_local(block: np.ndarray, shift: np.ndarray, start: int) -> np.ndarray:
    """Pool consecutive interpolated planes without keeping all 84 in memory.

    One gather per layer suffices: the upper neighbour at z is the lower
    neighbour at z+1. Clamp each neighbour separately to replicate edge planes.
    """
    depth, height, width = block.shape
    n = height * width
    src = np.ascontiguousarray(block).reshape(-1)
    s = np.clip(shift.ravel(), np.float32(-depth), np.float32(depth))
    whole = np.floor(s)
    columns = np.arange(n, dtype=np.intp)
    last = columns + (depth - 1) * n
    index = columns + (start + whole.astype(np.intp)) * n
    a = src[np.clip(index, columns, last)].astype(np.float32)
    out = np.empty((OUTPUT_Z, n), np.uint8)
    for k in range(OUTPUT_Z):
        total = np.zeros(n, np.float32)
        z0 = start + k * POOL_Z
        for z in range(z0, z0 + POOL_Z):
            index += n
            b = src[np.clip(index, columns, last)].astype(np.float32)
            # Adding z first preserves the reference sampler's float32 rounding.
            # If z+s rounds up to an integer, t=1 selects the upper neighbour.
            t = (s + np.float32(z)) - (whole + np.float32(z))
            total += a + t * (b - a)
            a = b
        out[k] = np.rint(total / POOL_Z)
    return out.reshape(OUTPUT_Z, height, width)


def pool_21(source, shift: np.ndarray | None = None, tile: int = 512) -> np.ndarray:
    """Return the (21, Y, X) uint8 model input from a (Z>=84, Y, X) 2.4 µm stack.

    `shift` (Y, X), in 2.4 µm layers, moves the sampling window per pixel:
    positive means the sheet is deeper than the middle layer.
    """
    Z, H, W = (int(v) for v in source.shape)
    z0, z1 = centered_slice(Z, INPUT_Z)
    out = np.zeros((OUTPUT_Z, H, W), np.uint8)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            block = np.asarray(source[:, y0:y1, x0:x1])
            dest = out[:, y0:y1, x0:x1]
            if shift is None:
                sel = block[z0:z1]
            else:
                field = shift[y0:y1, x0:x1]
                if (field.dtype == np.float32 and block.dtype == np.uint8
                        and np.isfinite(field).all()):
                    # The two shifted official inputs of D6 need only a slice.
                    offset = float(field[0, 0])
                    if (offset.is_integer() and -z0 <= offset <= Z - z1
                            and np.all(field == offset)):
                        sel = block[z0 + int(offset):z1 + int(offset)]
                    else:
                        dest[:] = _pool_local(block, field, z0)
                        continue
                else:
                    sel = sample_layers(block, np.arange(z0, z1, dtype=np.float32), field)
            if sel.dtype != np.uint8:
                sel = sel.astype(np.float32, copy=False)
            grouped = sel.reshape(OUTPUT_Z, POOL_Z, y1 - y0, x1 - x0)
            dest[:] = np.rint(grouped.mean(axis=1, dtype=np.float32)).astype(np.uint8)
    return out


def shift_stack(source, shift: np.ndarray, tile: int = 512) -> np.ndarray:
    """Return the whole stack resampled by `shift` (same number of layers), uint8."""
    Z, H, W = (int(v) for v in source.shape)
    out = np.zeros((Z, H, W), np.uint8)
    zi = np.arange(Z, dtype=np.float32)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            block = np.asarray(source[:, y0:y1, x0:x1])
            out[:, y0:y1, x0:x1] = np.rint(sample_layers(block, zi, shift[y0:y1, x0:x1])).astype(np.uint8)
    return out

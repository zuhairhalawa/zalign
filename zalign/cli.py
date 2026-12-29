"""zalign command line.

  zalign prepare SRC OUT     write a depth-aligned 21-layer input for 9 µm ink models
  zalign prepare-d4 SRC DIR  write the four outer depth inputs
  zalign prepare-d6 SRC DIR  write the six inputs of the D6 recipe
  zalign detect SRC CKPT [CKPT] OUT.tif
                             predict ink with one or two villa checkpoints
  zalign field SRC OUT.tif   write only the measured sheet-depth map (and a preview)
  zalign mean A.tif B.tif [...] OUT.tif
                             average ink predictions (e.g. the six D6 predictions)

SRC is a 2.4 µm surface volume (OME-Zarr group, local path or https URL).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import resources
from pathlib import Path

import numpy as np

from .estimate import FieldParams, estimate_field
from .io import open_level, write_input_zarr
from .resample import INPUT_Z, OUTPUT_Z, centered_slice, pool_21

FORMAT_TAG = "level2-zmean4-21slice-v1"


def default_target() -> float:
    data = json.loads(resources.files("zalign").joinpath("calibration.json").read_text())
    return float(data["target_shift"])


def compute_shift(field, mode: str, target: float | None, extra: float) -> tuple[np.ndarray, float]:
    """Per-pixel sampling shift (2.4 µm layers) for a mode. Returns (shift, reference)."""
    ok = field.confidence > 0
    if mode == "none":
        return np.full(field.shift.shape, extra, np.float32), 0.0
    if mode == "local":
        ref = float(np.median(field.shift[ok])) if ok.any() else 0.0
    elif mode == "calibrated":
        ref = default_target() if target is None else target
    else:
        raise ValueError(mode)
    return (field.shift - ref + extra).astype(np.float32), ref


def save_preview(path: Path, shift: np.ndarray, valid: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, w = shift.shape
    fig, ax = plt.subplots(figsize=(8, 8 * h / max(w, 1) + 0.6))
    im = ax.imshow(np.where(valid, shift, np.nan), cmap="RdBu_r", vmin=-12, vmax=12)
    ax.set_axis_off()
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("sheet depth vs. middle layer (2.4 µm layers)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def cmd_prepare(a) -> int:
    t0 = time.time()
    src = open_level(a.src, a.level)
    if len(src.shape) != 3 or src.dtype != np.uint8:
        raise SystemExit(f"expected a 3D uint8 stack, got {src.shape} {src.dtype}")
    if src.shape[0] < INPUT_Z:
        raise SystemExit(f"need at least {INPUT_Z} layers of 2.4 µm data, got {src.shape[0]}")
    print(f"reading {a.src} level {a.level} {tuple(src.shape)}", flush=True)
    vol = np.asarray(src[:])
    if a.mode == "none" and a.extra_shift == 0 and not (a.write_field or a.preview):
        data = pool_21(vol)  # the official input, nothing measured
        write_input_zarr(a.out, data, {"format": FORMAT_TAG, "source": str(a.src), "source_level": str(a.level),
                                       "source_shape_zyx": list(vol.shape), "zalign": {"mode": "none"}},
                         overwrite=a.overwrite)
        print(f"wrote {a.out} shape={(OUTPUT_Z,) + tuple(vol.shape[1:])} in {time.time() - t0:.1f}s")
        return 0
    params = FieldParams(max_shift=a.max_shift)
    field = estimate_field(vol, params)
    shift, ref = compute_shift(field, a.mode, a.target_shift, a.extra_shift)
    z0, z1 = centered_slice(vol.shape[0], INPUT_Z)
    room = min(z0, vol.shape[0] - z1)
    clipped = float((np.abs(shift) > room).mean())
    data = pool_21(vol, shift)
    stats = dict(field.stats)
    stats.update({"mode": a.mode, "reference_shift": ref, "extra_shift": a.extra_shift,
                  "applied_shift_median": float(np.median(shift[field.confidence > 0])) if (field.confidence > 0).any() else 0.0,
                  "fraction_beyond_stack": clipped})
    attrs = {
        "format": FORMAT_TAG,
        "source": str(a.src),
        "source_level": str(a.level),
        "source_shape_zyx": list(vol.shape),
        "z_pool": "rounded mean of 4 planes, centred on the measured sheet depth (zalign)",
        "zalign": stats,
    }
    write_input_zarr(a.out, data, attrs, overwrite=a.overwrite)
    if a.write_field:
        import tifffile
        tifffile.imwrite(a.write_field, shift.astype(np.float32), compression="zlib")
    if a.preview:
        save_preview(Path(a.preview), field.shift, field.confidence > 0)
    print(json.dumps(stats, indent=1))
    print(f"wrote {a.out} shape={(OUTPUT_Z,) + tuple(vol.shape[1:])} in {time.time() - t0:.1f}s")
    if clipped > 0.01:
        print(f"note: {clipped:.1%} of pixels wanted a shift beyond the stack; those layers were clamped",
              file=sys.stderr)
    return 0


D6_SET = (  # (name, local alignment?, extra shift in 2.4 µm layers)
    ("official", False, 0.0), ("official_m4", False, -4.0), ("official_p4", False, 4.0),
    ("zalign", True, 0.0), ("zalign_m4", True, -4.0), ("zalign_p4", True, 4.0),
)


D4_SET = tuple(row for row in D6_SET if row[2] != 0)


def cmd_prepare_set(a) -> int:
    """Measure the sheet once, then write the requested input set."""
    variants = D4_SET if a.recipe == "d4" else D6_SET
    t0 = time.time()
    src = open_level(a.src, a.level)
    if len(src.shape) != 3 or src.dtype != np.uint8:
        raise SystemExit(f"expected a 3D uint8 stack, got {src.shape} {src.dtype}")
    if src.shape[0] < INPUT_Z:
        raise SystemExit(f"need at least {INPUT_Z} layers of 2.4 µm data, got {src.shape[0]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.overwrite and any((out / f"{name}.zarr").exists() for name, _, _ in variants):
        raise SystemExit(f"An input already exists in {out} (use --overwrite)")
    if a.recipe == "d4" and any((out / f"{k}.zarr").exists() for k in ("official", "zalign")):
        raise SystemExit("D6 center inputs are present. Choose a separate D4 output directory.")
    print(f"reading {a.src} level {a.level} {tuple(src.shape)}", flush=True)
    vol = np.asarray(src[:])
    field = estimate_field(vol, FieldParams(max_shift=a.max_shift))
    local, ref = compute_shift(field, "local", None, 0.0)
    for name, aligned, extra in variants:
        if aligned:
            data = pool_21(vol, local + np.float32(extra))
        elif extra:
            data = pool_21(vol, np.full(vol.shape[1:], extra, np.float32))
        else:
            data = pool_21(vol)
        attrs = {"format": FORMAT_TAG, "source": str(a.src), "source_level": str(a.level),
                 "source_shape_zyx": list(vol.shape),
                 "zalign": {"set": a.recipe, "input": name, "aligned": aligned, "extra_shift": extra,
                            "reference_shift": ref if aligned else 0.0}}
        write_input_zarr(out / f"{name}.zarr", data, attrs, overwrite=a.overwrite)
        print(f"wrote {out / (name + '.zarr')}", flush=True)
    if a.preview:
        save_preview(Path(a.preview), field.shift, field.confidence > 0)
    print(json.dumps(field.stats, indent=1))
    flag = " --smooth" if a.recipe == "d4" else ""
    print(f"done in {time.time() - t0:.1f}s. Run the model on the {len(variants)} inputs, "
          f"then use zalign mean{flag} <prediction TIFFs> pred_{a.recipe}.tif")
    return 0


def cmd_field(a) -> int:
    import tifffile
    src = open_level(a.src, a.level)
    field = estimate_field(np.asarray(src[:]), FieldParams())
    tifffile.imwrite(a.out, field.shift.astype(np.float32), compression="zlib")
    if a.preview:
        save_preview(Path(a.preview), field.shift, field.confidence > 0)
    print(json.dumps(field.stats, indent=1))
    return 0


def cmd_mean(a) -> int:
    import tifffile
    if len(a.files) < 3:
        raise SystemExit("give at least two predictions and an output path")
    inputs, a.out = a.files[:-1], a.files[-1]
    arrs = [tifffile.imread(p) for p in inputs]
    if len({x.shape for x in arrs}) != 1:
        raise SystemExit(f"shapes differ: {[x.shape for x in arrs]}")
    dtype = arrs[0].dtype
    m = np.mean([x.astype(np.float32) for x in arrs], axis=0)
    if a.smooth:
        from scipy.ndimage import gaussian_filter
        if m.ndim != 2:
            raise SystemExit("--smooth expects 2D prediction maps")
        m = gaussian_filter(m, 5)
    elif np.issubdtype(dtype, np.integer):
        m = np.rint(m).astype(dtype)
    tifffile.imwrite(a.out, m, compression="zlib")
    print(f"wrote {a.out} {m.shape} {m.dtype}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zalign", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="write a depth-aligned 21-layer model input")
    p.add_argument("src", help="2.4 µm surface volume (OME-Zarr group, path or https URL)")
    p.add_argument("out", help="output .zarr (same layout as villa prepare_9um_isotropic_input)")
    p.add_argument("--level", default="2", help="pyramid level to read (default 2 = 9.6 µm XY)")
    p.add_argument("--mode", choices=("local", "calibrated", "none"), default="local",
                   help="local: flatten the sheet to this segment's own median depth (default); "
                        "calibrated: move it to a fixed target depth (--target-shift, experimental); "
                        "none: no alignment, byte-identical to the official input")
    p.add_argument("--target-shift", type=float, help="override the calibrated sheet depth (2.4 µm layers)")
    p.add_argument("--extra-shift", type=float, default=0.0, help="add a constant shift (2.4 µm layers)")
    p.add_argument("--max-shift", type=int, default=12, help="largest correction per region (2.4 µm layers)")
    p.add_argument("--write-field", help="also write the applied shift map as float32 TIFF")
    p.add_argument("--preview", help="also write a PNG of the measured sheet depth")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_prepare)

    for recipe, count in (("d4", 4), ("d6", 6)):
        d = sub.add_parser(f"prepare-{recipe}", help=f"write the {count} inputs of {recipe.upper()}")
        d.add_argument("src", help="2.4 µm surface volume (OME-Zarr group, path or https URL)")
        d.add_argument("out", help="output folder; gets official*.zarr and zalign*.zarr")
        d.add_argument("--level", default="2", help="pyramid level to read (default 2 = 9.6 µm XY)")
        d.add_argument("--max-shift", type=int, default=12, help="largest correction per region (2.4 µm layers)")
        d.add_argument("--preview", help="also write a PNG of the measured sheet depth")
        d.add_argument("--overwrite", action="store_true")
        d.set_defaults(func=cmd_prepare_set, recipe=recipe)

    f = sub.add_parser("field", help="measure the sheet depth only")
    f.add_argument("src")
    f.add_argument("out", help="float32 TIFF of sheet depth minus middle layer")
    f.add_argument("--level", default="2")
    f.add_argument("--preview")
    f.set_defaults(func=cmd_field)

    m = sub.add_parser("mean", help="average ink predictions made from different inputs")
    m.add_argument("files", nargs="+", metavar="TIFF", help="two or more prediction TIFFs, then the output path")
    m.add_argument("--smooth", action="store_true",
                   help="Gaussian sigma 5 after averaging, float32 output in the input score range")
    m.set_defaults(func=cmd_mean)

    from .detect import register

    register(sub)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())

"""Optional end-to-end ink inference. Torch and villa are imported only for inference."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter

from .estimate import FieldParams, estimate_field
from .io import open_level, write_input_zarr
from .resample import INPUT_Z, OUTPUT_Z, centered_slice, pool_21, sample_layers

# Each pair is (use local alignment, extra depth in model layers).
DEPTHS = ((False, -1), (False, 1), (True, -1), (True, 1))

CENTER = (False, 0)
D6 = DEPTHS + (CENTER, (True, 0))
PAIR = ((False, -1), (True, 1))
# (depths in original view, depths for each extra view)
PRESETS = {
    "d4": (DEPTHS, ()),
    "pair": (PAIR, ()),
    "center": ((CENTER,), ()),
    "adaptive": (D6, DEPTHS),
    "compact": (PAIR, PAIR),
    "unaligned": (DEPTHS[:2], DEPTHS[:2]),
    "d6": (D6, ()),
    "smoothed": (D6, ()),
    "transformed": ((), DEPTHS),
}


def transform(array, view, inverse=False):
    """Lossless spatial reindexing on the last two axes. Z stays unchanged."""
    if view == 0:
        return array
    if view == 1:
        return np.rot90(array, -1 if inverse else 1, axes=(-2, -1))
    if view == 2:
        return np.flip(array, -1)
    raise ValueError(f"Unknown view {view}")


def view_bounds(roi, shape, view):
    """Transform a half-open YX rectangle, including off-centre nonsquare crops."""
    if roi is None:
        return None
    w = shape[-1]
    a, b, c, d = roi
    return (roi, (w - d, w - c, a, b), (a, b, w - d, w - c))[view]


def blend(original, rotated, flipped):
    """Average restored maps, giving the original at least half the weight.

    Map values must share a common scale. Agreement is computed over the entire
    requested region, with no annotations or ground truth at prediction time.
    """
    if (
        original.ndim != 2
        or original.shape != rotated.shape
        or original.shape != flipped.shape
    ):
        raise ValueError("Expected three equally sized, two-dimensional maps")
    a = rotated.astype(np.float64)
    b = flipped.astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denominator = np.sqrt(np.sum(a * a) * np.sum(b * b))
    r = float(np.sum(a * b) / denominator) if denominator > 0 else 0.0
    weight = np.float32(np.clip(4 * (r - 0.65), 0, 0.5))
    base = original.astype(np.float32, copy=False)
    extra = 0.5 * (
        rotated.astype(np.float32, copy=False) + flipped.astype(np.float32, copy=False)
    )
    return gaussian_filter(base + weight * (extra - base), 5)


def read_crop(source, roi, native):
    """Read only the selected region plus up to 128 pixels of inference context."""
    minimum = OUTPUT_Z if native else INPUT_Z
    if len(source.shape) != 3 or source.dtype != np.uint8 or source.shape[0] < minimum:
        raise ValueError(f"Expected a ZYX uint8 stack with at least {minimum} layers")
    _, h, w = source.shape
    if roi is None:
        return np.asarray(source[:]), None
    y0, y1, x0, x1 = roi
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise ValueError(f"ROI outside {(h, w)} or empty")
    y = max(0, y0 - 128)
    x = max(0, x0 - 128)
    v = np.asarray(source[:, y : min(h, y1 + 128), x : min(w, x1 + 128)])
    return v, (y0 - y, y1 - y, x0 - x, x1 - x)


def model_input(v, local, offset, native):
    """Sample +/- one model layer, before any requested layer reversal."""
    shift = np.full(v.shape[1:], offset * (1 if native else 4), np.float32)
    if local is not None:
        shift += local
    if not native:
        return pool_21(v, shift if local is not None or offset else None)
    z0, z1 = centered_slice(len(v), OUTPUT_Z)
    out = np.empty((OUTPUT_Z, *v.shape[1:]), np.uint8)
    planes = np.arange(z0, z1, dtype=np.float32)
    for top in range(0, v.shape[1], 512):
        for left in range(0, v.shape[2], 512):
            region = np.s_[top : top + 512, left : left + 512]
            block = sample_layers(v[(slice(None),) + region], planes, shift[region])
            out[(slice(None),) + region] = np.rint(block).astype(np.uint8)
    return out


def choose_direction(pairs):
    """Pick the stronger upper tail of the two center maps, with forward winning ties."""

    def spread(pred):
        median, upper = np.percentile(pred, [50, 95])
        return upper - median

    scores = {
        key: np.mean([spread(p) for p in values]) for key, values in pairs.items()
    }
    return "reverse" if scores["reverse"] > scores["forward"] else "forward"


def predict_volume(
    volume, roi, run_models, *, native=False, direction="forward", preset="d4"
):
    """Return a float32 score on [0,1] and the direction used.

    run_models(input_zyx, roi, direction) yields one or two uint8 YX maps in input coordinates.
    """
    from .cli import compute_shift

    if direction == "both":
        maps = [
            predict_volume(
                volume, roi, run_models, native=native, direction=d, preset=preset
            )[0]
            for d in ("forward", "reverse")
        ]
        return (maps[0] + maps[1]) * 0.5, direction
    if direction not in ("auto", "forward", "reverse"):
        raise ValueError(f"Bad direction {direction}")
    original, extra = PRESETS[preset]
    depths = (original, extra, extra)
    cached = None
    if direction == "auto":
        center = model_input(volume, None, 0, native)
        pairs = {d: list(run_models(center, roi, d)) for d in ("forward", "reverse")}
        direction = choose_direction(pairs)
        cached = pairs[direction]
        del center, pairs
    local = None
    if any(aligned for aligned, _ in original + extra):
        # Native parameters follow wakotow/zalign-unseen-eval, scripts/zalign_native9.py.
        params = (
            FieldParams(sigma_z=0.55, search=4, refine=2, max_shift=3)
            if native
            else FieldParams()
        )
        local, _ = compute_shift(estimate_field(volume, params), "local", None, 0.0)
    shape = volume.shape[1:] if roi is None else (roi[1] - roi[0], roi[3] - roi[2])
    # Allocate maps only for the views requested by the recipe.
    totals = [np.zeros(shape, np.float32) if stack else None for stack in depths]
    counts = [0, 0, 0]
    for key in dict.fromkeys(original + extra):
        aligned, offset = key
        if key == CENTER and cached is not None:
            totals[0] += np.sum(cached, axis=0, dtype=np.float32)
            counts[0] += len(cached)
            continue
        data = model_input(volume, local if aligned else None, offset, native)
        for view, stack in enumerate(depths):
            if key not in stack:
                continue
            bounds = view_bounds(roi, data.shape[-2:], view)
            transformed = np.ascontiguousarray(transform(data, view))
            for pred in run_models(transformed, bounds, direction):
                result = transform(pred, view, True)
                if result.shape != shape or result.dtype != np.uint8:
                    raise ValueError(
                        "Expected a uint8 prediction covering the requested region"
                    )
                totals[view] += result
                counts[view] += 1
    for total, count, stack in zip(totals, counts, depths):
        if stack:
            if count not in (len(stack), 2 * len(stack)):
                raise ValueError("Expected one or two predictions per input")
            total /= count
    if not extra:
        score = (
            totals[0] if preset in ("d6", "center") else gaussian_filter(totals[0], 5)
        )
        return score / np.float32(255), direction
    if not original:
        return gaussian_filter((totals[1] + totals[2]) * 0.5, 5) / np.float32(
            255
        ), direction
    return blend(*totals) / np.float32(255), direction


def villa_runner(checkpoints, device):
    """Configure each frozen network once and reuse it on the different stacks."""
    try:
        import torch
        from vesuvius.ink_detection.inference import infer
    except ImportError as error:
        raise SystemExit(
            f"zalign detect needs villa's ink_9um environment. {error}"
        ) from error
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    models = {}

    def run_models(data, roi, direction):
        with TemporaryDirectory(prefix="zalign-") as tmp:
            root = Path(tmp)
            src = write_input_zarr(root / "input.zarr", data, {})
            for i, checkpoint in enumerate(checkpoints):
                dest = root / f"{i}.tif"
                argv = [
                    str(src),
                    str(checkpoint),
                    str(dest),
                    "--direction",
                    direction,
                    "--device",
                    device,
                    "--batch-size",
                    "4" if device == "cpu" else "16",
                    "--num-workers",
                    "0",
                    "--loader-threads",
                    "2",
                    "--no-compile",
                ]
                if roi is not None:
                    argv += ["--roi", *map(str, roi)]
                args = infer.normalize_inference_paths(infer.parse_args(argv))
                if checkpoint not in models:
                    net = infer.configure_model(args)
                    model, dev = infer.prepare_model_for_inference(
                        net.model,
                        gpu_ids=args.gpu_ids,
                        device_type=args.device,
                        compile_model=False,
                        compile_mode=args.compile_mode,
                    )
                    models[checkpoint] = replace(net, model=model), dev
                net, dev = models[checkpoint]
                infer.infer_single_zarr(
                    args=args,
                    input_zarr=src,
                    configured_model=net,
                    device=dev,
                    output_tiff=dest,
                    layer_direction=direction,
                )
                h, w = (
                    data.shape[-2:]
                    if roi is None
                    else (roi[1] - roi[0], roi[3] - roi[2])
                )
                img = tifffile.imread(dest)
                if img.dtype != np.uint8 or img.shape[-2:] != (h, w):
                    raise ValueError(
                        f"Unexpected villa output {img.shape}, {img.dtype}"
                    )
                yield img.reshape(h, w)

    return run_models


def cmd_detect(args):
    out = args.out
    if out.exists():
        raise SystemExit(f"Output exists: {out}")
    if len(args.weights) not in (1, 2) or not all(p.is_file() for p in args.weights):
        raise SystemExit("Supply one or two local checkpoint files")
    if len(args.weights) == 2 and args.weights[0].samefile(args.weights[1]):
        raise SystemExit("Supply two different checkpoints")
    level = args.level if args.level is not None else ("0" if args.native else "2")
    source = open_level(args.src, level)
    try:
        volume, roi = read_crop(source, args.roi, args.native)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    runner = villa_runner(args.weights, args.device)
    scores, direction = predict_volume(
        volume,
        roi,
        runner,
        native=args.native,
        direction=args.direction,
        preset=args.preset,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        tifffile.imwrite(
            f,
            scores,
            compression="zlib",
            metadata={
                "direction": direction,
                "roi": args.roi,
                "level": level,
                "preset": args.preset,
                "native": args.native,
                "checkpoints": [
                    f"{w.parent.name}/{w.name}"
                    if w.parent.name in ("seed42", "seed43")
                    else w.name
                    for w in args.weights
                ],
            },
        )
    print(f"wrote {out} {scores.shape}, preset={args.preset}, direction={direction}")
    return 0


def register(sub):
    p = sub.add_parser(
        "detect", help="predict ink (requires villa and local ink_9um weights)"
    )
    p.add_argument("src", help="raw surface Zarr group or array")
    p.add_argument(
        "weights",
        type=Path,
        metavar="WEIGHTS",
        nargs="+",
        help="one or two local ink_9um checkpoints",
    )
    p.add_argument("out", type=Path, help="new float32 TIFF of ink scores in [0, 1]")
    p.add_argument(
        "--level", help="source level, default 2 for fine scans and 0 for native"
    )
    p.add_argument(
        "--native", action="store_true", help="native 8-9 µm stack, no Z pooling"
    )
    p.add_argument(
        "--direction", choices=["auto", "forward", "reverse", "both"], default="forward"
    )
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--preset", choices=tuple(PRESETS), default="d4")
    p.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("Y0", "Y1", "X0", "X1"),
        help="half-open bounds in source level pixels, recommended for large surfaces",
    )
    p.set_defaults(func=cmd_detect)

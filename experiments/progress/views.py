"""Reuse the exact Round 2 work windows and inputs to evaluate extra XY views."""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import tifffile

from zalign.detect import transform, view_bounds, villa_runner
from zalign.io import open_level

SEGMENTS = ("pherc0814-46527", "pherc0139-w016", "pherc1667-w029")
KEYS = ("const_-4", "official", "const_4", "zalign_-4", "zalign", "zalign_4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Round 2 workspace with data/ckpt and runs")
    p.add_argument("destination", type=Path)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    logging.basicConfig(level=logging.ERROR)
    ckpts = [args.root / f"data/ckpt/seed{seed}/step-075000.pth" for seed in (42, 43)]
    run = villa_runner(ckpts, args.device)
    for seg in SEGMENTS:
        folder = args.root / "runs" / seg
        out = args.destination / seg
        out.mkdir(parents=True, exist_ok=True)
        roi = json.loads((folder / "window.json").read_text())["roi"]
        for k in (0, 2, 3, 5):
            a = np.asarray(open_level(str(folder / (KEYS[k] + ".zarr")), "0")[:])
            for r in (1, 2):
                path = out / f"view-{r}-{k}.tif"
                if path.is_file():
                    continue
                t0 = time.perf_counter()
                box = view_bounds(tuple(roi), a.shape[-2:], r)
                maps = list(run(np.ascontiguousarray(transform(a, r)), box, "forward"))
                result = np.ascontiguousarray(transform(np.stack(maps), r, True))
                assert (
                    result.shape == (2, roi[1] - roi[0], roi[3] - roi[2])
                    and result.dtype == np.uint8
                )
                tifffile.imwrite(
                    path.with_suffix(".partial"),
                    result,
                    compression="zlib",
                    photometric="minisblack",
                )
                path.with_suffix(".partial").replace(path)
                print("done", seg, k, r, round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

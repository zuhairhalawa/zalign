"""Time one loaded ink model on the first fixed public region, including preparation."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy.ndimage import gaussian_filter

from zalign.detect import predict_volume, villa_runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="folder created with regions.py")
    p.add_argument("weights", type=Path, help="seed42/step-075000.pth")
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    d = args.data / "pherc0009b-ag487"
    src = zarr.open_array(str(d / "scan"), mode="r")
    v = src[:, 5376:6016, 2944:3584]
    reference = tifffile.imread(d / "5504-3072.tif")[:, 0].astype(np.float32)
    expected = {
        "d4": gaussian_filter(reference[[0, 2, 3, 5]].mean(0), 5) / 255,
        "d6": reference.mean(0) / 255,
    }
    run = villa_runner([args.weights], args.device)

    def execute(preset):
        scores, _ = predict_volume(
            v, (128, 512, 128, 512), run, preset=preset, direction="forward"
        )
        return scores

    execute("center")
    times = {"d4": [], "d6": []}
    for i in range(3):
        for name in ("d6", "d4") if i % 2 == 0 else ("d4", "d6"):
            t = time.perf_counter()
            result = execute(name)
            duration = time.perf_counter() - t
            np.testing.assert_array_equal(result, expected[name])
            times[name].append(duration)
            print(name, duration, flush=True)
    summary = dict(
        device=args.device,
        seconds=times,
        medians={name: statistics.median(v) for name, v in times.items()},
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

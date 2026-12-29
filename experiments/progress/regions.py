"""Fixed crops with public September 2026 ink labels. Run fetch, predict, score in order."""

import argparse
import concurrent.futures
import itertools
import json
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import tifffile
import zarr
from score import evaluate, recipes, write
from views import KEYS

from zalign.cli import compute_shift
from zalign.detect import model_input, villa_runner
from zalign.estimate import estimate_field

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MANIFEST = Path(__file__).with_name("regions.json")
METHODS = ((False, -1), (False, 0), (False, 1), (True, -1), (True, 0), (True, 1))


def fetch_one(job):
    key, out, sparse = job
    if out.is_file():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        try:
            with urllib.request.urlopen(BUCKET + key, timeout=45) as r:
                raw = r.read(12_000_001)
                if len(raw) > 12_000_000 or len(raw) != int(
                    r.headers.get("Content-Length", len(raw))
                ):
                    raise ValueError("Invalid file size")
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(out)
            return
        except OSError as err:
            if sparse and isinstance(err, HTTPError) and err.code == 404:
                print("Zarr fill chunk", key, flush=True)
                return
            if i == 3:
                raise
            time.sleep(i + 1)


def fetch(folder, item):
    stem = item["sv"] + "/2/"
    scan = folder / "scan"
    fetch_one((stem + ".zarray", scan / ".zarray", False))
    meta = json.loads((scan / ".zarray").read_text())
    z, h, w = meta["shape"]
    assert meta["chunks"] == [z, 128, 128] and 84 <= z <= 128
    jobs = []
    for key in ["supervision", "validation", "inklabels"]:
        path = item["lbl"] + "/" + key + ".zarr/2/"
        d = folder / key
        fetch_one((path + "zarr.json", d / "zarr.json", False))
        m = json.loads((d / "zarr.json").read_text())
        assert m["shape"] == [h, w]
        sy, sx = m["chunk_grid"]["configuration"]["chunk_shape"]
        for y, x in itertools.product(range(-(-h // sy)), range(-(-w // sx))):
            chunk = f"c/{y}/{x}"
            jobs.append((path + chunk, d / chunk, False))
    for y, x in item["regions"]:
        for i, j in itertools.product(
            range(y // 128 - 1, y // 128 + 4), range(x // 128 - 1, x // 128 + 4)
        ):
            chunk = meta.get("dimension_separator", ".").join(map(str, [0, i, j]))
            jobs.append((stem + chunk, scan / chunk, True))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch_one, jobs))
    print("ready", item["name"], flush=True)


def slices(item):
    used = item["excluded"].copy()
    for y, x in item["regions"]:
        assert all(max(abs(y - a), abs(x - b)) >= 640 for a, b in used)
        used.append((y, x))
        yield f"{y}-{x}", y, x


def predict(folder, item, runner):
    sv = zarr.open_array(str(folder / "scan"), mode="r")
    for name, y, x in slices(item):
        dest = folder / f"{name}.tif"
        if dest.exists():
            continue
        v = sv[:, y - 128 : y + 512, x - 128 : x + 512]
        assert v.shape[1:] == (640, 640) and v.any()
        shift, _ = compute_shift(estimate_field(v), "local", None, 0)
        predictions = []
        for aligned, offset in METHODS:
            data = model_input(v, shift if aligned else None, offset, False)
            predictions.append(
                np.stack(list(runner(data, (128, 512, 128, 512), "forward")))
            )
        raw = np.stack(predictions)
        assert raw.shape == (len(KEYS), 2, 384, 384)
        temp = dest.with_suffix(".tmp")
        tifffile.imwrite(temp, raw, photometric="minisblack", compression="zlib")
        temp.replace(dest)
        print("done", item["name"], name, flush=True)


def select_regions(mask, ink, excluded):
    """Rebuild the published sample from masks alone, with no access to predictions."""
    h, w = (n // 128 for n in mask.shape)

    def counts(array):
        blocks = array[: h * 128, : w * 128].reshape(h, 128, w, 128)
        return blocks.sum((1, 3))

    valid, positive = counts(mask), counts(mask & ink)
    eligible = []
    for i, j in itertools.product(range(1, h - 3), range(1, w - 3)):
        n = valid[i : i + 3, j : j + 3].sum()
        k = positive[i : i + 3, j : j + 3].sum()
        y, x = i * 128, j * 128
        if n < 49152 or min(k, n - k) < 5000:
            continue
        if all(max(abs(y - a), abs(x - b)) >= 640 for a, b in excluded):
            eligible.append([y, x])
    selected = []
    for y, x in np.random.default_rng(4883).permutation(eligible):
        if all(max(abs(y - a), abs(x - b)) >= 640 for a, b in selected):
            selected.append([int(y), int(x)])
    return selected


def score(folder, item, ensemble=False):
    def read(key):
        return zarr.open_array(str(folder / key), mode="r")[:] > 0

    m = read("supervision")
    val = read("validation")
    if 0 < val.sum() < m.sum():
        m &= val
    ink = read("inklabels")
    if select_regions(m, ink, item["excluded"]) != item["regions"]:
        raise ValueError(f"Region selection no longer matches {item['name']}")
    for name, y, x in slices(item):
        roi = np.s_[y : y + 384, x : x + 384]
        mask = m[roi]
        target = ink[roi]
        assert (
            mask.sum() >= 49152
            and min(target[mask].sum(), (~target[mask]).sum()) >= 5000
        )
        a = tifffile.imread(folder / f"{name}.tif")
        if a.shape != (len(KEYS), 2, 384, 384) or a.dtype != np.uint8:
            raise ValueError(f"Unexpected score stack for {name}")
        pairs = (
            [("42+43", a.mean(1, dtype=np.float32))]
            if ensemble
            else [(42, a[:, 0]), (43, a[:, 1])]
        )
        for seed, maps in pairs:
            meta = dict(
                scroll=item["scroll"],
                segment=item["name"],
                y=y,
                x=x,
                seed=seed,
                step=75000,
            )
            yield evaluate(meta, target, mask, recipes(maps))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fetch", "predict", "score", "ensemble"))
    p.add_argument("data", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("regions.csv"))
    args = p.parse_args()
    if args.mode == "predict":
        if not args.weights:
            p.error("--weights is required for predict")
        run = villa_runner(
            [args.weights / f"seed{i}/step-075000.pth" for i in (42, 43)], args.device
        )
    rows = []
    for item in json.loads(MANIFEST.read_text()):
        d = args.data / item["name"]
        if args.mode == "fetch":
            fetch(d, item)
        elif args.mode == "predict":
            predict(d, item, run)
        else:
            rows.extend(score(d, item, args.mode == "ensemble"))
    if rows:
        write(rows, args.out)

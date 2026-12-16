"""Measure where the papyrus sheet sits in the ink_9um *training* surface volumes.

The ink_9um models learned from inputs where the sheet sat at some typical depth
relative to the middle layer. zalign's calibrated mode moves new data so the sheet
sits at that same depth. This script measures it from the training volumes alone
(no labels, no model), sampling random full-depth chunks of each segment.

The three online-validation segments are excluded, so the held-out scores stay clean.

Usage: python experiments/calibrate_target.py --chunks 48 --out zalign/calibration.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zalign.estimate import FieldParams, estimate_field  # noqa: E402

HELD_OUT = {"pherc0139-w016", "pherc0814-46527", "pherc1667-w029"}
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"


def training_volumes(readme: Path) -> list[tuple[str, str]]:
    rows = re.findall(r"^\| (\S+) \| [^|]+ \| \[[^\]]*2\.399 µm\]\((\S+?)\) \|", readme.read_text(), re.M)
    out = []
    for seg, url in rows:
        if seg in HELD_OUT:
            continue
        path = url.split("index.html#", 1)[1].rstrip("/")
        out.append((seg, S3 + path))
    return out


CACHE = ROOT / "data" / "calib_cache"


def fetch(url: str) -> bytes | None:
    """GET with a small on-disk cache (chunks are immutable)."""
    key = CACHE / url.replace(S3, "").replace("/", "__")
    if key.exists():
        return key.read_bytes() or None
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except Exception:
        data = b""
    CACHE.mkdir(parents=True, exist_ok=True)
    key.write_bytes(data)
    return data or None


def segment_offsets(seg: str, base: str, n_chunks: int, seed: int = 0, level: int = 3) -> dict:
    za = json.loads(fetch(f"{base}/{level}/.zarray"))
    Z, H, W = za["shape"]
    cz, cy, cx = za["chunks"]
    assert cz == Z, f"{seg}: expected full-depth chunks, got {za['chunks']}"
    sep = za.get("dimension_separator", ".")
    keys = [(j, i) for j in range(-(-H // cy)) for i in range(-(-W // cx))]
    random.Random(seed).shuffle(keys)
    vals = []
    used = 0

    def load(key):
        j, i = key
        raw = fetch(f"{base}/{level}/0{sep}{j}{sep}{i}")
        if raw is None:
            return None
        if za.get("compressor") is not None:
            raw = numcodecs.get_codec(za["compressor"]).decode(raw)
        a = np.frombuffer(raw, np.uint8)
        if a.size != Z * cy * cx:
            return None
        return a.reshape(Z, cy, cx)

    with ThreadPoolExecutor(8) as ex:
        for blk in ex.map(load, keys[: n_chunks * 3]):
            if blk is None or (blk > 0).mean() < 0.9:
                continue
            # same physical block size (about 77 µm) at every level
            f = estimate_field(blk, FieldParams(block=max(1, 8 >> (level - 2)), sigma_field=3.0))
            mid = (Z - 1) / 2.0
            pk = f.block_peaks
            pk = pk[np.isfinite(pk)] - mid
            if pk.size:
                vals.append(float(np.median(pk)))
                used += 1
            if used >= n_chunks:
                break
    v = np.array(vals)
    return {"segment": seg, "layers": Z, "chunks": used, "level": level,
            "median": float(np.median(v)) if v.size else None,
            "p25": float(np.percentile(v, 25)) if v.size else None,
            "p75": float(np.percentile(v, 75)) if v.size else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--readme", type=Path, default=ROOT / "data" / "hf" / "ink_9um_README.md")
    ap.add_argument("--out", type=Path, default=ROOT / "zalign" / "calibration.json")
    a = ap.parse_args()
    rows = []
    for seg, base in training_volumes(a.readme):
        r = segment_offsets(seg, base, a.chunks, level=a.level)
        print(json.dumps(r), flush=True)
        rows.append(r)
    meds = [r["median"] for r in rows if r["median"] is not None]
    target = float(np.median(meds))
    result = {
        "description": "Median depth of the papyrus intensity peak relative to the middle layer, "
                       "in 2.4 um layers, over the ink_9um training surface volumes "
                       "(held-out validation segments excluded). zalign --mode calibrated "
                       "moves new stacks so their sheet sits at this depth.",
        "target_shift": target,
        "segments": rows,
    }
    a.out.write_text(json.dumps(result, indent=1))
    print("target_shift", target)


if __name__ == "__main__":
    main()

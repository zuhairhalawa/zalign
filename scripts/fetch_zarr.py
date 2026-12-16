"""Mirror one level of a public zarr v2 array (and the group metadata) to local disk.

Usage: python scripts/fetch_zarr.py <https-url-of-zarr-group> <local-dir> [--level 2] [--workers 32]
       python scripts/fetch_zarr.py --hf-bucket <path-in-bucket> <local-dir>
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, itertools, json, os, sys, urllib.request, urllib.error, time

def get(url: str, tries: int = 12) -> bytes | None:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            # 429 = rate limited (Hugging Face): back off for longer
            time.sleep((30 if e.code == 429 else 1) * (1 + i))
        except Exception:
            time.sleep(1 + 2 * i)
    raise RuntimeError(f"failed: {url}")

def save(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)

def fetch_level(base: str, out: str, level: str, workers: int, roi=None) -> None:
    for meta in (".zattrs", ".zgroup"):
        d = get(f"{base}/{meta}")
        if d is not None:
            save(os.path.join(out, meta), d)
    zarray = json.loads(get(f"{base}/{level}/.zarray"))
    save(os.path.join(out, level, ".zarray"), json.dumps(zarray).encode())
    sep = zarray.get("dimension_separator", ".")
    grid = [range((s + c - 1) // c) for s, c in zip(zarray["shape"], zarray["chunks"])]
    if roi is not None:  # (y0, y1, x0, x1) in this level's pixels: only chunks that touch it
        y0, y1, x0, x1 = roi
        cy, cx = zarray["chunks"][-2:]
        grid[-2] = range(max(0, y0 // cy), min(len(grid[-2]), -(-y1 // cy)))
        grid[-1] = range(max(0, x0 // cx), min(len(grid[-1]), -(-x1 // cx)))
    keys = [sep.join(map(str, idx)) for idx in itertools.product(*grid)]
    todo = [k for k in keys if not os.path.exists(os.path.join(out, level, *k.split("/")))]
    print(f"{base}/{level}: shape={zarray['shape']} chunks={len(keys)} todo={len(todo)}", flush=True)

    def one(k: str) -> int:
        d = get(f"{base}/{level}/{k}")
        if d is None:  # missing chunk = fill value
            return 0
        save(os.path.join(out, level, *k.split("/")), d)
        return len(d)

    done = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, n in enumerate(ex.map(one, todo)):
            done += n
            if i % 200 == 0:
                print(f"  {i}/{len(todo)} {done/1e6:.0f} MB", flush=True)
    print(f"  done {done/1e6:.0f} MB", flush=True)

def fetch_hf_bucket(prefix: str, out: str, workers: int) -> None:
    url = f"https://huggingface.co/api/buckets/scrollprize/datasets/tree/{prefix}?recursive=true"
    files = []
    while url:
        r = urllib.request.urlopen(url, timeout=120)
        files += [e for e in json.load(r) if e["type"] == "file"]
        link = r.headers.get("Link")
        url = link.split(";")[0].strip("<>") if link and 'rel="next"' in link else None
    print(f"{prefix}: {len(files)} files", flush=True)

    def one(e):
        rel = e["path"][len(prefix):].lstrip("/")
        dst = os.path.join(out, rel)
        if os.path.exists(dst):
            return
        d = get(f"https://huggingface.co/buckets/scrollprize/datasets/resolve/{e['path']}")
        if d is not None:
            save(dst, d)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, files))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--level", default="2")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--hf-bucket", action="store_true")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("Y0", "Y1", "X0", "X1"),
                    help="only fetch chunks touching this rectangle (level pixels)")
    a = ap.parse_args()
    if a.hf_bucket:
        fetch_hf_bucket(a.src, a.out, a.workers)
    else:
        fetch_level(a.src.rstrip("/"), a.out, a.level, a.workers, a.roi)

"""Compare fixed prediction recipes on every available checkpoint and validation pixel."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr
from scipy.ndimage import gaussian_filter
from views import KEYS, SEGMENTS

from zalign.detect import blend


def metrics(truth, scores):
    """ROC AUC with half credit for ties and average precision at distinct thresholds."""
    values, index = np.unique(scores.ravel(), return_inverse=True)
    y = truth.ravel()
    pos = np.bincount(index[y], minlength=len(values)).astype(np.float64)
    neg = np.bincount(index[~y], minlength=len(values)).astype(np.float64)
    if not pos.sum() or not neg.sum():
        raise ValueError("Need both classes")
    auc = (pos * (np.cumsum(neg) - neg * 0.5)).sum() / (pos.sum() * neg.sum())
    ap = (
        pos[::-1] * np.cumsum(pos[::-1]) / np.cumsum((pos + neg)[::-1])
    ).sum() / pos.sum()
    return float(auc), float(ap)


def truth(root, seg):
    folder = root / "runs" / seg
    info = json.loads((folder / "window.json").read_text())
    y, _, x, _ = info["window"]
    a, b, c, d = info["roi"]

    def plane(key):
        src = zarr.open_array(
            str(root / "data" / "labels" / seg / (seg + "_" + key + ".zarr") / "0"),
            mode="r",
        )
        return np.asarray(src[src.shape[0] // 2, y + a : y + b, x + c : x + d]) > 0

    mask = plane("validation_mask")
    if np.any(mask & plane("supervision_mask")):
        raise ValueError("Supervised validation pixel")
    return mask, plane("inklabels")


def predictions(root, seg, seed, step):
    d = root / "runs" / seg
    roi = json.loads((d / "window.json").read_text())["roi"]

    def read(key):
        p = d / f"pred_{key}_seed{seed}_step-{step:06}_o+0.tif"
        meta = json.loads(Path(str(p) + ".roi.json").read_text())
        assert meta["roi_row_start_stop_col_start_stop"] == roi
        assert (
            meta["layer_indices"] == list(range(2, 19))
            and meta["direction"] == "forward"
        )
        return tifffile.imread(p).squeeze()

    return np.stack([read(k) for k in KEYS])


def recipes(stack):
    base = stack.mean(0, dtype=np.float32)

    def mean(indices):
        return stack[indices].mean(0, dtype=np.float32)

    smooth = lambda x: gaussian_filter(x, 5)
    yield "official", stack[1]
    yield "D3o", mean([0, 1, 2])
    yield "D6", base
    yield "official_smooth", smooth(stack[1].astype(np.float32))
    yield "D3o_smooth", smooth(mean([0, 1, 2]))
    yield "D6_smooth", smooth(base)
    yield "outer_unaligned", smooth(mean([0, 2]))
    yield "D4_raw", mean([0, 2, 3, 5])
    yield "D4", smooth(mean([0, 2, 3, 5]))
    yield "pair", smooth(mean([0, 5]))


def extra(stack, folder):
    views = np.stack(
        [
            np.stack(
                [
                    tifffile.imread(folder / f"view-{r}-{k}.tif").mean(
                        0, dtype=np.float32
                    )
                    for k in (0, 2, 3, 5)
                ]
            )
            for r in (1, 2)
        ]
    )
    yield "transformed", gaussian_filter(views.mean((0, 1)), 5)
    yield "adaptive", blend(stack.mean(0), *views.mean(1))
    yield "unaligned", blend(stack[[0, 2]].mean(0), *views[:, :2].mean(1))
    yield "compact", blend(stack[[0, 5]].mean(0), *views[:, [0, 3]].mean(1))


def evaluate(meta, truth, mask, pairs):
    data = dict(**meta, pixels=int(mask.sum()), ink=int(truth[mask].sum()))
    for name, p in pairs:
        if p.shape != mask.shape:
            raise ValueError(name)
        for metric, v in zip(("auc", "ap"), metrics(truth[mask], p[mask])):
            data[f"{name}_{metric}"] = v
    return data


def write(rows, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for k in rows[0]:
        if not k.endswith("_auc"):
            continue
        v = np.array([r[k] for r in rows])
        delta = v - np.array([r["D6_auc"] for r in rows])
        ap = np.mean([r[k[:-3] + "ap"] for r in rows])
        print(
            f"{k:25}",
            f"{v.mean():.6f}  AP {ap:.6f}  vs D6 {delta.mean():+.6f}  wins {(delta > 0).sum()}/{len(v)}  min {delta.min():+.6f}",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--views",
        type=Path,
        help="Evaluate two-seed ensembles with transformed views from views.py",
    )
    args = p.parse_args()
    rows = []
    for seg in SEGMENTS:
        mask, ink = truth(args.root, seg)
        if args.views:
            a = predictions(args.root, seg, 42, 75000).astype(np.float32)
            a += predictions(args.root, seg, 43, 75000)
            a /= 2
            rows.append(
                evaluate(
                    dict(segment=seg, seed="42+43", step=75000),
                    ink,
                    mask,
                    [*recipes(a), *extra(a, args.views / seg)],
                )
            )
        else:
            for seed in (42, 43):
                for step in (10000, 20000, 30000, 40000, 50000, 60000, 75000):
                    a = predictions(args.root, seg, seed, step)
                    rows.append(
                        evaluate(
                            dict(segment=seg, seed=seed, step=step),
                            ink,
                            mask,
                            recipes(a),
                        )
                    )
        print("scored", seg, mask.sum(), flush=True)
    write(rows, args.out)


if __name__ == "__main__":
    main()

"""Score zalign against the official input on the ink_9um held-out validation regions.

For one segment:
  1. build the official 21-layer input (villa prepare_9um_isotropic_input rule),
  2. build the zalign input (same rule, sheet re-centred per region, no labels used),
  3. run the official villa ink inference, unchanged, on both,
     for each checkpoint and each global depth offset,
  4. compute ROC AUC and average precision inside the segment's
     validation mask (the held-out region).

Usage:
  python experiments/eval_heldout.py pherc0814-46527 \
      --checkpoints data/ckpt/seed42/step-075000.pth data/ckpt/seed43/step-075000.pth \
      --offsets -2 -1 0 1 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zalign.estimate import FieldParams, estimate_field  # noqa: E402
from zalign.io import open_level, write_input_zarr  # noqa: E402
from zalign.resample import pool_21  # noqa: E402

DEFAULT_WINDOW = (2, 19)  # 17 of 21 layers, centred (layer-end exclusive)


def auc_ap(score: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """ROC AUC (Mann-Whitney, ties averaged) and average precision."""
    score = score.astype(np.float64).ravel()
    label = label.astype(bool).ravel()
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s), np.float64)
    # average ranks for ties
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1
    ranks[order] = np.repeat(avg, counts)
    auc = (ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    # average precision (descending score)
    o = np.argsort(-score, kind="mergesort")
    l = label[o]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(l) + 1)
    ap = float((prec * l).sum() / n_pos)
    return float(auc), ap


def load_eval_mask(label_dir: Path, seg: str) -> tuple[np.ndarray, np.ndarray]:
    def plane(name):
        a = zarr.open_array(str(label_dir / f"{seg}_{name}.zarr" / "0"), mode="r")
        c = a.shape[0] // 2
        return np.asarray(a[c])
    # The validation region is held out of the supervision mask (they never
    # overlap); every pixel inside it is labelled ink or no-ink.
    ink = plane("inklabels") > 0
    val = plane("validation_mask") > 0
    return ink, val


def bbox(mask: np.ndarray, pad: int = 64) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return (max(0, ys.min() - pad), min(mask.shape[0], ys.max() + 1 + pad),
            max(0, xs.min() - pad), min(mask.shape[1], xs.max() + 1 + pad))


WORK_PAD = 384  # context kept around the held-out region (9.6 µm pixels)


def load_case(seg: str, lab: Path | None = None):
    """Labels cropped to a work window around the held-out region.

    Returns ink, evalmask (both cropped), and the window (y0, y1, x0, x1) in segment pixels."""
    lab = lab or ROOT / "data" / "labels" / seg
    ink, evalmask = load_eval_mask(lab, seg)
    y0, y1, x0, x1 = bbox(evalmask, pad=WORK_PAD)
    # keep the window origin on the 128-pixel grid, so the model tiles the region
    # exactly as it would when run on the whole segment
    y0, x0 = (y0 // 128) * 128, (x0 // 128) * 128
    win = (int(y0), int(y1), int(x0), int(x1))
    return ink[y0:y1, x0:x1], evalmask[y0:y1, x0:x1], win


def run_infer(inp: Path, ckpt: Path, out: Path, roi, window, device: str) -> float:
    cmd = [sys.executable, "-m", "vesuvius.ink_detection.inference.infer", str(inp), str(ckpt), str(out),
           "--roi", *map(str, roi), "--no-compile", "--device", device, "--batch-size", "16",
           "--loader-threads", "4", "--num-workers", "0"]
    if window is not None:
        cmd += ["--layer-start", str(window[0]), "--layer-end", str(window[1])]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise RuntimeError(f"infer failed: {' '.join(cmd)}")
    return time.time() - t


def read_pred(path: Path, shape, roi) -> np.ndarray:
    """Place the ROI-cropped prediction back on the full segment grid."""
    p = tifffile.imread(str(path))
    if p.ndim == 3:
        p = p[0]
    if p.shape == tuple(shape):
        return p
    y0, y1, x0, x1 = roi
    if p.shape != (y1 - y0, x1 - x0):
        raise ValueError(f"{path}: shape {p.shape} does not match roi {roi}")
    out = np.zeros(shape, p.dtype)
    out[y0:y1, x0:x1] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("segment")
    ap.add_argument("--sv", type=Path, help="local 2.4 µm surface volume group (default data/sv/<seg>.zarr)")
    ap.add_argument("--labels", type=Path, help="label folder (default data/labels/<seg>)")
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--offsets", nargs="+", type=int, default=[0])
    ap.add_argument("--variants", nargs="+", default=["official", "zalign"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    a = ap.parse_args()

    seg = a.segment
    sv = a.sv or ROOT / "data" / "sv" / f"{seg}.zarr"
    lab = a.labels or ROOT / "data" / "labels" / seg
    out = a.out / seg
    out.mkdir(parents=True, exist_ok=True)

    ink, evalmask, win = load_case(seg, lab)
    roi = bbox(evalmask)  # inference rectangle, in work-window pixels
    json.dump({"window": [int(v) for v in win], "roi": [int(v) for v in roi]}, open(out / "window.json", "w"))
    print(f"{seg}: eval pixels {int(evalmask.sum())}, ink fraction {ink[evalmask].mean():.3f}, "
          f"window {win}, roi {roi}", flush=True)

    src = open_level(str(sv), "2")
    vol = np.asarray(src[:, win[0]:win[1], win[2]:win[3]])
    inputs = {}
    field = None
    for spec in a.variants:
        # official      : villa preparation
        # const:K       : whole stack moved K raw layers deeper (no local alignment)
        # zalign[:K]    : local alignment (median kept), plus K raw layers
        # zalign_cal    : zalign default: sheet to the depth measured on the training volumes
        # const_cal     : ablation: one constant shift to that depth, no local alignment
        # zalign@round / zalign@deadD / zalign@round@deadD : options on the local mode
        spec, *opts = spec.split("@")
        name = spec.replace(":", "_") + "".join("@" + o for o in opts)
        p = out / f"{name}.zarr"
        inputs[name] = p
        if p.exists():
            continue
        kind, _, k = spec.partition(":")
        k = float(k or 0)
        if kind == "official":
            data = pool_21(vol)
        elif kind == "const":
            data = pool_21(vol, np.full(vol.shape[1:], k, np.float32))
        elif kind in ("zalign", "zalign_cal", "const_cal"):
            if field is None:
                field = estimate_field(vol, FieldParams())
                ok = field.confidence > 0
                local = field.shift - float(np.median(field.shift[ok]))
                np.save(out / "zalign_shift.npy", local)
                json.dump(field.stats, open(out / "zalign_stats.json", "w"), indent=1)
            target = json.loads((ROOT / "zalign" / "calibration.json").read_text())["target_shift"]
            med = float(np.median(field.shift[field.confidence > 0]))
            if kind == "zalign":
                sh = local + k
                for o in opts:
                    if o.startswith("dead"):  # only correct offsets larger than D raw layers
                        d = float(o[4:])
                        sh = np.sign(sh) * np.maximum(np.abs(sh) - d, 0)
                for o in opts:
                    if o == "round":  # whole raw layers: no interpolation
                        sh = np.rint(sh)
                data = pool_21(vol, sh.astype(np.float32))
            elif kind == "zalign_cal":
                data = pool_21(vol, field.shift - target)
            else:
                data = pool_21(vol, np.full(vol.shape[1:], med - target, np.float32))
        else:
            raise ValueError(spec)
        write_input_zarr(p, data, {"format": "level2-zmean4-21slice-v1", "variant": spec})
    del vol

    results = []
    res_path = out / "results.json"
    if res_path.exists():
        results = json.load(open(res_path))
    done = {(r["variant"], r["checkpoint"], r["offset"]) for r in results}
    for variant, inp in inputs.items():
        for ck in a.checkpoints:
            ckname = f"{ck.parent.name}/{ck.stem}"
            for off in a.offsets:
                if (variant, ckname, off) in done:
                    continue
                window = None if off == 0 else (DEFAULT_WINDOW[0] + off, DEFAULT_WINDOW[1] + off)
                pred = out / f"pred_{variant}_{ck.parent.name}_{ck.stem}_o{off:+d}.tif"
                secs = run_infer(inp, ck, pred, roi, window, a.device) if not pred.exists() else 0.0
                p = read_pred(pred, ink.shape, roi)
                auc, apv = auc_ap(p[evalmask], ink[evalmask])
                r = {"segment": seg, "variant": variant, "checkpoint": ckname, "offset": off,
                     "auc": auc, "ap": apv, "seconds": round(secs, 1)}
                print(json.dumps(r), flush=True)
                results.append(r)
                json.dump(results, open(res_path, "w"), indent=1)


if __name__ == "__main__":
    main()

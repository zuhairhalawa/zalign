"""Figures for the README, from runs/<segment>/ produced by eval_heldout.py.

  python experiments/make_figures.py --variant zalign_cal --checkpoint seed42/step-075000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import zarr  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from eval_heldout import auc_ap, bbox, load_case, read_pred  # noqa: E402

PAPER = "#f3ecdd"
INK = "#1d1a16"
RULE = "#b9ab8f"
ACCENT = "#b5442a"
MUTED = "#8a8174"
INK_CMAP = LinearSegmentedColormap.from_list("ink", [PAPER, "#d8c9a8", "#6b5a44", INK])

SEGMENTS = {
    "pherc0814-46527": "PHerc. 0814",
    "pherc0139-w016": "PHerc. 0139",
    "pherc1667-w029": "PHerc. 1667",
}


def set_style():
    family = "sans-serif"
    for name in ("Avenir Next", "Avenir", "Helvetica Neue"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            family = name
            break
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "figure.facecolor": PAPER,
        "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    })


def display(p: np.ndarray) -> np.ndarray:
    """Model card: outputs live in [0.25, 0.75]; rescale (p - 0.25) / 0.5 for display."""
    return np.clip((p.astype(np.float32) / 255.0 - 0.25) / 0.5, 0, 1)


def ct_layer(seg: str, roi) -> np.ndarray:
    a = zarr.open_array(str(ROOT / "runs" / seg / "official.zarr" / "0"), mode="r")
    y0, y1, x0, x1 = roi
    return np.asarray(a[10, y0:y1, x0:x1]).astype(np.float32)


D6_INPUTS = ["const_-4", "official", "const_4", "zalign_-4", "zalign", "zalign_4"]


def variant_pred(run: Path, variant: str, seed: str, step: str, shape, eroi) -> np.ndarray:
    """Prediction in [0, 255] as float; "D6" is the mean of the six round-2 predictions."""
    names = D6_INPUTS if variant == "D6" else [variant]
    return np.mean([read_pred(run / f"pred_{v}_{seed}_{step}_o+0.tif", shape, eroi).astype(np.float32)
                    for v in names], axis=0)


def hero(variant: str, ck: str, segs: list[str], out: Path, results: dict):
    seed, step = ck.split("/")
    label = "D6 (recommended)" if variant == "D6" else "zalign input"
    cols = ["CT, middle layer", "official input", label, "hand label (held out)"]
    cases = []
    for seg in segs:
        ink, val, _ = load_case(seg)
        cases.append((seg, ink, val, bbox(val, pad=8)))
    colw = 12.5 * 0.96 / 4
    heights = [colw * (r[1] - r[0]) / (r[3] - r[2]) for *_, r in cases]
    gap, top, bottom = 0.55, 1.55, 0.15
    H = top + bottom + sum(heights) + gap * len(heights)
    fig = plt.figure(figsize=(12.5, H))
    ratios = []
    for h in heights:
        ratios += [h, gap]
    gs = fig.add_gridspec(2 * len(segs), 4, height_ratios=ratios, wspace=0.04, hspace=0.0,
                          left=0.02, right=0.98, top=1 - top / H, bottom=bottom / H)
    fig.text(0.02, 1 - 0.32 / H, "Same model, same weights. Only the depth of the input changes.",
             fontsize=15, weight="bold", color=INK, va="top")
    note = ("D6 = mean of the model over six inputs (official and zalign, each at three depths). "
            if variant == "D6" else "")
    fig.text(0.02, 1 - 0.62 / H, f"ink_9um {seed} {step}, the last published checkpoint, picked before the test region "
             "PHerc. 1667 was scored. Held-out validation regions; AUC inside the outline.\n"
             f"{note}Other checkpoints gain less: see the tables.",
             fontsize=10, color=MUTED, va="top", linespacing=1.4)
    for r, (seg, ink, val, roi) in enumerate(cases):
        y0, y1, x0, x1 = roi
        run = ROOT / "runs" / seg
        eroi = bbox(val)
        po = read_pred(run / f"pred_official_{seed}_{step}_o+0.tif", ink.shape, eroi)[y0:y1, x0:x1]
        pz_full = variant_pred(run, variant, seed, step, ink.shape, eroi)
        if variant == "D6":
            results[(seg, variant, ck)] = auc_ap(pz_full[val], ink[val])[0]
        pz = pz_full[y0:y1, x0:x1]
        ct = ct_layer(seg, roi)
        lo, hi = np.percentile(ct[ct > 0], [1, 99]) if (ct > 0).any() else (0, 255)
        lab = np.where(val[y0:y1, x0:x1], ink[y0:y1, x0:x1].astype(float), np.nan)
        panels = [(ct, "gray", lo, hi), (display(po), INK_CMAP, 0, 1), (display(pz), INK_CMAP, 0, 1),
                  (lab, INK_CMAP, 0, 1)]
        for c, (img, cmap, vmin, vmax) in enumerate(panels):
            ax = fig.add_subplot(gs[2 * r, c])
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.contour(val[y0:y1, x0:x1], levels=[0.5], colors=[RULE], linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=10.5, color=MUTED, loc="left", pad=6)
            ax.set_aspect("auto")
            if c == 0:
                ax.annotate(SEGMENTS.get(seg, seg), (0, 0), xycoords="axes fraction", xytext=(0, -5),
                            textcoords="offset points", fontsize=12, weight="bold", va="top")
            key_o = (seg, "official", ck)
            key_z = (seg, variant, ck)
            if c == 1 and key_o in results:
                ax.text(0.99, 0.02, f"AUC {results[key_o]:.3f}", transform=ax.transAxes, ha="right",
                        va="bottom", fontsize=10, color=INK, bbox=dict(fc=PAPER, ec="none", pad=2))
            if c == 2 and key_z in results:
                ax.text(0.99, 0.02, f"AUC {results[key_z]:.3f}", transform=ax.transAxes, ha="right",
                        va="bottom", fontsize=10, color=ACCENT, weight="bold",
                        bbox=dict(fc=PAPER, ec="none", pad=2))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def dumbbell(variant: str, rows: list[dict], out: Path):
    segs = [s for s in SEGMENTS if any(r["segment"] == s for r in rows)]
    cks = sorted({r["checkpoint"] for r in rows})
    get = {(r["segment"], r["variant"], r["checkpoint"]): r["auc"] for r in rows if r["offset"] == 0}
    fig, axes = plt.subplots(1, len(segs), figsize=(4.1 * len(segs), 0.32 * len(cks) + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, seg in zip(axes, segs):
        ys = np.arange(len(cks))
        for y, ck in zip(ys, cks):
            a, b = get.get((seg, "official", ck)), get.get((seg, variant, ck))
            if a is None or b is None:
                continue
            ax.plot([a, b], [y, y], color=RULE, lw=1.6, zorder=1)
            ax.scatter([a], [y], s=34, facecolor=PAPER, edgecolor=MUTED, lw=1.3, zorder=2)
            ax.scatter([b], [y], s=34, color=ACCENT if b >= a else INK, zorder=3)
        ax.set_yticks(ys, [c.replace("/step-0", " · ").replace("/step-", " · ") for c in cks], fontsize=8.5)
        ax.set_title(SEGMENTS.get(seg, seg), loc="left", fontsize=12, weight="bold")
        ax.grid(axis="x", color=RULE, lw=0.4, alpha=0.6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("AUC on the held-out region")
    fig.text(0.01, 0.985, "Every published ink_9um checkpoint, before and after zalign",
             fontsize=13, weight="bold", va="top")
    fig.text(0.01, 0.935, "hollow: official input     red: zalign is better     black: zalign is worse",
             fontsize=9.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def why(seg: str, out: Path, rows_span: int = 256):
    """A depth cross-section of the 2.4 µm stack: the mesh (straight line) against the sheet zalign finds."""
    from zalign.estimate import FieldParams, estimate_field
    from zalign.io import open_level
    ink, val, win = load_case(seg)
    y0, y1, x0, x1 = bbox(val, pad=8)
    yc = (y0 + y1) // 2
    ys = (win[0] + yc - rows_span // 2, win[0] + yc + rows_span // 2)
    xs = (win[2] + max(0, x0 - 128), win[2] + min(val.shape[1], x1 + 128))
    src = open_level(str(ROOT / "data" / "sv" / f"{seg}.zarr"), "2")
    vol = np.asarray(src[:, ys[0]:ys[1], xs[0]:xs[1]])
    field = estimate_field(vol, FieldParams())
    mid = (vol.shape[0] - 1) / 2
    # the row (inside the strip) where the sheet wanders most
    sm = np.where(field.confidence > 0, field.shift, np.nan)
    rng = np.nanpercentile(sm, 95, axis=1) - np.nanpercentile(sm, 5, axis=1)
    r = int(np.clip(np.nanargmax(rng[8:-8]) + 8, 2, rows_span - 3))
    sec = vol[:, r - 2:r + 2, :].astype(np.float32).mean(1)
    depth = mid + field.shift[r]
    um = 2.399
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.17)
    lo, hi = np.percentile(sec[sec > 0], [2, 99.5])
    w = sec.shape[1] * 9.596 / 1000
    ext = (0, w, (sec.shape[0] - 1 - mid) * um, -mid * um)
    ax.imshow(sec, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=ext, interpolation="bilinear")
    xx = np.linspace(0, w, sec.shape[1])
    ax.axhline(0, color=PAPER, lw=1.1, ls=(0, (5, 4)))
    ax.plot(xx, (depth - mid) * um, color=ACCENT, lw=1.8)
    for k in (-42, 42):  # the 84 layers the official input pools
        ax.axhline(k * um, color=RULE, lw=0.7)
    ax.set_ylim(60 * um, -60 * um)
    ax.set_xlabel("along the segment (mm)")
    ax.set_ylabel("depth (µm)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.06, 0.93, f"The mesh is flat. The papyrus is not.  ({SEGMENTS.get(seg, seg)}, one row of the held-out region)",
             fontsize=13.5, weight="bold", va="top")
    fig.text(0.06, 0.855, "dashed: the mesh (middle layer)     red: the sheet zalign finds from CT alone     "
             "thin lines: the depth band the official input pools", fontsize=9.5, color=MUTED, va="top")
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="zalign_cal")
    ap.add_argument("--checkpoint", default="seed42/step-075000")
    ap.add_argument("--hero-variant", help="variant for the before/after picture (default --variant; D6 allowed)")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "img")
    ap.add_argument("--why-only", action="store_true")
    ap.add_argument("--why-segment", default="pherc0139-w016")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    set_style()
    why(a.why_segment, a.out / "why.png")
    if a.why_only:
        return
    rows = []
    for seg in SEGMENTS:
        f = ROOT / "runs" / seg / "results.json"
        if f.exists():
            rows += json.load(open(f))
    res = {(r["segment"], r["variant"], r["checkpoint"]): r["auc"] for r in rows if r["offset"] == 0}
    segs = [s for s in SEGMENTS if (s, a.variant, a.checkpoint) in res]
    hero(a.hero_variant or a.variant, a.checkpoint, segs, a.out / "before_after.png", res)
    dumbbell(a.variant, rows, a.out / "auc_all_checkpoints.png")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

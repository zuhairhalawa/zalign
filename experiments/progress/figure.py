"""Plot the 75k seed42 predictions on the three public masks with identical scales."""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from score import SEGMENTS, metrics, predictions, recipes, truth


def rectangle(mask):
    """Highest coverage on a 32-pixel grid, no scores or ink values in selection."""
    h, w = mask.shape
    rows = sorted(set(range(0, h - 383, 32)) | {h - 384})
    cols = sorted(set(range(0, w - 383, 32)) | {w - 384})

    def pixels(pair):
        a, b = pair
        return int(mask[a : a + 384, b : b + 384].sum())

    i, j = max(itertools.product(rows, cols), key=pixels)
    return np.s_[i : i + 384, j : j + 384]


def main(root, out):
    bg = "#f9f8f4"
    fg = "#192f33"
    gray = "#486065"
    teal = "#00685b"
    fig = plt.figure(figsize=(12.5, 11.5), facecolor=bg)
    fig.text(
        0.042,
        0.960,
        "Ink detection on three public validation regions",
        fontsize=20,
        color=fg,
        weight="bold",
        va="top",
    )
    fig.text(
        0.043,
        0.918,
        "Same checkpoint throughout    /    ink_9um    /    seed 42    /    75,000 steps",
        fontsize=11,
        color=gray,
        va="top",
    )
    grid = fig.add_gridspec(
        3, 4, left=0.15, right=0.958, top=0.84, bottom=0.092, wspace=0.044, hspace=0.185
    )
    cm = LinearSegmentedColormap.from_list("score", ["#f1e8d8", "#9e8973", "#1b211f"])
    cm.set_bad("#e3e7e6")
    for i, seg in enumerate(SEGMENTS):
        mask, ink = truth(root, seg)
        field = rectangle(mask)
        print(seg, "row", field[0].start, "col", field[1].start)
        outputs = dict(recipes(predictions(root, seg, 42, 75000)))
        for j, (key, title) in enumerate(
            [
                ("official", "Official  ·  1 pass"),
                ("D6", "D6  ·  6 passes"),
                ("D4", "D4  ·  4 passes"),
                ("truth", "Reference ink"),
            ]
        ):
            ax = fig.add_subplot(grid[i, j])
            z = (
                ink[field].astype(np.float32)
                if key == "truth"
                else outputs[key][field].astype(np.float32)
            )
            if key != "truth":
                z = (z - 55) / 150
            ax.imshow(
                np.where(mask[field], z, np.nan),
                cmap=cm,
                interpolation="nearest",
                vmin=0,
                vmax=1,
            )
            ax.set_axis_off()
            if i == 0:
                ax.set_title(
                    title,
                    loc="left",
                    fontsize=12,
                    pad=9,
                    weight="bold",
                    color=teal if j == 2 else fg,
                )
            if j == 0:
                ax.text(
                    -0.54,
                    0.98,
                    "PHerc.",
                    fontsize=10,
                    transform=ax.transAxes,
                    color=gray,
                    va="top",
                )
                ax.text(
                    -0.54,
                    0.88,
                    seg[5:9],
                    fontsize=16,
                    transform=ax.transAxes,
                    color=fg,
                    va="top",
                    weight="bold",
                )
                ax.text(
                    -0.54,
                    0.71,
                    seg.split("-")[1],
                    fontsize=10,
                    transform=ax.transAxes,
                    color=gray,
                    va="top",
                )
            if key != "truth":
                a = metrics(ink[mask], outputs[key][mask])[0]
                ax.text(
                    0,
                    -0.035,
                    f"ROC AUC   {a:.4f}",
                    transform=ax.transAxes,
                    fontsize=10.5,
                    va="top",
                    color=teal if j == 2 else fg,
                    weight="bold" if j == 2 else "normal",
                )
    fig.text(
        0.043,
        0.040,
        "Scores cover each full mask. Insets show the 384 × 384 area with the most labeled pixels on a 32-pixel grid.",
        color=gray,
        fontsize=10,
    )
    fig.text(
        0.043,
        0.020,
        "Darker pixels indicate stronger ink predictions. Gray is unscored. Data and labels from the Vesuvius Challenge.",
        color=gray,
        fontsize=10,
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.root, args.out)

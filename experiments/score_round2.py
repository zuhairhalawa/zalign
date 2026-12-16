"""Round 2 (see PROTOCOL.md): depth averaging and confidence-picked depth, all label-free."""
import glob, json, statistics, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from eval_heldout import auc_ap, load_case, read_pred, bbox  # noqa: E402

SEGS = {"pherc0814-46527": "PHerc. 0814", "pherc0139-w016": "PHerc. 0139", "pherc1667-w029": "PHerc. 1667"}
INPUTS = ["const_-4", "official", "const_4", "zalign_-4", "zalign", "zalign_4"]
METHODS = {
    "zalign": ["zalign"],
    "both": ["official", "zalign"],
    "D3o (control)": ["const_-4", "official", "const_4"],
    "D3z": ["zalign_-4", "zalign", "zalign_4"],
    "D6": INPUTS,
}


def main():
    table = {}
    for seg in SEGS:
        ink, val, _ = load_case(seg)
        roi = bbox(val)
        y0, y1, x0, x1 = roi
        for f in sorted(glob.glob(str(ROOT / f"runs/{seg}/pred_official_seed*_o+0.tif"))):
            ck = Path(f).name[len("pred_official_"):-len("_o+0.tif")]
            preds = {}
            for v in INPUTS:
                p = ROOT / f"runs/{seg}/pred_{v}_{ck}_o+0.tif"
                if p.exists():
                    preds[v] = read_pred(p, val.shape, roi).astype(np.float32) / 255
            if len(preds) < len(INPUTS):
                continue
            base = auc_ap(preds["official"][val], ink[val])[0]
            row = {}
            for m, vs in METHODS.items():
                e = np.mean([preds[v] for v in vs], axis=0)
                row[m] = auc_ap(e[val], ink[val])[0] - base
            conf = {v: float(np.mean(np.abs(preds[v][y0:y1, x0:x1] - 0.5))) for v in INPUTS}
            pick = max(conf, key=conf.get)
            row["Pick"] = auc_ap(preds[pick][val], ink[val])[0] - base
            row["_pick"] = pick
            row["_official"] = base
            table[(seg, ck)] = row
    names = list(METHODS) + ["Pick"]
    out = ["| Method | " + " | ".join(SEGS.values()) + " | All | Better | Worst |", "| --- " * (len(SEGS) + 4) + "|"]
    for m in names:
        cells, alld = [], []
        for seg in SEGS:
            d = [r[m] for (s, _), r in table.items() if s == seg]
            alld += d
            cells.append(f"{statistics.mean(d):+.4f}" if d else "–")
        out.append(f"| {m} | " + " | ".join(cells) + f" | {statistics.mean(alld):+.4f} | "
                   f"{sum(x > 0 for x in alld)}/{len(alld)} | {min(alld):+.4f} |")
    print("\n".join(out))
    print("\nPick chose:", {v: sum(r["_pick"] == v for r in table.values()) for v in INPUTS})
    json.dump({f"{s}|{c}": r for (s, c), r in table.items()}, open(ROOT / "runs" / "round2.json", "w"), indent=1)
    (ROOT / "docs" / "round2.md").write_text("# Round 2: depth averaging (AUC change vs the official input)\n\n"
                                            "Made by `experiments/score_round2.py`; plan in `experiments/PROTOCOL.md`.\n\n"
                                            + "\n".join(out) + "\n")


if __name__ == "__main__":
    main()

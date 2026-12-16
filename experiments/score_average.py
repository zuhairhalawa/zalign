"""Score the average of two variants' predictions (no new inference)."""
import glob, json, statistics, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from eval_heldout import auc_ap, load_case, read_pred, bbox  # noqa: E402

def score(seg, a="official", b="zalign"):
    ink, val, win = load_case(seg)
    roi = bbox(val)
    rows = []
    for pa in sorted(glob.glob(str(ROOT / f"runs/{seg}/pred_{a}_seed*_o+0.tif"))):
        pb = pa.replace(f"pred_{a}_", f"pred_{b}_")
        if not Path(pb).exists():
            continue
        A = read_pred(Path(pa), val.shape, roi).astype(np.float32)
        B = read_pred(Path(pb), val.shape, roi).astype(np.float32)
        r = [auc_ap(x[val], ink[val])[0] for x in (A, B, (A + B) / 2)]
        rows.append((Path(pa).name, *r))
    return rows

if __name__ == "__main__":
    seg = sys.argv[1]; b = sys.argv[2] if len(sys.argv) > 2 else "zalign"
    rows = score(seg, b=b)
    for n, o, z, m in rows:
        print(f"{n[14:40]:28s} off {o:.4f}  {b} {z:.4f}  avg {m:.4f}")
    for i, lab in ((2, b), (3, "avg")):
        d = [r[i] - r[1] for r in rows]
        print(f"{lab}: mean {statistics.mean(d):+.4f} min {min(d):+.4f} wins {sum(x > 0 for x in d)}/{len(d)}")

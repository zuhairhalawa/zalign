"""Markdown tables of held-out AUC: official input vs zalign vs the mean of both predictions."""
import json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from score_average import score  # noqa: E402

NAMES = {"pherc0814-46527": "PHerc. 0814", "pherc0139-w016": "PHerc. 0139", "pherc1667-w029": "PHerc. 1667"}
ROLE = {"pherc0814-46527": "tuning", "pherc0139-w016": "tuning", "pherc1667-w029": "test"}


def main():
    allrows, per = [], {}
    for seg in NAMES:
        if not (ROOT / "runs" / seg / "results.json").exists():
            continue
        rows = score(seg)
        if rows:
            per[seg] = rows
            allrows += rows
    out = ["| Region | Role | Checkpoints | Official (mean) | zalign (mean) | Both (mean) | zalign better | Both better | Worst change, both |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for seg, rows in list(per.items()) + [("all", allrows)]:
        o = [r[1] for r in rows]; z = [r[2] for r in rows]; m = [r[3] for r in rows]
        dz = [b - a for a, b in zip(o, z)]; dm = [b - a for a, b in zip(o, m)]
        out.append(f"| {NAMES.get(seg, 'All three')} | {ROLE.get(seg, '')} | {len(rows)} | {statistics.mean(o):.3f} | "
                   f"{statistics.mean(z):.3f} ({statistics.mean(dz):+.3f}) | {statistics.mean(m):.3f} ({statistics.mean(dm):+.3f}) | "
                   f"{sum(d > 0 for d in dz)}/{len(dz)} | {sum(d > 0 for d in dm)}/{len(dm)} | {min(dm):+.3f} |")
    out += ["", "| Region | Checkpoint | Official | zalign | Both |", "| --- | --- | --- | --- | --- |"]
    for seg, rows in per.items():
        for n, o, z, m in rows:
            ck = n.split("_seed")[1].split("_o")[0]
            out.append(f"| {NAMES[seg]} | seed{ck.replace('_step-0', ' · ').replace('_step-', ' · ')} | {o:.4f} | {z:.4f} | {m:.4f} |")
    text = "\n".join(out)
    (ROOT / "docs" / "results.md").write_text("# Held-out AUC, all checkpoints\n\nMade by `experiments/summarize.py`.\n\n" + text + "\n")
    print(text)


if __name__ == "__main__":
    main()

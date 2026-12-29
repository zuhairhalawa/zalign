# zalign: label-free depth alignment for 9 µm ink detection

**Repository:** https://github.com/zuhairhalawa/zalign (MIT)

## December follow-up

The [four-pass detector](../docs/detect.md) combines the original local alignment
with depth averaging and light spatial smoothing. On 17 new regions of PHerc.
0009B, 0500P2 and 0841, mean ROC AUC increased from 0.85808 for the previous
six-pass method to **0.86389** for D4. D4 won 30 of 34 comparisons with the same
two 75k checkpoints scored separately. Smoothed D6 reached 0.86226, so the
filter accounts for much of the gain. On one crop, D4 cut the median runtime
with a loaded model from 3.98 to 2.67 seconds.

[See all comparisons, losses and reproduction commands](../docs/progress.md).
The original alignment study follows. Its test region was already known when
developing D4.

## The problem

The `ink_9um` models read a 21-layer stack pooled from a 2.4 µm surface volume,
centred on the mesh. Their model card warns that they are "quite sensitive" to a
z offset and suggests trying other `--layer-start/--layer-end` windows by hand.
But the offset is not one number per segment. Across a segment the papyrus moves
20–30 µm above and below the mesh, so a single window cannot fit everywhere, and
on a scroll with no known text there is nothing to tune it against.

## What zalign does

1. Finds the papyrus sheet in every 77 µm block from the CT intensity profile
   (nearest prominent peak to the mesh, sub-layer precise), with no labels and no
   model.
2. Smooths this into a depth field and re-checks each block against it, so a block
   that jumped to a neighbouring wrap is pulled back.
3. Re-centres every column of the full 109-layer stack on that field (minus the
   segment median), then pools 84 → 21 layers exactly like villa's
   `prepare_9um_isotropic_input`.

The output has the same layout as the official input, so the official inference
runs unchanged. With alignment off, the output is byte-identical to villa's
preparation. A full segment takes about 20 seconds on a laptop CPU.

## Evidence

All 14 published `ink_9um` checkpoints, scored on the three held-out validation
regions of the public `ink_9um` labels (never used to train those checkpoints).
AUC is computed inside each validation mask. Two regions were used while building
the method; the method was frozen before running the third (PHerc. 1667), which
is the clean test.

| Region | Role | Checkpoints | Official (mean) | zalign (mean) | Both (mean) | zalign better | Both better | Worst change, both |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PHerc. 0814 | tuning | 14 | 0.865 | 0.870 (+0.004) | 0.870 (+0.005) | 10/14 | 11/14 | -0.006 |
| PHerc. 0139 | tuning | 14 | 0.870 | 0.877 (+0.007) | 0.878 (+0.007) | 6/14 | 10/14 | -0.003 |
| PHerc. 1667 | test | 14 | 0.899 | 0.893 (-0.005) | 0.900 (+0.002) | 5/14 | 7/14 | -0.012 |
| All three |  | 42 | 0.878 | 0.880 (+0.002) | 0.883 (+0.005) | 21/42 | 28/42 | -0.012 |

"Both" is the mean of the predictions from the official input and the zalign
input. Full per-checkpoint numbers, figures and the commands to reproduce them are
in the repository (`experiments/`, `docs/results.md`).

A second, pre-planned round averaged predictions over six depths (official and
zalign, each also one model layer up and down): +0.007 mean AUC, better on 31 of
42 checkpoint-region pairs. About half of that comes from depth averaging alone.
Letting model confidence pick the depth did not help. Table: `docs/round2.md`.

An independent test by another participant on five segments outside the original study
([wakotow/zalign-unseen-eval](https://github.com/wakotow/zalign-unseen-eval))
found the same: D6 +0.012 mean AUC over the official input, better on 9 of 10
pairs and better than depth averaging alone on 9 of 10; zalign alone +0.002.

## Honest limits

- The last published checkpoint (seed42 step-75000) improves on all three regions
  (0.874 → 0.881, 0.774 → 0.828, 0.870 → 0.883).
- But the average gain over all checkpoints is small (+0.002 zalign, +0.005 both),
  and on the untouched test region zalign alone was slightly worse on average
  (−0.005), mostly from early checkpoints. So zalign should not be used alone:
  combine aligned and mesh-based predictions, as D4 and D6 do.
- zalign removes depth variation inside a segment. The best overall depth still
  differs between segments; setting that without labels is open work.

## Next

Train the `ink_9um` recipe on depth-aligned inputs, so the model and its input
agree, and offer alignment as a single option in the official inference.

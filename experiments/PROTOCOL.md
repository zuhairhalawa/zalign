# Test protocol (fixed 16 Dec 2026, before any PHerc. 1667 result)

Tuning used two held-out regions only: PHerc. 0814 (46527) and PHerc. 0139 (w016).
Settled on those two:

- Method: `zalign prepare --mode local` with the default `FieldParams`
  (block 8, search ±16, refine ±6, field sigma 6 blocks, clamp ±12).
- Second method: the mean of the official-input and zalign-input predictions
  ("both"), which needs two inference runs.
- Rejected on the tuning regions: whole-layer rounding, a ±2-layer dead band,
  fixed deeper offsets, and the "calibrated" target depth.

Test: PHerc. 1667 (w029) held-out region, all 14 published `ink_9um` checkpoints,
AUC inside the validation mask. Nothing above is changed after seeing it.

# Round 2 (fixed 16 Dec 2026, before running it)

All three regions were seen by now, so this round is judged on each region
separately, with no parameter tuned on any of them. One model layer = 4 raw
2.4 µm layers.

New inputs, all 14 checkpoints, all three regions:
`const:-4`, `const:+4` (whole stack one model layer up / down) and
`zalign:-4`, `zalign:+4` (zalign, then one model layer up / down).

Methods scored (all label-free):

- **D3o**, control: mean of predictions from `const:-4`, `official`, `const:+4`
  (depth averaging without zalign).
- **D3z**: mean of `zalign:-4`, `zalign`, `zalign:+4`.
- **D6**: mean of all six.
- **Pick**: of the six inputs, the prediction with the highest mean |p − 0.5|
  over the whole inference rectangle (model confidence, no labels).

Keep a method only if it gains at least +0.01 mean AUC over `official` on
**each** of the three regions. zalign gets credit only if D3z or D6 beats the
control D3o.

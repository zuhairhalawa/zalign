# zalign

**Put the papyrus where the ink model expects it.**

The surface volumes that ink models read are cut along a mesh. The mesh is
smooth, but the papyrus can shift relative to it. In places the sheet sits 20–30 µm above or below
the middle layer, and the `ink_9um` models are sensitive to that.

zalign measures the sheet depth region by region from the CT intensity alone
(no labels, no model output), re-centres every column on the sheet, and then pools
the stack exactly as villa's `prepare_9um_isotropic_input` does. The official villa
ink inference runs on the result unchanged.

## Four passes for ink detection

**D4 is the recommended starting point for fine scans.** It runs the same
`ink_9um` checkpoint one layer above and below each of two references, the mesh
and the measured sheet. It averages those four maps and applies a Gaussian
filter with a five-pixel standard deviation. No retraining is needed.

| Mean ROC AUC | Official center | Previous D6 | D6 + same filter | D4 | D4 wins vs previous D6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 new regions × 2 checkpoints | 0.84500 | 0.85808 | 0.86226 | **0.86389** | 30/34 |
| 3 public validation masks × 14 checkpoints | 0.87812 | 0.88509 | 0.89014 | **0.89057** | 42/42 |

Most of the increase over D6 comes from filtering. D4 also saves two passes.
On a PHerc. 0009B crop the median time with one loaded model fell from **3.98 s
to 2.67 s** on Apple MPS. If you already have the six prediction TIFFs,
`zalign mean --smooth d6/*.tif scores.tif` gives the filtered D6 result without
another model run.

The 17 regions come from five surfaces of three previously studied scrolls.
The original validation masks were also seen during development. These numbers
measure ink ranking. Thin strokes can blur, and some individual regions lose.

[Try one public crop](#use-it) · [Results, controls and reproduction](docs/progress.md) · [Detector options](docs/detect.md)

![Official input, D6, D4 and the reference ink on three public validation regions](docs/img/d4-public.png)

## Results, honestly

### Original alignment study

![Before and after on the held-out regions](docs/img/before_after.png)

All 14 published `ink_9um` checkpoints, scored on the three held-out validation
regions of the public `ink_9um` labels (no checkpoint trained on them). AUC inside
each validation mask. I built the method on PHerc. 0814 and 0139, then froze it
([protocol](experiments/PROTOCOL.md)) before scoring PHerc. 1667.

| Region | Role | Checkpoints | Official (mean) | zalign (mean) | Both (mean) | zalign better | Both better | Worst change, both |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PHerc. 0814 | tuning | 14 | 0.865 | 0.870 (+0.004) | 0.870 (+0.005) | 10/14 | 11/14 | -0.006 |
| PHerc. 0139 | tuning | 14 | 0.870 | 0.877 (+0.007) | 0.878 (+0.007) | 6/14 | 10/14 | -0.003 |
| PHerc. 1667 | test | 14 | 0.899 | 0.893 (-0.005) | 0.900 (+0.002) | 5/14 | 7/14 | -0.012 |
| All three |  | 42 | 0.878 | 0.880 (+0.002) | 0.883 (+0.005) | 21/42 | 28/42 | -0.012 |

"Both" = the mean of the predictions from the official input and the zalign input.

What this says:

- **The last published checkpoint (seed42 step-75000) improves on all three
  regions:** with zalign alone 0.874 → 0.881, 0.774 → 0.828, 0.870 → 0.883. I picked
  it for the picture before the test region was scored. The picture now shows D6
  (round 2 below): 0.884, 0.821, 0.889.
- **Across all checkpoints the average gain is small** (+0.002 for zalign alone,
  +0.005 for both). On the untouched test region, zalign alone was slightly worse
  on average (−0.005); the early checkpoints (step 10k–20k) lose the most.
- **Do not use zalign alone on new data.** On the test region it lost on average.
  Average it with the official input ("both": better on 28 of 42 pairs, worst loss
  −0.012), or use one of the multi-depth methods.

![AUC for every checkpoint](docs/img/auc_all_checkpoints.png)

Full table: [docs/results.md](docs/results.md).

### Round 2: averaging over depth

After the test above I tried two more label-free ideas, with the plan
[fixed in advance](experiments/PROTOCOL.md): average predictions over several
depths (one model layer = 4 raw layers up and down), and let the model's own
confidence pick the depth. AUC change against the official input, all 14
checkpoints:

| Method | PHerc. 0814 | PHerc. 0139 | PHerc. 1667 | All | Better | Worst |
| --- | --- | --- | --- | --- | --- | --- |
| zalign | +0.0042 | +0.0072 | -0.0052 | +0.0021 | 21/42 | -0.0335 |
| both | +0.0047 | +0.0073 | +0.0019 | +0.0046 | 29/42 | -0.0123 |
| D3o (control) | +0.0012 | +0.0061 | +0.0031 | +0.0035 | 33/42 | -0.0054 |
| D3z | +0.0084 | +0.0097 | -0.0033 | +0.0050 | 23/42 | -0.0281 |
| D6 | +0.0065 | +0.0112 | +0.0032 | +0.0070 | 31/42 | -0.0103 |
| Pick | +0.0035 | +0.0022 | -0.0055 | +0.0001 | 18/42 | -0.0429 |

- **D6** (mean of six inputs: official, ±1 model layer, zalign, zalign ±1) is the
  best recipe in round 2. Its mean gain was +0.007 with 31 wins in 42 pairs.
- About half of that comes from depth averaging alone (the control **D3o**, without
  zalign: +0.0035). zalign adds the other half.
- Letting confidence pick one depth did not work (+0.000).
- Nothing reached the +0.01 gain on every region that I set as the bar, so I ended
  [round 2](docs/round2.md) there. (Tiny differences from the table above
  come from rounding the averaged predictions.)

To run D6: `zalign prepare-d6` (see [Use it](#use-it)).

### Independent test on five more segments

wakotow tested zalign on five segments outside the original study (PHerc. 0009B ag487,
PHerc. 0500P2, PHerc. 0841 ag144, ag174 and w00), with the seed42 and seed43
checkpoints at steps 50k and 75k:
[wakotow/zalign-unseen-eval](https://github.com/wakotow/zalign-unseen-eval).
AUC change against the official input, from `results/results_new_segments.json`
there (forward direction):

| Method | Pairs | Mean | Better | Worst |
| --- | --- | --- | --- | --- |
| zalign | 20 | +0.0021 | 13/20 | -0.0229 |
| both | 20 | +0.0052 | 18/20 | -0.0083 |
| D3o (control) | 10 (75k only) | +0.0076 | 10/10 | +0.0012 |
| D6 | 10 (75k only) | +0.0118 | 9/10 | -0.0021 |

Averaging reduced the worst loss on those five segments. D6 also beat
the depth-averaging control on 9 of 10 pairs, so the alignment adds something on
unseen data too. That repo also has an optional damping step for places where two
wraps touch; on its frozen test it kept D6 from ever losing to the official input,
with about the same mean gain.


## Why this matters

The `ink_9um` model card says it plainly:

> If a checkpoint is not responding well on your data, it might just be a z layer
> offset; the models can be quite sensitive to it.

Today the fix is manual: try `--layer-start/--layer-end` and look. That has three limits:

1. **One offset per segment.** The sheet moves up and down within a segment
   (below: ±30 µm across 20 mm of PHerc. 0139), so no single offset fits everywhere.
2. **Only ±2 layers of room.** The prepared 21-layer input leaves 2 spare layers on
   each side of the 17-layer model window. zalign resamples the full 109-layer
   2.4 µm stack instead.
3. **It needs ground truth to choose.** On a scroll with no known text there is
   nothing to compare against. zalign's choice comes from the CT alone.

![The measured sheet against the mesh](docs/img/why.png)

## Setup

zalign alone (makes the inputs, Python 3.10 or newer):

```bash
pip install git+https://github.com/zuhairhalawa/zalign
```

To run the ink model as well you need the official code from
[villa](https://github.com/ScrollPrize/villa) (Python 3.14) and a checkpoint from
[scrollprize/ink_9um](https://huggingface.co/scrollprize/ink_9um). This uses
[uv](https://docs.astral.sh/uv/) and skips the parts of villa that ink inference does
not need:

```bash
# only the two villa folders that are needed
git clone --depth 1 --filter=blob:none --sparse https://github.com/ScrollPrize/villa
git -C villa sparse-checkout set vesuvius vc_reader

uv venv --python 3.14 ink && source ink/bin/activate
uv pip install ./villa/vc_reader --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF
uv pip install -e ./villa/vesuvius torch tqdm einops timm
uv pip install git+https://github.com/zuhairhalawa/zalign

# one checkpoint (138 MB); the other 13 are in the same place
curl -LO https://huggingface.co/scrollprize/ink_9um/resolve/main/hybrid_3d2d-seed42/step-075000.pth
```

`vc_reader` is compiled from source (a few minutes) and needs some system libraries first.
On a Mac:

```bash
brew install boost c-blosc c-blosc2 concurrentqueue nlohmann-json zstd lz4 libtiff libpng jpeg-turbo pkgconf
```

For Ubuntu, see the list in
[villa's README](https://github.com/ScrollPrize/villa/blob/main/vesuvius/README.md#installation).
The original setup used villa at `9adb258`. The D4 detector was tested on Apple
Silicon with [villa at `a546cf2`](https://github.com/ScrollPrize/villa/tree/a546cf25691a1349053e6cca87c2fa86c13c1dac) and Python 3.14.

## Use it

After [setup](#setup), try this public PHerc. 0009B crop. It reads the selected
area plus context from the open-data bucket and writes a 384 × 384 float32
TIFF of ink scores between 0 and 1. Higher scores mean stronger evidence for ink.

```bash
VOL=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339.zarr
zalign detect "$VOL" step-075000.pth ink.tif --roi 5504 5888 3072 3456 --preset d4 --direction forward
```

The [detector guide](docs/detect.md) covers native scans, a second checkpoint,
direction, and how to use `zalign prepare-d4` with your own inference runner.
Use a region of interest for large scans. Omitting it reads the entire level.

### Reproduce the previous D6 workflow

```bash
# a 2.4 µm surface volume: a local path or a link, here the PHerc. 0814 segment
VOL=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0814/segments/20260226000000-46527_2um_try2/surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr
# 1. the six inputs (the sheet is measured once)
zalign prepare-d6 "$VOL" d6/ --preview depth.png
# 2. the official villa inference, unchanged, on each of them
for f in d6/*.zarr; do
  python -m vesuvius.ink_detection.inference.infer "$f" step-075000.pth "${f%.zarr}.tif"
done
# 3. average
zalign mean d6/*.tif pred_d6.tif
```

Cheaper (two model runs instead of six): average the official input and the
aligned one ("both" in the tables).

```bash
zalign prepare <surface-volume> aligned.zarr
zalign prepare <surface-volume> official.zarr --mode none
python -m vesuvius.ink_detection.inference.infer official.zarr step-075000.pth pred_official.tif
python -m vesuvius.ink_detection.inference.infer aligned.zarr step-075000.pth pred_zalign.tif
zalign mean pred_official.tif pred_zalign.tif pred_both.tif
```

Keep the same depth direction for every input. zalign keeps the layer order of
the stack and does not choose a direction; if you choose it automatically, decide
once on the official input and use that for all of them.

`zalign prepare` reads level 2 of a 2.4 µm surface volume (a local path or straight
from the open-data bucket) and writes the same Zarr layout, shape and chunking as
villa's preparation: `(21, Y, X)` uint8, group `0`, chunks `(21, 128, 128)`.

| Option | What it does |
| --- | --- |
| `--mode local` (default) | Flatten the sheet to the segment's own median depth |
| `--mode none` | No alignment. Byte-identical to villa's `prepare_9um_isotropic_input` (checked on the full PHerc. 0814 segment) |
| `--mode calibrated [--target-shift T]` | Move the sheet to a fixed depth T (default 0: onto the mesh) instead of the median. Experimental, see Limits |
| `--extra-shift K` | Add a constant K raw layers on top |
| `--max-shift N` | Largest correction per region, in 2.4 µm layers (default 12) |
| `--write-field f.tif` | Save the applied shift per pixel (float32) |
| `--preview depth.png` | Save a picture of the measured sheet depth |

Other commands: `zalign prepare-d6 <surface-volume> DIR` writes the six D6 inputs
(byte-identical to the six `prepare` runs used in round 2, checked on PHerc. 0814);
`zalign field <surface-volume> depth.tif` writes only the measured depth map;
`zalign mean a.tif b.tif ... out.tif` averages predictions.

In the original implementation the full PHerc. 0814 segment (2130 × 3455 pixels at 9.6 µm, 109 layers) took
23 seconds and 2.3 GB of memory on an M-series laptop CPU.

## How it works

1. **Profiles.** Average the 109-layer stack over 8 × 8 pixel blocks (77 µm), using
   only non-zero voxels, and smooth lightly in depth and across blocks.
2. **Find the sheet.** In each block, take the intensity peak nearest the middle
   layer (within ±16 layers), with sub-layer precision and a prominence score.
3. **Make it smooth and safe.** Turn the clear peaks into a smooth field (weighted
   Gaussian, about 0.5 mm), then search again within ±6 layers of that field, so a
   block that jumped to a neighbouring wrap is pulled back. Clamp to ±12 layers.
4. **Re-centre and pool.** Subtract the segment median, sample every column at its
   own depth (linear interpolation in z), then take the official 84 centred layers
   and pool 4 → 1, exactly like `prepare_9um_isotropic_input`.

## Reproduce

For D4 and all controls, follow the [December reproduction guide](docs/progress.md#reproduce).
The commands below are for the original alignment study.

```bash
# data: level 2 of the surface volume around each validation region, the labels, the checkpoints
python scripts/fetch_zarr.py <surface-volume url> data/sv/pherc1667-w029.zarr --level 2 --roi 2688 5557 4480 7603
# official vs zalign for all checkpoints (runs the official villa inference)
python experiments/eval_heldout.py pherc1667-w029 --variants official zalign --checkpoints data/ckpt/seed4*/step-*.pth
python experiments/summarize.py          # tables -> docs/results.md
python experiments/make_figures.py --variant zalign --checkpoint seed42/step-075000
```

The evaluation crops a window around each validation region with its origin on
the model's 128-pixel tile grid, so the model tiles the region as it would on the
whole segment (this reproduces the published 0.874 AUC for seed42 step-75000 on
PHerc. 0814). Tiling alone moves AUC by about ±0.01, so treat single small
differences with care.

## Related work

- **Depth windows, directions and averaging, checked on held-out data.** A
  pre-registered study posted in the Vesuvius Challenge Discord (`#robots`,
  20 Oct 2026; code at
  [Sartoshirelli/villa](https://github.com/Sartoshirelli/villa/tree/evidence-w035-2026-09/pherc0841-heldout);
  villa [PR #1946](https://github.com/ScrollPrize/villa/pull/1946)) used the same
  three validation regions plus three held-out PHerc. 0841 segments. It found that
  choosing the depth direction matters most, and that averaging seeds, windows or
  test-time augmentation never beat the *best single run* (0 of 6 segments). The
  tables here compare against the official input of the *same* checkpoint, not
  against the best run, so the two results answer different questions. Running both
  depth directions, as that study suggests, can be combined with zalign.
- **Global depth sweeps.** villa
  [PR #1872](https://github.com/ScrollPrize/villa/pull/1872) added a sweep over
  checkpoints, depth windows and directions. zalign differs in moving the depth
  region by region, from the CT alone.

## Limits

- The gain is small on average and not consistent across checkpoints (see the
  chart). It helps most where a checkpoint responds poorly to the official input.
  zalign alone can lose on a new segment; averaging (both, or D6) removes most of
  the downside, and about half of D6's gain comes from depth averaging alone.
- The D4 results above cover 2.2–2.4 µm scans pooled for `ink_9um`. Native
  8–9 µm scans and automated choice of layer direction are experimental.
- The best overall depth differs between segments (on PHerc. 0814 the models like
  the stack moved deeper; on PHerc. 0139 they do not). zalign removes the variation
  *inside* a segment; it does not guess that overall depth. A label-free way to set
  it is open work; `--mode calibrated` is there to try it, but no target value is
  validated yet.
- The sheet finder follows the brightest band near the mesh. Where two wraps touch,
  it can pick the wrong one; the field smoothing limits the damage, and the
  preview shows where it happened. One more reason to average rather than use
  zalign alone.
- It moves each column along z. It does not fix the mesh itself.

## Data and licence

Code: MIT. Scroll data: Vesuvius Challenge open data
([licence](https://dl.ash2txt.org/LICENSE.txt)). Labels and checkpoints: the
public `ink_9um` release. The images show the published validation regions only.

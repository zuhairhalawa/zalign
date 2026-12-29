# Predict ink with zalign

`zalign detect` runs [villa](https://github.com/ScrollPrize/villa/tree/a546cf25691a1349053e6cca87c2fa86c13c1dac) on one or two local [ink_9um](https://huggingface.co/scrollprize/ink_9um) checkpoints. The output is a float32 TIFF of scores on a 0–1 scale. Higher values indicate more evidence for ink. The scores have no probability calibration.

## Run a small public example

Follow [Setup](../README.md#setup) for the villa environment and the seed42 checkpoint. Run this in the directory containing `step-075000.pth`. The source is a real PHerc. 0009B surface. This command reads a 640 × 640 window and returns its central 384 × 384 pixels.

```bash
VOL=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339.zarr
zalign detect "$VOL" step-075000.pth ink.tif --roi 5504 5888 3072 3456 --preset d4 --direction forward
```

D4 runs the same frozen checkpoint four times. Two inputs keep the mesh as the reference and two use the local sheet-depth estimate from the CT. Each pair samples one model layer above and below its reference. For a fine scan each offset is four raw layers. The four float32 score maps are averaged and smoothed with a Gaussian of sigma 5 pixels. Keeping the score map before thresholding lets readers choose a display contrast.

## Use the inputs with a different runner

The preparation commands work without PyTorch. `prepare-d4` writes four ordinary villa inputs and excludes both centers. Write each recipe to a separate folder. The following example processes an entire local surface, so use a small one for the first run.

```bash
zalign prepare-d4 surface.zarr d4 --preview sheet.png
for z in d4/*.zarr; do
  python -m vesuvius.ink_detection.inference.infer "$z" step-075000.pth "${z%.zarr}.tif" --direction forward
done
zalign mean --smooth d4/*.tif combined.tif
```

`mean --smooth` preserves the input scale (0–255 for villa's uint8 maps) in float32. Divide by 255 to compare to `detect` on the same scan, ROI context, depth order and model. Plain `mean` keeps the original rounding behavior. Existing D6 users can apply `mean --smooth` directly to all six prediction TIFFs without rerunning inference or omit the two center maps to compute D4.

## Options and cost

Give a second checkpoint before the output path to average both models in each view. The added models load once per command.

```bash
zalign detect surface.zarr weights/seed42/step-075000.pth weights/seed43/step-075000.pth two.tif \
    --roi 512 896 384 768 --preset adaptive --device mps
```

| Preset | Original view | Each of two extra views | Passes per checkpoint, fixed direction |
| --- | --- | --- | ---: |
| center | Official center | None | 1 |
| pair | Official −1, aligned +1 | None | 2 |
| d4 (default) | Official and aligned at ±1 | None | 4 |
| d6 | Original D6 | None | 6 |
| smoothed | D6 plus smoothing | None | 6 |
| adaptive | D6 | Four outer depths | 14 |
| compact | Official −1, aligned +1 | Same pair | 6 |
| unaligned | Official ±1 | Same pair | 6 |
| transformed | None | Four outer depths | 8 |

All presets except `center` and `d6` use the same final smoothing. The two-pass pair is an exploratory asymmetric depth choice. See the [matched comparisons](progress.md) before choosing it. The optional spatial ensembles were studied with two 75k checkpoints.

- `--roi Y0 Y1 X0 X1` uses row and column coordinates at the selected input level, with exclusive stops. Up to 128 extra pixels per edge supply context. The local median depth, tiling, agreement and filtering can change if the crop changes. Without an ROI the entire level is read into memory. Existing output files are protected.
- Fine scans default to level 2, at least 84 uint8 layers, and 4-to-1 pooling in Z. `--native` selects level 0 for native 8–9 µm stacks with at least 21 layers. It interpolates the central 21 with clamped edges. Native alignment parameters follow [wakotow's implementation](https://github.com/wakotow/zalign-unseen-eval/blob/main/scripts/zalign_native9.py). `--level` can override the level. A bare Zarr array also works.
- Depth order defaults to `--direction forward`. Choose `reverse` if that is the known convention. `both` averages two independently fused directions and doubles the fixed-direction cost. `auto` compares the mean 95th percentile minus median of the official center maps. The higher spread wins, with ties going forward. This heuristic can fail. It adds one pass per checkpoint if the original view contains the official center, two otherwise.
- `--device` accepts auto, cpu, mps or cuda. These tests used Apple MPS with Python 3.14.

## Spatial ensembles

Use a counterclockwise 90° rotation and a horizontal reflection. Undo each transform before combining scores. The adaptive, compact and unaligned presets calculate the Pearson correlation r of the two restored prediction maps over the requested ROI. The weight on their average is `clip(4 * (r - 0.65), 0, 0.5)`, or zero for a constant map. The original view gets the remaining weight. The transformed-only comparison drops the original view entirely. Agreement can reflect artifacts, and the transformed-only method sometimes loses substantially.

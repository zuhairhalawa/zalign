# Four-pass ink detection on six scrolls

D4 uses the same frozen [ink_9um models](https://huggingface.co/scrollprize/ink_9um) as [the previous D6 release](https://github.com/zuhairhalawa/zalign/tree/0a3114e02b10862a6c1a7f850c510f99ea4fd6b7). The change saves two model runs per checkpoint and raises mean ROC AUC on both sets below. Most of the improvement over D6 comes from smoothing. If you have six predictions already, [reuse them](detect.md#use-the-inputs-with-a-different-runner).

## What changed

1. Estimate the papyrus sheet depth locally from the CT intensity and subtract its median. The detector uses no labels or model predictions to estimate depth.
2. Sample one model layer above and below the mesh, then one above and below the estimated sheet. Each offset is four raw layers on these scans. D6 also samples the two centers.
3. Run villa in the forward direction with the same weights and tile coordinates on each input. Average the unrounded maps in float32, then apply a Gaussian filter with a standard deviation of five output pixels. The detector divides by 255 to return a 0–1 score.

This comparison holds the checkpoint fixed. ROC AUC measures how often an ink pixel outranks a background pixel, with half credit for ties. Average precision (AP) rewards finding ink near the top of the ranking. It uses one precision value per distinct threshold. Each table row averages the metrics of individual region/checkpoint pairs, with equal weight per pair. Results are rounded for display. The CSV files contain all scores.

## New regions on three previously studied scrolls

We fixed [17 regions on five surfaces](../experiments/progress/regions.json) before running inference on them. Each uses a 384 × 384 scoring area and 128 pixels of context on each side. The [sampling protocol](../experiments/progress/PROTOCOL.md) uses label coverage, class counts and a fixed permutation. Inputs on the same surface share no pixels with each other or the excluded pilot windows. The scorer reconstructs the selection from the downloaded masks and checks it against the list.

The September 2026 public annotations supply reference ink and the scoring mask. These regions are new to this comparison. The scrolls were known, the sampling favors well-labeled areas, and nearby regions can be correlated. The 34 comparisons come from two 75k checkpoints on each region. [Download all 34 rows](region-checkpoints.csv).

| PHerc. | Regions | Center AUC | D6 AUC | D4 AUC | D4 wins vs D6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0009B | 1 | 0.91616 | 0.91657 | 0.91842 | 1/2 |
| 0500P2 | 7 | 0.82654 | 0.84487 | 0.85228 | 14/14 |
| 0841 | 9 | 0.85145 | 0.86186 | 0.86686 | 15/18 |
| All regions | 17 | 0.84500 | 0.85808 | **0.86389** | **30/34** |
| Equal weight per scroll |  | 0.86472 | 0.87443 | **0.87919** | 3/3 scroll means |

D4 gained **0.00581 AUC** and **0.00517 AP** compared with D6. It improved AP on 26/34 pairs. Averaging the two AUCs within each region, 16/17 regions improved. The largest individual AUC loss was **0.00785** on PHerc. 0841 ag174, row 512, column 2432, seed 43.

## Three public validation masks

These are the three original validation masks. Each excludes supervised training pixels. We reused the existing round 2 predictions for all 14 checkpoints. Earlier development had already used these masks, so the comparison is retrospective. [Download all 42 rows](validation-checkpoints.csv).

| Region | Labeled pixels | Center AUC | D6 AUC | D4 AUC | D4 wins vs D6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 0814 46527 | 161,051 | 0.86547 | 0.87201 | 0.87575 | 14/14 |
| PHerc. 0139 w016 | 178,146 | 0.87024 | 0.88143 | 0.88847 | 14/14 |
| PHerc. 1667 w029 | 382,353 | 0.89865 | 0.90182 | 0.90748 | 14/14 |
| Mean | | 0.87812 | 0.88509 | **0.89057** | **42/42** |

Against D6, D4 improved AP on 41/42 pairs. Its smallest AUC gain was 0.00007. Against the single official center it won 39/42 on AUC. The figure shows one checkpoint, seed 42 at 75k. Each inset maximizes mask coverage on a 32-pixel grid, with the same display range of 55–205 for every prediction. Metrics cover the entire mask.

![Predicted ink and reference on PHerc. 0814, 0139 and 1667](img/d4-public.png)

## Where the gain comes from

| Method | Passes | New AUC | New AP | Validation AUC | Validation AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official center | 1 | 0.84500 | 0.73525 | 0.87812 | 0.76955 |
| Center + filter | 1 | 0.85012 | 0.74310 | 0.88382 | 0.77880 |
| Mesh at −1, 0, +1 (D3o) | 3 | 0.85134 | 0.74115 | 0.88160 | 0.77618 |
| D3o + filter | 3 | 0.85613 | 0.74669 | 0.88680 | 0.78321 |
| Mesh at ±1 + filter | 2 | 0.85708 | 0.74643 | 0.88722 | 0.78411 |
| Previous D6 | 6 | 0.85808 | 0.74573 | 0.88509 | 0.78063 |
| D6 + filter | 6 | 0.86226 | 0.75056 | 0.89014 | 0.78725 |
| Four inputs before filtering | 4 | 0.85969 | 0.74581 | 0.88552 | 0.78099 |
| **D4 with filter** | **4** | **0.86389** | **0.75090** | **0.89057** | **0.78773** |
| Exploratory mesh −1 and aligned +1 with filter | 2 | 0.86020 | 0.74501 | 0.89130 | 0.78846 |

- Matching the filter on D6 narrows D4's lead to 0.00163 AUC on new regions and 0.00042 on the original masks. D4 won 20/34 and 26/42 of these matched comparisons. Smoothed D6 improved on original D6 in 33/34 and 42/42, respectively.
- Adding the two aligned predictions to the filtered mesh ±1 average raised mean AUC by 0.00681 and 0.00334. This comparison also adds two passes. The two-pass asymmetric variant led on the original masks but lost as much as 0.04497 against D6 in the new comparisons.
- Every recipe uses the same uint8 model outputs. We compute metrics before any optional TIFF rounding. Small differences from the historical D6 table arise from the order of float32 scaling and averaging. Smoothing can erase narrow strokes. These measurements alone cannot establish the readability of a letter.

### Combining two models

A separate analysis averages the predictions from both 75k checkpoints before computing metrics. This doubles the pass counts. We added this comparison on the 17 regions after the single-checkpoint analysis. The two ways of averaging answer different questions.

| Method | New AUC | New AP | Validation AUC | Validation AP |
| --- | ---: | ---: | ---: | ---: |
| D6 | 0.86923 | 0.76761 | 0.91283 | 0.82728 |
| D6 + filter | 0.87212 | 0.77105 | 0.91724 | 0.83178 |
| D4 | 0.87375 | 0.77172 | 0.91678 | 0.83087 |

D4 beat two-model D6 on 15/17 regions, and smoothed D6 beat it on 17/17. Additional rotations and reflections gave mixed results on the original masks. For example, the adaptive preset averaged 0.91668 AUC and lost 0.01139 against D6 on one mask. [New region scores](region-ensembles.csv) · [Validation and spatial ensemble scores](validation-ensembles.csv) · [Preset definitions](detect.md#spatial-ensembles)

## Runtime

| Task | Reference | Updated D6 | D4 |
| --- | ---: | ---: | ---: |
| Prepare Zarr inputs on PHerc. 0814 | 5.69 s | 1.69 s | 1.19 s |
| Loaded model on PHerc. 0009B | | 3.98 s | 2.67 s |

- [Preparation](preparation.json) used a local uncompressed 109 × 978 × 1201 level-2 crop, 128 × 128 XY chunks and a rotating order. The new sampler reuses adjacent depth planes, and constant integral offsets use direct slices where possible. The benchmark checks every generated array against the corresponding input from commit `0a3114e`. Updated D6 was 3.36× faster on this crop.
- [Inference](runtime.json) used the first public example, one seed 42 checkpoint at 75k and Apple MPS. It includes alignment, temporary Zarr and TIFF files, prediction and averaging, with input in memory and the model warm. It excludes downloads, loading the model and saving the final TIFF. Both timings are medians of three runs on one machine. They do not predict throughput on other hardware.

## Reproduce

Start in a checkout of this repository with the [villa environment](../README.md#setup) active. We used Python 3.14 and Apple MPS. Replace `mps` with your torch device if needed. Use a fresh working directory for each experiment when changing weights or inference code. Both scripts reuse existing predictions. The weights, public scan chunks and labels are downloaded separately and are subject to their source licenses.

### Seventeen regions

This downloads the two model files and only the level-2 scan chunks needed for the new regions, plus the label planes. `regions.py predict` runs six inputs for each checkpoint to support every control. The scoring steps reuse these maps on CPU.

```bash
uv pip install -e '.[test]'
python -m pytest -q
models=https://huggingface.co/scrollprize/ink_9um/resolve/main
for seed in seed42 seed43; do
  mkdir -p "data/ckpt/$seed"
  curl -fL "$models/hybrid_3d2d-$seed/step-075000.pth" -o "data/ckpt/$seed/step-075000.pth"
done
python experiments/progress/regions.py fetch data/regional
python experiments/progress/regions.py predict data/regional --weights data/ckpt --device mps
python experiments/progress/regions.py score data/regional --out region-checkpoints.csv
python experiments/progress/regions.py ensemble data/regional --out region-ensembles.csv
python experiments/progress/runtime.py data/regional data/ckpt/seed42/step-075000.pth runtime.json --device mps
```

### Original three validation masks

Run the setup and weight downloads above first. The additional twelve checkpoints and the three model validation regions require a larger download. The [public labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) use a different layout from the September annotations. Keep the validation and supervision masks separate. The scorer checks that they are disjoint.

```bash
models=https://huggingface.co/scrollprize/ink_9um/resolve/main
for seed in seed42 seed43; do
  for step in 010000 020000 030000 040000 050000 060000; do
    curl -fL "$models/hybrid_3d2d-$seed/step-$step.pth" -o "data/ckpt/$seed/step-$step.pth"
  done
done
bucket=https://vesuvius-challenge-open-data.s3.amazonaws.com
python scripts/fetch_zarr.py "$bucket/PHerc0814/segments/20260226000000-46527_2um_try2/surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr" data/sv/pherc0814-46527.zarr --level 2 --roi 1152 2130 0 1201
python scripts/fetch_zarr.py "$bucket/PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr" data/sv/pherc0139-w016.zarr --level 2 --roi 4480 5809 1408 4339
python scripts/fetch_zarr.py "$bucket/PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr" data/sv/pherc1667-w029.zarr --level 2 --roi 2688 5557 4480 7603
for seg in pherc0814-46527 pherc0139-w016 pherc1667-w029; do
  python scripts/fetch_zarr.py --hf-bucket "ink_9um/labels/aligned-scrollprizeorg-21slices/$seg" "data/labels/$seg"
  python experiments/eval_heldout.py "$seg" --variants official const:-4 const:4 zalign zalign:-4 zalign:4 --checkpoints data/ckpt/seed4*/step-*.pth --device mps
done
python experiments/progress/score.py . validation-checkpoints.csv
python experiments/progress/figure.py . comparison.png
python experiments/progress/views.py . runs/xy --device mps
python experiments/progress/score.py . validation-ensembles.csv --views runs/xy
```

Use the CSV files from `progress/score.py` for this comparison. Its AP treats tied scores as a group. The historical evaluation script supplies the predictions and work windows.

### Preparation benchmark

After obtaining PHerc. 0814 as above, create the uncompressed local test crop and compare to the previous code. The benchmark excludes imports and validates the arrays outside the timed section.

```bash
git worktree add --detach ../zalign-baseline 0a3114e02b10862a6c1a7f850c510f99ea4fd6b7
python - <<'PY'
import zarr
from zalign.io import open_level
crop = open_level("data/sv/pherc0814-46527.zarr", "2")[:, 1152:2130, 0:1201]
g = zarr.open_group("data/benchmark.zarr", mode="w-", zarr_format=2)
g.create_array("2", data=crop, chunks=(109,128,128), compressors=None)
PY
python experiments/progress/benchmark.py ../zalign-baseline data/benchmark.zarr preparation.json
```

# Experiment log: dead zones, annotation v2

All numbers: 4-fold cross-validation over the 20 stacks with normal staining (282 slices, 374 zones, 115 slices with
zones, 167 without), every stack predicted by the model that never saw it (not in training, not in epoch choice).
Metrics with the team's `dz_eval.py`: one-to-one Hungarian matching at IoU >= 0.5, TP / FP / FN summed over all
slices; post-processing (+ probability threshold for our models) chosen by nested cross-validation (for each test
fold the best setting on the other three folds). Raw rows: `results.csv` (appended by `tools/eval_run.py`).

## Summary (2026-12-08)

| System | P | R | F1@0.5 | F1@50-95 | F1@0.3 | Dice |
| --- | --- | --- | --- | --- | --- | --- |
| InstanSeg v8+v9 union + post (team baseline) | 0.153 | 0.270 | 0.195 | 0.088 | 0.272 | 0.319 |
| **Final: U-Net ensemble E3, 16 models + post** (`../final/`) | **0.490** | **0.316** | **0.384** | **0.185** | **0.468** | **0.481** |
| best nested number seen: E2 ensemble of 3 systems + post (no weights kept) | 0.484 | 0.361 | 0.413 | 0.205 | 0.505 | 0.494 |

- **Gain over the baseline.** F1 is 2x, precision 3.2x, recall slightly higher, and there are far fewer false zones: 241 predicted against 374 annotated, where the baseline predicts 662.
- **Environment.** The same final maps scored on Kaggle's current image give 0.377 instead of 0.384.
  - Its newer OpenCV rasterises the annotation polygons about 0.7% smaller, which flips the nested choice in 2 folds.
  - Compare systems in one environment. The local one (OpenCV 4.10) reproduces the team's baseline exactly.
- **Noise.** Single systems differ by +-0.02-0.03 F1 under the nested protocol, because of the per-fold choice of the post-processing. At fixed settings the final ensemble scores 0.40-0.42 (E3 section).
- **What helped:**
  - an ImageNet-pretrained U-Net on the annotators' composite at 0.6 um/px (E1);
  - a fixed training schedule instead of the epoch choice on 2 VAL stacks (E2);
  - ensembles (E2, E3).
- **What did not help:** pixel weights, EfficientNet-B3, 0.45 um/px, Lovasz loss, resolution augmentation, z-context, multi-scale TTA, hysteresis thresholds, a learned object filter.
- **Limit.** About half of the annotated zones are faint gaps between cells that the model scores as background. Similar unannotated gaps exist, and the three annotators differ: F1 is 0.53, 0.32 and 0.14 per annotator.

## Task-level metrics for the course report (2026-12-11)

`tools/task_metrics.py`, same cross-validated labels as above. One network (r34-comp-px06-fix-s7, 8x TTA) | E3 ensemble (16) | InstanSeg baseline. 95% intervals: bootstrap over the 20 stacks.

| Metric | One network | Ensemble 16 | InstanSeg |
| --- | --- | --- | --- |
| Slice has zones: accuracy | 0.848 (0.79-0.89) | 0.851 | 0.766 (0.69-0.83) |
| Slice has zones: sensitivity / specificity | 0.765 / 0.904 | 0.757 / 0.916 | 0.809 / 0.737 |
| Slice has zones: ROC-AUC (max of 3x3-smoothed map) | 0.929 (0.90-0.96) | 0.951 | - |
| Zones per slice within +-1 | 0.844 | 0.844 | 0.656 |
| Per-stack volume, probability sum: Pearson / Spearman / total ratio | 0.861 / 0.821 / 0.86 | 0.852 / 0.835 / 0.86 | - |
| Per-stack volume, masks: Pearson / Spearman / total ratio | 0.787 / 0.779 / 0.67 | 0.613 / 0.707 / 0.65 | 0.814 / 0.489 / 1.67 |
| F1 at IoU 0.5 / 0.1 | 0.381 (0.25-0.50) / 0.484 | 0.384 / 0.501 | 0.195 (0.15-0.25) / 0.292 |

- The probability-sum area (sum of p x pixel area, no threshold) was added after seeing that the masks under-estimate area by about 30%. It is parameter-free and was the only alternative estimator tried. A nested calibration (one scale factor fitted on the other three folds) removes the bias of either estimator but lowers the correlation (probability sum: Pearson 0.79 instead of 0.85 on area), so it is not used.
- Annotation (`tools/annotation_stats.py`): eroding each annotated zone by 2 px drops its IoU with itself below 0.5 for 66% of the zones; dilating by 2 px, for 32%; shifting by 2 px, for 26%. Median zone 132 um^2, 112 px.
- Per annotator, one network: F1 0.54 (Lalita), 0.15 (Sviatoslav), 0.32 (Viktoriia); slice accuracy 0.86 / 0.77 / 0.91.
- Speed for all 402 slices (`tools/bench_infer.py`): one network 1.0 min (no TTA) / 3.2 min (8x TTA) on an RTX 4060 Laptop GPU, 12 / 90 min on the CPU (Ryzen 7 7435HS); 16-model ensemble at 4x TTA 32 min on the GPU, about 12.6 h on the CPU (estimate).
- Full write-up: `../report/preliminary_report.md`.
- **One InstanSeg model** (run v8 base + nested post; `task_metrics.py --baseline --baseline-runs v8`), the single-model comparison used in section 5 of the team's explanatory note (`../report/note_uk/`):
  - instance: TP 86, FP 406, FN 288, F1 0.199 (bootstrap 0.13-0.28), F1@0.1 0.360, Dice 0.324; post chosen in all folds: min area 40, ring 0.5, 3D filter;
  - slices: accuracy 0.809 (0.74-0.86), sensitivity 0.843, specificity 0.784; zones per slice within +-1: 0.684 (slices with zones 0.409);
  - per-stack volume, masks: Pearson 0.835, Spearman 0.379, total ratio 1.20, within 2x 12 of 20; 492 zones on slices, 162 linked 3D zones (annotation 374 / 132);
  - per annotator F1: 0.28 (Lalita), 0.12 (Sviatoslav), 0.15 (Viktoriia).
- Script report for six stacks with the deploy setting, each stack predicted by the fold model that did not see it (no TTA; `tools/predict.py`), model / annotation: zst_001 39/33 zones, probability-sum volume 82.0 / 70.5 x10^3 um^3; zst_002 61/59, 187.2 / 228.7; zst_004 14/22, 49.2 / 53.7; zst_023 9/16, 30.8 / 25.6; zst_030 25/46, 115.6 / 98.6; low-dye zst_027 0/2 zones, 3.1 / 24.3.

## Baseline (team, InstanSeg runs v8 / v9), re-computed with our harness

Re-computed from the saved predictions of `cryo6-dead-zones-models` (`tools/eval_baseline.py`); identical to the
report notebook `cryo6-dead-zones-metrics` (table 6.1), so the harness is verified.

| System | P | R | F1 | Acc | F1@50-95 | F1@0.3 | Dice | zone slices found | neg. slices with FP | zones model / GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| InstanSeg base v8 + post | 0.175 | 0.230 | 0.199 | 0.110 | 0.069 | 0.298 | 0.324 | 97 / 115 | 36 / 167 | 492 / 374 |
| InstanSeg base v9 + post | 0.137 | 0.158 | 0.147 | 0.079 | 0.066 | 0.231 | 0.268 | 84 / 115 | 31 / 167 | 430 / 374 |
| **InstanSeg v8+v9 union + post (team's chosen system)** | **0.153** | **0.270** | **0.195** | **0.108** | **0.088** | **0.272** | **0.319** | 93 / 115 | 44 / 167 | 662 / 374 |

Ceiling of any semantic-mask approach (ground truth blurred and re-thresholded, `fake_run` check): F1 0.970 - touching
annotated zones merge into one component, zones < 10 um^2 are dropped.

## Experiments

| Run | Hypothesis | Systems | Status |
| --- | --- | --- | --- |
| E1 `cryo6-dzseg-e1` | pretrained U-Net vs InstanSeg; 1.0 vs 0.6 um/px; composite vs green+grey; z-context | r34-comp-px10, r34-comp-px06, r34-ch2-px06, r34-g3z-px06 | done (50 min on 2 x T4) |
| E2 `cryo6-dzseg-e2` | fixed schedule (100 epochs, last EMA weights, VAL stacks in training) instead of epoch choice on VAL; per-zone pixel weights; EfficientNet-B3; 0.45 um/px | r34-comp-px06-fix, r34-comp-px06-fix-iw, effb3-comp-px06-fix, r34-comp-px045-fix | done (2 h 15 min) |
| E3 `cryo6-dzseg-e3` | Lovasz loss; resolution augmentation; z-context (composite + green of both neighbours); seed replicate. Weights kept, multi-scale TTA | r34-comp-px06-fix-s7, -lov, -lr, -z | done (2 h 53 min) |
| E4 `cryo6-dzseg-e4` | 200-epoch schedule; 1.0 um/px; third seed. Weights kept | r34-comp-px06-fix-e200, r34-comp-px06-fix-s13, r34-comp-px10-fix | done (started after the stuck queue was cleared; about 2.3 h) |

### E1: pretrained U-Net, pixel size, input channels

Cross-validated, nested choice of threshold + post-processing (same protocol as the baseline):

| System | P | R | F1 | Acc | F1@50-95 | F1@0.3 | Dice | zone slices found | neg. slices with FP | zones model / GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **r34-comp-px06 + post** | **0.430** | **0.297** | **0.351** | **0.213** | **0.158** | **0.424** | **0.485** | 81 / 115 | 14 / 167 | 258 / 374 |
| r34-comp-px06 (threshold only) | 0.297 | 0.337 | 0.316 | 0.188 | 0.136 | 0.404 | 0.498 | 88 / 115 | 26 / 167 | 424 / 374 |
| r34-comp-px10 + post | 0.314 | 0.243 | 0.274 | 0.159 | 0.103 | 0.398 | 0.417 | 81 / 115 | 13 / 167 | 290 / 374 |
| r34-g3z-px06 + post | 0.357 | 0.174 | 0.234 | 0.132 | 0.083 | 0.342 | 0.378 | 59 / 115 | 11 / 167 | 182 / 374 |
| r34-ch2-px06 + post | 0.289 | 0.147 | 0.195 | 0.108 | 0.079 | 0.273 | 0.385 | 53 / 115 | 15 / 167 | 190 / 374 |
| baseline InstanSeg v8+v9 + post | 0.153 | 0.270 | 0.195 | 0.108 | 0.088 | 0.272 | 0.319 | 93 / 115 | 44 / 167 | 662 / 374 |

Conclusions:
- An ImageNet-pretrained U-Net on the composite at 0.6 um/px gives F1 0.351 against 0.195 (x1.8). Precision is almost x3 (0.43 vs 0.15) at a slightly higher recall. Dice is 0.485 against 0.319.
- A finer model pixel helps: 0.6 um/px beats 1.0 um/px by 0.08 F1. E2 tries 0.45 um/px.
- **The epoch choice on the 2 VAL stacks is noise.** They hold 16-33 zones, so recall moves in steps of 0.03-0.06. Most models stopped at epoch 20-23 and kept epoch 1-8, although the training loss was still falling. Two models (ch2 f4, g3z f4) kept epoch 1 and never produced a zone on VAL, which ruins those systems' cross-validation. The input-channel comparison is therefore not conclusive. From E2 on, every model trains on a fixed schedule and keeps its last EMA weights.
- The training is cheap: about 15 s per epoch with 2 jobs per T4. A 100-epoch model costs about 25 min of a lane.

Post-processing variants on the best E1 maps (r34-comp-px06), all with the nested choice:

| Variant | P | R | F1 | Note |
| --- | --- | --- | --- | --- |
| threshold + dz_eval post grid (reference) | 0.430 | 0.297 | **0.351** | 5 thresholds x 64 settings |
| + hysteresis pairs (`--hyst`) | 0.372 | 0.257 | 0.304 | the larger choice space overfits the other folds; without the post grid hysteresis gives 0.327 vs 0.316 |
| learned object filter (`dzseg/objfilter.py`) | 0.429 | 0.305 | 0.356 | logistic / boosting on 17 per-object features, fully nested; same as the grid within noise |

Neither variant helps. The errors are mostly misses, not false zones: FN 263 against FP 147.

Errors per stack (`per_stack_r34-comp-px06.csv`):
- F1 is 0.73-0.78 on zst_001 and zst_008 but 0 on zst_005, zst_014 and zst_022.
- The model under-predicts in zst_005, 007, 014, 016, 018 and 030, and over-predicts in zst_019, 020, 021, 025 and 029.
- The failures cluster at the extreme magnifications (0.59 and 2.49 um/px) and on the stacks of one annotator (zst_013-021).
- Visual check:
  - zst_005: small holes in the bright rim around a large dark core; the model gives only 0.3-0.4 there.
  - zst_016: many small gaps between cells are annotated.
  - zst_014: 2.49 um/px, blurred after resampling.
- Next ideas: longer training (E2); resolution augmentation (`lowres_p`: shrink and re-enlarge the input crop, so the model sees the whole range of blur); seed ensembles.

**Correction (found while reading the E1 logs after E2):**
- Every E1 model was stopped early, at epoch 20-41, and kept an epoch between 1 and 26.
- So all four E1 systems are under-trained. Their comparison of pixel size (1.0 vs 0.6) and of input channels (green + grey, z-context) says nothing about properly trained models.
- E3 and E4 re-test z-context and 1.0 um/px on the fixed schedule.

### E2: fixed training schedule

All 16 models trained the full schedule, about 31 min each with 2 models per T4: resnet34 for 100 epochs, EfficientNet-B3 for 80.

Cross-validated, with the nested choice of threshold and post-processing:

| System | P | R | F1 | Acc | F1@50-95 | F1@0.3 | Dice | zone slices found | neg. slices with FP | zones model / GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **r34-comp-px06-fix + post** | **0.466** | **0.313** | **0.374** | **0.230** | **0.194** | **0.483** | **0.491** | 89 / 115 | 16 / 167 | 251 / 374 |
| **ensemble r34-comp-px06-fix + r34-comp-px045-fix + r34-comp-px06-fix-iw + post** | **0.484** | **0.361** | **0.413** | **0.261** | **0.205** | **0.505** | **0.494** | 100 / 115 | 13 / 167 | 279 / 374 |
| ensemble of the same 3 + effb3-comp-px06-fix + post | 0.446 | 0.310 | 0.366 | 0.224 | 0.182 | 0.464 | 0.468 | 95 / 115 | 13 / 167 | 260 / 374 |
| r34-comp-px06-fix (threshold only) | 0.375 | 0.350 | 0.362 | 0.221 | 0.182 | 0.465 | 0.497 | 98 / 115 | 18 / 167 | 349 / 374 |
| r34-comp-px045-fix + post | 0.417 | 0.321 | 0.363 | 0.221 | 0.185 | 0.453 | 0.484 | 94 / 115 | 21 / 167 | 288 / 374 |
| r34-comp-px06-fix-iw + post | 0.432 | 0.307 | 0.359 | 0.219 | 0.184 | 0.456 | 0.469 | 94 / 115 | 16 / 167 | 266 / 374 |
| effb3-comp-px06-fix + post | 0.350 | 0.299 | 0.323 | 0.192 | 0.159 | 0.421 | 0.462 | 83 / 115 | 14 / 167 | 320 / 374 |
| E1 r34-comp-px06 + post (epoch chosen on VAL) | 0.430 | 0.297 | 0.351 | 0.213 | 0.158 | 0.424 | 0.485 | 81 / 115 | 14 / 167 | 258 / 374 |
| baseline InstanSeg v8+v9 + post | 0.153 | 0.270 | 0.195 | 0.108 | 0.088 | 0.272 | 0.319 | 93 / 115 | 44 / 167 | 662 / 374 |

Conclusions:
- **The fixed schedule helps.**
  - F1 rises from 0.351 to 0.374 and F1@50-95 from 0.158 to 0.194.
  - At the best fixed threshold chosen in-sample (min area 40 um^2), F1 goes from 0.358 to 0.396.
- **Ensembling the three resnet34 systems gives F1 0.413** (mean of the probability maps).
  - The nested choice becomes stable: threshold 0.4 in all 4 folds, min area 20 um^2 (40 in f4), z3d on.
  - The single systems chose thresholds from 0.3 to 0.6.
  - Adding the weaker EfficientNet-B3 brings back the unstable choice and gives 0.366.
- **Nested selection costs about 0.02-0.03 F1.**
  - Across folds the chosen threshold ranges from 0.3 to 0.6, and the chosen min area from 10 to 40 um^2.
  - So the choice of post-processing is noisy. Ensembles should make the maps steadier.
- The other variants:
  - Pixel weights (`-iw`) trade precision for recall (threshold only: R 0.382 vs 0.350) and lose 0.015 F1.
  - 0.45 um/px equals 0.6 within noise and costs 1.8x the pixels.
  - EfficientNet-B3 reaches a lower training loss but generalises worse (0.323).

**Error anatomy of r34-comp-px06-fix** (threshold 0.5, min area 10 um^2; scripts in the session scratchpad):

Of the 374 annotated zones:
- **141 are matched** (IoU >= 0.5).
- **58 are partial** (IoU 0.1-0.5).
  - The predicted mask is mostly smaller than the annotation: median area ratio 0.42.
  - 12% are merged with a neighbouring zone, 3% are split.
- **175 are missed** (IoU < 0.1).
  - The model is confident nothing is there: for 70% of them the maximum probability inside the zone is below 0.2 (median 0.00).
  - Lowering the threshold cannot recover them.
  - They are small (median 85 um^2 vs 179 for matched zones).
  - A visual check (zst_016, zst_030) shows they are mostly faint dark gaps between cells. Unannotated gaps elsewhere look the same.

Matched share by group:

| Group | Matched |
| --- | --- |
| Annotator Lalita | 50% |
| Annotator Viktoriia | 36% |
| Annotator Sviatoslav | 18% |
| Stacks at 1.76 um/px | 50% |
| Stacks at 0.88 um/px | 35% |
| Stacks at 2.49 um/px | 31% |
| Stacks at 0.59 um/px | 28% |

The worst stacks are zst_016 (27 of 34 missed) and zst_030 (27 of 46).

False zones (IoU < 0.1 with every annotation):
- There are 191. Median area is 80 um^2 and median maximum probability is 0.87, so they are confident.
- A visual check shows two kinds:
  - holes among green cells that look like zones but are not annotated;
  - artefacts at the spheroid edge or debris outside it.

So a large part of the remaining error comes from ambiguous annotation: which gaps between cells count as a zone.

Red channel (dead nuclei):
- It is not in the Kaggle dataset, so it was checked locally.
- Inside annotated zones it is darker than the surrounding tissue (median ratio 0.47-0.62).
- Only about 15% of zones contain a red spot brighter than the slice's 99th percentile.
- So the zones are empty holes, not clusters of dead nuclei. Adding the channel is not worth a new dataset.

Next steps:
- E3: Lovasz loss for the partial matches; resolution augmentation for the per-pixel-size gaps; z-context; a seed replicate.
- E4: a longer schedule; 1.0 um/px; a third seed.
- Then a seed and variant ensemble.

### E3: Lovasz loss, resolution augmentation, z-context, seed replicate

All 16 models trained the full 100 epochs:
- about 29 min each;
- 43-46 min for the z-context models, whose 5-channel input slows the data loading.

Every job also produced the following, so E3 models can form a deployable ensemble:
- `test`: the cross-validated set, 8x TTA;
- `test_ms`: multi-scale TTA at 0.83 / 1 / 1.2 x the model pixel, each with 8x TTA;
- `all`: all 402 slices, 4x TTA;
- `model.pt`: the weights.

Cross-validated, with the nested choice of threshold and post-processing (the team's protocol):

| System | P | R | F1 | Acc | F1@50-95 | F1@0.3 | Dice | zone slices found | neg. slices with FP | zones model / GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r34-comp-px06-fix-lr + post | 0.468 | 0.353 | 0.402 | 0.252 | 0.194 | 0.466 | 0.478 | 86 / 115 | 16 / 167 | 282 / 374 |
| r34-comp-px06-fix, seeds 42 + 7, + post | 0.468 | 0.329 | 0.386 | 0.239 | 0.199 | 0.462 | 0.485 | 89 / 115 | 16 / 167 | 263 / 374 |
| ensemble E3: s7 + lov + lr + z, + post | 0.490 | 0.316 | 0.384 | 0.237 | 0.185 | 0.468 | 0.481 | 87 / 115 | 14 / 167 | 241 / 374 |
| ensemble E2 (3) + E3 (4), + post | 0.464 | 0.329 | 0.385 | 0.238 | 0.192 | 0.482 | 0.495 | 93 / 115 | 14 / 167 | 265 / 374 |
| r34-comp-px06-fix-s7 + post | 0.476 | 0.318 | 0.381 | 0.236 | 0.199 | 0.442 | 0.490 | 88 / 115 | 16 / 167 | 250 / 374 |
| r34-comp-px06-fix-lov + post | 0.424 | 0.326 | 0.369 | 0.226 | 0.185 | 0.456 | 0.483 | 83 / 115 | 14 / 167 | 288 / 374 |
| r34-comp-px06-fix-z + post | 0.440 | 0.297 | 0.355 | 0.216 | 0.165 | 0.422 | 0.466 | 77 / 115 | 11 / 167 | 252 / 374 |

**The nested numbers are noisy.**
- The chosen threshold jumps between 0.3 and 0.7 from fold to fold. One fold that picks a poor setting moves the pooled F1 by 0.02-0.03.
- So the systems were also compared without any selection: dz_eval scores on all 282 slices at fixed post-processing settings, the mean over the whole post grid (threshold 0.4 and 0.5, 64 settings each), and the in-sample best (an upper bound, not an estimate).
- The fixed settings below were not chosen to favour any system. "a20 z" means min area 20 um^2 with 3D consistency on; no ring, no max area.

| System (models) | t0.4 a20 z | t0.5 a20 z | t0.5 a40 z | t0.5 a40 | grid mean | in-sample best |
| --- | --- | --- | --- | --- | --- | --- |
| r34-comp-px06-fix, seed 42 (4) | 0.396 | 0.396 | 0.396 | 0.396 | 0.350 | 0.396 |
| r34-comp-px06-fix, seed 7 (4) | 0.387 | 0.402 | 0.392 | 0.402 | 0.344 | 0.402 |
| r34-comp-px06-fix-lr (4) | 0.392 | 0.387 | 0.378 | 0.370 | 0.347 | 0.400 |
| r34-comp-px045-fix (4) | 0.387 | 0.398 | 0.384 | 0.378 | 0.343 | 0.398 |
| r34-comp-px06-fix-iw (4) | 0.387 | 0.377 | 0.390 | 0.382 | 0.338 | 0.392 |
| r34-comp-px06-fix-z (4) | 0.379 | 0.370 | 0.360 | 0.383 | 0.340 | 0.387 |
| r34-comp-px06-fix-lov (4) | 0.372 | 0.367 | 0.365 | 0.379 | 0.326 | 0.379 |
| seeds 42 + 7 (8) | 0.398 | 0.402 | 0.397 | 0.412 | 0.355 | 0.412 |
| ensemble E2: base + px045 + iw (12) | 0.430 | 0.395 | 0.397 | 0.392 | 0.360 | 0.430 |
| **ensemble E3: s7 + lov + lr + z (16)** | 0.404 | **0.419** | 0.412 | 0.416 | **0.363** | 0.419 |
| ensemble E2 + E3 (28) | 0.400 | 0.404 | 0.383 | 0.389 | 0.356 | 0.405 |

Conclusions:
- **No E3 training change beats the base model.**
  - Resolution augmentation (`lr`) equals the base. Its nested 0.402 came from a lucky, steady threshold choice; at fixed settings it scores 0.37-0.39.
  - Lovasz (`lov`) and z-context (`z`) are a little worse: about 0.01-0.02 lower at every setting and on the grid mean.
  - The z-context model trades recall for precision (P 0.54 vs 0.45 at t 0.5).
  - Seed noise of one system is about 0.01 (seed 42 vs 7: 0.396 vs 0.402 in-sample).
- **Ensembles are the one reliable gain**: grid mean 0.355-0.363 against 0.326-0.350 for single systems.
  - The E3 ensemble has the best grid mean and 0.40-0.42 at every fixed setting with min area 20-40 um^2.
  - Its nested result, 0.384, is low because fold f2 picked threshold 0.3 with a ring filter and no 3D check. The other folds picked 0.5.
- **Multi-scale TTA does not help.** On the quick in-sample screen (min area 40, best threshold) it changes F1 by -0.006 to +0.011 per system, and by -0.001 for the E3 ensemble. It is not used.
- **The final system is the E3 ensemble.** Its 16 models all have weights, it has the best selection-free quality, and its official (nested) F1 is 0.384 against 0.195 for InstanSeg.

### E4: longer schedule, 1.0 um/px, third seed; one model vs ensemble; TTA (2026-12-11)

Cross-validated, nested choice (team's protocol). The last two rows are the same E3 / E4 models re-predicted locally
without TTA (`tools/predict_cv.py --tta 1`, set `test_tta1`); all other rows use 8x TTA.

| System (models) | P | R | F1 | Acc | F1@50-95 | F1@0.3 | Dice | zone slices found | neg. slices with FP | zones model / GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r34-comp-px06-fix-s13 + post (4) | 0.425 | 0.342 | 0.379 | 0.234 | 0.189 | 0.462 | 0.490 | 93 / 115 | 21 / 167 | 301 / 374 |
| r34-comp-px06-fix-e200 + post (4) | 0.505 | 0.294 | 0.372 | 0.228 | 0.193 | 0.449 | 0.458 | 81 / 115 | 7 / 167 | 218 / 374 |
| r34-comp-px10-fix + post (4) | 0.363 | 0.326 | 0.344 | 0.207 | 0.164 | 0.423 | 0.453 | 87 / 115 | 24 / 167 | 336 / 374 |
| seeds 7 + 13 + post (8) | 0.487 | 0.310 | 0.379 | 0.234 | 0.194 | 0.471 | 0.501 | 87 / 115 | 15 / 167 | 238 / 374 |
| E3 + E4, 7 systems + post (28) | 0.450 | 0.326 | 0.378 | 0.233 | 0.189 | 0.484 | 0.496 | 88 / 115 | 14 / 167 | 271 / 374 |
| r34-comp-px06-fix-s7, no TTA, + post (4) | 0.489 | 0.297 | 0.369 | 0.227 | 0.183 | 0.443 | 0.484 | 87 / 115 | 13 / 167 | 227 / 374 |
| r34-comp-px06-fix-s13, no TTA, + post (4) | 0.532 | 0.307 | 0.390 | 0.242 | 0.188 | 0.468 | 0.499 | 81 / 115 | 15 / 167 | 216 / 374 |

The base recipe (r34-comp-px06-fix: resnet34 U-Net, composite, 0.6 um/px, 100 epochs), one network per slice:

| Seed | 8x TTA | no TTA |
| --- | --- | --- |
| 42 (E2, no weights kept) | 0.374 | - |
| 7 (E3) | 0.381 | 0.369 |
| 13 (E4) | 0.379 | 0.390 |
| ensembles of 8 / 16 / 28 models | 0.379 / 0.384 / 0.378 | - |

Conclusions:
- **A longer schedule does not help.** 200 epochs: 0.372, with higher precision but lower recall.
- **1.0 um/px stays worse** on the fixed schedule too: 0.344 vs 0.38. The coarser grid loses the small zones, as in E1.
- **Seeds are stable**: the three seeds of the base recipe give 0.374-0.381.
- **An ensemble adds nothing measurable** under the nested protocol: 0.378-0.384 against 0.374-0.381 for one network.
  - At fixed settings (E3 table) the 16-model ensemble is about 0.02 higher (0.419 vs 0.396-0.402 at t0.5 a20 z), which is within the selection noise of the protocol.
- **TTA adds nothing measurable either**: -0.012 for seed 7 and +0.011 for seed 13.
- **Decision for the report: one network** of the base recipe, seed 7, the first with weights. With TTA 1 it needs about 1 min on a laptop GPU (RTX 4060) for all 402 slices, against 32 min for the 16-model ensemble at 4x TTA (`tools/bench_infer.py`). The ensemble is kept only for comparison. The task-level metrics (classification, counting, area) of both are in `../report/`.

### Dropping small zones (2026-12-11)

Question: does it help to discard zones below some area?

Two scenarios, with the same fixed post-processing for both systems: threshold 0.5 for the U-Net, objects < X um^2 dropped, 3D consistency on, no ring. These are fixed settings, not the nested protocol.
- **A**: only predicted objects < X are dropped. This is the team's metric; the annotation is unchanged.
- **B**: annotated zones < X are dropped as well, so a zone is redefined as >= X um^2. Not comparable with 0.195.

| X, um^2 | annotated zones left (B) | U-Net E3, F1 A | U-Net E3, F1 B (P / R) | InstanSeg v8+v9, F1 A | InstanSeg, F1 B |
| --- | --- | --- | --- | --- | --- |
| 10 | 374 | 0.419 | 0.419 (0.55 / 0.34) | 0.140 | 0.140 |
| 20 | 353 | 0.419 | 0.431 (0.59 / 0.34) | 0.153 | 0.152 |
| 40 | 317 | 0.412 | 0.452 (0.64 / 0.35) | 0.175 | 0.177 |
| 80 | 237 | 0.369 | 0.483 (0.66 / 0.38) | 0.176 | 0.193 |
| 120 | 202 | 0.315 | 0.493 (0.74 / 0.37) | 0.186 | 0.227 |
| 160 | 157 | 0.296 | 0.512 (0.69 / 0.41) | 0.195 | 0.254 |
| 200 | 126 | 0.264 | 0.485 (0.63 / 0.40) | 0.193 | 0.270 |
| 300 | 90 | 0.177 | 0.519 (0.78 / 0.39) | 0.143 | 0.292 |

Conclusions:
- **A (team's metric).** A larger min area on the predictions does not help: the best is 10-40 um^2 (the deployment setting uses 20). Above that, precision rises to 0.7-0.8, but correct small zones are thrown away, and 37% of the annotated zones are smaller than 80 um^2.
- **B (redefinition).** Dropping small zones from the annotation too raises F1 to 0.45 (X = 40) and 0.48-0.52 (X = 80-160). The U-Net stays about 2x ahead of InstanSeg.
- **Recall stays low even for large zones**: 0.41 for zones >= 160 um^2. So the misses are not only tiny gaps.
- Whether zones below e.g. 40 um^2 (diameter about 7 um, smaller than a cell) count as dead zones is for the team to decide. If they do not, the next step is to retrain on the filtered annotation, not only to filter at evaluation.

### Smoothing the probability map before the threshold; 8-connectivity (2026-12-18)

Question: does one convolution over the probability map before the threshold and `ndi.label` help?

Setup:
- The saved cross-validated maps of the three seeds of the base recipe.
- The team's protocol, with the nested choice of threshold and post-processing.
- Kaggle CPU kernel `cryo6-dzseg-smooth`, script `tools/smoothing_check.py`, rows in `smoothing_check.csv`.

Smoothing variants:
- `box3`: 3x3 mean;
- `g1`, `g2`: Gaussian, sigma 1 or 2 px of the 512 x 512 grid;
- `g1um`, `g2um`: sigma 1 or 2 um, so the same physical width on every stack;
- `conn8`: 8-connected components instead of the default 4, without smoothing.

| Variant | F1, seed 42 | F1, seed 7 | F1, seed 13 | F1 mean | F1@0.3 mean | Pixel Dice mean | Zones (TP + FP) mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none (reference) | 0.373 | 0.381 | 0.402 | **0.385** | 0.464 | 0.494 | 261 |
| box3 | 0.378 | 0.354 | 0.387 | 0.373 | 0.453 | 0.480 | 262 |
| g1 | 0.384 | 0.343 | 0.383 | 0.370 | 0.450 | 0.478 | 245 |
| g1um | 0.371 | 0.374 | 0.405 | 0.383 | 0.455 | 0.484 | 254 |
| g2 | 0.339 | 0.330 | 0.341 | 0.337 | 0.425 | 0.471 | 250 |
| g2um | 0.362 | 0.357 | 0.365 | 0.361 | 0.441 | 0.470 | 235 |
| conn8 | 0.373 | 0.381 | 0.402 | 0.385 | 0.464 | 0.494 | 261 |

Seed 13 scores 0.402 here against 0.379 locally. This is the Kaggle environment effect described in the summary (newer OpenCV), so compare the variants only within this table.

Conclusions:
- **Smoothing does not help.**
  - Light smoothing (`box3`, `g1`, `g1um`) is at or below the reference: -0.002 to -0.015 mean F1, within the seed noise.
  - Sigma 2 px / 2 um is clearly worse: -0.024 to -0.048.
  - Pixel Dice drops with every smoothing variant (0.494 -> 0.470-0.484).
  - Likely reason: the maps are already smooth. They are upsampled from the 0.6 um model grid and averaged over 8x TTA. Further blurring lowers the peak of small zones (median 112 px, radius about 6 px) below the threshold and merges neighbours.
- **8-connectivity changes nothing.** TP, FP and FN are identical for all three seeds: after the threshold, no component touches another only at a corner.

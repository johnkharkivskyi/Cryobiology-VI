# dead_zones_instanseg: InstanSeg baseline for necrotic (dead) zones

This folder holds the InstanSeg work on necrotic zones that came before the U-Net in `../dead_zones_unet`:
- the training notebook and data preparation;
- post-processing and the comparison of systems;
- the stack report script of the InstanSeg stage;
- the team's metric module and its report notebook;
- the result tables.

In section 5 of the explanatory note, InstanSeg is the baseline (5.3.1). The main model is now the U-Net.

All numbers below come from 4-fold cross-validation by stacks on the 20 normally stained stacks (282 sections, 374 zones of annotation v2). This is the same protocol as for the U-Net.

| System | Zones: Precision / Recall / F1 (IoU >= 0.5) | Pixels: Precision / Recall / Dice / IoU |
| --- | --- | --- | 
| InstanSeg `base`, v8 + post-processing (baseline of the note) | 0.17 / 0.23 / 0.20 | 0.33 / 0.32 / 0.32 / 0.19 |
| Vote of 4 `base` models (a pixel is a zone if >= 2 of 4 mark it) + post-processing | 0.20 / 0.30 / 0.24 | 0.39 / 0.33 / 0.36 / 0.22 |
| U-Net, one network (`../dead_zones_unet`), for comparison | 0.48 / 0.32 / 0.38 | 0.55 / 0.44 / 0.49 / 0.32 |

- Post-processing has four filters: minimum area, maximum area, a ring of live tissue around the zone, and a 3D overlap with the neighbouring section. Their parameters are chosen by nested cross-validation.
- Zones cover about 0.1% of the pixels, so pixel accuracy is about 0.999 for every system, an empty mask included. It is not reported.

## Layout

| Path | Role |
| --- | --- |
| `InstanSeg_training/instanseg_dead_zones.ipynb` | Training notebook (Kaggle, 2x T4; also Colab or local smoke run). It covers data plus annotation v2, parallel training of the variants x seeds x 4 folds, inference on all 402 sections, metrics, and archives. Public on Kaggle: `dmytrokoziuk/cryo6-instanseg-dead-zones` (versions 8-11 = runs v8, v9, v9_final, v10). |
| `InstanSeg_training/prepare_dataset.py` | Builds the Kaggle dataset `cryo6_dead_zones.zip`: 402 composites, single channels, the old COCO annotation, `voxel_sizes.csv`. |
| `InstanSeg_training/prepare_labels_v2.py` | Converts annotation v2 (YOLO polygons of the annotation team) into `cryo6_dead_zones_labels_v2.zip`: COCO plus `slices_v2.csv` with annotator, zone count and stack quality. |
| `InstanSeg_training/README.md` | Detailed log of every run, v5 to v10 (Russian). Runs v5-v7 used the old annotation, where a zone is the large dark core; that is a different object. |
| `src/dz/` | Shared code: data access, inference of a trained InstanSeg model with TTA, post-processing (`post.py`), metrics, the classical threshold method. |
| `src/run_benchmark_v8.py` | Comparison of systems on annotation v2: single models, unions, votes, classical. Nested choice of post-processing; writes `results/benchmark_v8`, `results/benchmark_v10`. |
| `src/run_benchmark.py` | The same for the old annotation (v6/v7). |
| `src/pixel_metrics.py` | Pixel metrics (Precision, Recall, Dice, IoU, Accuracy) of the systems, recomputed from the saved cross-validated predictions with the same post-processing. Writes `results/pixel_metrics`. |
| `src/stack_report.py` | Stack report of the InstanSeg stage. Input is `.lsm` or TIFF; output is presence, 2D/3D zone count, areas, volume, and an "unreliable" flag for weakly stained stacks. |
| `src/run_infer.py`, `src/export_masks.py`, `src/seed_agreement.py`, `src/make_training_extras.py`, `src/export_cvat_preannotation.py`, `src/analysis/` | Inference, mask export, agreement between seeds, hard negatives and pseudo-labels, CVAT pre-annotation, audits and contact sheets. Most of these belong to the old annotation. |
| `notebooks/dz_eval.py` | The team's metric module: Hungarian matching, IoU thresholds, Dice. `../dead_zones_unet/dzseg/dz_eval.py` is its verbatim copy. |
| `notebooks/dead_zones_metrics.ipynb` | Metric report of the InstanSeg systems in the format of the autumn-2025 note. Public on Kaggle: `dmytrokoziuk/cryo6-dead-zones-metrics`. |
| `results/benchmark_v8/`, `results/benchmark_v10/` | `systems.csv` (metrics of all systems), `chosen.json`, `post_choices.json` (post-processing per fold), `low_dye_stacks.csv`. |
| `results/final_system/` | Settings of the final InstanSeg system (`final_system.json`) and the summary of its stack reports for 30 stacks. |
| `results/pixel_metrics/` | `pixel_metrics_v2.csv` (systems on annotation v2), `pixel_metrics_v2_slices.csv` (per section), `pixel_metrics_old.csv` (v6/v7 and the first U-Net control, old annotation). |

## Data and weights

These are not stored here:
- **Data.** It is in the public Kaggle datasets `dmytrokoziuk/cryo6-dead-zones` and `dmytrokoziuk/cryo6-dead-zones-labels-v2`; `python scripts/get_kaggle_data.py --instanseg` from the repository root puts them in place. The scripts expect them as `InstanSeg_training/kaggle_upload/cryo6_dead_zones.zip` and `.../cryo6_dead_zones_labels_v2.zip`. A few scripts also read the full dataset from `Data/Spheroids.zip` at the repository root.
- **Weights and raw predictions** of all runs, and the cross-validated predictions (`cv_predictions_*.npz`) that `pixel_metrics.py` reads. They stay in the outputs of the Kaggle kernel.

The InstanSeg weights used by the pipeline are `../Spheroids_processing/models/dead_zones_instanseg.pth`.

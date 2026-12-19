# dead_zones_unet: U-Net for necrotic (dead) zones

This folder trains and evaluates the U-Net that finds necrotic zones on every confocal section of a spheroid. The cell-count pipeline in `../Spheroids_processing` runs it as its dead-zone stage. In that pipeline it replaces the InstanSeg model of `link_zones_lsm.py`.

A dead zone, as defined by the team's annotation instruction, is a small compact dark "hole" among live (green) cells. Large dark regions (half of the spheroid and more) are imaging artefacts, not zones.

## How the model works

1. A U-Net with an ImageNet-pretrained ResNet-34 encoder predicts, for every pixel, the probability that it belongs to a dead zone.
   - Input: the annotators' composite, R = B = grey, G = max(green, grey).
   - Every section is resampled to 0.6 um/px first, so stacks of different magnification look alike to the network.
2. The map is cut at probability 0.5.
3. Connected regions of the cut become zones; zones smaller than 40 um^2 are dropped. The threshold and the minimum area are stored in `report/deploy_setting_single.json`.
4. Zone counts, areas in um^2 and the volume per stack follow. The volume is dz x the sum of the section areas (Cavalieri).

## Results

The numbers below come from 4-fold cross-validation on the 20 normally stained stacks, under the team's protocol.

| Task | U-Net (one network) | InstanSeg baseline (one model) |
| --- | --- | --- |
| Does a section have zones? Accuracy | 0.85 | 0.81 |
| Volume per stack vs annotation, Pearson r | 0.86 (probability sum) | 0.83 (masks) |
| Zone outlines, F1 at IoU 0.5 | 0.38 | 0.20 |

- The volume estimate from the probability sum (sum of p x pixel area) is better than the one from the masks. The masks give about 0.67 of the annotated volume.
- Full details: `report/preliminary_report.md` (Russian) and section 5 of the team's explanatory note (`report/note_uk/section5_uk.md`, Ukrainian).

## Use in the pipeline

The model used by the pipeline is `../Spheroids_processing/models/dead_zones_unet.pt` (49 MB). It is the fold-f1 network of `r34-comp-px06-fix-s7`.
- It was trained on 15 of the 20 good stacks, so its output on those stacks is in-sample.
- The 10 low-dye stacks (009, 010, 011, 012, 013, 017, 024, 026, 027, 028) were never used for training or evaluation. Its output there is unverified.

The stage is `../Spheroids_processing/src/dead_zones/unet_dead_zones.py`. It imports from this folder:
- `dzseg.infer.load_model` and `dzseg.infer.predict_prob`;
- `dzseg.report.apply_setting`.

It also reads `report/deploy_setting_single.json`. Keep these functions and that file compatible.

## Layout

| Path | Role |
| --- | --- |
| `dzseg/data.py` | `Data`: slices, annotation v2 masks, voxel sizes, input channels including z-neighbours (`green@-1`). Also `FOLDS`, `VAL`, `splits()`, percentile normalisation, resizing to the model pixel size. |
| `dzseg/model.py` | `UNet` over torchvision encoders: `ENCODERS` = resnet18/34/50, efficientnet_b0-b4. Optional full-resolution branch. |
| `dzseg/train.py` | One training job: `python -m dzseg.train job.json`. All job keys and their defaults are in `DEFAULTS`; unknown keys are rejected. |
| `dzseg/infer.py` | Whole-slice inference with up to 8x dihedral TTA. Saves and loads `probs_*.npz` (uint8 maps at the native 512 x 512 grid). Loads `model.pt`. |
| `dzseg/metrics.py` | Instance metrics without stardist (used for the epoch choice on Kaggle). `labels_from_prob()` turns a map into components, with a threshold or a (low, high) hysteresis pair. |
| `dzseg/run.py` | `run_all()`: many jobs as subprocesses, N per GPU, with a time cap. |
| `dzseg/evaluate.py` | Final metrics through `dz_eval`. Nested-CV choice of threshold plus post-processing. Needs stardist and fastremap. |
| `dzseg/dz_eval.py` | **Verbatim copy** of the team's metric module (Kaggle dataset `cryo6-dead-zones-report-code`). Never edit it: the comparability with the baseline depends on it. |
| `dzseg/report.py` | Final report of a system: CV metrics, the deployment setting, labels of all 402 slices, zones / area / volume per stack, overlays. |
| `dzseg/objfilter.py` | Experimental learned object filter. It equalled the rule-based post-processing, so it is not used. |
| `configs/eN.json` | Experiment definitions: systems x folds x seeds. `report_e3.json` defines the CPU report kernel. |
| `tools/build_kernel.py` | Turns an experiment JSON into `kaggle/<slug>/{<slug>.ipynb, kernel-metadata.json}`. The notebook embeds the package through `%%writefile` cells, so it is self-contained. |
| `tools/build_report.py` | Report JSON to a **CPU** Kaggle notebook that runs `report.full_report` on the outputs of training kernels. Uses no GPU quota. |
| `tools/smoke_test.py` | Local smoke test: 2 tiny jobs through `run_all`, then the evaluation code. |
| `tools/smoke_kernel.py` | Runs a generated notebook locally in smoke mode (`DZ_SMOKE=1`: 2 jobs, 1 epoch, 2 steps). |
| `tools/eval_run.py` | Evaluates downloaded runs on CPU; prints rows and appends them to `experiments/results.csv`. |
| `tools/report_run.py` | `report.full_report` for downloaded runs, locally on CPU. |
| `tools/eval_baseline.py` | Re-computes the team's InstanSeg baseline from its saved predictions. It reproduces the team's report exactly. |
| `tools/predict.py` | Applies one trained model (`*.pt` + a deploy setting JSON) to new data in the dataset layout (`images/`, `channels/green/`, `voxel_sizes.csv`). Writes masks, zones / area / volume per slice and per stack, and overlays. |
| `tools/task_metrics.py` | Metrics for the three course tasks: slice / stack classification with ROC-AUC, zone counts, area and volume agreement, instance and pixel metrics, recall by zone size. |
| `tools/predict_cv.py` | Re-predicts the cross-validated test slices of trained jobs with another TTA. |
| `tools/bench_infer.py` | Inference time per slice and for all 402 slices. |
| `tools/annotation_stats.py` | Annotation properties: per-annotator zone counts and sizes; sensitivity of IoU to 1-2 px boundary shifts. |
| `tools/min_zone_area.py` | Instance F1 when small zones are dropped. |
| `tools/smoothing_check.py` | Instance and pixel metrics when the probability map is smoothed before the threshold, and with 8-connected components (`experiments/smoothing_check.csv`). |
| `tools/report_figures.py` | Figures and tables of `report/`. |
| `tools/note_figures.py` | Ukrainian figures and tables for section 5 of the explanatory note (`report/note_uk/`). |
| `tools/note_section5_docx.py` | Builds a .docx of section 5 from `report/note_uk/section5_uk.md`, cloning the formatting of a .docx export of the note. |
| `kaggle/<slug>/` | Generated Kaggle kernels: `cryo6-dzseg-e1` ... `e4` (training experiments), `cryo6-dead-zones-unet-report` (CPU report, saves the model weights). Never edit them by hand: change `dzseg/` or the config and rebuild. |
| `experiments/` | `RESULTS.md` (experiment log with conclusions), `results.csv` (raw metric rows), `baseline_instanseg_v8_v9.csv`. |
| `report/` | Preliminary course report (`preliminary_report.md`, Russian), its figures and tables, `deploy_setting_single.json`. `note_uk/`: section 5 of the explanatory note (Ukrainian md, figures, tables). |

Not stored here:
- The data. It lives in public Kaggle datasets, listed below; `python ../scripts/get_kaggle_data.py` downloads them.
- The weights of all other trained models. They stay in the outputs of the Kaggle kernels.
- The generated masks and overlays of all 402 sections.

## Data (Kaggle datasets, public since 2026-12-18, owner `dmytrokoziuk`)

| Kaggle id | Content |
| --- | --- |
| dataset `cryo6-dead-zones` | `images/zst_XXX_YYY.tif` (composite), `channels/{green,grey}/`, `voxel_sizes.csv` (stack, dx_um, dy_um, dz_um) |
| dataset `cryo6-dead-zones-labels-v2` | `instances_dead_zones_v2.json` (annotation v2 in COCO), `slices_v2.csv` (slice, stack, z, annotator, n_zones, zone_area_um2, stack_quality = good / low_dye) |
| dataset `cryo6-dead-zones-models` | Team InstanSeg runs v7-v9: weights and saved cross-validation predictions (the baseline) |
| dataset `cryo6-dead-zones-report-code` | `dz_eval.py`, the team's metric code |

## Workflow of one experiment

Rule: **training runs on Kaggle only; locally run smoke tests and CPU evaluation only.** The Kaggle account is free.

Paths used below:
- `PY`: a Python with the packages of `requirements.txt`.
- `<kdata>`: a local copy of the Kaggle datasets, about 0.8 GB. Download it with `kaggle datasets download dmytrokoziuk/<id> -p <kdata>/<name> --unzip`. The code finds the folders at any depth.
- Never commit the Kaggle API token.

Steps:
1. Change `dzseg/` and/or write `configs/eN.json`. Every new option must be a key in `train.DEFAULTS`.
2. `PY tools/smoke_test.py --data <kdata> --work <tmp> [--px 0.6] [--set key=value ...]`. Takes 2-3 minutes.
3. `PY tools/build_kernel.py configs/eN.json`.
4. `PY tools/smoke_kernel.py kaggle/<slug>/<slug>.ipynb --data <kdata> --work <tmp>`. This checks the notebook itself before any GPU quota is spent.
5. `kaggle kernels push -p kaggle/<slug>`, then check with `kaggle kernels status <owner>/<slug>`.
6. `kaggle kernels output <owner>/<slug> -p <tmp>/<slug>`, then unzip `<slug>.zip`. It contains `out/<job>/{status.json, log.csv, train.log, probs_<set>.npz[, model.pt]}` and `experiment.json`.
7. `PY -W ignore tools/eval_run.py --data <kdata> --runs <unzipped>`.
8. Add the result and its conclusion to `experiments/RESULTS.md`.

Job conventions:
- Job names: `<system>__<fold>` for seed 42, otherwise `<system>-s<seed>__<fold>`.
- `save_ckpt: true` keeps `model.pt` (fp16 state dict plus config).
- `px` is the model pixel size in um/px.
- `inputs` are tokens: `composite`, `green`, `grey`, with an optional z offset such as `green@-1`.

Kaggle budget (free account):
- The GPU quota is about 30 h per week.
- At most 2 GPU sessions can exist at once (running or queued).
- Every kernel uses 2 x T4 with 2 jobs per GPU.
- Metrics are never computed in the GPU session. The kernel only saves probability maps; evaluation runs locally on CPU.

## Evaluation protocol (the team's; do not change it)

- Data: 20 stacks with normal staining, 282 sections, 374 zones. The 10 low-dye stacks are excluded.
- Folds (test stacks; VAL stacks in brackets), defined in `dzseg/data.py` and identical to `dz_eval.py`:
  - f1: 002, 008, 019, 020, 022 (003, 025)
  - f2: 001, 003, 016, 025, 029 (006, 018)
  - f3: 004, 006, 018, 021, 030 (007, 015)
  - f4: 005, 007, 014, 015, 023 (019, 020)
- Every good section is predicted by the one model that never saw its stack.
- Metric: zones and predictions are matched one-to-one (Hungarian) at IoU >= 0.5; TP, FP and FN are summed over all sections.
- Post-processing is chosen for each test fold on the other three folds (nested), never on the test fold itself.

## Gotchas

- `evaluate.py`, `report.py` and the pipeline stage import `dz_eval`, which needs stardist and fastremap.
- The OpenCV version changes the ground truth slightly: `dz_eval.rasterize` uses `cv2.fillPoly`, and different OpenCV builds rasterise the polygons up to 0.7% differently. Compare systems in the same environment.
- After changing `dzseg/`, rebuild the kernels. The notebooks embed the source as it was at build time.
- If you add a module to the package, add it to `MODULES` in `tools/build_kernel.py`.
- Annotators differ in style, and each annotated a different block of stacks. Check per-stack tables before trusting a gain.

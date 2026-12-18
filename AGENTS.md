# AGENTS.md — Cryobiology VI

Student project of NTU "KhPI" (autumn 2026). Input: confocal Z-stacks of cell spheroids (Zeiss LSM 510, `.lsm`;
channels green = live cells, red = dead nuclei, grey = transmitted light). Two tasks:

1. **Cell count** of a spheroid from the section areas and the cell size, with its spread (section 4 of the
   explanatory note).
2. **Necrotic (dead) zones**: are there any, how many, their area and volume (section 5).

The explanatory note itself (Ukrainian) is a Google Doc outside this repository. Each folder below has its own
README with details; read it before changing that folder.

## Layout

| Path | What it is | Status |
| --- | --- | --- |
| `Spheroids_processing/` | The pipeline: `.lsm` → channels and spheroid masks → volume and cell count → dead zones (U-Net) → reports, 3D | Main code. Run and test here. Guide in Ukrainian: `GUIDE.md` |
| `dead_zones_unet/` | U-Net for dead zones: training (Kaggle only), inference, metrics, report, section 5 figures | The model the pipeline uses |
| `dead_zones_instanseg/` | InstanSeg baseline that came before the U-Net: training notebook, benchmarks v8 / v10, pixel metrics | Baseline and history; the pipeline uses it only with `--deadzone-model instanseg` |
| `cell_count_theory/` | Theory of the cell-count estimate (Ukrainian) and its checks (Russian) | Documents only, no runnable code |
| `deadzone_linking/` | Standalone linking of 2D zones across slices | Older copy of `Spheroids_processing/src/dead_zones/standalone/`; do not edit |
| `scripts/` | `check.py` (all checks, the same as CI), `get_kaggle_data.py` (download of the data) | Repository tools |

## Setup and checks

- Python 3.11. `requirements.txt` pins exact versions; the tests also pass with older ones (checked with numpy 1.26,
  torch 2.7 CPU).
- Install: `python -m pip install -r Spheroids_processing/requirements.txt -r requirements-dev.txt` (without a GPU add
  `--extra-index-url https://download.pytorch.org/whl/cpu`).
- **All checks: `python scripts/check.py`** from the repository root; CI runs the same script. Steps can also run
  one at a time (`python scripts/check.py tests`):
  - `lint`: ruff with `ruff.toml` (syntax errors and undefined names only, notebooks skipped). Do not widen the rules
    in a PR that also changes code;
  - `hygiene`: nothing over 10 MB in the git index except the two pipeline models, no `.lsm`, no credential files;
  - `tests`: the unit tests of `Spheroids_processing`, under a minute on CPU, no data, GPU or network (they also load
    the two stored models and run the U-Net on a synthetic slice). Run them after any
    change in `Spheroids_processing/src/` or `dead_zones_unet/dzseg/` (the pipeline imports `dzseg`).
- **CI** (`.github/workflows/tests.yml`) runs it on every push and pull request, with the pinned requirements and the
  CPU build of torch. Keep it green. The job log needs admin rights on the repository, so `check.py` also writes the
  tail of a failed step into an error annotation, which anyone can read:
  `GET https://api.github.com/repos/johnkharkivskyi/Cryobiology-VI/check-runs/<job id>/annotations`.
- U-Net changes: also `python tools/smoke_test.py --data ../kaggle_data --work <tmp>` in `dead_zones_unet/` (needs the
  Kaggle data, 2–3 min). The full workflow of an experiment is in `dead_zones_unet/README.md`.
- **Training experiment on Kaggle:** follow `.claude/skills/kaggle-experiment/SKILL.md`, which gives the order of the
  steps, the stop points, the budget check and how to judge and log the result. Claude Code loads it as a skill; other
  agents can use it as a checklist.
- Full run on real data: `cd Spheroids_processing && python -m src.run_pipeline --start 1 --end 30`
  (`--deadzone-device cpu` without a GPU).

## Data and weights

- **The data are not in the repository.** 30 stacks `zst_001` … `zst_030`, 402 slices 512×512. They live in public
  Kaggle datasets of the account `dmytrokoziuk` (public since 2026-12-18; no account or token needed).
  **`python scripts/get_kaggle_data.py`** downloads the sections and annotation v2 into `kaggle_data/`
  (`--instanseg` also puts the zips where `dead_zones_instanseg` expects them, `--models` adds the InstanSeg runs
  v7–v9, `--list` describes the datasets).
- Raw `.lsm` stacks are not on Kaggle; the pipeline needs them in `Spheroids_processing/data/raw_data/`.
- Annotation v2 of dead zones: 386 zones on 124 slices of 23 stacks, three annotators, every slice reviewed (an empty
  label file means "no zones").
- The 10 low-dye stacks (009, 010, 011, 012, 013, 017, 024, 026, 027, 028) are excluded from training and evaluation.
  In the code the list lives only in `Spheroids_processing/src/stack_quality.py`; a test keeps the copies in the
  historical results and in this file consistent with it.
- Weights stored in git: `Spheroids_processing/models/dead_zones_unet.pt` (49 MB) and `dead_zones_instanseg.pth`
  (15 MB). All other weights stay in the outputs of the Kaggle kernels. Do not add more large binaries.
- Checkpoints are loaded with `torch.load(..., weights_only=True)`: save only tensors and plain Python types in them
  (convert numpy scalars with `float()`), or the pipeline will refuse to load them.
- **Training runs on Kaggle only** (free account, 2× T4). Locally: tests, smoke tests and CPU evaluation.

## Rules

- Do not change the evaluation protocol: the folds in `dead_zones_unet/dzseg/data.py` (`FOLDS`, `VAL`), matching at
  IoU ≥ 0.5 with TP / FP / FN summed over slices, nested choice of post-processing. All reported numbers depend on it.
- Never edit `dz_eval.py`. `dead_zones_unet/dzseg/dz_eval.py` and `dead_zones_instanseg/notebooks/dz_eval.py` are
  verbatim copies of the team's metric module and must stay identical (a test checks this).
- `dead_zones_unet/report/deploy_setting_single.json` (threshold 0.5, min area 40 µm²) is read by the pipeline.
  Change it only together with a new evaluation.
- Never edit `dead_zones_unet/kaggle/<slug>/` by hand: change `dzseg/` or `configs/` and rebuild with
  `tools/build_kernel.py`.
- Never commit data, generated results, Kaggle or Google tokens (`.gitignore` covers the usual places).
- Changes go through a branch and a pull request to `main`; the PR template lists the checks.
- Keep this file current: if a change moves folders, changes a command or adds a rule or a trap, update `AGENTS.md`
  in the same pull request.

## Conventions

- Slice names: `zst_XXX_YYY` (stack, slice from 001) in every file name and table.
- Units: µm. The voxel size differs between stacks (dx 0.59–2.49 µm, dz 8–13.75 µm): read it from the `.lsm`
  metadata or `voxel_size_zst_XXX.txt`, never hardcode it.
- Language: new code, comments and READMEs in English; pipeline log messages and the note in Ukrainian. Some earlier
  documents are in Ukrainian or Russian; the folder READMEs say which.
- A new experiment result goes into `dead_zones_unet/experiments/results.csv` and, with its conclusion, into
  `experiments/RESULTS.md`, including negative results.

## Where the reported numbers come from

| In the note | Source |
| --- | --- |
| Section 5: tables, figures, text | `dead_zones_unet/report/note_uk/` (`section5_uk.md`, `tables/`, `fig/`), built by `dead_zones_unet/tools/note_figures.py` |
| U-Net experiments (variants tried) | `dead_zones_unet/experiments/RESULTS.md`, `results.csv` |
| InstanSeg systems, pixel metrics | `dead_zones_instanseg/results/benchmark_v10/systems.csv`, `results/pixel_metrics/` |
| Section 4: theory and its corrections | `cell_count_theory/` |
| Section 4: counts per stack | output of `Spheroids_processing` (`data/results/`, not stored) |

## Known traps

- torch 2.16 removed `torch.jit` (`load`, `script`, `trace`). InstanSeg needs it for the cell-size model of
  `get_cell_size.py` and for the InstanSeg dead-zone model, so `requirements.txt` pins `torch<2.16`; a test fails
  with a clear message if `torch.jit.load` disappears. The U-Net itself works with 2.16.
- `link_zones_lsm.py` exists three times. The pipeline uses `Spheroids_processing/src/dead_zones/link_zones_lsm.py`;
  the copies in `src/dead_zones/standalone/` and `deadzone_linking/` are older (their READMEs say so).
- `dead_zones_instanseg/src/stack_report.py` votes over the four v10 InstanSeg models, which come from a Kaggle kernel
  output. `Spheroids_processing/models/dead_zones_instanseg.pth` is only one of them (`final_base_v1`).
- `dead_zones_unet/report/tables/` and `report/note_uk/tables/` partly hold the same files; the note uses `note_uk/`.
- The OpenCV version changes the rasterised ground truth (`cv2.fillPoly`) by up to 0.7% of pixels, and F1 by up to
  about 0.02. Compare systems only within one environment.
- `cell_count_theory/verification/*.md` cite scripts and paths of the authors' workspace (`task1_cell_count/…`,
  `scratchpad/…`). Those are not in this repository.

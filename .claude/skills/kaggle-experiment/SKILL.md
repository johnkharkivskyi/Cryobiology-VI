---
name: kaggle-experiment
description: Run one dead-zone U-Net training experiment on Kaggle end to end - change dzseg/ or write a config, smoke test locally, build and push the GPU kernel, wait, download the outputs, evaluate on CPU and log the result in experiments/RESULTS.md. Use whenever a new U-Net variant (loss, encoder, input, pixel size, schedule, augmentation, seeds) is to be trained or compared.
---

# One U-Net experiment on Kaggle

The commands and file formats are in `dead_zones_unet/README.md` ("Workflow of one experiment", "Kaggle budget",
"Evaluation protocol", "Gotchas"). Read those sections first. This skill adds the order, the stop points and the
lessons of the earlier runs. Run every command from `dead_zones_unet/` unless a path says otherwise.

Rule: **training runs on Kaggle only.** Locally: smoke tests and CPU evaluation.

## 0. Before you start

- Read `experiments/RESULTS.md` (the "Summary" and the experiment sections). Many variants were already tried and did
  not help: epoch choice on 2 VAL stacks, 200 epochs, 1.0 and 0.45 µm/px, EfficientNet-B3, pixel weights for small
  zones, Lovász loss, z-context, ensembles, TTA, hysteresis, smoothing the map. Do not repeat one without a new reason.
- Write down the hypothesis and the system it is compared with (normally `r34-comp-px06-fix`, F1 about 0.38).
- Data: `python ../scripts/get_kaggle_data.py` (from the repository root: `python scripts/get_kaggle_data.py`) puts
  the datasets into `kaggle_data/`; below `<kdata>` is that folder.
- Evaluation needs stardist and fastremap. Use the same environment as the rows you compare with: the OpenCV version
  alone moves F1 by up to about 0.02.

## 1. Change the code or write a config

- A config is `configs/eN.json` (format in the docstring of `tools/build_kernel.py`): `common` job keys, `systems`
  with their overrides, `folds`, `seeds`, `jobs_per_gpu` (2), `hard_cap_min`, `save_ckpt`.
- Every new job option must be a key of `train.DEFAULTS`; unknown keys are rejected.
- A new module of the package goes into `MODULES` in `tools/build_kernel.py`.
- Never touch the folds (`dzseg/data.py`), `dzseg/dz_eval.py` or `report/deploy_setting_single.json`.
- Use both T4: 2 jobs per GPU, so 4 jobs run at once. 4 folds × 1 system ≈ 30 min; plan the session around that.

## 2. Local smoke test — STOP if it fails

```bash
python tools/smoke_test.py --data <kdata> --work <tmp> --px 0.6 [--set key=value ...]
```

2–3 minutes. It must finish without errors and write probability maps. Then run `python ../scripts/check.py` from
`dead_zones_unet/` (unit tests of the pipeline, which imports `dzseg`).

## 3. Build the kernel and smoke it — STOP if it fails

```bash
python tools/build_kernel.py configs/eN.json
python tools/smoke_kernel.py kaggle/<slug>/<slug>.ipynb --data <kdata> --work <tmp>
```

The notebook embeds the package as it is at build time: rebuild after every change in `dzseg/`. Never edit
`kaggle/<slug>/` by hand.

## 4. Check the budget, then push — ask the user first

```bash
kaggle quota                                   # GPU hours left this week (about 30 h per week)
kaggle kernels list --mine                     # then `kaggle kernels status` of any recent GPU kernel
```

- At most 2 GPU sessions may exist at once, running or queued.
- Estimate the session length (jobs / 4 × about 30 min + setup). Tell the user the experiment, the number of jobs and
  the GPU hours it will take, and push only after they agree, unless they already approved this experiment.

```bash
kaggle kernels push -p kaggle/<slug> --accelerator NvidiaTeslaT4 -t <seconds>
```

`-t` is a safety cap a little above `hard_cap_min`, for example `(hard_cap_min + 20) × 60`.

## 5. Wait

- Poll `kaggle kernels status dmytrokoziuk/<slug>` every few minutes in a background loop with retries (the network
  can drop for minutes). End states: `COMPLETE`, `ERROR`, `CANCEL...`; also stop on a status that does not change for
  far longer than the cap.
- `kaggle kernels logs` may stay empty while the kernel runs; do not take silence for a hang.
- Metrics are never computed in the GPU session: the kernel only saves probability maps.

## 6. Download and evaluate on CPU

```bash
kaggle kernels output dmytrokoziuk/<slug> -p <tmp>/<slug>      # then unzip <slug>.zip
python -W ignore tools/eval_run.py --data <kdata> --runs <unzipped>
```

- Check `out/<job>/status.json` of every job first: a job that hit the time cap or failed gives a misleading row.
- `eval_run.py` appends the rows to `experiments/results.csv` (nested choice of threshold and post-processing).
- On `ERROR`, read `train.log` of the failed job, fix, and go back to step 2, not straight to a new push.

## 7. Judge the result honestly

- Seed noise of the base recipe is about ±0.01 F1 (3 seeds: 0.374 / 0.381 / 0.379). A gain smaller than about 0.02 is
  not a gain. Before claiming one, repeat the system with another seed (`"seeds": [7]` in the system).
- Look at the per-annotator and per-stack tables: annotators differ a lot (F1 0.54 / 0.15 / 0.32), and each annotated
  a different block of stacks.
- Compare with the base evaluated in the same environment, never with a number from another machine.

## 8. Log it — negative results too

- Add a section `### EN: <title> (<date>)` to `experiments/RESULTS.md`: hypothesis, what changed, the table of the
  rows, the conclusion. Update the "Summary" if the conclusion changes it.
- Commit the config, the code, `results.csv` and `RESULTS.md` in a branch; open a pull request.
- Changing the model the pipeline uses (`Spheroids_processing/models/dead_zones_unet.pt`, `deploy_setting_single.json`)
  is a separate decision of the team, not part of an experiment.

## What and why

## Checks

- [ ] `python scripts/check.py` passes (lint, hygiene, unit tests; CI runs the same)
- [ ] New experiment results, negative ones too, are in `dead_zones_unet/experiments/results.csv` and `RESULTS.md`
- [ ] No data, generated results, extra weights or tokens are committed
- [ ] The evaluation protocol (folds, `dz_eval.py`, `deploy_setting_single.json`) is unchanged, or the PR says why
- [ ] `AGENTS.md` and the folder README are updated if the layout, commands or rules changed

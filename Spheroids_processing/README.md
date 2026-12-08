# Spheroid image processing

## Project layout

- `run_pipeline.py` — main command-line pipeline.
- `preprocessing/` — LSM channel export and spheroid-mask creation.
- `cell_count/` — cell-size analysis, volume/count calculations, and summaries.
- `dead_zones/` — dead-zone segmentation/linking and retained standalone tools.
- `3d_reconstruction/` — optional 3D visualization.
- `main.ipynb`, `main_commented.ipynb` — examples for interactive use.
- `tests/` — focused automated tests.
- `docs/ИНСТРУКЦИЯ.md` — detailed usage instructions.

Microscopy inputs, intermediate images, model weights, and generated results are
local-only. Their folder structure is retained with `.gitkeep` files, while
their contents are excluded by `.gitignore`.

## Run

Install dependencies and run the complete pipeline from this directory:

```powershell
python -m pip install -r requirements.txt
python run_pipeline.py --start 1 --end 30
```

The dead-zone model checkpoint is expected at
`models_only_dead_zones_v10/final_base_v1/model_weights_best.pth`. Override its
location with `--deadzone-weights` when needed.

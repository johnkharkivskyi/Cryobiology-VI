# Spheroid image processing

## Project layout

- `src/run_pipeline.py` — main command-line pipeline.
- `src/preprocessing/` — LSM channel export and spheroid-mask creation.
- `src/cell_count/` — cell-size analysis, volume/count calculations, and summaries.
- `src/dead_zones/` — dead-zone segmentation/linking and retained standalone tools.
- `src/3d_reconstruction/` — optional 3D visualization.
- `data/raw_data/` — raw microscopy inputs.
- `data/processed_data/` — exported channels, masks, and voxel metadata.
- `data/models_only_dead_zones_v10/` — local model checkpoints.
- `data/results/` — generated reports, masks, and logs.
- `main.ipynb`, `main_commented.ipynb` — examples for interactive use.
- `tests/` — focused automated tests.
- `docs/ИНСТРУКЦИЯ.md` — detailed usage instructions.

Microscopy inputs, intermediate images, model weights, and generated results are
stored under `data/`. Their folder structure is retained with `.gitkeep` files,
while their contents are excluded by `.gitignore`.

## Run

From the project root, install dependencies and run the complete pipeline:

```powershell
python -m pip install -r requirements.txt
python -m src.run_pipeline --start 1 --end 30
```

The dead-zone model checkpoint is expected at
`data/models_only_dead_zones_v10/final_base_v1/model_weights_best.pth`. Override
its location with `--deadzone-weights` when needed.

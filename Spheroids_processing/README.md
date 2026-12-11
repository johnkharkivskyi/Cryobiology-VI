# Spheroid image processing

## Project layout

- `src/run_pipeline.py` — main command-line pipeline.
- `src/preprocessing/` — LSM channel export and spheroid-mask creation.
- `src/cell_count/` — cell-size analysis, volume/count calculations, and summaries.
- `src/dead_zones/` — dead-zone stage: `unet_dead_zones.py` (U-Net, the default) and `link_zones_lsm.py`
  (linking of zones across slices; the earlier InstanSeg model), plus retained standalone tools.
- `models/dead_zones_unet.pt` — weights of the dead-zone U-Net (49 MB, stored in the repository).
- `models/dead_zones_instanseg.pth` — weights of the earlier InstanSeg dead-zone model (15 MB, stored in the repository).
- `../dead_zones_unet/` — code of the U-Net: training on Kaggle, inference, metrics, report.
- `src/3d_reconstruction/` — optional 3D visualization.
- `data/raw_data/` — raw microscopy inputs.
- `data/processed_data/` — exported channels, masks, and voxel metadata.
- `data/results/` — generated reports, masks, and logs.
- `main.ipynb`, `main_commented.ipynb` — examples for interactive use.
- `tests/` — focused automated tests.
- `docs/ИНСТРУКЦИЯ.md` — detailed usage instructions.

Microscopy inputs, intermediate images, local model weights, and generated results are
stored under `data/`. Their folder structure is retained with `.gitkeep` files,
while their contents are excluded by `.gitignore`.

## Run

From the project root, install dependencies and run the complete pipeline:

```powershell
python -m pip install -r requirements.txt
python -m src.run_pipeline --start 1 --end 30
```

Dead zones are found by the U-Net of `../dead_zones_unet` with the weights
`models/dead_zones_unet.pt`, which are part of the repository. Its results go to
`data/results/deadzones/unet/zst_<id>/` (binary masks for `count_cells.py`, numbered zone
masks, per-slice and per-zone tables, an image of every slice, a summary).
Use `--deadzone-device cpu` to run it on the CPU.

The earlier InstanSeg model is still available with `--deadzone-model instanseg`; its
checkpoint `models/dead_zones_instanseg.pth` is stored in the repository.
Its results go to a separate folder, `data/results/deadzones/instanseg/zst_<id>/`.
Override the weights of either model with `--deadzone-weights`.

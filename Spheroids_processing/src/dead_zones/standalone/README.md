# 3D Spheroid Dead-Zone Linking & Quantification

> **Older copy, do not edit.** The pipeline uses `Spheroids_processing/src/dead_zones/link_zones_lsm.py`. This folder and `deadzone_linking/` are earlier standalone versions of the same zone-linking code; change the pipeline copy instead.

Tools for 3D reconstruction, graph-based slice linking, and volumetric quantification of necrotic/dead zones in 3D spheroid `.lsm` z-stacks.

## Repository Structure

```text
spheroid-deadzones-3d/
├── pipeline/
│   └── link_zones_lsm.py      # Full pipeline: .lsm -> InstanSeg 2D segmentation -> 3D linking -> CSV & overlays
├── linking_logic/
│   └── link_zones_masks.py    # Standalone 3D linking: .lsm + pre-made masks/labels -> 3D linking -> CSV & overlays
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
pip install -r src/dead_zones/standalone/requirements.txt
```

> If you only need `linking_logic/link_zones_masks.py` (without neural network inference), `numpy`, `opencv-python`, `tifffile`, and `scipy` are sufficient.

---

## 1. Standalone 3D Linking (`linking_logic/link_zones_masks.py`)

Use this script when you already have 2D dead-zone annotations (either YOLO polygon `.txt` files or 2D instance/binary mask images `.tif`/`.png`) alongside `.lsm` z-stacks.

- Reads physical voxel dimensions `(VoxelSizeX, VoxelSizeY, VoxelSizeZ)` directly from `.lsm` metadata.
- Links 2D dead zones across z-slices using an overlap connectivity graph (with configurable `max_gap`) and Disjoint Set Union (DSU).
- Estimates total spheroid/cell volume from the `.lsm` fluorescence channels to compute each dead zone's `% of cell volume`.
- Skips stacks with 0 dead zones.

```bash
# Run on all .lsm stacks
python src/dead_zones/standalone/linking_logic/link_zones_masks.py --lsm path/to/lsm --masks path/to/masks_or_yolo_labels --out data/results

# Run on a specific stack
python src/dead_zones/standalone/linking_logic/link_zones_masks.py --lsm path/to/lsm --masks path/to/masks_or_yolo_labels --files 1
```

---

## 2. Full InstanSeg Pipeline (`pipeline/link_zones_lsm.py`)

Runs per-slice 2D dead-zone segmentation using a trained **InstanSeg** (`InstanSeg_UNet`) checkpoint on a 3-channel composite `[brightfield, max(green, brightfield), brightfield]`, then applies the same 3D graph linking and quantification.

```bash
# Run on all .lsm stacks
python src/dead_zones/standalone/pipeline/link_zones_lsm.py --lsm path/to/lsm --weights models/dead_zones_instanseg.pth --out data/results_lsm

# Run on a specific stack
python src/dead_zones/standalone/pipeline/link_zones_lsm.py --files 1
```

---

## Outputs

For every stack that contains dead zones:
- `<out_dir>/<stack>/overlays/slice_XXX.png` — per-slice overlays with zone IDs and contours
- `<out_dir>/<stack>/montage.png` — grid montage of all active slices
- `<out_dir>/<stack>/zones.csv` — per-zone volume ($\mu\text{m}^3$), `% of cell volume`, slice count, and a `TOTAL` row
- `<out_dir>/summary.csv` — summary across all stacks (`stack`, `n_deadzones`, `total_deadzone_volume_um3`, `deadzone_percent_of_cell`)

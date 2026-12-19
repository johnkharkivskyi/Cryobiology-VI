# Cryobiology VI: cell count and necrotic zones in spheroids

Курсовий проєкт «Кріобіологія VI» (НТУ «ХПІ», осінь 2026): оцінка кількості клітин і пошук некротичних зон
у Z-стеках клітинних сфероїдів.

The input is confocal Z-stacks of cell spheroids taken on a Zeiss LSM 510 (`.lsm`). The green channel shows live
cells, the red channel dead nuclei, and the grey channel transmitted light. The project has two tasks:

1. **Cell count.** It estimates the number of cells in a spheroid and its spread from the section areas and the cell
   size. The theory is in `cell_count_theory/`, the code in `Spheroids_processing/src/cell_count/`.
2. **Necrotic (dead) zones.** A U-Net finds small dark zones among live cells on every section. For each stack it
   reports whether there are zones, how many, their area and their volume.

## Results for dead zones

4-fold cross-validation by stacks: 20 normally stained stacks, 282 sections, 374 annotated zones.

| | InstanSeg (baseline) | U-Net |
| --- | --- | --- |
| Zones, F1 at IoU ≥ 0.5 | 0.20 | 0.38 |
| Pixels, Dice | 0.32 | 0.49 |
| Does a section have zones? Accuracy | 0.81 | 0.85 |

The details and every variant tried are in `dead_zones_unet/README.md` and `dead_zones_unet/experiments/RESULTS.md`.

## Layout

| Folder | Content |
| --- | --- |
| `Spheroids_processing/` | The pipeline: `.lsm` → spheroid masks → volume and cell count → dead zones → reports, 3D view. Guide in Ukrainian: `GUIDE.md` |
| `dead_zones_unet/` | The dead-zone U-Net: training on Kaggle, inference, metrics, report |
| `dead_zones_instanseg/` | The InstanSeg baseline that came before the U-Net |
| `cell_count_theory/` | Theory of the cell-count estimate and its checks |
| `deadzone_linking/` | An older standalone copy of the zone-linking code |

## Quick start

```bash
python -m pip install -r Spheroids_processing/requirements.txt -r requirements-dev.txt   # Python 3.11
python scripts/check.py              # lint, repository hygiene, unit tests (under a minute, no data needed)
python scripts/get_kaggle_data.py    # sections and annotation from the public Kaggle datasets (no account needed)
cd Spheroids_processing && python -m src.run_pipeline --start 1 --end 30   # needs the .lsm stacks in data/raw_data/
```

The data are not in the repository. They live in public Kaggle datasets of the account `dmytrokoziuk`.
The two dead-zone models used by the pipeline are in `Spheroids_processing/models/`.

## Contributing

Work in a branch and open a pull request to `main`. CI runs the unit tests and a minimal lint on every push.
Coding agents (and people) should read [AGENTS.md](AGENTS.md) first: it lists the commands, the rules that keep the
reported metrics comparable, and the known traps.

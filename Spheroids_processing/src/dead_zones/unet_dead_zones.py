"""Find necrotic (dead) zones on every Z-slice of a stack with the U-Net of `../dead_zones_unet` (one network).

The model, its inference and its post-processing are imported from the package `dzseg` of `../dead_zones_unet`, so
the result is the same as the system evaluated there (`../dead_zones_unet/report/preliminary_report.md`):
    - a ResNet-34 U-Net;
    - input = the annotators' composite (R = B = grey, G = max(green, grey)) resampled to 0.6 um/px;
    - probability threshold and a minimum zone area from `report/deploy_setting_single.json`.
Zones of neighbouring slices are linked into 3D zones by `link_zones_graph` of `link_zones_lsm.py`, with its CONFIG.

Run from the Spheroids_processing folder, after file_prep and get_masks:
    python -m src.dead_zones.unet_dead_zones --id 001

Input:
    data/processed_data/green/zst_<id>_<z>.tif      green channel (in G of an RGB image)
    data/processed_data/combined/zst_<id>_<z>.tif   max(green, red, grey); its B channel is the grey channel
    data/processed_data/voxel_size_zst_<id>.txt     x, y, z in um
    data/processed_data/masks/zst_<id>_<z>.tif      spheroid mask (optional: only for the outline, the spheroid area
                                                    and the zone share of it; filled as in count_cells.py)

Output, in --out/zst_<id>/ (default data/results/deadzones/unet/zst_<id>/; the InstanSeg stage writes to
data/results/deadzones/instanseg/):
    masks/zst_<id>_<z>.tif    binary dead-zone mask (0 / 255) of every slice, the input of count_cells --deadzone-masks
                              (same format as link_zones_lsm.py)
    labels/zst_<id>_<z>.tif   uint16 zone numbers (0 = background, 1..n = zone number on the slice)
    slices/zst_<id>_<z>.jpg   every slice: composite and probability map with the spheroid outline and the numbered
                              zone outlines, slice and zone figures (dead_zone_figures.py)
    slices.csv                per slice: zones, area from the masks, area from the probability sum, maximum
                              probability, spheroid area, zone area as % of the spheroid
    zones.csv                 per zone: slice, zone number, 3D zone, area, equivalent diameter, mean / max probability,
                              centroid, share inside the spheroid outline
    summary.txt               per stack: zones 2D / 3D, slices with a zone, total area and volume, zone share of the
                              spheroid
Slice images of an earlier run that this run does not draw again (all of them with --no_images) are deleted first
(remove_stale_images), so no image of another run stays next to this run's masks and tables.

Volume = dz x sum of the slice areas (Cavalieri). The probability-sum estimate (sum of p x pixel area, no threshold)
agreed better with the annotated volume in cross-validation than the masks did (Pearson 0.86 vs 0.79 over 20 stacks;
the masks give about 0.67 of the annotated volume), so it is reported next to the mask-based one.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cell_count.count_cells import get_mask_properties  # noqa: E402
from src.dead_zones.dead_zone_figures import SliceInfo, ZoneRow, save_slice_figure  # noqa: E402
from src.dead_zones.link_zones_lsm import CONFIG as LINK_CONFIG  # noqa: E402
from src.dead_zones.link_zones_lsm import link_zones_graph  # noqa: E402
from src.project_paths import PROCESSED_DATA_DIR, RESULTS_DIR, UNET_CODE_DIR, UNET_WEIGHTS_PATH  # noqa: E402

# Stacks with too little dye: excluded from the evaluation of the model, so its output there is unverified.
LOW_DYE_STACKS = {"009", "010", "011", "012", "013", "017", "024", "026", "027", "028"}
MAX_GAP = int(LINK_CONFIG.get("max_gap", 1))
MIN_OVERLAP_PX = int(LINK_CONFIG.get("min_overlap_px", 1))
MIN_OVERLAP_FRAC = float(LINK_CONFIG.get("min_overlap_frac", 0.0))


def link_rule_text() -> str:
    """How 3D zones are formed, from the linking CONFIG of link_zones_lsm.py."""
    later = " or ".join(f"z+{d}" for d in range(1, MAX_GAP + 2))
    frac = f" and ≥ {100 * MIN_OVERLAP_FRAC:g}% of the smaller zone" if MIN_OVERLAP_FRAC > 0 else ""
    return f"overlap ≥ {MIN_OVERLAP_PX} px{frac} with a zone on slice {later} (link_zones_graph)"


def link_rule_text_uk() -> str:
    """The same rule in Ukrainian, for the log."""
    later = " або ".join(f"z+{d}" for d in range(1, MAX_GAP + 2))
    frac = f" і ≥ {100 * MIN_OVERLAP_FRAC:g}% меншої зони" if MIN_OVERLAP_FRAC > 0 else ""
    return f"перекриття ≥ {MIN_OVERLAP_PX} пікс.{frac} із зоною на зрізі {later}"


def read_voxel_size(meta_dir: Path, stack_id: str) -> tuple[float, float, float]:
    path = meta_dir / f"voxel_size_zst_{stack_id}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Не знайдено файл розмірів вокселя: {path}")
    values = [float(line) for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    if len(values) < 3 or any(not np.isfinite(v) or v <= 0 for v in values[:3]):
        raise ValueError(f"У {path} очікуються додатні розміри вокселя x, y і z")
    return values[0], values[1], values[2]


class StackData:
    """The part of the dzseg.data.Data interface that inference and post-processing use, over the processed_data/
    folders of this pipeline (one stack)."""

    def __init__(self, green_dir: Path, combined_dir: Path, meta_dir: Path, stack_id: str):
        self.green_dir, self.combined_dir = Path(green_dir), Path(combined_dir)
        self.stack = f"zst_{stack_id}"
        self.stems = sorted((p.stem for p in self.green_dir.glob(f"{self.stack}_*.tif")),
                            key=lambda s: int(s.rsplit("_", 1)[1]))
        if not self.stems:
            raise FileNotFoundError(f"Немає зрізів зеленого каналу стека {stack_id} у {self.green_dir}")
        missing = [s for s in self.stems if not (self.combined_dir / f"{s}.tif").is_file()]
        if missing:
            raise FileNotFoundError(f"У {self.combined_dir} немає композитних зрізів для: {', '.join(missing[:5])}")
        self.vox = read_voxel_size(Path(meta_dir), stack_id)
        self._cache = {}

    # geometry (the stack argument is ignored: one stack only)
    def dx(self, stack=None):
        return self.vox[0]

    def dz(self, stack=None):
        return self.vox[2]

    def px_area(self, stack=None):
        return self.vox[0] * self.vox[1]

    def _read(self, folder: Path, stem: str) -> np.ndarray:
        key = (folder, stem)
        if key not in self._cache:
            img = tifffile.imread(folder / f"{stem}.tif")
            if img.ndim != 3 or img.shape[-1] < 3 or img.dtype != np.uint8:
                raise ValueError(f"Очікується 8-бітний RGB-зріз із file_prep.py: {folder / stem}.tif, "
                                 f"отримано {img.dtype} {img.shape}")
            self._cache[key] = img
        return self._cache[key]

    def channel(self, stem: str, name: str) -> np.ndarray:
        """'green' / 'grey' (HxW uint8) or 'composite' (HxWx3 uint8: R = B = grey, G = max(green, grey))."""
        if name == "green":
            return np.ascontiguousarray(self._read(self.green_dir, stem)[..., 1])
        if name == "grey":
            # combined = max(green_rgb, red_rgb, grey_rgb): its blue channel holds only the grey channel
            return np.ascontiguousarray(self._read(self.combined_dir, stem)[..., 2])
        if name == "composite":
            grey, green = self.channel(stem, "grey"), self.channel(stem, "green")
            return np.stack([grey, np.maximum(green, grey), grey], -1)
        raise ValueError(f"Невідомий канал {name!r}")

    def neighbour(self, stem: str, dz: int) -> str:
        i = self.stems.index(stem)
        return self.stems[min(max(i + dz, 0), len(self.stems) - 1)]

    def input(self, stem: str, spec) -> np.ndarray:
        """Network input HxWxC uint8 for the model's input tokens ('composite', 'green@-1', ...)."""
        chans = []
        for tok in spec:
            name, _, off = tok.partition("@")
            a = self.channel(self.neighbour(stem, int(off)) if off else stem, name)
            chans += [a[..., i] for i in range(a.shape[-1])] if a.ndim == 3 else [a]
        return np.ascontiguousarray(np.stack(chans, -1))


def zone_ids_3d(labels: list[np.ndarray], slice_numbers: list[int]) -> dict[tuple[int, int], int]:
    """(slice index in `labels`, zone number) -> number of its 3D zone, from link_zones_graph of link_zones_lsm.py
    (3D zones numbered 1..K by first slice, then by total area)."""
    res = link_zones_graph(labels, slice_numbers, MAX_GAP, MIN_OVERLAP_PX, MIN_OVERLAP_FRAC)
    nodes = res["nodes"]
    return {(nodes[m].z, nodes[m].label_in_slice): obj
            for obj, members in enumerate(res["components"], start=1) for m in members}


def remove_stale_images(out_dir: Path, written_stems: set[str]) -> list[Path]:
    """Delete the slice images (slices/*.jpg) of an earlier run that this run does not write again; return them.

    written_stems: the slices this run draws (none with --no_images), so no image of another run stays next to
    this run's masks and tables.
    """
    old = [p for p in sorted((out_dir / "slices").glob("*.jpg")) if p.stem not in written_stems]
    for p in old:
        p.unlink()
    return old


def read_spheroid(masks_dir: Path | None, stem: str, shape: tuple[int, int]) -> np.ndarray | None:
    """Filled spheroid outline of get_masks.py (filled as count_cells.py does), or None if there is no mask."""
    if masks_dir is None:
        return None
    path = Path(masks_dir) / f"{stem}.tif"
    if not path.is_file():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Маска сфероїда {path} не читається або має розмір не {shape[1]} x {shape[0]} пікс.")
    filled, _ = get_mask_properties(mask)
    return filled > 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find necrotic zones on every slice of a stack with the U-Net.")
    parser.add_argument("--id", type=str, required=True, help="Z-stack ID (e.g. 001).")
    parser.add_argument("--green_dir", type=Path, default=PROCESSED_DATA_DIR / "green")
    parser.add_argument("--combined_dir", type=Path, default=PROCESSED_DATA_DIR / "combined")
    parser.add_argument("--meta_dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--masks_dir", type=Path, default=PROCESSED_DATA_DIR / "masks",
                        help="Spheroid masks of get_masks.py (for the outline and the zone share of the spheroid).")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "deadzones" / "unet",
                        help="Results folder; the stack goes to <out>/zst_<id>/.")
    parser.add_argument("--model", type=Path, default=UNET_WEIGHTS_PATH, help="Model file (*.pt) of dead_zones_unet.")
    parser.add_argument("--dz_root", type=Path, default=UNET_CODE_DIR, help="Folder of the dead_zones_unet code.")
    parser.add_argument("--setting", type=Path, default=None,
                        help="Threshold + post-processing JSON (default: <dz_root>/report/deploy_setting_single.json).")
    parser.add_argument("--tta", type=int, default=1,
                        help="Dihedral test-time augmentation (1 = off; 8 is slower and not more accurate).")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available).")
    parser.add_argument("--no_images", action="store_true", help="Do not save the per-slice images (slices/).")
    args = parser.parse_args(argv)

    if not (args.dz_root / "dzseg" / "infer.py").is_file():
        raise FileNotFoundError(f"Не знайдено код dead_zones_unet у {args.dz_root} (очікується dzseg/infer.py); "
                                "вкажіть --dz_root.")
    if not args.model.is_file():
        raise FileNotFoundError(f"Не знайдено файл моделі: {args.model}; вкажіть --model.")
    setting_path = args.setting or args.dz_root / "report" / "deploy_setting_single.json"
    setting = json.loads(Path(setting_path).read_text(encoding="utf-8"))
    setting = setting.get("setting", setting)

    sys.path.insert(0, str(args.dz_root.resolve()))
    import torch  # noqa: E402
    from dzseg import infer as I  # noqa: E402
    from dzseg import report as R  # noqa: E402

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = StackData(args.green_dir, args.combined_dir, args.meta_dir, args.id)
    net, cfg = I.load_model(args.model, device)
    print(f"Стек {args.id}, зрізів: {len(data.stems)}, воксель {data.vox[0]:.3f} x {data.vox[1]:.3f} x "
          f"{data.vox[2]:.3f} мкм")
    print(f"Модель: {args.model.name} (U-Net {cfg.get('encoder', '?')}, вхід {'+'.join(cfg['inputs'])} при "
          f"{cfg['px']} мкм/пікс., TTA {args.tta}, {device}); зони: ймовірність ≥ {setting['thresh']}, "
          f"площа ≥ {setting.get('min_area')} мкм²")

    probs = {}
    with torch.no_grad():
        for s in data.stems:
            probs[s] = I.predict_prob(net, data.input(s, cfg["inputs"]), data.dx(), cfg, args.tta, device)
    del net
    labels = R.apply_setting(probs, data, setting)

    out_dir = args.out / data.stack
    masks_dir, labels_dir, images_dir = out_dir / "masks", out_dir / "labels", out_dir / "slices"
    for d in (masks_dir, labels_dir) + (() if args.no_images else (images_dir,)):
        d.mkdir(parents=True, exist_ok=True)
    stale = remove_stale_images(out_dir, set() if args.no_images else set(data.stems))
    if stale:
        print(f"Видалено зображень зрізів попереднього запуску (slices/): {len(stale)}")
    zones_csv = out_dir / "zones.csv"
    slice_numbers = [int(s.rsplit("_", 1)[1]) for s in data.stems]
    ids3d = zone_ids_3d([labels[s] for s in data.stems], slice_numbers)
    n_3d = len(set(ids3d.values()))
    link_rule = link_rule_text()
    low_dye = args.id in LOW_DYE_STACKS
    model_text = f"U-Net ({cfg.get('encoder', '?')}), one network, TTA {args.tta}"
    px_area = data.px_area()
    rows, objects, no_spheroid = [], [], []
    t_images = 0.0
    for i, s in enumerate(data.stems):
        lab, prob = labels[s], probs[s]
        z = slice_numbers[i]
        sph = read_spheroid(args.masks_dir, s, lab.shape)
        if sph is None:
            no_spheroid.append(s)
        sph_area = float(sph.sum() * px_area) if sph is not None else None
        zone_rows = []
        for k in (int(v) for v in np.unique(lab[lab > 0])):
            m = lab == k
            area = float(m.sum() * px_area)
            ys, xs = np.nonzero(m)
            zone_rows.append(ZoneRow(k, area, 2 * math.sqrt(area / math.pi), float(prob[m].mean()), ids3d[(i, k)]))
            objects.append(dict(slice=z, zone=k, zone_3d=ids3d[(i, k)], area_um2=round(area, 2),
                                diameter_um=round(2 * math.sqrt(area / math.pi), 2),
                                mean_probability=round(float(prob[m].mean()), 3),
                                max_probability=round(float(prob[m].max()), 3),
                                x_px=round(float(xs.mean()), 1), y_px=round(float(ys.mean()), 1),
                                in_spheroid_pct=round(100 * float((m & sph).sum()) / m.sum(), 1)
                                if sph is not None else np.nan))
        n = len(zone_rows)
        area_um2 = float((lab > 0).sum() * px_area)
        soft_um2 = float(prob.sum() * px_area)
        tifffile.imwrite(masks_dir / f"{s}.tif", (lab > 0).astype(np.uint8) * 255)
        tifffile.imwrite(labels_dir / f"{s}.tif", lab.astype(np.uint16), compression="zlib")
        if not args.no_images:
            t0 = time.perf_counter()
            info = SliceInfo(stack=data.stack, z_index=z, n_slices=len(data.stems), z_um=i * data.dz(),
                             dx_um=data.dx(), spheroid_area_um2=sph_area, zone_area_um2=area_um2,
                             soft_area_um2=soft_um2, max_prob=float(prob.max()), thresh=float(setting["thresh"]),
                             min_area_um2=setting.get("min_area"), model_text=model_text, zones=zone_rows,
                             objects_csv=zones_csv.name,
                             warning="Low-dye stack: never used to evaluate the model, the result is unverified."
                             if low_dye else "", link_rule=link_rule)
            save_slice_figure(images_dir / f"{s}.jpg", data.channel(s, "composite"), prob, lab, sph, info)
            t_images += time.perf_counter() - t0
        rows.append(dict(slice=z, zones=n,
                         area_um2=round(area_um2, 2),
                         soft_area_um2=round(soft_um2, 2),
                         max_probability=round(float(prob.max()), 3),
                         spheroid_area_um2=round(sph_area, 1) if sph_area is not None else np.nan,
                         zone_pct_of_spheroid=round(100 * area_um2 / sph_area, 2) if sph_area else np.nan))
    print(f"Зон за зрізами {slice_numbers[0]:03d}..{slice_numbers[-1]:03d}: {' '.join(str(r['zones']) for r in rows)}")
    per_slice = pd.DataFrame(rows)
    csv_path = out_dir / "slices.csv"
    per_slice.to_csv(csv_path, index=False)
    pd.DataFrame(objects, columns=["slice", "zone", "zone_3d", "area_um2", "diameter_um", "mean_probability",
                                   "max_probability", "x_px", "y_px", "in_spheroid_pct"]).to_csv(zones_csv,
                                                                                                 index=False)

    area, soft = float(per_slice.area_um2.sum()), float(per_slice.soft_area_um2.sum())
    if no_spheroid:
        share = (f"Spheroid masks missing for {len(no_spheroid)} of {len(data.stems)} slices in {args.masks_dir} "
                 "(run get_masks first or pass --masks_dir): the zone share of the spheroid is not computed.")
        share_short = "частку від сфероїда не обчислено (немає масок сфероїда)"
        share_uk = (f"Немає масок сфероїда для {len(no_spheroid)} із {len(data.stems)} зрізів у {args.masks_dir} "
                    "(спершу запустіть get_masks або вкажіть --masks_dir): частку зон від сфероїда не обчислено.")
    else:
        sph_total = float(per_slice.spheroid_area_um2.sum())
        share = (f"Dead-zone share of the spheroid (sum of zone areas / sum of spheroid outline areas): masks "
                 f"{100 * area / sph_total:.2f}%, probability sum {100 * soft / sph_total:.2f}%")
        share_short = f"{100 * soft / sph_total:.2f}% / {100 * area / sph_total:.2f}% об'єму сфероїда"
    lines = [
        f"Dataset: {args.id}",
        f"Model: {args.model.name} (dead_zones_unet U-Net, one network), TTA {args.tta}",
        "Post-processing: probability >= {thresh}, zones >= {min_area} um^2, 3D consistency {z3d}".format(
            thresh=setting["thresh"], min_area=setting.get("min_area"), z3d="on" if setting.get("z3d") else "off"),
        f"Slices: {len(data.stems)}; slices with a dead zone: {int((per_slice.zones > 0).sum())}",
        f"Dead zones on slices (2D): {int(per_slice.zones.sum())}",
        f"Dead zones linked across slices (3D): {n_3d} ({link_rule})",
        f"Total zone area, masks: {area:.1f} um^2",
        f"Dead-zone volume, masks (dz x sum of areas): {area * data.dz():.1f} um^3",
        f"Total zone area, probability sum: {soft:.1f} um^2",
        f"Dead-zone volume, probability sum: {soft * data.dz():.1f} um^3",
        share,
        "Note: the probability-sum volume is the recommended volume estimate; the masks under-estimate the "
        "annotated volume (about 0.67 of it in cross-validation).",
        "Cross-validated quality (20 stacks, ../dead_zones_unet/report/preliminary_report.md): slice has zones "
        "or not - accuracy 0.85; per-stack volume vs annotation - Pearson r 0.86; zone outlines - F1 0.38 at IoU 0.5.",
    ]
    if low_dye:
        lines.append("WARNING: low-dye stack. It was excluded from the evaluation of the model; check the slice images.")
    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Мертвих зон: {int(per_slice.zones.sum())} на {int((per_slice.zones > 0).sum())} із {len(data.stems)} "
          f"зрізів; тривимірних зон: {n_3d} ({link_rule_text_uk()})")
    print(f"Об'єм мертвих зон: {soft * data.dz():.1f} мкм³ за сумою ймовірностей (рекомендовано), "
          f"{area * data.dz():.1f} мкм³ за масками; {share_short}")
    if no_spheroid:
        print(share_uk)
    if low_dye:
        print("УВАГА: стек зі слабким забарвленням. Його не використовували для оцінювання моделі; "
              "перевірте зображення зрізів.")
    images = "" if args.no_images else f"slices/ (зображень: {len(data.stems)}, {t_images:.1f} с), "
    print(f"Результати: {out_dir} (masks/, labels/, {images}slices.csv, zones.csv, summary.txt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

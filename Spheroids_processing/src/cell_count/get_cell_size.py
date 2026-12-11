"""Segment a Z-stack once, saving both profile areas and a robust mean area."""
import argparse
import csv
import gc
from pathlib import Path

import cv2
import numpy as np
from scipy import stats
from instanseg import InstanSeg

from src.project_paths import PROCESSED_DATA_DIR, RESULTS_DIR


def extract_object_areas(labeled_output: np.ndarray) -> np.ndarray:
    """Return foreground component areas in pixels, excluding small objects."""
    labels_image = np.squeeze(np.asarray(labeled_output)).astype(np.int32, copy=False)
    if labels_image.ndim != 2:
        raise ValueError(
            f"Вихід InstanSeg для клітин має зводитися до 2D-зображення з мітками; "
            f"отримано форму {np.asarray(labeled_output).shape}."
        )

    labels, counts = np.unique(labels_image, return_counts=True)
    areas_px = counts[labels != 0]
    return areas_px[areas_px > 10]


def estimate_expected_cell_area(
    areas_um2: np.ndarray, sigma_multiplier: float = 1.5
) -> float:
    """Estimate mean profile area after robust KDE/MAD outlier filtering."""
    data = np.asarray(areas_um2, dtype=float)
    if data.ndim != 1 or len(data) < 10:
        raise ValueError("Потрібно щонайменше 10 виявлених профілів клітин.")
    if not np.isfinite(data).all() or np.any(data <= 0):
        raise ValueError("Площі профілів мають бути скінченними й додатними.")
    if not np.isfinite(sigma_multiplier) or sigma_multiplier <= 0:
        raise ValueError("Множник сигми має бути скінченним і додатним.")

    if np.ptp(data) == 0:
        return float(data[0])

    grid = np.linspace(
        np.percentile(data, 0.5),
        np.percentile(data, 99.5),
        1000,
    )
    try:
        mode_area = float(grid[np.argmax(stats.gaussian_kde(data)(grid))])
    except (np.linalg.LinAlgError, ValueError):
        mode_area = float(np.median(data))

    sigma_robust = 1.4826 * np.median(np.abs(data - mode_area))
    if sigma_robust == 0:
        return mode_area
    inlier_areas = data[
        (data >= mode_area - sigma_multiplier * sigma_robust)
        & (data <= mode_area + sigma_multiplier * sigma_robust)
    ]
    return float(inlier_areas.mean()) if len(inlier_areas) else mode_area


def read_pixel_area(metadata_dir: Path, dataset_id: str) -> float:
    voxel_file = metadata_dir / f"voxel_size_zst_{dataset_id}.txt"
    if not voxel_file.is_file():
        raise FileNotFoundError(f"Не знайдено файл розмірів вокселя: {voxel_file}")
    values = [
        float(line.strip())
        for line in voxel_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(values) < 2 or any(
        not np.isfinite(value) or value <= 0 for value in values[:2]
    ):
        raise ValueError(f"У {voxel_file} очікуються додатні розміри вокселя x і y")
    return values[0] * values[1]


def get_expected_cell_area(
    img_dir_path: str | Path,
    meta_dir_path: str | Path,
    dataset_id: str,
    sigma_multiplier: float = 1.5,
    out_dir_path: str | Path = RESULTS_DIR,
    device: str | None = None,
) -> float:
    """Segment every slice once and write CSV areas plus the robust mean area."""
    img_dir = Path(img_dir_path)
    meta_dir = Path(meta_dir_path)
    output_dir = Path(out_dir_path)
    img_files = sorted(img_dir.glob(f"zst_{dataset_id}_*.tif"))
    if not img_files:
        raise FileNotFoundError(
            f"У {img_dir} немає файлів zst_{dataset_id}_*.tif"
        )

    pixel_area_um2 = read_pixel_area(meta_dir, dataset_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    areas_csv = output_dir / f"cell_areas_zst_{dataset_id}.csv"
    model = InstanSeg(
        "fluorescence_nuclei_and_cells",
        device=device,
        verbosity=0,
        image_reader="skimage.io",
    )
    area_chunks = []

    print(f"Стек {dataset_id}, зрізів: {len(img_files)}")
    print(f"Площа пікселя: {pixel_area_um2:.4f} мкм²")
    print(f"Профілі клітин записуються в {areas_csv}")

    with areas_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("slice", "area_um2"))
        for image_index, image_path in enumerate(img_files, start=1):
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise OSError(f"Не вдалося прочитати зображення: {image_path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_array = image_rgb.astype(np.float32)
            outputs = model.eval_small_image(
                image_array,
                pixel_size=1.0,
                return_image_tensor=False,
                target="cells",
            )
            labeled_output = outputs[0]
            if hasattr(labeled_output, "cpu"):
                labeled_output = labeled_output.detach().cpu().numpy()
            areas_px = extract_object_areas(np.asarray(labeled_output))
            areas_um2 = areas_px.astype(np.float64) * pixel_area_um2
            slice_index = int(image_path.stem.rsplit("_", 1)[1])
            writer.writerows(
                (slice_index, float(area_um2)) for area_um2 in areas_um2
            )
            if len(areas_um2):
                area_chunks.append(areas_um2)

            del image_bgr, image_rgb, image_array, outputs, labeled_output
            if image_index % 8 == 0:
                gc.collect()

    del model
    gc.collect()
    all_object_areas = (
        np.concatenate(area_chunks) if area_chunks else np.empty(0, dtype=float)
    )
    print(f"Виявлено профілів клітин: {len(all_object_areas)}")
    return estimate_expected_cell_area(all_object_areas, sigma_multiplier)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Segment a Z-stack and calculate the robust mean cell area."
    )
    parser.add_argument("--id", type=str, required=True, help="Dataset ID (e.g., 001).")
    parser.add_argument(
        "--dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "green",
        help="Directory containing green-channel images.",
    )
    parser.add_argument("--meta_dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--out_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sigma", type=float, default=1.5)
    parser.add_argument(
        "--device",
        default=None,
        help="InstanSeg device (e.g. cpu or cuda:0); default lets InstanSeg choose.",
    )
    args = parser.parse_args(argv)

    unit_area = get_expected_cell_area(
        args.dir,
        args.meta_dir,
        args.id,
        args.sigma,
        args.out_dir,
        args.device,
    )
    print(f"Розрахункова площа клітини: {unit_area:.4f} мкм²")

    output_path = args.out_dir / f"cell_size_zst_{args.id}.txt"
    output_path.write_text(f"{unit_area}\n", encoding="utf-8")
    print(f"Результат збережено: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

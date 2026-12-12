"""Estimate spheroid cell count from segmented volume and cell-profile sizes.

The primary estimate follows the volumetric model in the theory document:
E[N] = P * V_spheroid / E[V_cell]. It is given twice: for the visible part
(the measured slices integrated with trapezoids) and for the whole spheroid
(an ellipsoid fitted to the slices between the near pole and the largest
section, see fit_ellipsoid_volume). The Abercrombie correction is provided
for comparison but is not applied until optical section thickness is known.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.cell_count.cell_count_math import (
    _estimate_3d_cell_params_with_status,
    cv_method_uk,
    mean_cell_volume,
    relative_cell_volume_variance,
)
from src.project_paths import PROCESSED_DATA_DIR, RESULTS_DIR


def get_mask_properties(
    mask: np.ndarray,
    deadzone_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Close small gaps, fill the segmented outline, and return its pixel area."""
    if mask.ndim != 2:
        raise ValueError("Маска сфероїда має бути двовимірним зображенням.")
    if deadzone_mask is not None and deadzone_mask.shape != mask.shape:
        raise ValueError("Маски сфероїда й мертвих зон мають бути однакового розміру.")
    if not np.any(mask):
        return mask, 0.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled_mask = np.zeros_like(mask)
    cv2.drawContours(
        filled_mask, contours, -1, 255, thickness=cv2.FILLED
    )
    if deadzone_mask is not None:
        filled_mask[deadzone_mask > 0] = 0
    return filled_mask, float(np.count_nonzero(filled_mask))


def read_voxel_size(path: Path) -> tuple[float, float, float]:
    """Read x, y, z voxel spacing in micrometers from the prepared metadata."""
    if not path.is_file():
        raise FileNotFoundError(f"Не знайдено файл розмірів вокселя: {path}")

    values = [
        float(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(values) < 3 or any(not np.isfinite(value) or value <= 0 for value in values[:3]):
        raise ValueError(f"У {path} очікуються три додатні розміри вокселя (x, y, z)")
    return values[0], values[1], values[2]


def profile_diameter_statistics(areas_um2: np.ndarray) -> tuple[int, float, float]:
    """Return profile count, mean equivalent 2D diameter, and diameter CV."""
    areas = np.asarray(areas_um2, dtype=float)
    if areas.ndim != 1 or len(areas) < 2:
        raise ValueError("Потрібні площі щонайменше двох 2D-профілів клітин.")
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Площі профілів клітин мають бути скінченними й додатними.")

    diameters_2d = 2.0 * np.sqrt(areas / np.pi)
    mean_diameter_2d = float(diameters_2d.mean())
    cv_diameter = float(diameters_2d.std(ddof=1) / mean_diameter_2d)
    return len(diameters_2d), mean_diameter_2d, cv_diameter


def integrate_spheroid_volume(
    slice_indices: np.ndarray,
    areas_px: np.ndarray,
    voxel_x_um: float,
    voxel_y_um: float,
    voxel_z_um: float,
) -> tuple[float, np.ndarray]:
    """Integrate measured cross-sectional areas with the trapezoidal rule."""
    indices = np.asarray(slice_indices, dtype=float)
    areas = np.asarray(areas_px, dtype=float) * voxel_x_um * voxel_y_um
    if indices.ndim != 1 or areas.ndim != 1 or len(indices) != len(areas):
        raise ValueError("Номери зрізів і площі мають бути одновимірними масивами однакової довжини.")
    if len(indices) < 2:
        raise ValueError("Для оцінки об'єму потрібні щонайменше два Z-зрізи.")
    if not np.isfinite(indices).all() or not np.isfinite(areas).all() or np.any(areas < 0):
        raise ValueError("Номери зрізів і площі мають бути скінченними; площі не можуть бути від'ємними.")
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Номери зрізів мають строго зростати.")
    if any(not np.isfinite(value) or value <= 0 for value in (voxel_x_um, voxel_y_um, voxel_z_um)):
        raise ValueError("Розміри вокселя мають бути скінченними й додатними.")

    z_positions_um = indices * voxel_z_um
    interval_volumes = (
        (areas[:-1] + areas[1:])
        * 0.5
        * np.diff(z_positions_um)
    )
    per_slice_volume = np.zeros(len(areas), dtype=float)
    per_slice_volume[:-1] += interval_volumes * 0.5
    per_slice_volume[1:] += interval_volumes * 0.5
    return float(interval_volumes.sum()), per_slice_volume


# Slices whose area is below this share of the largest section count as empty (mask noise near the pole).
ELLIPSOID_EMPTY_FRACTION = 0.02
# Non-empty slices needed between the near pole and the equator to fit the polar semi-axis.
ELLIPSOID_MIN_FIT_SLICES = 2


def fit_ellipsoid_volume(
    slice_indices: np.ndarray,
    areas_um2: np.ndarray,
    voxel_z_um: float,
) -> dict[str, float | int | str]:
    """Fit an ellipsoid to the cross-section areas from the near pole to the largest section.

    Slice 1 is the one nearest the objective. Deeper slices lose signal, and past the
    largest section the area falls much faster than the shape allows, so only the
    slices from the first non-empty one to the largest are used. The largest section is
    taken as the equator, with area A_eq = pi*a*b. At distance d from the equator an
    ellipsoid has the section area A_eq*(1 - d^2/c^2), so the polar semi-axis c is the
    least-squares fit of 1 - A/A_eq = d^2/c^2 through the origin. The volume is
    4/3*pi*a*b*c = 4/3*A_eq*c: the hidden part is restored as a mirror image of the
    visible one. If the equator lies deeper than the signal reaches, the volume is
    underestimated.

    Returns a dict with "status" "ok" and the fit, or "failed" and a Ukrainian "reason".
    """
    indices = np.asarray(slice_indices, dtype=float)
    areas = np.asarray(areas_um2, dtype=float)
    if indices.ndim != 1 or areas.ndim != 1 or len(indices) != len(areas):
        raise ValueError("Номери зрізів і площі мають бути одновимірними масивами однакової довжини.")
    if not np.isfinite(voxel_z_um) or voxel_z_um <= 0:
        raise ValueError("Крок між зрізами має бути скінченним і додатним.")
    if not np.isfinite(indices).all() or not np.isfinite(areas).all() or np.any(areas < 0):
        raise ValueError("Номери зрізів і площі мають бути скінченними; площі не можуть бути від'ємними.")

    equator = int(np.argmax(areas)) if len(areas) else 0
    if len(areas) == 0 or areas[equator] <= 0:
        return {"status": "failed", "reason": "на зрізах немає маски сфероїда"}
    equator_area = float(areas[equator])
    non_empty = np.nonzero(areas > ELLIPSOID_EMPTY_FRACTION * equator_area)[0]
    fit = np.arange(non_empty[0], equator)
    if len(fit) < ELLIPSOID_MIN_FIT_SLICES:
        return {
            "status": "failed",
            "reason": (
                f"найбільший переріз (зріз {int(indices[equator])}) лежить надто близько до першого "
                f"непорожнього зрізу: для підгонки потрібно щонайменше {ELLIPSOID_MIN_FIT_SLICES} зрізи перед ним"
            ),
        }

    z_um = indices * voxel_z_um
    distance_squared = (z_um[fit] - z_um[equator]) ** 2
    relative_deficit = 1.0 - areas[fit] / equator_area
    inverse_c_squared = float(
        (distance_squared * relative_deficit).sum() / (distance_squared ** 2).sum()
    )
    if inverse_c_squared <= 0:
        return {
            "status": "failed",
            "reason": "площа перерізу не зменшується до полюса, полярну піввісь оцінити неможливо",
        }
    polar_semi_axis = 1.0 / np.sqrt(inverse_c_squared)
    equatorial_radius = float(np.sqrt(equator_area / np.pi))
    residuals = relative_deficit - inverse_c_squared * distance_squared
    return {
        "status": "ok",
        "volume_um3": 4.0 / 3.0 * equator_area * polar_semi_axis,
        "equator_slice": int(indices[equator]),
        "equator_area_um2": equator_area,
        "equatorial_radius_um": equatorial_radius,
        "polar_semi_axis_um": float(polar_semi_axis),
        "fit_slices": int(len(fit) + 1),
        "fit_rms": float(np.sqrt(np.mean(residuals ** 2))),
    }


def abercrombie_correct_profile_count(
    profile_count: float,
    z_step_um: float,
    mean_diameter_3d_um: float,
    optical_thickness_um: float,
) -> float:
    """Calculate the theory's Abercrombie-corrected 2D profile count.

    Formula used: N_2D_sum * h_step / (mean_D_3D + t). The theory document's
    worked example gives the reciprocal factor, so confirm the convention
    before enabling this calculation.
    """
    values = (profile_count, z_step_um, mean_diameter_3d_um, optical_thickness_um)
    if any(not np.isfinite(value) for value in values):
        raise ValueError("Параметри поправки Аберкромбі мають бути скінченними.")
    if profile_count < 0 or z_step_um <= 0 or mean_diameter_3d_um <= 0 or optical_thickness_um < 0:
        raise ValueError("Неприпустимі параметри поправки Аберкромбі.")
    return profile_count * z_step_um / (mean_diameter_3d_um + optical_thickness_um)


def load_profile_areas(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(
            f"Не знайдено площі профілів клітин: {path}. Спершу запустіть "
            "`python -m src.cell_count.get_cell_size`."
        )
    frame = pd.read_csv(path)
    if "area_um2" not in frame.columns:
        raise ValueError(f"{path} має містити стовпець 'area_um2'.")
    return pd.to_numeric(frame["area_um2"], errors="coerce").to_numpy(dtype=float)


def calculate_stack(
    masks_dir: Path,
    dataset_id: str,
    metadata_dir: Path,
    areas_csv: Path,
    packing_fraction: float = 1.0,
    cell_cv_3d: float | None = None,
    deadzone_masks_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Calculate geometric volume, expected cell count, and uncertainty.

    "spheroid_volume_um3" and "expected_count" refer to the visible part; the
    "whole_*" keys, present when the ellipsoid fit succeeds, to the whole spheroid.
    """
    if not np.isfinite(packing_fraction) or not 0 < packing_fraction <= 1:
        raise ValueError("Коефіцієнт заповнення має бути в інтервалі (0, 1].")
    if cell_cv_3d is not None and (
        not np.isfinite(cell_cv_3d) or cell_cv_3d < 0
    ):
        raise ValueError("CV діаметра 3D-клітин має бути скінченним і невід'ємним.")

    mask_files = sorted(masks_dir.glob(f"zst_{dataset_id}_*.tif"))
    if len(mask_files) < 2:
        raise FileNotFoundError(
            f"Для стека {dataset_id} у {masks_dir} потрібні маски щонайменше двох зрізів."
        )
    if deadzone_masks_dir is not None and not deadzone_masks_dir.is_dir():
        raise FileNotFoundError(
            f"Не знайдено папку масок мертвих зон: {deadzone_masks_dir}"
        )

    x_um, y_um, z_um = read_voxel_size(
        metadata_dir / f"voxel_size_zst_{dataset_id}.txt"
    )
    profile_areas = load_profile_areas(areas_csv)
    profile_count, mean_diameter_2d, cv_diameter = profile_diameter_statistics(
        profile_areas
    )
    (
        mean_diameter_3d,
        estimated_cell_cv_3d,
        cv_estimation_method,
    ) = _estimate_3d_cell_params_with_status(
        2.0 * np.sqrt(profile_areas / np.pi)
    )
    if cell_cv_3d is None:
        cell_cv_3d = estimated_cell_cv_3d
    else:
        cv_estimation_method = "explicit --cell-cv-3d override"

    slice_indices = []
    areas_px = []
    gross_areas_px = []
    deadzone_areas_px = []
    for mask_file in mask_files:
        try:
            slice_index = int(mask_file.stem.rsplit("_", 1)[1])
        except ValueError as error:
            raise ValueError(f"Не вдалося визначити номер Z-зрізу з назви {mask_file.name}") from error
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError(f"Не вдалося прочитати маску: {mask_file}")
        _, gross_area_px = get_mask_properties(mask)
        area_px = gross_area_px
        deadzone_area_px = 0.0
        if deadzone_masks_dir is not None:
            deadzone_path = deadzone_masks_dir / mask_file.name
            if not deadzone_path.is_file():
                raise FileNotFoundError(
                    f"Не знайдено маску мертвих зон для зрізу {slice_index}: {deadzone_path}"
                )
            deadzone_mask = cv2.imread(
                str(deadzone_path), cv2.IMREAD_GRAYSCALE
            )
            if deadzone_mask is None:
                raise OSError(f"Не вдалося прочитати маску мертвих зон: {deadzone_path}")
            _, area_px = get_mask_properties(mask, deadzone_mask)
            deadzone_area_px = gross_area_px - area_px
        slice_indices.append(slice_index)
        areas_px.append(area_px)
        gross_areas_px.append(gross_area_px)
        deadzone_areas_px.append(deadzone_area_px)

    if deadzone_masks_dir is not None:
        volume_before_correction, per_slice_volume_before_correction = (
            integrate_spheroid_volume(
                np.asarray(slice_indices),
                np.asarray(gross_areas_px),
                x_um,
                y_um,
                z_um,
            )
        )
    total_volume, per_slice_volume = integrate_spheroid_volume(
        np.asarray(slice_indices), np.asarray(areas_px), x_um, y_um, z_um
    )
    if total_volume <= 0:
        raise ValueError(f"Для стека {dataset_id} не знайдено сегментованого об'єму сфероїда.")
    cell_volume_um3 = mean_cell_volume(mean_diameter_3d, cell_cv_3d)
    cv_cell_volume_squared = relative_cell_volume_variance(cell_cv_3d)
    expected_count = packing_fraction * total_volume / cell_volume_um3
    count_variance = expected_count * cv_cell_volume_squared
    count_sd = float(np.sqrt(count_variance))

    pixel_area_um2 = x_um * y_um
    analysis = pd.DataFrame(
        {
            "Slice": slice_indices,
            "Method": ["MeasuredMask"] * len(slice_indices),
            "Final_Area_um2": np.asarray(areas_px) * pixel_area_um2,
            "Cells": packing_fraction * per_slice_volume / cell_volume_um3,
            "Volume": per_slice_volume,
        }
    )
    if deadzone_masks_dir is not None:
        analysis["Final_Area_before_deadzone_um2"] = (
            np.asarray(gross_areas_px) * pixel_area_um2
        )
        analysis["Deadzone_Area_um2"] = (
            np.asarray(deadzone_areas_px) * pixel_area_um2
        )
        analysis["Volume_before_deadzone_um3"] = per_slice_volume_before_correction
        analysis["Deadzone_Volume_um3"] = (
            per_slice_volume_before_correction - per_slice_volume
        )
    summary: dict[str, float | int | str] = {
        "profile_count": profile_count,
        "mean_diameter_2d_um": mean_diameter_2d,
        "mean_diameter_3d_um": mean_diameter_3d,
        "cv_diameter": cv_diameter,
        "cell_cv_3d": cell_cv_3d,
        "cell_cv_estimation_method": cv_estimation_method,
        "cell_volume_um3": cell_volume_um3,
        "cv_cell_volume_squared": cv_cell_volume_squared,
        "spheroid_volume_um3": total_volume,
        "packing_fraction": packing_fraction,
        "expected_count": expected_count,
        "count_variance": count_variance,
        "count_sd": count_sd,
        "ci95_low": max(0.0, expected_count - 1.96 * count_sd),
        "ci95_high": expected_count + 1.96 * count_sd,
        "z_step_um": z_um,
    }
    deadzone_volume = 0.0
    visible_gross_volume = total_volume
    if deadzone_masks_dir is not None:
        summary["spheroid_volume_before_deadzone_um3"] = volume_before_correction
        summary["deadzone_volume_um3"] = volume_before_correction - total_volume
        deadzone_volume = volume_before_correction - total_volume
        visible_gross_volume = volume_before_correction

    # Whole spheroid: an ellipsoid fitted to the outline before the dead zones are removed.
    # Only the visible dead zones are subtracted; those in the hidden part are unknown.
    ellipsoid = fit_ellipsoid_volume(
        np.asarray(slice_indices),
        np.asarray(gross_areas_px) * pixel_area_um2,
        z_um,
    )
    summary["ellipsoid_status"] = ellipsoid["status"]
    if ellipsoid["status"] == "ok":
        for key in (
            "equator_slice", "equatorial_radius_um", "polar_semi_axis_um", "fit_slices", "fit_rms",
        ):
            summary[f"ellipsoid_{key}"] = ellipsoid[key]
        ellipsoid_volume = float(ellipsoid["volume_um3"])
        summary["ellipsoid_volume_um3"] = ellipsoid_volume
        # A visible part larger than the fitted ellipsoid means the deeper slices still show
        # the spheroid: then the whole spheroid is taken as visible.
        whole_gross_volume = max(ellipsoid_volume, visible_gross_volume)
        summary["whole_volume_source"] = (
            "ellipsoid" if ellipsoid_volume >= visible_gross_volume else "visible"
        )
        summary["visible_fraction"] = visible_gross_volume / whole_gross_volume
        whole_volume = whole_gross_volume - deadzone_volume
        whole_count = packing_fraction * whole_volume / cell_volume_um3
        whole_sd = float(np.sqrt(whole_count * cv_cell_volume_squared))
        summary.update({
            "whole_volume_um3": whole_volume,
            "whole_expected_count": whole_count,
            "whole_count_sd": whole_sd,
            "whole_ci95_low": max(0.0, whole_count - 1.96 * whole_sd),
            "whole_ci95_high": whole_count + 1.96 * whole_sd,
        })
    else:
        summary["ellipsoid_reason"] = ellipsoid["reason"]
    return analysis, summary


def volume_table(summary: dict[str, float | int | str]) -> pd.DataFrame:
    """One-row table of the spheroid volumes, read by mc_cells.py."""
    columns = {  # column: summary key
        "visible_volume_um3": "spheroid_volume_um3",
        "visible_volume_before_deadzone_um3": "spheroid_volume_before_deadzone_um3",
        "deadzone_volume_um3": "deadzone_volume_um3",
        "ellipsoid_status": "ellipsoid_status",
        "ellipsoid_volume_um3": "ellipsoid_volume_um3",
        "whole_volume_source": "whole_volume_source",
        "whole_volume_um3": "whole_volume_um3",
        "visible_fraction": "visible_fraction",
        "ellipsoid_equator_slice": "ellipsoid_equator_slice",
        "ellipsoid_equatorial_radius_um": "ellipsoid_equatorial_radius_um",
        "ellipsoid_polar_semi_axis_um": "ellipsoid_polar_semi_axis_um",
        "ellipsoid_fit_slices": "ellipsoid_fit_slices",
        "ellipsoid_fit_rms": "ellipsoid_fit_rms",
    }
    return pd.DataFrame([{column: summary.get(key, np.nan) for column, key in columns.items()}])


def whole_spheroid_lines(result: dict[str, float | int | str]) -> list[str]:
    """Summary lines about the ellipsoid and the cell count in the whole spheroid."""
    if result["ellipsoid_status"] != "ok":
        return [f"Об'єм усього сфероїда не оцінено: {result['ellipsoid_reason']}."]
    radius = float(result["ellipsoid_equatorial_radius_um"])
    polar = float(result["ellipsoid_polar_semi_axis_um"])
    lines = [
        f"Еліпсоїд: екватор — зріз {result['ellipsoid_equator_slice']}, еквівалентний радіус екватора "
        f"{radius:.1f} мкм, полярна піввісь {polar:.1f} мкм (c/a = {polar / radius:.2f}); "
        f"підгонка за {result['ellipsoid_fit_slices']} зрізами, відхилення {result['ellipsoid_fit_rms']:.3f}",
    ]
    whole_gross = float(result["whole_volume_um3"]) + float(result.get("deadzone_volume_um3", 0.0))
    if result["whole_volume_source"] == "ellipsoid":
        lines.append(
            f"Об'єм усього сфероїда за еліпсоїдом: {whole_gross:.2f} мкм³ "
            f"(видима частина — {100 * float(result['visible_fraction']):.0f}%)"
        )
    else:
        lines.append(
            f"Об'єм усього сфероїда: {whole_gross:.2f} мкм³ — дорівнює видимому, бо еліпсоїд "
            f"({float(result['ellipsoid_volume_um3']):.2f} мкм³) менший за видиму частину"
        )
    if "deadzone_volume_um3" in result:
        lines.append(
            f"Об'єм усього сфероїда без видимих мертвих зон: {float(result['whole_volume_um3']):.2f} мкм³"
        )
    count = float(result["whole_expected_count"])
    lines += [
        f"Очікувана кількість клітин у всьому сфероїді E[N]: {count:.2f}",
        f"Стандартне відхилення кількості клітин у всьому сфероїді: {float(result['whole_count_sd']):.2f}",
        "Наближений нормальний 95% інтервал для всього сфероїда: "
        f"[{float(result['whole_ci95_low']):.2f}, {float(result['whole_ci95_high']):.2f}]",
        f"Точкова оцінка для всього сфероїда (ціле число): {int(round(count))}",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate spheroid cell count from volume and cell-size distributions."
    )
    parser.add_argument("--id", required=True, help="Dataset ID, for example 002.")
    parser.add_argument("--dir", type=Path, default=PROCESSED_DATA_DIR / "masks")
    parser.add_argument("--meta_dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--deadzone-masks",
        type=Path,
        help="Directory containing matching per-slice binary dead-zone TIFF masks.",
    )
    parser.add_argument(
        "--areas",
        type=Path,
        help="CSV of 2D profile areas; defaults to <output>/cell_areas_zst_<id>.csv.",
    )
    parser.add_argument(
        "--packing",
        type=float,
        default=1.0,
        help="Коефіцієнт заповнення P за теорією (0 < P <= 1; без інших даних рекомендовано 1.0).",
    )
    parser.add_argument(
        "--cell-cv-3d",
        type=float,
        default=None,
        help=(
            "Optional override for the automatically estimated 3D cell-diameter CV."
        ),
    )
    args = parser.parse_args(argv)
    areas_csv = args.areas or args.output / f"cell_areas_zst_{args.id}.csv"

    analysis, result = calculate_stack(
        args.dir,
        args.id,
        args.meta_dir,
        areas_csv,
        args.packing,
        args.cell_cv_3d,
        args.deadzone_masks,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    analysis_path = args.output / f"{args.id}_analysis.csv"
    analysis.to_csv(analysis_path, index=False)
    volume_path = args.output / f"{args.id}_volume.csv"
    volume_table(result).to_csv(volume_path, index=False)

    count_mean = float(result["expected_count"])
    count_sd = float(result["count_sd"])
    summary_lines = [
        f"Стек: {args.id}",
        f"Об'єм видимої частини сфероїда: {result['spheroid_volume_um3']:.2f} мкм³",
        f"Використано профілів клітин: {result['profile_count']}",
        f"Середній діаметр 2D-профілю: {result['mean_diameter_2d_um']:.3f} мкм",
        f"Оцінений середній діаметр 3D-клітини: {result['mean_diameter_3d_um']:.3f} мкм",
        f"CV діаметра 2D-профілів (лише описово): {result['cv_diameter']:.5f}",
        f"CV діаметра 3D-клітин у моделі: {result['cell_cv_3d']:.5f}",
        f"Спосіб оцінки CV діаметра 3D-клітин: {cv_method_uk(result['cell_cv_estimation_method'])}",
        f"Середній об'єм клітини: {result['cell_volume_um3']:.2f} мкм³",
        f"CV_V^2: {result['cv_cell_volume_squared']:.6f}",
        f"Коефіцієнт заповнення P: {result['packing_fraction']:.3f}",
        f"Очікувана кількість клітин у видимій частині E[N]: {count_mean:.2f}",
        f"Дисперсія кількості клітин D(N): {result['count_variance']:.2f}",
        f"Стандартне відхилення кількості клітин: {count_sd:.2f}",
        f"Наближений нормальний 95% інтервал: [{result['ci95_low']:.2f}, {result['ci95_high']:.2f}]",
        f"Точкова оцінка (ціле число): {int(round(count_mean))}",
        *whole_spheroid_lines(result),
        "Поправку Аберкромбі не застосовано: оптична товщина t невідома.",
        "Примітка: 3D-параметри оцінюються за 2D-профілями логнормальною моделлю з проєкцією Абеля, якщо дозволяє вибірка; інакше — резервним методом моментів Вікселла.",
        "Примітка: об'єм усього сфероїда — еліпсоїд, підігнаний за зрізами від першого непорожнього до найбільшого "
        "перерізу (екватора); невидиму частину відновлено дзеркально, мертві зони в ній не враховано.",
    ]
    if "deadzone_volume_um3" in result:
        summary_lines.insert(
            2,
            f"Вирахуваний об'єм мертвих зон: {result['deadzone_volume_um3']:.2f} мкм³",
        )
        summary_lines.insert(
            3,
            "Об'єм видимої частини до вирахування мертвих зон: "
            f"{result['spheroid_volume_before_deadzone_um3']:.2f} мкм³",
        )
    summary_path = args.output / f"{args.id}_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    # Enable only after confirming microscope optical thickness t and resolving
        # the formula/example discrepancy in the theory; voxel z-step is not t.
        # corrected_count = abercrombie_correct_profile_count(
        #     result["profile_count"], result["z_step_um"],
        #     result["mean_diameter_3d_um"], optical_thickness_um=t_um,
        # )

    print("\n".join(summary_lines))
    print(f"Аналіз за зрізами збережено: {analysis_path}")
    print(f"Об'єми сфероїда збережено: {volume_path}")
    print(f"Зведення збережено: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

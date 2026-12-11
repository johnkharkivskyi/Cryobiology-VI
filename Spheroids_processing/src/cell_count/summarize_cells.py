"""Summarize detected 2D cell profiles and their equivalent-circle diameters."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.project_paths import RESULTS_DIR


def summarize_profiles(areas_csv: Path) -> dict[str, float | int]:
    """Return profile count and diameter statistics from get_cell_size output."""
    df = pd.read_csv(areas_csv)
    if "area_um2" not in df.columns:
        raise ValueError(f"{areas_csv} має містити стовпець 'area_um2'")
    if df.empty:
        raise ValueError(f"У {areas_csv} немає виявлених профілів")

    areas = pd.to_numeric(df["area_um2"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError(f"{areas_csv} містить нескінченні або недодатні площі")

    diameters = 2 * np.sqrt(areas / np.pi)
    return {
        "profile_count": len(diameters),
        "slice_count": int(df["slice"].nunique()) if "slice" in df.columns else 0,
        "mean_diameter_um": float(diameters.mean()),
        "median_diameter_um": float(np.median(diameters)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count detected cell profiles and calculate their mean diameter."
    )
    parser.add_argument("--id", default="017", help="Dataset ID (default: 017)")
    parser.add_argument(
        "--areas",
        type=Path,
        help="CSV with area_um2 values (default: data/results/cell_areas_zst_<id>.csv)",
    )
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    areas_csv = args.areas or args.output / f"cell_areas_zst_{args.id}.csv"
    summary = summarize_profiles(areas_csv)

    lines = [
        f"Стек: {args.id}",
        f"Виявлено 2D-профілів клітин: {summary['profile_count']}",
    ]
    if summary["slice_count"]:
        lines.append(f"Зрізів із профілями: {summary['slice_count']}")
    lines.extend(
        [
            f"Середній діаметр еквівалентного кола: {summary['mean_diameter_um']:.2f} мкм",
            f"Медіанний діаметр еквівалентного кола: {summary['median_diameter_um']:.2f} мкм",
            "Примітка: профілі на різних зрізах можуть належати одній 3D-клітині.",
        ]
    )
    report = "\n".join(lines) + "\n"

    args.output.mkdir(parents=True, exist_ok=True)
    output_file = args.output / f"{args.id}_cell_summary.txt"
    output_file.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Зведення збережено: {output_file}")


if __name__ == "__main__":
    main()

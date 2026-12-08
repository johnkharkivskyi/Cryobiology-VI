"""Monte Carlo cell-count distribution for the volumetric spheroid model.

The measured spheroid volume is held fixed. Cell-profile areas are bootstrapped
to propagate finite-sample uncertainty through a monodisperse Wicksell
approximation. The 3D cell-diameter CV is supplied independently; the observed
2D profile CV is not treated as an estimate of it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cell_count.cell_count_math import (
    cell_volume_moments,
    _estimate_3d_cell_params_with_status,
)


MAX_BOOTSTRAP_VALUES = 131_072


def simulate_cell_counts(
    spheroid_volume_um3: float,
    profile_areas_um2: np.ndarray,
    packing_fraction: float = 1.0,
    iterations: int = 20_000,
    seed: int = 0,
    cell_cv_3d: float | None = None,
) -> dict[str, float | str]:
    """Bootstrap profile sizes and draw N from the theory's normal approximation.

    The 3D parameters are fitted once; bootstrap changes to the mean 2D
    diameter scale the fitted 3D mean while its estimated CV stays fixed.
    """
    areas = np.asarray(profile_areas_um2, dtype=float)
    if not np.isfinite(spheroid_volume_um3) or spheroid_volume_um3 <= 0:
        raise ValueError("Spheroid volume must be finite and positive.")
    if not np.isfinite(packing_fraction) or not 0 < packing_fraction <= 1:
        raise ValueError("Packing fraction must be in the interval (0, 1].")
    if cell_cv_3d is not None and (
        not np.isfinite(cell_cv_3d) or cell_cv_3d < 0
    ):
        raise ValueError("3D cell-diameter CV must be finite and non-negative.")
    if areas.ndim != 1 or len(areas) < 2:
        raise ValueError("At least two cell-profile areas are required.")
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError("Cell-profile areas must be finite and positive.")
    if iterations < 1:
        raise ValueError("Monte Carlo iterations must be at least one.")

    profile_diameters_2d = 2.0 * np.sqrt(areas / np.pi)
    reference_mean_diameter_2d = float(profile_diameters_2d.mean())
    (
        mean_diameter_3d_um,
        estimated_cell_cv_3d,
        cv_estimation_method,
    ) = _estimate_3d_cell_params_with_status(profile_diameters_2d)
    if cell_cv_3d is None:
        cell_cv_3d = estimated_cell_cv_3d
    else:
        cv_estimation_method = "explicit --cell-cv-3d override"
    rng = np.random.default_rng(seed)
    expected_counts = np.empty(iterations, dtype=float)
    count_variances = np.empty(iterations, dtype=float)
    simulated_counts = np.empty(iterations, dtype=float)
    batch_size = max(
        1,
        min(
            256,
            MAX_BOOTSTRAP_VALUES // len(profile_diameters_2d),
        ),
    )

    for start in range(0, iterations, batch_size):
        stop = min(start + batch_size, iterations)
        batch_count = stop - start
        bootstrap_diameters = rng.choice(
            profile_diameters_2d,
            size=(batch_count, len(profile_diameters_2d)),
            replace=True,
        )
        mean_diameter_2d_um = bootstrap_diameters.mean(axis=1)
        bootstrap_mean_diameter_3d_um = (
            mean_diameter_3d_um
            * mean_diameter_2d_um
            / reference_mean_diameter_2d
        )
        mean_cell_volume_um3, cv_cell_volume_squared = cell_volume_moments(
            bootstrap_mean_diameter_3d_um, cell_cv_3d
        )
        expected_count = (
            packing_fraction * spheroid_volume_um3 / mean_cell_volume_um3
        )
        count_variance = expected_count * cv_cell_volume_squared
        expected_counts[start:stop] = expected_count
        count_variances[start:stop] = count_variance
        simulated_counts[start:stop] = np.maximum(
            0.0,
            rng.normal(expected_count, np.sqrt(count_variance)),
        )

    low, median, high = np.percentile(simulated_counts, [2.5, 50.0, 97.5])
    return {
        "cell_cv_3d": float(cell_cv_3d),
        "cell_cv_estimation_method": cv_estimation_method,
        "bootstrap_expected_count": float(expected_counts.mean()),
        "mean_theoretical_variance": float(count_variances.mean()),
        "parameter_uncertainty_sd": float(expected_counts.std(ddof=0)),
        "simulated_mean": float(simulated_counts.mean()),
        "simulated_sd": float(simulated_counts.std(ddof=0)),
        "ci95_low": float(low),
        "median": float(median),
        "ci95_high": float(high),
    }


def read_spheroid_volume(analysis_path: Path) -> float:
    """Read the measured volume from the slice analysis written by count_cells."""
    if not analysis_path.is_file():
        raise FileNotFoundError(f"Slice analysis not found: {analysis_path}")
    analysis = pd.read_csv(analysis_path)
    if "Volume" not in analysis.columns:
        raise ValueError(
            f"{analysis_path} must contain a 'Volume' column from count_cells.py."
        )
    volumes = pd.to_numeric(analysis["Volume"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(volumes).all() or np.any(volumes < 0):
        raise ValueError(f"{analysis_path} contains invalid slice volumes.")
    volume_um3 = float(volumes.sum())
    if volume_um3 <= 0:
        raise ValueError(f"{analysis_path} has no positive spheroid volume.")
    return volume_um3


def read_profile_areas(areas_path: Path) -> np.ndarray:
    if not areas_path.is_file():
        raise FileNotFoundError(f"Cell-profile areas not found: {areas_path}")
    areas = pd.read_csv(areas_path)
    if "area_um2" not in areas.columns:
        raise ValueError(f"{areas_path} must contain an 'area_um2' column.")
    return pd.to_numeric(areas["area_um2"], errors="coerce").to_numpy(dtype=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Monte Carlo estimate using the volumetric cell-count model."
    )
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--areas", required=True, type=Path)
    parser.add_argument(
        "--packing",
        type=float,
        default=1.0,
        help="Коефіцієнт заповнення P за теорією (0 < P <= 1; типове значення 1.0).",
    )
    parser.add_argument(
        "--cell-cv-3d",
        type=float,
        default=None,
        help=(
            "Optional override for the automatically estimated 3D cell-diameter CV."
        ),
    )
    parser.add_argument("--B", type=int, default=20_000, help="Monte Carlo draws.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    volume_um3 = read_spheroid_volume(args.analysis)
    profile_areas_um2 = read_profile_areas(args.areas)
    result = simulate_cell_counts(
        volume_um3,
        profile_areas_um2,
        packing_fraction=args.packing,
        cell_cv_3d=args.cell_cv_3d,
        iterations=args.B,
        seed=args.seed,
    )

    print(f"Spheroid volume (fixed): {volume_um3:.2f} um^3")
    print(f"Cell profiles bootstrapped: {len(profile_areas_um2)}")
    print(f"Packing fraction P: {args.packing:.3f}")
    print(f"3D cell-diameter CV: {result['cell_cv_3d']:.5f}")
    print(f"3D cell-diameter CV estimation: {result['cell_cv_estimation_method']}")
    print("2D profile sizes are not used as a proxy for the 3D cell-size CV.")
    print(
        "Mean E[N] across bootstrap samples: "
        f"{result['bootstrap_expected_count']:.2f}"
    )
    print(
        "Mean theoretical D(N) across bootstrap samples: "
        f"{result['mean_theoretical_variance']:.2f}"
    )
    print(
        "SD from bootstrap uncertainty in E[N]: "
        f"{result['parameter_uncertainty_sd']:.2f}"
    )
    print(
        "Monte Carlo N: "
        f"mean={result['simulated_mean']:.2f}, "
        f"sd={result['simulated_sd']:.2f}, "
        f"median={result['median']:.2f}, "
        f"95%=[{result['ci95_low']:.2f}; {result['ci95_high']:.2f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

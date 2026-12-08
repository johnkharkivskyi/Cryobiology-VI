"""Shared, image-processing-independent cell-volume formulas."""
import numpy as np


def cell_volume_moments(
    mean_diameter_3d_um: float | np.ndarray,
    cv_diameter: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return E[V_cell] and CV_V^2 for scalar or batched diameter parameters."""
    diameter, cv = np.broadcast_arrays(
        np.asarray(mean_diameter_3d_um, dtype=float),
        np.asarray(cv_diameter, dtype=float),
    )
    if not np.isfinite(diameter).all() or np.any(diameter <= 0):
        raise ValueError("Mean 3D cell diameter must be finite and positive.")
    if not np.isfinite(cv).all() or np.any(cv < 0):
        raise ValueError("Cell-diameter CV must be finite and non-negative.")

    mean_volume = np.pi / 6.0 * diameter**3 * (1.0 + cv**2) ** 3
    relative_variance = np.expm1(9.0 * np.log1p(cv**2))
    if not np.isfinite(mean_volume).all() or not np.isfinite(relative_variance).all():
        raise ValueError("Cell-volume moments overflowed for the supplied parameters.")
    return mean_volume, relative_variance


def mean_cell_volume(mean_diameter_3d_um: float, cv_diameter: float) -> float:
    """Calculate mean spherical cell volume with the lognormal correction."""
    mean_volume, _ = cell_volume_moments(mean_diameter_3d_um, cv_diameter)
    return float(mean_volume)


def relative_cell_volume_variance(cv_diameter: float) -> float:
    """Calculate CV_V^2 = exp(9 ln(1 + CV_D^2)) - 1."""
    _, relative_variance = cell_volume_moments(1.0, cv_diameter)
    return float(relative_variance)

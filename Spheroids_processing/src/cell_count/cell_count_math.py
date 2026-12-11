"""Shared, image-processing-independent cell-volume formulas."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, roots_legendre


_ABEL_QUADRATURE_ORDER = 96
_QUADRATURE_NODES, _QUADRATURE_WEIGHTS = roots_legendre(_ABEL_QUADRATURE_ORDER)
_THETA = (_QUADRATURE_NODES + 1.0) * (np.pi / 4.0)
_THETA_WEIGHTS = _QUADRATURE_WEIGHTS * (np.pi / 4.0)
_LOG_SIN_THETA = np.log(np.sin(_THETA))
_TRUNCATION_NODES = (_QUADRATURE_NODES + 1.0) / 2.0
_TRUNCATION_WEIGHTS = _QUADRATURE_WEIGHTS / 2.0


def _profile_log_density(
    diameters: np.ndarray,
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Evaluate the Abel-projected lognormal profile density."""
    log_d = np.log(diameters)
    log_density = np.empty_like(log_d)
    log_normalizer = np.log(sigma * np.sqrt(2.0 * np.pi))
    mean_diameter_weight = mu + 0.5 * sigma**2

    for start in range(0, len(diameters), 4096):
        stop = min(start + 4096, len(diameters))
        observed_log_d = log_d[start:stop, np.newaxis]
        log_sphere_d = observed_log_d - _LOG_SIN_THETA
        standardized = (log_sphere_d - mu) / sigma
        log_sphere_pdf = (
            -0.5 * standardized**2
            - log_sphere_d
            - log_normalizer
        )
        log_integrand = (
            log_sphere_pdf
            - _LOG_SIN_THETA
            + np.log(_THETA_WEIGHTS)
        )
        log_density[start:stop] = (
            log_d[start:stop]
            - mean_diameter_weight
            + logsumexp(log_integrand, axis=1)
        )
    return log_density


def _profile_survival_probability(
    log_minimum_diameter: float,
    mu: float,
    sigma: float,
) -> float:
    """Return P(profile diameter >= minimum_diameter) under the model."""
    if np.isneginf(log_minimum_diameter):
        return 1.0
    if np.isposinf(log_minimum_diameter):
        return 0.0
    log_remaining_radius = 0.5 * np.log1p(-_TRUNCATION_NODES**2)
    size_biased_mean = mu + sigma**2
    z_scores = (
        size_biased_mean
        - log_minimum_diameter
        + log_remaining_radius
    ) / sigma
    return float(np.dot(_TRUNCATION_WEIGHTS, ndtr(z_scores)))


def _fallback_3d_estimate(diameters_2d: np.ndarray) -> tuple[float, float]:
    """Apply the moment-based Wicksell approximation to filtered profiles."""
    scale = float(diameters_2d.max())
    scaled_diameters = diameters_2d / scale
    scaled_mean = float(scaled_diameters.mean())
    mean_diameter_2d = scale * scaled_mean
    cv_diameter_2d = (
        float(scaled_diameters.std(ddof=1) / scaled_mean)
        if len(diameters_2d) > 1
        else 0.0
    )
    mean_diameter_3d = 4.0 / np.pi * mean_diameter_2d
    cv_diameter_3d = np.sqrt(
        max(0.0, (3.0 * np.pi**2 / 32.0) * (1.0 + cv_diameter_2d**2) - 1.0)
    )
    return mean_diameter_3d, float(cv_diameter_3d)


def _estimate_3d_cell_params_with_status(
    diameters_2d: np.ndarray,
    cv_noise: float = 0.0,
    d_min_ratio: float = 0.25,
) -> tuple[float, float, str]:
    """Estimate 3D parameters and report whether the moment fallback was used.

    Positive finite 2D profiles are filtered by a relative lower cutoff and
    a robust MAD limit in log space. For at least 30 remaining profiles, a
    truncated-lognormal MLE is fitted to their Abel-projected 2D distribution.
    Smaller samples or a failed fit use the moment-based Wicksell fallback.
    ``cv_noise`` is removed in quadrature from the fitted 3D CV. The final
    string reports the estimation method or an explicit zero-CV placeholder.
    """
    diameters = np.asarray(diameters_2d, dtype=float)
    if diameters.ndim != 1:
        raise ValueError("2D cell diameters must be a one-dimensional array.")
    if not np.isfinite(cv_noise) or cv_noise < 0:
        raise ValueError("Segmentation-noise CV must be finite and non-negative.")
    if not np.isfinite(d_min_ratio) or not 0 <= d_min_ratio <= 1:
        raise ValueError("Minimum-diameter ratio must be in the interval [0, 1].")

    valid_diameters = diameters[np.isfinite(diameters) & (diameters > 0)]
    if len(valid_diameters) == 0:
        raise ValueError("At least one finite, positive 2D diameter is required.")

    minimum_diameter = d_min_ratio * float(np.median(valid_diameters))
    above_minimum = valid_diameters[valid_diameters >= minimum_diameter]
    log_diameters = np.log(above_minimum)
    log_median = float(np.median(log_diameters))
    mad = float(np.median(np.abs(log_diameters - log_median)))
    lower_log_cutoff = (
        float(np.log(minimum_diameter)) if minimum_diameter > 0 else -np.inf
    )
    upper_log_cutoff = np.inf
    if mad > 0:
        robust_limit = 2.5 * 1.4826 * mad
        lower_log_cutoff = max(
            lower_log_cutoff,
            log_median - robust_limit,
        )
        upper_log_cutoff = log_median + robust_limit
        inlier_mask = np.abs(log_diameters - log_median) <= robust_limit
        filtered_diameters = above_minimum[inlier_mask]
    else:
        filtered_diameters = above_minimum

    if len(filtered_diameters) < 30:
        estimation_method = "Wicksell moment fallback"
        mean_diameter_3d, cv_diameter_3d = _fallback_3d_estimate(
            filtered_diameters
        )
    else:
        log_filtered = np.log(filtered_diameters)
        initial_mu = float(log_filtered.mean() + 0.25)
        initial_sigma = max(float(log_filtered.std()), 0.1)
        bounds = (
            (float(log_filtered.min() - 5.0), float(log_filtered.max() + 5.0)),
            (float(np.log(0.005)), float(np.log(1.5))),
        )

        def negative_log_likelihood(parameters: np.ndarray) -> float:
            mu, log_sigma = parameters
            sigma = float(np.exp(log_sigma))
            log_density = _profile_log_density(filtered_diameters, mu, sigma)
            interval_probability = (
                _profile_survival_probability(
                    lower_log_cutoff, mu, sigma
                )
                - _profile_survival_probability(
                    upper_log_cutoff, mu, sigma
                )
            )
            if (
                not np.isfinite(log_density).all()
                or not np.isfinite(interval_probability)
                or interval_probability <= 0.0
            ):
                return 1e100
            return float(
                (
                    -log_density.sum()
                    + len(filtered_diameters) * np.log(interval_probability)
                )
                / len(filtered_diameters)
            )

        initial_mu = float(np.clip(initial_mu, *bounds[0]))
        initial_log_sigma = float(
            np.clip(np.log(initial_sigma), *bounds[1])
        )
        starts = (
            (initial_mu, initial_log_sigma),
            (initial_mu, float(np.log(0.2))),
            (initial_mu, float(np.log(0.5))),
        )
        fits = [
            minimize(
                negative_log_likelihood,
                x0=np.asarray(start),
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-12, "maxiter": 1000, "maxls": 50},
            )
            for start in starts
        ]
        converged_fits = [
            fit
            for fit in fits
            if fit.success and np.isfinite(fit.fun) and np.isfinite(fit.x).all()
        ]
        if converged_fits:
            estimation_method = "Abel-projected lognormal MLE"
            best_fit = min(converged_fits, key=lambda fit: fit.fun)
            mu, log_sigma = best_fit.x
            sigma = float(np.exp(log_sigma))
            mean_diameter_3d = float(np.exp(mu + 0.5 * sigma**2))
            cv_diameter_3d = float(np.sqrt(np.expm1(sigma**2)))
        else:
            estimation_method = "Wicksell moment fallback"
            mean_diameter_3d, cv_diameter_3d = _fallback_3d_estimate(
                filtered_diameters
            )

    if not np.isfinite(cv_diameter_3d) or cv_diameter_3d < 0:
        cv_diameter_3d = 0.0
        estimation_method = "CV=0 placeholder (Wicksell fallback failed)"
    cv_diameter_bio = float(
        np.sqrt(max(0.0, cv_diameter_3d**2 - cv_noise**2))
    )
    if not np.isfinite(mean_diameter_3d) or mean_diameter_3d <= 0:
        raise ValueError("Could not estimate a finite, positive 3D cell diameter.")
    return mean_diameter_3d, cv_diameter_bio, estimation_method


def estimate_3d_cell_params(
    diameters_2d: np.ndarray,
    cv_noise: float = 0.0,
    d_min_ratio: float = 0.25,
) -> tuple[float, float]:
    """Estimate the mean 3D diameter and biological CV from 2D profiles.

    Uses a truncated, Abel-projected lognormal MLE when at least 30 cleaned
    profiles remain; otherwise falls back to the moment-based Wicksell estimate.
    The segmentation-noise CV is removed in quadrature from the 3D CV.
    """
    mean_diameter_3d, cv_diameter_bio, _ = _estimate_3d_cell_params_with_status(
        diameters_2d,
        cv_noise=cv_noise,
        d_min_ratio=d_min_ratio,
    )
    return mean_diameter_3d, cv_diameter_bio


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


# Ukrainian names of the ways the 3D cell-diameter CV is obtained, for the logs.
CV_METHOD_NAMES_UK = {
    "Abel-projected lognormal MLE": "логнормальна модель із проєкцією Абеля (MLE)",
    "Wicksell moment fallback": "метод моментів Вікселла (резервний)",
    "CV=0 placeholder (Wicksell fallback failed)": "CV = 0 (метод Вікселла не спрацював)",
    "explicit --cell-cv-3d override": "задано явно через --cell-cv-3d",
}


def cv_method_uk(method: str) -> str:
    """Ukrainian name of a CV estimation method (the method itself if unknown)."""
    return CV_METHOD_NAMES_UK.get(method, method)


def relative_cell_volume_variance(cv_diameter: float) -> float:
    """Calculate CV_V^2 = exp(9 ln(1 + CV_D^2)) - 1."""
    _, relative_variance = cell_volume_moments(1.0, cv_diameter)
    return float(relative_variance)

import unittest

import numpy as np

from src.cell_count.cell_count_math import estimate_3d_cell_params
from src.cell_count.mc_cells import simulate_cell_counts


class Estimate3DCellParamsTests(unittest.TestCase):
    def test_recovers_lognormal_spheres_from_noisy_profiles_and_outliers(self):
        rng = np.random.default_rng(20261208)
        true_mean = 18.0
        true_cv = 0.18
        sigma = np.sqrt(np.log1p(true_cv**2))
        mu = np.log(true_mean) - 0.5 * sigma**2

        # A plane samples spheres in proportion to diameter; the sampled
        # diameters are therefore drawn from the size-biased lognormal.
        sphere_diameters = rng.lognormal(
            mean=mu + sigma**2,
            sigma=sigma,
            size=10_000,
        )
        offsets = rng.uniform(0.0, 1.0, size=len(sphere_diameters))
        profiles = sphere_diameters * np.sqrt(1.0 - offsets**2)
        outliers = np.array([0.05, 0.1, 3.0, 5.0]) * np.median(profiles)
        measured_profiles = np.concatenate((profiles, outliers, [np.nan, -1.0]))

        estimated_mean, estimated_cv = estimate_3d_cell_params(measured_profiles)

        self.assertAlmostEqual(estimated_mean, true_mean, delta=true_mean * 0.07)
        self.assertAlmostEqual(estimated_cv, true_cv, delta=0.07)

    def test_small_sample_uses_wicksell_moment_fallback_and_noise_correction(self):
        profiles = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        mean_2d = profiles.mean()
        cv_2d = profiles.std(ddof=1) / mean_2d
        expected_mean_3d = 4.0 / np.pi * mean_2d
        expected_cv_3d = np.sqrt(
            max(0.0, (3.0 * np.pi**2 / 32.0) * (1.0 + cv_2d**2) - 1.0)
        )

        mean_3d, cv_bio = estimate_3d_cell_params(
            profiles,
            cv_noise=0.05,
            d_min_ratio=0.0,
        )

        self.assertAlmostEqual(mean_3d, expected_mean_3d)
        self.assertAlmostEqual(
            cv_bio,
            np.sqrt(max(0.0, expected_cv_3d**2 - 0.05**2)),
        )

    def test_rejects_input_without_positive_finite_diameters(self):
        with self.assertRaises(ValueError):
            estimate_3d_cell_params(np.array([0.0, -1.0, np.nan]))

    def test_monte_carlo_uses_automatically_estimated_nonzero_cv(self):
        rng = np.random.default_rng(42)
        true_cv = 0.25
        sigma = np.sqrt(np.log1p(true_cv**2))
        mu = np.log(18.0) - 0.5 * sigma**2
        sphere_diameters = rng.lognormal(
            mean=mu + sigma**2,
            sigma=sigma,
            size=500,
        )
        profiles = sphere_diameters * np.sqrt(
            1.0 - rng.uniform(0.0, 1.0, size=len(sphere_diameters)) ** 2
        )
        areas = np.pi * profiles**2 / 4.0

        result = simulate_cell_counts(
            1_000_000.0,
            areas,
            iterations=100,
            seed=7,
        )

        self.assertGreater(result["cell_cv_3d"], 0.0)
        self.assertGreater(result["mean_theoretical_variance"], 0.0)
        self.assertEqual(
            result["cell_cv_estimation_method"],
            "Abel-projected lognormal MLE",
        )


if __name__ == "__main__":
    unittest.main()

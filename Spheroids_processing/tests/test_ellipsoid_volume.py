import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.cell_count.count_cells import (
    calculate_stack,
    fit_ellipsoid_volume,
    volume_table,
    whole_spheroid_lines,
)
from src.cell_count.mc_cells import read_whole_volume

A_UM, B_UM, C_UM = 120.0, 90.0, 70.0
DZ_UM = 10.0


def ellipsoid_areas(slices, equator_slice, attenuation_after_equator=None):
    """Section areas of the test ellipsoid; deeper than the equator optionally faded to a share."""
    z = (np.asarray(slices, dtype=float) - equator_slice) * DZ_UM
    areas = np.pi * A_UM * B_UM * np.clip(1.0 - (z / C_UM) ** 2, 0.0, None)
    if attenuation_after_equator is not None:
        areas = np.where(z > 0, areas * attenuation_after_equator, areas)
    return areas


class FitEllipsoidVolumeTests(unittest.TestCase):
    def test_recovers_the_volume_when_the_far_half_fades(self):
        slices = np.arange(1, 16)
        fit = fit_ellipsoid_volume(slices, ellipsoid_areas(slices, 9, 0.2), DZ_UM)
        self.assertEqual(fit["status"], "ok")
        self.assertEqual(fit["equator_slice"], 9)
        self.assertAlmostEqual(fit["polar_semi_axis_um"], C_UM, places=6)
        self.assertAlmostEqual(fit["volume_um3"], 4 / 3 * np.pi * A_UM * B_UM * C_UM, delta=1e-6 * A_UM ** 3)
        self.assertAlmostEqual(fit["equatorial_radius_um"], np.sqrt(A_UM * B_UM))

    def test_equator_between_slices_is_underestimated_a_little(self):
        # The equator is taken at a slice; 0.4 of a step off with c = 7 steps costs under 10%.
        slices = np.arange(1, 16)
        fit = fit_ellipsoid_volume(slices, ellipsoid_areas(slices, 9.4, 0.2), DZ_UM)
        ratio = fit["volume_um3"] / (4 / 3 * np.pi * A_UM * B_UM * C_UM)
        self.assertLess(ratio, 1.0)
        self.assertGreater(ratio, 0.9)

    def test_fails_without_two_slices_before_the_largest_section(self):
        fit = fit_ellipsoid_volume([1, 2, 3, 4], [0.0, 50.0, 100.0, 30.0], DZ_UM)
        self.assertEqual(fit["status"], "failed")
        self.assertIn("зріз 3", fit["reason"])
        self.assertEqual(fit_ellipsoid_volume([1, 2], [0.0, 0.0], DZ_UM)["status"], "failed")

    def test_noise_near_the_pole_is_not_used(self):
        slices = np.arange(1, 16)
        areas = ellipsoid_areas(slices, 9, 0.2)
        areas[0] = 0.01 * areas.max()  # a speck above the pole
        fit = fit_ellipsoid_volume(slices, areas, DZ_UM)
        self.assertAlmostEqual(fit["polar_semi_axis_um"], C_UM, places=6)


class WholeSpheroidInCalculateStackTests(unittest.TestCase):
    def write_stack(self, root, radii_px, deadzone_slice=None):
        masks_dir, deadzones_dir, metadata_dir = root / "masks", root / "deadzones", root / "meta"
        for folder in (masks_dir, deadzones_dir, metadata_dir):
            folder.mkdir()
        size = 2 * int(np.ceil(max(radii_px))) + 11
        for slice_number, radius in enumerate(radii_px, start=1):
            name = f"zst_001_{slice_number:03d}.tif"
            spheroid = np.zeros((size, size), dtype=np.uint8)
            if radius > 0:
                cv2.circle(spheroid, (size // 2, size // 2), int(round(radius)), 255, thickness=-1)
            deadzone = np.zeros_like(spheroid)
            if slice_number == deadzone_slice:
                deadzone[size // 2 - 5:size // 2 + 5, size // 2 - 5:size // 2 + 5] = 255
            self.assertTrue(cv2.imwrite(str(masks_dir / name), spheroid))
            self.assertTrue(cv2.imwrite(str(deadzones_dir / name), deadzone))
        (metadata_dir / "voxel_size_zst_001.txt").write_text(f"1\n1\n{DZ_UM}\n", encoding="utf-8")
        areas_path = root / "areas.csv"
        pd.DataFrame({"area_um2": [80.0, 100.0, 120.0, 90.0]}).to_csv(areas_path, index=False)
        return masks_dir, deadzones_dir, metadata_dir, areas_path

    def test_fading_far_half_gives_the_ellipsoid_and_subtracts_visible_dead_zones(self):
        radius_px, c_um, equator = 60.0, 70.0, 9
        z = (np.arange(1, 16) - equator) * DZ_UM
        radii = radius_px * np.sqrt(np.clip(1 - (z / c_um) ** 2, 0, None))
        radii[z > 0] *= 0.4  # the signal fades past the equator
        with tempfile.TemporaryDirectory() as temp_dir:
            masks, deadzones, meta, areas = self.write_stack(Path(temp_dir), radii, deadzone_slice=equator)
            _, summary = calculate_stack(masks, "001", meta, areas, deadzone_masks_dir=deadzones)

        self.assertEqual(summary["ellipsoid_status"], "ok")
        self.assertEqual(summary["whole_volume_source"], "ellipsoid")
        exact = 4 / 3 * np.pi * radius_px ** 2 * c_um
        self.assertLess(abs(summary["ellipsoid_volume_um3"] / exact - 1), 0.03)
        self.assertGreater(summary["deadzone_volume_um3"], 0)
        self.assertAlmostEqual(
            summary["whole_volume_um3"], summary["ellipsoid_volume_um3"] - summary["deadzone_volume_um3"]
        )
        self.assertAlmostEqual(
            summary["whole_expected_count"] / summary["expected_count"],
            summary["whole_volume_um3"] / summary["spheroid_volume_um3"],
        )
        self.assertLess(summary["visible_fraction"], 0.8)
        lines = whole_spheroid_lines(summary)
        self.assertTrue(lines[0].startswith("Еліпсоїд: екватор — зріз 9"))
        self.assertTrue(lines[-1].startswith("Точкова оцінка для всього сфероїда (ціле число): "))

    def test_spheroid_seen_deeper_than_the_mirror_keeps_the_visible_volume(self):
        # Fast rise, slow fall: the ellipsoid mirrored from the near side is smaller than what is seen.
        radii = [0, 30, 55, 60, 58, 55, 50, 45, 38, 30, 20, 10, 0]
        with tempfile.TemporaryDirectory() as temp_dir:
            masks, deadzones, meta, areas = self.write_stack(Path(temp_dir), radii)
            _, summary = calculate_stack(masks, "001", meta, areas, deadzone_masks_dir=deadzones)

        self.assertEqual(summary["whole_volume_source"], "visible")
        self.assertAlmostEqual(summary["whole_volume_um3"], summary["spheroid_volume_um3"])
        self.assertAlmostEqual(summary["visible_fraction"], 1.0)
        self.assertIn("дорівнює видимому", whole_spheroid_lines(summary)[1])

    def test_volume_table_feeds_monte_carlo_and_a_failed_fit_gives_none(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            masks, deadzones, meta, areas = self.write_stack(root, [0, 20, 40, 60, 20])
            _, summary = calculate_stack(masks, "001", meta, areas, deadzone_masks_dir=deadzones)
            path = root / "001_volume.csv"
            volume_table(summary).to_csv(path, index=False)
            self.assertAlmostEqual(read_whole_volume(path), summary["whole_volume_um3"], places=3)

            masks2 = root / "two"
            masks2.mkdir()
            for slice_number in (1, 2):
                cv2.imwrite(str(masks2 / f"zst_001_{slice_number:03d}.tif"), np.full((10, 10), 255, np.uint8))
            _, failed = calculate_stack(masks2, "001", meta, areas)
            self.assertEqual(failed["ellipsoid_status"], "failed")
            self.assertTrue(whole_spheroid_lines(failed)[0].startswith("Об'єм усього сфероїда не оцінено: "))
            volume_table(failed).to_csv(path, index=False)
            self.assertIsNone(read_whole_volume(path))


if __name__ == "__main__":
    unittest.main()

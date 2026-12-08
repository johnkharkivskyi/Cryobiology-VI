import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.cell_count.count_cells import calculate_stack, get_mask_properties


class DeadzoneVolumeCorrectionTests(unittest.TestCase):
    def test_deadzone_only_subtracts_where_it_overlaps_spheroid(self):
        spheroid = np.zeros((21, 21), dtype=np.uint8)
        spheroid[5:16, 5:16] = 255
        deadzone = np.zeros_like(spheroid)
        deadzone[7:9, 7:10] = 255
        deadzone[0:3, 0:3] = 255

        _, corrected_area = get_mask_properties(spheroid, deadzone)

        self.assertEqual(corrected_area, 11 * 11 - 6)

    def test_calculate_stack_uses_deadzone_corrected_volume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            masks_dir = root / "spheroid_masks"
            deadzones_dir = root / "deadzone_masks"
            metadata_dir = root / "metadata"
            masks_dir.mkdir()
            deadzones_dir.mkdir()
            metadata_dir.mkdir()

            for slice_number in (1, 2):
                name = f"zst_001_{slice_number:03d}.tif"
                spheroid = np.full((10, 10), 255, dtype=np.uint8)
                deadzone = np.zeros_like(spheroid)
                deadzone[2:4, 2:7] = 255
                self.assertTrue(cv2.imwrite(str(masks_dir / name), spheroid))
                self.assertTrue(cv2.imwrite(str(deadzones_dir / name), deadzone))

            (metadata_dir / "voxel_size_zst_001.txt").write_text(
                "1\n1\n1\n", encoding="utf-8"
            )
            areas_path = root / "areas.csv"
            pd.DataFrame({"area_um2": [1.0, 2.0]}).to_csv(
                areas_path, index=False
            )

            analysis, summary = calculate_stack(
                masks_dir,
                "001",
                metadata_dir,
                areas_path,
                deadzone_masks_dir=deadzones_dir,
            )

            self.assertAlmostEqual(
                summary["spheroid_volume_before_deadzone_um3"], 100.0
            )
            self.assertAlmostEqual(summary["deadzone_volume_um3"], 10.0)
            self.assertAlmostEqual(summary["spheroid_volume_um3"], 90.0)
            self.assertAlmostEqual(analysis["Volume"].sum(), 90.0)
            self.assertTrue((analysis["Deadzone_Area_um2"] == 10.0).all())


if __name__ == "__main__":
    unittest.main()

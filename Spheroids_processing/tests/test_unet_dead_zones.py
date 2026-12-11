import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dead_zones import link_zones_lsm as L
from src.dead_zones import unet_dead_zones as U


class ZoneIds3dTests(unittest.TestCase):
    def test_links_across_one_skipped_slice_and_numbers_by_first_slice(self):
        labels = [np.zeros((12, 12), dtype=np.int32) for _ in range(4)]
        labels[0][2:5, 2:5] = 1      # zone A, slice 0
        labels[2][3:6, 3:6] = 1      # zone A again on slice 2 (slice 1 has no zone): linked
        labels[1][8:10, 8:10] = 1    # zone B, starts on slice 1, overlaps nothing
        labels[3][0:2, 10:12] = 1    # zone C, slice 3, no overlap with A on slice 2

        ids = U.zone_ids_3d(labels, [1, 2, 3, 4])

        self.assertEqual(ids[(0, 1)], ids[(2, 1)])
        self.assertEqual(ids[(0, 1)], 1)     # first slice first
        self.assertEqual(ids[(1, 1)], 2)
        self.assertEqual(ids[(3, 1)], 3)
        self.assertEqual(len(set(ids.values())), 3)

    def test_rule_text_follows_the_linking_config(self):
        text = U.link_rule_text()
        self.assertIn(f"{U.MIN_OVERLAP_PX} px", text)
        self.assertIn(f"z+{U.MAX_GAP + 1}", text)


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"old")


class StaleImageTests(unittest.TestCase):
    def test_unet_stage_removes_images_of_an_earlier_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stale = [out / "overlays" / "slice_003.png", out / "montage.png", out / "slices" / "zst_001_003.jpg"]
            kept = [out / "overlays" / ".gitkeep", out / "masks" / "zst_001_003.tif", out / "zones.csv"]
            for p in stale + kept:
                touch(p)

            removed = U.remove_stale_images(out)

            self.assertEqual(sorted(removed), sorted(stale))
            self.assertTrue(all(not p.exists() for p in stale))
            self.assertTrue(all(p.exists() for p in kept))

    def test_instanseg_export_removes_overlays_of_an_earlier_run(self):
        stats = {"summary": {"total_deadzone_volume_um3": 0.0, "deadzone_percent_of_cell": 0.0},
                 "meta": {"unit": "um", "slices_with_deadzones": 1}}
        lsm = np.zeros((2, 2, 16, 16), dtype=np.uint8)
        labels3d = np.zeros((2, 16, 16), dtype=np.int32)
        labels3d[1, 4:8, 4:8] = 1                  # a zone on slice 2 only
        with tempfile.TemporaryDirectory() as tmp:
            stack_out = Path(tmp) / "zst_001"
            touch(stack_out / "overlays" / "slice_001.png")   # an earlier run found a zone on slice 1
            touch(stack_out / "overlays" / ".gitkeep")
            unet = [stack_out / "slices" / "zst_001_001.jpg", stack_out / "labels" / "zst_001_001.tif",
                    stack_out / "slices.csv", stack_out / "summary.txt"]
            for p in unet:                                     # outputs of an earlier U-Net run
                touch(p)

            L.export_stack_results(tmp, "zst_001", lsm, [1, 2], labels3d, [], stats)

            self.assertFalse((stack_out / "overlays" / "slice_001.png").exists())
            self.assertTrue((stack_out / "overlays" / "slice_002.png").exists())
            self.assertTrue((stack_out / "overlays" / ".gitkeep").exists())
            self.assertTrue((stack_out / "montage.png").exists())
            self.assertTrue(all(not p.exists() for p in unet))
            self.assertFalse((stack_out / "slices").exists())
            self.assertFalse((stack_out / "labels").exists())
            self.assertTrue((stack_out / "masks" / "zst_001_001.tif").exists())
            self.assertTrue((stack_out / "zones.csv").exists())

            L.export_stack_results(tmp, "zst_001", lsm, [1, 2], np.zeros_like(labels3d), [], stats)

            self.assertEqual(list((stack_out / "overlays").glob("slice_*.png")), [])
            self.assertFalse((stack_out / "montage.png").exists())


if __name__ == "__main__":
    unittest.main()

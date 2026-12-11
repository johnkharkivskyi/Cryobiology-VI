import unittest

import numpy as np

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


if __name__ == "__main__":
    unittest.main()

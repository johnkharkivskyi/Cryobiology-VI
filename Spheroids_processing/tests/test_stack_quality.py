import json
import unittest
from pathlib import Path

from src.stack_quality import LOW_DYE_STACKS

REPO = Path(__file__).resolve().parents[2]


class LowDyeStacksTest(unittest.TestCase):
    """src/stack_quality.py is the only copy of the low-dye list in the code; the historical results and the
    documentation that repeat it must agree with it."""

    def test_matches_the_final_instanseg_system(self):
        cfg = json.loads((REPO / "dead_zones_instanseg/results/final_system/final_system.json").read_text("utf-8"))
        self.assertEqual({s.removeprefix("zst_") for s in cfg["weak_staining_stacks"]}, set(LOW_DYE_STACKS))

    def test_documentation_lists_the_same_stacks(self):
        listed = ", ".join(sorted(LOW_DYE_STACKS))
        for doc in ("AGENTS.md", "dead_zones_unet/README.md"):
            with self.subTest(doc=doc):
                self.assertIn(listed, (REPO / doc).read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()

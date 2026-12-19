"""The two dead-zone models stored in the repository load the way the pipeline loads them (safe loading,
weights_only=True), and the U-Net predicts on a synthetic slice. Catches a torch version that can no longer read the
checkpoints, which no other test would notice."""
import importlib.util
import sys
import unittest

import numpy as np

from src.project_paths import DEADZONE_WEIGHTS_PATH, UNET_CODE_DIR, UNET_WEIGHTS_PATH


def synthetic_composite(size=512, seed=0):
    """Bright 'live tissue' disc with a few dark holes on a dark background, as the annotators' composite."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    img = np.full((size, size, 3), 20, np.float32)
    tissue = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (0.4 * size) ** 2
    img[tissue, 1] = 170
    for cy, cx in rng.integers(size // 3, 2 * size // 3, (4, 2)):
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < 36, 1] = 15
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class RealWeightsTest(unittest.TestCase):
    def test_torch_still_has_torchscript(self):
        import torch

        self.assertTrue(hasattr(torch.jit, "load"),
                        f"torch {torch.__version__} has no torch.jit.load: InstanSeg (cell size in get_cell_size.py, the "
                        "InstanSeg dead-zone model) cannot load its models; keep torch below 2.16 in requirements.txt")

    def test_unet_loads_and_predicts(self):
        if str(UNET_CODE_DIR) not in sys.path:
            sys.path.insert(0, str(UNET_CODE_DIR))
        from dzseg import infer as I

        net, cfg = I.load_model(UNET_WEIGHTS_PATH, "cpu")
        prob = I.predict_prob(net, synthetic_composite(), 0.879, cfg, 1, "cpu")
        self.assertEqual(prob.shape, (512, 512))
        self.assertTrue(np.isfinite(prob).all())
        self.assertGreaterEqual(float(prob.min()), 0.0)
        self.assertLessEqual(float(prob.max()), 1.0)

    @unittest.skipUnless(importlib.util.find_spec("instanseg"), "instanseg-torch is not installed")
    def test_instanseg_loads(self):
        from src.dead_zones.link_zones_lsm import load_instanseg_model

        self.assertIsNotNone(load_instanseg_model(DEADZONE_WEIGHTS_PATH, device="cpu"))


if __name__ == "__main__":
    unittest.main()

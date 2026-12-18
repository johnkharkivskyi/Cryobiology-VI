"""InstanSeg inference for dead zones with optional test-time augmentation (dihedral group, label-level voting).

Recipe = notebook section 5 (make_predictor); verified to reproduce the Kaggle masks pixel for pixel.
"""
import tempfile
import zipfile
from pathlib import Path

import fastremap
import numpy as np
import torch

from . import common as C


def dihedral(a, k):
    """k in 0..7: rotate by 90*k (k mod 4), then mirror left-right if k >= 4. Works on HxW and HxWxC."""
    a = np.rot90(a, k % 4, axes=(0, 1))
    return np.flip(a, 1) if k >= 4 else a


def dihedral_inv(a, k):
    a = np.flip(a, 1) if k >= 4 else a
    return np.rot90(a, -(k % 4), axes=(0, 1))


def keep_big(lab, px_area, min_area=C.MIN_AREA_UM2):
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    small = ids[counts * px_area < min_area]
    if len(small):
        lab = np.where(np.isin(lab, small), 0, lab)
    return fastremap.renumber(lab)[0].astype(np.int32)


def patch_dim_in():
    """Fork bug: model_loader.build_model_from_dict hard-codes dim_in = 3; build the UNet with the stored dim_in."""
    import instanseg.utils.model_loader as ML
    orig = getattr(ML.build_model_from_dict, "_cryo_orig", ML.build_model_from_dict)

    def build_model_from_dict(d):
        n = d.get("dim_in")
        n = 3 if n in (None, 0, "None") else int(n)
        if d.get("model_str") != "InstanSeg_UNet" or n == 3:
            return orig(d)
        from instanseg.utils.models.InstanSeg_UNet import InstanSeg_UNet
        head = [d["dim_coords"], d["n_sigma"], 1]
        if d["cells_and_nuclei"]:
            out = [head, head] if d.get("multihead") else head + head
        else:
            out = [[d["dim_coords"]], [d["n_sigma"]], [1]] if d.get("multihead") else [head]
        return InstanSeg_UNet(in_channels=n, layers=np.array(d["layers"])[::-1], out_channels=out, norm=d["norm"],
                              dropout=d.get("dropprob", 0.0))

    build_model_from_dict._cryo_orig = orig
    ML.build_model_from_dict = build_model_from_dict


class InstanSegPredictor:
    def __init__(self, run, job, device="cpu"):
        patch_dim_in()
        import instanseg.utils.loss.instanseg_loss as ISL
        from instanseg.utils.model_loader import load_model
        from instanseg.utils.tiling import _instanseg_padding, _recover_padding
        from instanseg.utils.utils import percentile_normalize
        self._pad, self._unpad, self._norm = _instanseg_padding, _recover_padding, percentile_normalize
        cfg = C.job_cfg(run, job)
        self.req, self.tile = cfg["requested_pixel_size"], cfg["tile_size"]
        self.input_kind = cfg.get("input", "composite")
        self.min_area = C.run_info(run)["config"]["min_area_um2"]
        self.device = device
        with tempfile.TemporaryDirectory() as tmp:
            z = zipfile.ZipFile(C.RUNS / run / f"models_only_{run}.zip")
            for name in ("model_weights_best.pth", "experiment_log.csv"):
                Path(tmp, name).write_bytes(z.read(f"{job}/{name}"))
            self.model, md = load_model(folder="", path=tmp, device=device)
        self.model.eval()
        self.method = ISL.InstanSeg(binary_loss_fn_str=md["binary_loss_fn"], seed_loss_fn=md["seed_loss_fn"],
                                    n_sigma=int(md["n_sigma"]), cells_and_nuclei=bool(md["cells_and_nuclei"]),
                                    to_centre=bool(md["to_centre"]), window_size=int(float(md["window_size"])),
                                    dim_coords=int(md["dim_coords"]), device=device,
                                    feature_engineering_function=str(md["feature_engineering"]))
        self.method.initialize_pixel_classifier(self.model)
        assert abs(float(md["pixel_size"]) - self.req) < 1e-6
        self.min_size = max(1, int(0.8 * self.min_area / self.req ** 2))

    @torch.no_grad()
    def labels(self, img, dx):
        H, W = img.shape[:2]
        x, _, pad = C.to_model_space(img, None, dx, self.req, self.tile)
        x = self._norm(x).to(self.device)
        x, pad32 = self._pad(x, extra_pad=0, min_dim=32, ensure_square=False)
        out = self._unpad(self.model(x[None]), pad32).squeeze(0)
        lab = self.method.postprocessing(out, device=self.device, max_seeds=10000,
                                         window_size=self.method.window_size, min_size=self.min_size).squeeze()
        return C.from_model_space(lab, pad, H, W).astype(np.int32)

    def predict(self, img, dx, px_area, tta=1):
        """Returns (identity labels after the area filter, votes = number of TTA variants marking the pixel)."""
        lab0, votes = None, np.zeros(img.shape[:2], np.uint8)
        for k in range(tta):
            lab = keep_big(dihedral_inv(self.labels(np.ascontiguousarray(dihedral(img, k)), dx), k), px_area,
                           self.min_area)
            if k == 0:
                lab0 = lab
            votes += (lab > 0).astype(np.uint8)
        return lab0, votes

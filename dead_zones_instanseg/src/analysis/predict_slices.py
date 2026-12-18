"""Run one trained dead-zone model on chosen slices, exactly as the notebook does (section 5, make_predictor).

The results zip of a run keeps prediction masks of the main model only; this script gives masks of any job
(e.g. cv_001 on zst_001, which that model never saw). Runs on CPU in a few seconds per slice.

Usage (from the workspace root, in an env with the pinned InstanSeg fork, see notebook section 1):
  python -I dead_zones_instanseg/src/analysis/predict_slices.py --job cv_001 \
      --slices zst_001_020,zst_001_021 --out_dir dead_zones_instanseg/results/good_examples/pred_masks
Writes <out_dir>/<job>/<slice>_pred.tif (int32 instance labels at the original 512x512 resolution).
"""
import argparse
import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path

import fastremap
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import instanseg.utils.loss.instanseg_loss as ISL
from instanseg.utils.model_loader import load_model
from instanseg.utils.tiling import _instanseg_padding, _recover_padding
from instanseg.utils.utils import percentile_normalize

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "dead_zones_instanseg" / "InstanSeg_training"


# --- model space: identical to notebook section 2 ---
def model_shape(H, W, pixel_size, req):
    return max(1, round(H * pixel_size / req)), max(1, round(W * pixel_size / req))


def tile_pad(h, w, tile):
    ph, pw = max(0, tile - h), max(0, tile - w)
    return (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)  # left, right, top, bottom


def resize_labels(lab, size):
    lab = torch.as_tensor(lab)
    return TF.resize(lab[None].float(), list(size), interpolation=InterpolationMode.NEAREST_EXACT)[0].round().to(torch.int32)


def to_model_space(img, pixel_size, req, tile):
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
    h, w = model_shape(*x.shape[-2:], pixel_size, req)
    x = TF.resize(x, [h, w], antialias=True)
    pad = tile_pad(h, w, tile)
    if any(pad):
        border = torch.cat([x[:, 0, :], x[:, -1, :], x[:, :, 0], x[:, :, -1]], dim=1)
        fill = border.median(dim=1).values
        x = torch.stack([F.pad(x[c], pad, value=float(fill[c])) for c in range(x.shape[0])])
    return x, pad


def from_model_space(lab_small, pad, H, W):
    l, r, t, b = pad
    lab_small = torch.as_tensor(lab_small)
    lab_small = lab_small[t: lab_small.shape[-2] - b, l: lab_small.shape[-1] - r]
    return resize_labels(lab_small, (H, W)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dead_zones_v6")
    ap.add_argument("--job", required=True)
    ap.add_argument("--slices", required=True, help="comma-separated zst_XXX_YYY")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    run_dir = TASK / "runs" / args.run
    res = zipfile.ZipFile(run_dir / f"dead_zones_results_{args.run}.zip")
    info = json.loads(res.read(f"results/{args.run}/run_info.json"))
    job = next(j for j in info["jobs"] if j["name"] == args.job)
    req, tile, min_area = job["requested_pixel_size"], job["tile_size"], info["config"]["min_area_um2"]

    data = zipfile.ZipFile(TASK / "kaggle_upload" / "cryo6_dead_zones.zip")
    vox = {r["stack"]: r for r in csv.DictReader(io.StringIO(data.read("cryo6_dead_zones/voxel_sizes.csv").decode()))}

    out = Path(args.out_dir) / args.job
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        models = zipfile.ZipFile(run_dir / f"models_only_{args.run}.zip")
        for name in ("model_weights_best.pth", "experiment_log.csv"):
            Path(tmp, name).write_bytes(models.read(f"{args.job}/{name}"))
        model, md = load_model(folder="", path=tmp, device="cpu")
    model.eval()
    method = ISL.InstanSeg(binary_loss_fn_str=md["binary_loss_fn"], seed_loss_fn=md["seed_loss_fn"],
                           n_sigma=int(md["n_sigma"]), cells_and_nuclei=bool(md["cells_and_nuclei"]),
                           to_centre=bool(md["to_centre"]), window_size=int(float(md["window_size"])),
                           dim_coords=int(md["dim_coords"]), device="cpu",
                           feature_engineering_function=str(md["feature_engineering"]))
    method.initialize_pixel_classifier(model)
    assert abs(float(md["pixel_size"]) - req) < 1e-6
    min_size = max(1, int(0.8 * min_area / req ** 2))

    for stem in args.slices.split(","):
        img = tifffile.imread(io.BytesIO(data.read(f"cryo6_dead_zones/images/{stem}.tif")))
        v = vox[stem[:7]]
        dx, px_area = float(v["dx_um"]), float(v["dx_um"]) * float(v["dy_um"])
        H, W = img.shape[:2]
        with torch.no_grad():
            x, pad = to_model_space(img, dx, req, tile)
            x = percentile_normalize(x)
            x, pad32 = _instanseg_padding(x, extra_pad=0, min_dim=32, ensure_square=False)
            o = _recover_padding(model(x[None]), pad32).squeeze(0)
            lab = method.postprocessing(o, device="cpu", max_seeds=10000, window_size=method.window_size,
                                        min_size=min_size).squeeze()
        lab = from_model_space(lab, pad, H, W).astype(np.int32)
        ids, counts = np.unique(lab[lab > 0], return_counts=True)
        small = ids[counts * px_area < min_area]
        if len(small):
            lab = np.where(np.isin(lab, small), 0, lab)
        lab = fastremap.renumber(lab)[0].astype(np.int32)
        tifffile.imwrite(out / f"{stem}_pred.tif", lab, compression="zlib")
        print(f"{args.job} {stem}: {lab.max()} zone(s), {float((lab > 0).sum() * px_area):.0f} um2")


if __name__ == "__main__":
    main()

"""Shared data access and model-space helpers for the dead-zone experiments (read-only access to the data)."""
import csv
import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "dead_zones_instanseg"
TRAINING = TASK / "InstanSeg_training"
RUNS = TRAINING / "runs"
RESULTS = TASK / "results"
MIN_AREA_UM2 = 1500.0


# ---------------------------------------------------------------- data
@lru_cache(maxsize=None)
def data_zip():
    return zipfile.ZipFile(TRAINING / "kaggle_upload" / "cryo6_dead_zones.zip")


@lru_cache(maxsize=None)
def spheroids_zip():
    return zipfile.ZipFile(ROOT / "Data" / "Spheroids.zip")


@lru_cache(maxsize=None)
def vox():
    rows = csv.DictReader(io.StringIO(data_zip().read("cryo6_dead_zones/voxel_sizes.csv").decode()))
    return {r["stack"]: (float(r["dx_um"]), float(r["dy_um"]), float(r["dz_um"])) for r in rows}


def px_area(stack):
    dx, dy, _ = vox()[stack]
    return dx * dy


@lru_cache(maxsize=None)
def all_stems():
    return sorted(Path(n).stem for n in data_zip().namelist() if n.endswith(".tif") and "/images/" in n)


def stack_stems(stack):
    return [s for s in all_stems() if s.startswith(stack + "_")]


def composite(stem):
    return tifffile.imread(io.BytesIO(data_zip().read(f"cryo6_dead_zones/images/{stem}.tif")))


@lru_cache(maxsize=None)
def _tiff_index():
    return {n.split("/")[-2] + "/" + Path(n).stem: n for n in spheroids_zip().namelist()
            if "processed_data/tiff/" in n and n.endswith(".tif")}


_RGB_INDEX = {"green": 1, "grey": 0, "red": 0}  # the channel TIFFs are RGB: green in G, grey in R = G = B, red in R


def channel(stem, name):
    a = tifffile.imread(io.BytesIO(spheroids_zip().read(_tiff_index()[f"{name}/{stem}"])))
    return a[..., _RGB_INDEX[name]] if a.ndim == 3 else a


def build_input(stem, kind="composite"):
    """HxWxC uint8 network input. composite: R=B=grey, G=max(green, grey) (runs v1-v6);
    ch2: green, grey; ch2_z: green, grey of slices z-1, z, z+1 (edge slices repeated)."""
    if kind == "composite":
        return composite(stem)
    if kind == "ch2":
        return np.stack([channel(stem, "green"), channel(stem, "grey")], -1)
    if kind == "ch2_z":
        stems = stack_stems(stem[:7])
        i = stems.index(stem)
        nb = [stems[max(i - 1, 0)], stem, stems[min(i + 1, len(stems) - 1)]]
        return np.concatenate([build_input(s, "ch2") for s in nb], -1)
    raise ValueError(kind)


# ---------------------------------------------------------------- runs
@lru_cache(maxsize=None)
def run_zip(run):
    return zipfile.ZipFile(RUNS / run / f"dead_zones_results_{run}.zip")


@lru_cache(maxsize=None)
def run_info(run):
    return json.loads(run_zip(run).read(f"results/{run}/run_info.json"))


def job_cfg(run, job):
    return next(j for j in run_info(run)["jobs"] if j["name"] == job)


@lru_cache(maxsize=None)
def gt_masks(run="dead_zones_v6"):
    """Cleaned annotation of the curated slices: 1 = zone, 0 = background, -1 = ignore."""
    z = run_zip(run)
    out = {}
    for n in z.namelist():
        if f"results/{run}/gt_masks/" in n and n.endswith("_gt.tif"):
            out[Path(n).stem[:-3]] = tifffile.imread(io.BytesIO(z.read(n))).astype(np.int16)
    return out


# ---------------------------------------------------------------- model space (identical to the notebook)
def model_shape(H, W, pixel_size, req):
    return max(1, round(H * pixel_size / req)), max(1, round(W * pixel_size / req))


def tile_pad(h, w, tile):
    ph, pw = max(0, tile - h), max(0, tile - w)
    return (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)  # left, right, top, bottom


def resize_labels(lab, size):
    lab = torch.as_tensor(lab)
    return TF.resize(lab[None].float(), list(size), interpolation=InterpolationMode.NEAREST_EXACT)[0].round().to(torch.int32)


def to_model_space(img, lab=None, pixel_size=1.0, req=2.5, tile=160):
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
    h, w = model_shape(*x.shape[-2:], pixel_size, req)
    x = TF.resize(x, [h, w], antialias=True)
    y = None if lab is None else resize_labels(lab, (h, w))
    pad = tile_pad(h, w, tile)
    if any(pad):
        border = torch.cat([x[:, 0, :], x[:, -1, :], x[:, :, 0], x[:, :, -1]], dim=1)
        fill = border.median(dim=1).values
        x = torch.stack([F.pad(x[c], pad, value=float(fill[c])) for c in range(x.shape[0])])
        if y is not None:
            y = F.pad(y, pad, value=-1)
    return x, y, pad


def from_model_space(lab_small, pad, H, W):
    l, r, t, b = pad
    lab_small = torch.as_tensor(lab_small)
    lab_small = lab_small[t: lab_small.shape[-2] - b, l: lab_small.shape[-1] - r]
    return resize_labels(lab_small, (H, W)).cpu().numpy()

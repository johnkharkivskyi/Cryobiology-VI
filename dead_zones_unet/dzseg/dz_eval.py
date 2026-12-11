"""Helpers of the dead-zone report (dead_zones_metrics.ipynb), run v8 / annotation v2 of 25.11.2026: data, annotation,
trained models and their saved predictions, post-processing for small zones, classical baseline, metrics.
CPU is enough.

Recipes are the ones of the training notebook instanseg_dead_zones.ipynb (run v8): model space and inference = its
sections 2-3 (cryo_common.py / cryo_infer.py). Instance metrics follow the 2025 report (section 4.2): IoU matrix ->
Hungarian matching at a threshold -> TP / FP / FN summed over all slices.
The previous version of this module (runs v6 / v7, old annotation) is kept in archive_v6v7/.
"""
import contextlib
import csv
import io
import json
import platform
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import fastremap
import numpy as np
import pandas as pd
import tifffile
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from stardist import matching as SM
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

MIN_AREA_UM2 = 10.0  # predicted objects smaller than this are dropped by the model wrapper (training notebook v8)
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
# 4-fold cross-validation of run v8 over the 20 stacks with normal staining (same as the training notebook)
FOLDS = {
    "f1": ["zst_002", "zst_008", "zst_019", "zst_020", "zst_022"],
    "f2": ["zst_001", "zst_003", "zst_016", "zst_025", "zst_029"],
    "f3": ["zst_004", "zst_006", "zst_018", "zst_021", "zst_030"],
    "f4": ["zst_005", "zst_007", "zst_014", "zst_015", "zst_023"],
}
VAL = {"f1": ["zst_003", "zst_025"], "f2": ["zst_006", "zst_018"], "f3": ["zst_007", "zst_015"],
       "f4": ["zst_019", "zst_020"]}
FOLD_OF = {s: f for f, ss in FOLDS.items() for s in ss}


# ------------------------------------------------------------------ files: a folder or a zip archive
class Source:
    """Files of a folder or of a zip archive, addressed relative to the folder that holds `marker`
    (a relative path such as "images/zst_001_001.tif")."""

    def __init__(self, path, marker):
        self.path = Path(path)
        depth = len(Path(marker).parts)
        if self.path.is_dir():
            hits = sorted((p for p in self.path.rglob(Path(marker).name) if p.as_posix().endswith("/" + marker)),
                          key=lambda p: len(p.parts))
            if not hits:
                raise FileNotFoundError(f"{marker} not found under {self.path}")
            self.zip, self.root = None, hits[0].parents[depth - 1]
        else:
            self.zip = zipfile.ZipFile(self.path)
            self._names = set(self.zip.namelist())
            hits = sorted((n for n in self._names if n == marker or n.endswith("/" + marker)), key=len)
            if not hits:
                raise FileNotFoundError(f"{marker} not found in {self.path}")
            self.root = hits[0][: len(hits[0]) - len(marker)]

    def read(self, rel):
        return (self.root / rel).read_bytes() if self.zip is None else self.zip.read(self.root + rel)

    def exists(self, rel):
        return (self.root / rel).exists() if self.zip is None else (self.root + rel) in self._names

    def names(self, prefix):
        if self.zip is None:
            return sorted(p.relative_to(self.root).as_posix() for p in (self.root / prefix).rglob("*") if p.is_file())
        start = self.root + prefix
        return sorted(n[len(self.root):] for n in self._names if n.startswith(start) and not n.endswith("/"))


def locate(candidates, marker):
    """The first candidate (folder or zip) that holds `marker`."""
    for c in candidates:
        if c and Path(c).exists():
            try:
                return Source(c, marker)
            except (FileNotFoundError, zipfile.BadZipFile):
                pass
    raise FileNotFoundError(f"{marker}: not found in any of {[str(c) for c in candidates]}")


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


# ------------------------------------------------------------------ data and annotation v2
def rasterize(anns, shape=(512, 512)):
    m = np.zeros(shape, np.uint16)
    for k, a in enumerate(anns, 1):
        for seg in a["segmentation"]:
            p = np.round(np.asarray(seg, float).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(m, [p], k)
    return m.astype(np.int32)


class Data:
    """Dataset cryo6_dead_zones (images/ = composite, channels/{green,grey}/, voxel_sizes.csv) + annotation v2
    (instances_dead_zones_v2.json, slices_v2.csv)."""

    def __init__(self, src, labels_src, cache=500):
        self.src = src
        rows = csv.DictReader(io.StringIO(src.read("voxel_sizes.csv").decode()))
        self.vox = {r["stack"]: (float(r["dx_um"]), float(r["dy_um"]), float(r["dz_um"])) for r in rows}
        self.stems = sorted(Path(n).stem for n in src.names("images/") if n.endswith(".tif"))
        self.slices = pd.read_csv(io.BytesIO(labels_src.read("slices_v2.csv"))).set_index("slice")
        self.coco = json.loads(labels_src.read("instances_dead_zones_v2.json").decode("utf-8"))
        assert set(self.slices.index) == set(self.stems), "images and annotation v2 do not match"
        self.quality = self.slices.groupby("stack").stack_quality.first().to_dict()
        self.annotator = self.slices.groupby("stack").annotator.first().to_dict()
        self.stacks = sorted(self.vox)
        self.good_stacks = [s for s in self.stacks if self.quality[s] == "good"]
        self.low_dye_stacks = [s for s in self.stacks if self.quality[s] != "good"]
        id2stem = {im["id"]: Path(im["file_name"]).stem for im in self.coco["images"]}
        self.polygons = defaultdict(list)
        for a in self.coco["annotations"]:
            self.polygons[id2stem[a["image_id"]]].append(a)
        self._cache, self._cache_size, self._labels = {}, cache, None

    def stack_stems(self, stack):
        return [s for s in self.stems if s[:7] == stack]

    def dx(self, stack):
        return self.vox[stack][0]

    def dz(self, stack):
        return self.vox[stack][2]

    def px_area(self, stack):
        dx, dy, _ = self.vox[stack]
        return dx * dy

    def _tif(self, rel):
        if rel not in self._cache:
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[rel] = tifffile.imread(io.BytesIO(self.src.read(rel)))
        return self._cache[rel]

    def composite(self, stem):
        # RGB 512x512: R = B = grey (transmitted light), G = max(green FDA, grey)
        return self._tif(f"images/{stem}.tif")

    def channel(self, stem, name):
        return self._tif(f"channels/{name}/{stem}.tif")

    def input(self, stem, kind):
        """HxWxC uint8 network input: composite (3 channels) or ch2 (green, grey)."""
        if kind == "composite":
            return self.composite(stem)
        if kind == "ch2":
            return np.stack([self.channel(stem, "green"), self.channel(stem, "grey")], -1)
        raise ValueError(kind)

    @property
    def labels(self):
        """slice -> int32 instance mask of annotation v2 (0 = background, 1..n = zones), for all 402 slices."""
        if self._labels is None:
            self._labels = {s: fastremap.renumber(rasterize(self.polygons.get(s, [])))[0].astype(np.int32)
                            for s in self.stems}
        return self._labels


# ------------------------------------------------------------------ model space (training notebook v8, section 2)
def model_shape(H, W, pixel_size, req):
    return max(1, round(H * pixel_size / req)), max(1, round(W * pixel_size / req))


def resize_labels(lab, size):
    lab = torch.as_tensor(lab)
    return TF.resize(lab[None].float(), list(size), interpolation=InterpolationMode.NEAREST_EXACT)[0].round().to(
        torch.int32)


def to_model_space(img, lab=None, pixel_size=1.0, req=1.0, tile=256, mult=1):
    """HxWxC uint8 image (and HxW labels) -> Cxhxw float tensor (integer values 0..255) at `req` um/px, padded with
    the border median to >= tile and to a multiple of `mult`; returns (x, y, pad)."""
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()
    h, w = model_shape(*x.shape[-2:], pixel_size, req)
    x = TF.resize(x, [h, w], antialias=True).round().clamp(0, 255)
    y = None if lab is None else resize_labels(lab, (h, w))
    H2, W2 = -(-max(h, tile) // mult) * mult, -(-max(w, tile) // mult) * mult
    pad = ((W2 - w) // 2, W2 - w - (W2 - w) // 2, (H2 - h) // 2, H2 - h - (H2 - h) // 2)  # left, right, top, bottom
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


def union_labels(*labs):
    """Ensemble of several models on one slice: pixels marked by any of them -> connected components = zones."""
    m = np.zeros(np.shape(labs[0]), bool)
    for lab in labs:
        m |= np.asarray(lab) > 0
    return ndi.label(m)[0].astype(np.int32)


def keep_big(lab, px_area, min_area=MIN_AREA_UM2):
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    small = ids[counts * px_area < min_area]
    if len(small):
        lab = np.where(np.isin(lab, small), 0, lab)
    return fastremap.renumber(np.asarray(lab, np.int32))[0].astype(np.int32)


# ------------------------------------------------------------------ trained models and saved predictions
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


def run_jobs(src):
    """jobs.json of a models_only_<run>.zip -> (job name -> config, job name -> training status, run config)."""
    j = json.loads(src.read("jobs.json").decode("utf-8"))
    jobs = {}
    for jb in j["jobs"]:
        jobs[jb["name"]] = dict(input=jb.get("input", "composite"), kind=jb.get("kind", "instanseg"),
                                variant=jb.get("variant"), fold=jb.get("fold"),
                                requested_pixel_size=float(jb["requested_pixel_size"]), tile_size=int(jb["tile_size"]),
                                holdout=list(jb.get("holdout", [])), val=list(jb.get("val", [])),
                                low_dye_train=bool(jb.get("low_dye_train", False)), final=bool(jb.get("final", False)))
    return jobs, j.get("status", {}), j.get("cfg", {})


class InstanSegModel:
    """Trained InstanSeg model: full slice -> model space -> percentile normalisation -> network -> InstanSeg
    post-processing -> labels at the original resolution, objects >= min_area (identical to cryo_infer.make_predictor
    of the training notebook v8)."""

    def __init__(self, src, job, cfg, device="cpu", min_area=MIN_AREA_UM2):
        import instanseg.utils.loss.instanseg_loss as ISL
        from instanseg.utils.model_loader import load_model
        from instanseg.utils.tiling import _instanseg_padding, _recover_padding
        from instanseg.utils.utils import percentile_normalize
        patch_dim_in()
        self._pad, self._unpad, self._norm = _instanseg_padding, _recover_padding, percentile_normalize
        self.input, self.req, self.tile, self.device = cfg["input"], cfg["requested_pixel_size"], cfg["tile_size"], device
        self.min_area = min_area
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):  # silence the loader
            for name in ("model_weights_best.pth", "experiment_log.csv"):
                Path(tmp, name).write_bytes(src.read(f"{job}/{name}"))
            self.model, md = load_model(folder="", path=tmp, device=device)
        self.model.eval()
        self.method = ISL.InstanSeg(binary_loss_fn_str=md["binary_loss_fn"], seed_loss_fn=md["seed_loss_fn"],
                                    n_sigma=int(md["n_sigma"]), cells_and_nuclei=bool(md["cells_and_nuclei"]),
                                    to_centre=bool(md["to_centre"]), window_size=int(float(md["window_size"])),
                                    dim_coords=int(md["dim_coords"]), device=device,
                                    feature_engineering_function=str(md["feature_engineering"]))
        self.method.initialize_pixel_classifier(self.model)
        assert abs(float(md["pixel_size"]) - self.req) < 1e-6
        self.min_size = max(1, int(0.8 * min_area / self.req ** 2))

    @torch.no_grad()
    def raw(self, img, dx):
        H, W = img.shape[:2]
        x, _, pad = to_model_space(img, None, dx, self.req, self.tile)
        x = self._norm(x).to(self.device)
        x, pad32 = self._pad(x, extra_pad=0, min_dim=32, ensure_square=False)
        out = self._unpad(self.model(x[None]), pad32).squeeze(0)
        lab = self.method.postprocessing(out, device=self.device, max_seeds=10000,
                                         window_size=self.method.window_size, min_size=self.min_size).squeeze()
        return from_model_space(lab, pad, H, W).astype(np.int32)

    def predict(self, img, dx):
        return keep_big(self.raw(img, dx), dx * dx, self.min_area)


class SavedPredictions:
    """infer_<run>.zip of the training notebook: <job>/<slice>.npz with lab0 (plain prediction at the original
    resolution, objects >= min_area_um2 of the run)."""

    def __init__(self, src):
        self.src = src

    def get(self, job, stem):
        return np.load(io.BytesIO(self.src.read(f"{job}/{stem}.npz")))["lab0"].astype(np.int32)

    def has(self, job, stem):
        return self.src.exists(f"{job}/{stem}.npz")


def cv_assignment(jobs, variant, data, low_dye_fold="f1"):
    """slice -> job of `variant` whose predictions score it: every stack with normal staining by the fold model that
    held it out; weakly stained stacks by the `low_dye_fold` model if this variant never trained on them."""
    by_fold = {j["fold"]: name for name, j in jobs.items() if j["variant"] == variant}
    out = {}
    for s in data.stems:
        st = s[:7]
        if st in FOLD_OF:
            out[s] = by_fold[FOLD_OF[st]]
        elif not jobs[by_fold[low_dye_fold]]["low_dye_train"]:
            out[s] = by_fold[low_dye_fold]
    return out


# ------------------------------------------------------------------ classical baseline (no training)
def _otsu(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return float(centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def tissue_mask(green, dx, sigma_um=4.0, close_um=10.0, min_level=10.0):
    """Live tissue of the spheroid: smoothed green above Otsu (at least `min_level`), closed, holes filled."""
    g = ndi.gaussian_filter(np.asarray(green, np.float32), sigma_um / dx)
    live = g > max(_otsu(g), min_level)
    r = max(1, int(round(close_um / dx)))
    closed = ndi.binary_closing(np.pad(live, r + 1), structure=_disk(r))[r + 1:-(r + 1), r + 1:-(r + 1)]
    return ndi.binary_fill_holes(closed), live


class ClassicalModel:
    """A dead zone = a dark spot inside live tissue: pixels of the tissue mask whose smoothed green is below `k` times
    the local mean green (Gaussian, `bg_um`) -> connected components of `min_area`..`max_area` um2."""
    input = "green"

    def __init__(self, k=0.5, sigma_um=1.5, bg_um=15.0, min_area=20.0, max_area=5000.0, erode_um=3.0):
        self.k, self.sigma_um, self.bg_um = k, sigma_um, bg_um
        self.min_area, self.max_area, self.erode_um = min_area, max_area, erode_um

    def predict(self, green, dx):
        g = np.asarray(green, np.float32)
        tissue, _ = tissue_mask(g, dx)
        e = max(1, int(round(self.erode_um / dx)))
        tissue = ndi.binary_erosion(tissue, structure=_disk(e))
        sm = ndi.gaussian_filter(g, self.sigma_um / dx)
        local = ndi.gaussian_filter(g, self.bg_um / dx)
        lab = ndi.label((sm < self.k * local) & tissue)[0].astype(np.int32)
        ids, cnt = np.unique(lab[lab > 0], return_counts=True)
        a = cnt * dx * dx
        bad = ids[(a < self.min_area) | (a > self.max_area)]
        if len(bad):
            lab[np.isin(lab, bad)] = 0
        return fastremap.renumber(lab)[0].astype(np.int32)


# ------------------------------------------------------------------ post-processing for small zones
POST_DEFAULT = dict(min_area=10.0, max_area=None, ring=None, z3d=False)


def _border_band(shape, width):
    b = np.zeros(shape, bool)
    b[:width], b[-width:], b[:, :width], b[:, -width:] = True, True, True, True
    return b


def object_table(lab, green, dx, ring_um=4.0, border_px=4):
    """One row per predicted object: area (um2), touches the image border, ring = mean green in a ring of `ring_um`
    around the object divided by the median green of the live tissue of the slice (~1: the zone lies among live
    cells; ~0: among dark background or inside a dark core), contrast = mean green inside / mean green of the ring."""
    ids = np.unique(lab[lab > 0])
    if not len(ids):
        return pd.DataFrame(columns=["id", "area_um2", "border", "ring", "contrast"])
    g = np.asarray(green, np.float32)
    tissue, live = tissue_mask(g, dx)
    level = float(np.median(g[live])) if live.any() else float(g.max() or 1.0)
    r = max(1, int(round(ring_um / dx)))
    band = _border_band(lab.shape, border_px)
    rows = []
    for k in ids:
        m = lab == k
        ys, xs = np.nonzero(m)
        y0, y1 = max(0, ys.min() - r - 1), min(lab.shape[0], ys.max() + r + 2)
        x0, x1 = max(0, xs.min() - r - 1), min(lab.shape[1], xs.max() + r + 2)
        mm = m[y0:y1, x0:x1]
        ring = ndi.binary_dilation(mm, structure=_disk(r)) & ~mm & (lab[y0:y1, x0:x1] == 0)
        gg = g[y0:y1, x0:x1]
        ring_mean = float(gg[ring].mean()) if ring.any() else 0.0
        rows.append(dict(id=int(k), area_um2=float(m.sum() * dx * dx), border=bool((m & band).any()),
                         ring=ring_mean / max(level, 1e-3), contrast=float(gg[mm].mean()) / max(ring_mean, 1e-3)))
    return pd.DataFrame(rows)


def z_links(labs, min_overlap=0.1):
    """labs: 2D label arrays of one stack in z order -> set of linked (z, id) pairs of neighbouring slices (overlap
    >= `min_overlap` of the smaller object)."""
    links = defaultdict(set)
    for z in range(len(labs) - 1):
        a, b = labs[z], labs[z + 1]
        both = (a > 0) & (b > 0)
        if not both.any():
            continue
        pairs, inter = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
        area_a = dict(zip(*np.unique(a[a > 0], return_counts=True)))
        area_b = dict(zip(*np.unique(b[b > 0], return_counts=True)))
        for (ka, kb), n in zip(pairs.T, inter):
            if n / min(area_a[ka], area_b[kb]) >= min_overlap:
                links[(z, int(ka))].add((z + 1, int(kb)))
                links[(z + 1, int(kb))].add((z, int(ka)))
    return links


def keep_ids(table, cfg):
    """Object ids of one slice that pass the 2D filters of `cfg` (min_area, max_area, ring)."""
    t = table
    ok = t.area_um2 >= cfg.get("min_area", 0)
    if cfg.get("max_area"):
        ok &= t.area_um2 <= cfg["max_area"]
    if cfg.get("ring") is not None:
        ok &= t.ring >= cfg["ring"]
    return set(t.id[ok].astype(int))


def postprocess(preds, data, cfg, tables=None):
    """preds: slice -> labels. 2D filters per slice, then (z3d) drop objects without a linked kept object on a
    neighbouring slice. Returns slice -> renumbered labels."""
    out = {}
    by_stack = defaultdict(list)
    for s in sorted(preds):
        by_stack[s[:7]].append(s)
    for stack, stems in by_stack.items():
        dx = data.dx(stack)
        kept = []
        for s in stems:
            t = tables[s] if tables is not None else object_table(preds[s], data.channel(s, "green"), dx)
            kept.append(keep_ids(t, cfg))
        if cfg.get("z3d"):
            links = z_links([preds[s] for s in stems])
            kept = [{k for k in kz if any(k2 in kept[z2] for z2, k2 in links.get((z, k), ()))}
                    for z, kz in enumerate(kept)]
        for s, kz in zip(stems, kept):
            lab = np.where(np.isin(preds[s], list(kz)), preds[s], 0) if kz else np.zeros_like(preds[s])
            out[s] = fastremap.renumber(lab.astype(np.int32))[0].astype(np.int32)
    return out


# ------------------------------------------------------------------ fast scoring of many post-processing settings
def _iou_matrix(gt, pr):
    """IoU between every annotated zone (rows, ids 1..n) and every predicted object (columns, ids of pr)."""
    gids, pids = np.unique(gt[gt > 0]), np.unique(pr[pr > 0])
    if not len(gids) or not len(pids):
        return np.zeros((len(gids), len(pids))), gids, pids
    both = (gt > 0) & (pr > 0)
    ga = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    pa = dict(zip(*np.unique(pr[pr > 0], return_counts=True)))
    gi, pi = {g: i for i, g in enumerate(gids)}, {p: i for i, p in enumerate(pids)}
    m = np.zeros((len(gids), len(pids)))
    if both.any():
        pairs, inter = np.unique(np.stack([gt[both], pr[both]]), axis=1, return_counts=True)
        for (g, p), n in zip(pairs.T, inter):
            m[gi[g], pi[p]] = n / (ga[g] + pa[p] - n)
    return m, gids, pids


def match_tp(iou, thresh):
    """Number of one-to-one matches with IoU >= thresh (same rule as stardist.matching)."""
    n_true, n_pred = iou.shape
    n = min(n_true, n_pred)
    if n == 0 or not np.any(iou >= thresh):
        return 0
    costs = -(iou >= thresh).astype(float) - iou / (2 * n)
    ti, pi = linear_sum_assignment(costs)
    return int(np.count_nonzero(iou[ti, pi] >= thresh))


class FastScorer:
    """Pre-computes, for the predictions of one system on a set of slices, the IoU matrix, the pixel overlap and the
    features of every predicted object, so that many post-processing settings can be scored quickly."""

    def __init__(self, data, preds, stems):
        self.data, self.stems = data, list(stems)
        self.preds = {s: preds[s] for s in self.stems}
        self.tables, self.iou, self.ovl, self.gpx, self.ngt = {}, {}, {}, {}, {}
        for s in self.stems:
            gt, pr = data.labels[s], self.preds[s]
            t = object_table(pr, data.channel(s, "green"), data.dx(s[:7]))
            m, gids, pids = _iou_matrix(gt, pr)
            self.tables[s] = t
            self.iou[s] = (m, list(map(int, pids)))
            ov = dict(zip(*np.unique(pr[(pr > 0) & (gt > 0)], return_counts=True)))
            ar = dict(zip(*np.unique(pr[pr > 0], return_counts=True)))
            self.ovl[s] = {int(k): (int(ar[k]), int(ov.get(k, 0))) for k in ar}
            self.gpx[s], self.ngt[s] = int((gt > 0).sum()), len(gids)
        by_stack = defaultdict(list)
        for s in sorted(self.stems):
            by_stack[s[:7]].append(s)
        self.by_stack = by_stack
        self.links = {st: z_links([self.preds[s] for s in ss]) for st, ss in by_stack.items()}

    def kept(self, cfg):
        out = {}
        for st, ss in self.by_stack.items():
            kz = [keep_ids(self.tables[s], cfg) for s in ss]
            if cfg.get("z3d"):
                links = self.links[st]
                kz = [{k for k in k0 if any(k2 in kz[z2] for z2, k2 in links.get((z, k), ()))} for z, k0 in enumerate(kz)]
            out.update(zip(ss, kz))
        return out

    def score(self, cfg, stems=None, thresh=0.5):
        """Pooled TP / FP / FN at `thresh`, pixel TP / FP / FN, slice detection over `stems` (default: all)."""
        kept = self.kept(cfg)
        r = defaultdict(int)
        for s in (self.stems if stems is None else stems):
            m, pids = self.iou[s]
            cols = [i for i, p in enumerate(pids) if p in kept[s]]
            tp = match_tp(m[:, cols], thresh) if cols and m.shape[0] else 0
            r["tp"] += tp
            r["fp"] += len(kept[s]) - tp
            r["fn"] += self.ngt[s] - tp
            ptp = sum(self.ovl[s][k][1] for k in kept[s])
            pall = sum(self.ovl[s][k][0] for k in kept[s])
            r["ptp"] += ptp
            r["pfp"] += pall - ptp
            r["pfn"] += self.gpx[s] - ptp
            r["slices"] += 1
            r["gt_slices"] += self.ngt[s] > 0
            r["found_slices"] += (self.ngt[s] > 0) and len(kept[s]) > 0
            r["false_slices"] += (self.ngt[s] == 0) and len(kept[s]) > 0
        return summarize_counts(r)


def summarize_counts(r):
    tp, fp, fn = r["tp"], r["fp"], r["fn"]
    out = dict(r)
    out.update(precision=_div(tp, tp + fp), recall=_div(tp, tp + fn), f1=_div(2 * tp, 2 * tp + fp + fn),
               accuracy=_div(tp, tp + fp + fn), dice=_div(2 * r["ptp"], 2 * r["ptp"] + r["pfp"] + r["pfn"]))
    return out


def post_grid(min_areas=(10, 20, 40, 80), max_areas=(None, 3000), rings=(None, 0.3, 0.5, 0.7), z3d=(False, True)):
    return [dict(min_area=float(a), max_area=b, ring=c, z3d=d)
            for a in min_areas for b in max_areas for c in rings for d in z3d]


def nested_choice(scorer, grid, folds=FOLDS, key="f1"):
    """For every test fold: the setting with the best pooled `key` on the other folds (ties: earlier in grid).
    Returns (fold -> chosen setting, pooled counts over all folds with the chosen settings)."""
    stems_of = {f: [s for s in scorer.stems if s[:7] in ss] for f, ss in folds.items()}
    chosen, total = {}, defaultdict(int)
    for f in folds:
        other = [s for g, ss in stems_of.items() if g != f for s in ss]
        best = max(grid, key=lambda c: (np.nan_to_num(scorer.score(c, other)[key], nan=-1), -grid.index(c)))
        chosen[f] = best
        r = scorer.score(best, stems_of[f])
        for k in ("tp", "fp", "fn", "ptp", "pfp", "pfn", "slices", "gt_slices", "found_slices", "false_slices"):
            total[k] += r[k]
    return chosen, summarize_counts(total)


# ------------------------------------------------------------------ metrics (report tables)
def scoring_pair(gt, pr):
    return (fastremap.renumber(np.asarray(gt, np.int32))[0], fastremap.renumber(np.asarray(pr, np.int32))[0])


def instance_table(pairs, thresholds=IOU_THRESHOLDS):
    """2025 report, section 4.2: for every IoU threshold the zones are matched one-to-one (Hungarian algorithm on the
    IoU matrix, a match counts if IoU >= threshold); TP / FP / FN are summed over all slices, then
    Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R), Accuracy = TP/(TP+FP+FN)."""
    gts, prs = [g for g, _ in pairs], [p for _, p in pairs]
    rows = []
    for t in thresholds:
        s = SM.matching_dataset(gts, prs, thresh=t, by_image=False, show_progress=False)
        rows.append({"Thresh (IoU)": t, "TP": int(s.tp), "FP": int(s.fp), "FN": int(s.fn),
                     "Precision": float(s.precision), "Recall": float(s.recall), "F1": float(s.f1),
                     "Accuracy": float(s.accuracy)})
    return pd.DataFrame(rows)


def _div(a, b):
    return float(a / b) if b else float("nan")


def zone_metrics(data, preds, stems):
    """Task-specific metrics on the scored slices: pixel Dice / IoU summed over slices, slice-level detection, number
    of zones and total zone area of the model / of the annotation."""
    tp = fp = fn = 0
    found = missed = false_zone = clean = 0
    n_gt = n_pr = 0
    a_gt = a_pr = 0.0
    for s in stems:
        g, p = data.labels[s], preds[s]
        gb, pb = g > 0, p > 0
        tp += int((gb & pb).sum())
        fp += int((~gb & pb).sum())
        fn += int((gb & ~pb).sum())
        if gb.any():
            found += int(pb.any())
            missed += int(not pb.any())
        else:
            false_zone += int(pb.any())
            clean += int(not pb.any())
        n_gt += int(g.max())
        n_pr += len(np.unique(p[p > 0]))
        a_gt += gb.sum() * data.px_area(s[:7])
        a_pr += pb.sum() * data.px_area(s[:7])
    return {"Dice (пікселі)": _div(2 * tp, 2 * tp + fp + fn), "IoU (пікселі)": _div(tp, tp + fp + fn),
            "зрізи із зонами: знайдено": found, "зрізи із зонами: пропущено": missed,
            "зрізи без зон: хибні зони": false_zone, "зрізи без зон: чисто": clean,
            "зон: модель / розмітка": f"{n_pr} / {n_gt}", "площа: модель / розмітка": _div(a_pr, a_gt)}


def per_group_table(data, preds, stems, group, thr=0.5, name="Стек"):
    """Instance metrics at one IoU threshold for every group of slices (group(slice) -> key), plus the number of
    zones and the total zone area (um2) of the annotation and of the model."""
    rows = []
    groups = defaultdict(list)
    for s in stems:
        groups[group(s)].append(s)
    for key in sorted(groups):
        ss = groups[key]
        pairs = [scoring_pair(data.labels[s], preds[s]) for s in ss]
        t = instance_table(pairs, [thr]).iloc[0]
        a_g = sum((g > 0).sum() * data.px_area(s[:7]) for s, (g, _) in zip(ss, pairs))
        a_p = sum((p > 0).sum() * data.px_area(s[:7]) for s, (_, p) in zip(ss, pairs))
        rows.append({name: key, "Зрізів": len(ss), "Зон у розмітці": int(t.TP + t.FN), "Зон у моделі": int(t.TP + t.FP),
                     "TP": int(t.TP), "FP": int(t.FP), "FN": int(t.FN),
                     "Precision": t.Precision if t.TP + t.FP else np.nan, "Recall": t.Recall if t.TP + t.FN else np.nan,
                     "F1": t.F1 if t.TP + t.FP + t.FN else np.nan,
                     "Площа зон: модель / розмітка": _div(a_p, a_g)})
    return pd.DataFrame(rows)


def stack_report(data, preds, stack, min_overlap=0.1):
    """What the stack script reports: 3D zones (objects of neighbouring slices linked by overlap), number of zones,
    area per slice (um2) and volume (Cavalieri, dz * sum of areas, um3), also for the annotation."""
    stems = data.stack_stems(stack)
    out = {}
    for name, labs in (("model", [preds[s] for s in stems]), ("annotation", [data.labels[s] for s in stems])):
        links = z_links(labs, min_overlap)
        parent = {}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for z, lab in enumerate(labs):
            for k in np.unique(lab[lab > 0]):
                parent[(z, int(k))] = (z, int(k))
        for a, bs in links.items():
            for b in bs:
                parent[find(a)] = find(b)
        n3d = len({find(n) for n in parent})
        areas = [float((lab > 0).sum() * data.px_area(stack)) for lab in labs]
        out[name] = dict(zones_3d=n3d, zones_2d=sum(len(np.unique(l[l > 0])) for l in labs),
                         slices_with_zone=sum(a > 0 for a in areas), area_um2=areas,
                         volume_um3=data.dz(stack) * sum(areas))
    return out


# ------------------------------------------------------------------ pictures
def outline(mask, width=1):
    m = np.asarray(mask, np.uint8)
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return (cv2.dilate(m, k) - cv2.erode(m, k)) > 0


def overlay(img, layers, width=1):
    """RGB copy of `img` with the contours of each (mask, rgb colour) drawn over it."""
    out = np.array(img, np.uint8, copy=True)
    for mask, color in layers:
        out[outline(mask, width)] = color
    return out


def crop_box(masks, shape=(512, 512), pad=40, min_size=200):
    """(row slice, column slice) around the union of `masks`, padded; the whole frame if all masks are empty."""
    m = np.zeros(shape, bool)
    for x in masks:
        m |= np.asarray(x) > 0
    if not m.any():
        return slice(0, shape[0]), slice(0, shape[1])
    ys, xs = np.nonzero(m)
    out = []
    for lo, hi, n in ((ys.min(), ys.max(), shape[0]), (xs.min(), xs.max(), shape[1])):
        size = max(hi - lo + 1 + 2 * pad, min_size)
        c = (lo + hi) // 2
        a = int(np.clip(c - size // 2, 0, max(0, n - size)))
        out.append(slice(a, min(n, a + size)))
    return tuple(out)


def timed(fn, *args):
    t = time.perf_counter()
    r = fn(*args)
    return r, time.perf_counter() - t

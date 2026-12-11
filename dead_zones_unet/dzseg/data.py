"""Data of the dead-zone task: slices (composite / green / grey), voxel sizes, annotation v2 and the fixed 4-fold
cross-validation over the 20 stacks with normal staining.

The folds and validation stacks are the ones of the InstanSeg runs v8-v10 and of dz_eval.py, so metrics of every
system are computed on the same 282 slices / 374 zones and are directly comparable.
"""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

FOLDS = {
    "f1": ["zst_002", "zst_008", "zst_019", "zst_020", "zst_022"],
    "f2": ["zst_001", "zst_003", "zst_016", "zst_025", "zst_029"],
    "f3": ["zst_004", "zst_006", "zst_018", "zst_021", "zst_030"],
    "f4": ["zst_005", "zst_007", "zst_014", "zst_015", "zst_023"],
}
VAL = {"f1": ["zst_003", "zst_025"], "f2": ["zst_006", "zst_018"], "f3": ["zst_007", "zst_015"],
       "f4": ["zst_019", "zst_020"]}  # epoch choice: 2 stacks of another fold
FOLD_OF = {s: f for f, ss in FOLDS.items() for s in ss}


def find_root(roots, marker):
    """First folder under one of `roots` that holds the relative path `marker` (Kaggle mounts a dataset somewhere
    below /kaggle/input, the depth changed over time)."""
    marker = Path(marker)
    for root in map(Path, roots):
        if not root.exists():
            continue
        if (root / marker).exists():
            return root
        hits = sorted((p for p in root.rglob(marker.name) if p.as_posix().endswith(marker.as_posix())),
                      key=lambda p: len(p.parts))
        if hits:
            return hits[0].parents[len(marker.parts) - 1]
    raise FileNotFoundError(f"{marker} not found under {[str(r) for r in roots]}")


def renumber(lab):
    """Labels -> 1..n in increasing order of the old ids (0 stays background)."""
    lab = np.asarray(lab)
    ids = np.unique(lab[lab > 0])
    if not len(ids):
        return np.zeros(lab.shape, np.int32)
    lut = np.zeros(int(ids.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lut[np.clip(lab, 0, None)]


def rasterize(anns, shape=(512, 512)):
    """COCO polygons -> instance mask, the same rule as dz_eval.rasterize (cv2.fillPoly in annotation order, a later
    polygon covers an earlier one)."""
    m = np.zeros(shape, np.uint16)
    for k, a in enumerate(anns, 1):
        for seg in a["segmentation"]:
            p = np.round(np.asarray(seg, float).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(m, [p], k)
    return renumber(m.astype(np.int32))


# ------------------------------------------------------------------ live tissue (crop sampling), as in dz_eval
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
    """Live tissue of the spheroid: smoothed green above Otsu (>= min_level), closed, holes filled."""
    g = ndi.gaussian_filter(np.asarray(green, np.float32), sigma_um / dx)
    live = g > max(_otsu(g), min_level)
    r = max(1, int(round(close_um / dx)))
    closed = ndi.binary_closing(np.pad(live, r + 1), structure=_disk(r))[r + 1:-(r + 1), r + 1:-(r + 1)]
    return ndi.binary_fill_holes(closed)


# ------------------------------------------------------------------ dataset
class Data:
    """Dataset cryo6_dead_zones (images/ = composite, channels/{green,grey}/, voxel_sizes.csv) + annotation v2
    (instances_dead_zones_v2.json, slices_v2.csv)."""

    def __init__(self, data_dir, labels_dir=None):
        """labels_dir None: new, unannotated data (tools/predict.py): images/<stack>_<z>.tif with a 7-character
        stack id, every stack counted as 'good', no zones."""
        self.data_dir = Path(data_dir)
        self.labels_dir = Path(labels_dir) if labels_dir is not None else None
        vox = pd.read_csv(self.data_dir / "voxel_sizes.csv").set_index("stack")
        self.vox = {s: (float(r.dx_um), float(r.dy_um), float(r.dz_um)) for s, r in vox.iterrows()}
        self.polygons = defaultdict(list)
        if self.labels_dir is not None:
            self.slices = pd.read_csv(self.labels_dir / "slices_v2.csv").set_index("slice")
            coco = json.loads((self.labels_dir / "instances_dead_zones_v2.json").read_text(encoding="utf-8"))
            id2stem = {im["id"]: Path(im["file_name"]).stem for im in coco["images"]}
            for a in coco["annotations"]:
                self.polygons[id2stem[a["image_id"]]].append(a)
            self.stems = sorted(p.stem for p in (self.data_dir / "images").glob("zst_*.tif"))
            assert set(self.stems) == set(self.slices.index), "images and annotation v2 do not match"
            self.quality = self.slices.groupby("stack").stack_quality.first().to_dict()
            self.annotator = self.slices.groupby("stack").annotator.first().to_dict()
        else:
            self.stems = sorted(p.stem for p in (self.data_dir / "images").glob("*.tif"))
            missing = sorted({s[:7] for s in self.stems} - set(self.vox))
            assert not missing, f"stacks without a row in voxel_sizes.csv: {missing}"
            self.slices = pd.DataFrame({"stack": [s[:7] for s in self.stems]}, index=self.stems)
            self.quality = {s[:7]: "good" for s in self.stems}
            self.annotator = {s[:7]: "-" for s in self.stems}
        self.stacks = sorted({s[:7] for s in self.stems})
        self.good_stacks = [s for s in self.stacks if self.quality[s] == "good"]
        self.low_dye_stacks = [s for s in self.stacks if self.quality[s] != "good"]
        self.by_stack = defaultdict(list)
        for s in self.stems:
            self.by_stack[s[:7]].append(s)
        for st in self.by_stack:
            self.by_stack[st].sort(key=lambda s: int(s[8:]))
        self._labels, self._img = {}, {}

    # --- geometry
    def dx(self, stack):
        return self.vox[stack[:7]][0]

    def dz(self, stack):
        return self.vox[stack[:7]][2]

    def px_area(self, stack):
        dx, dy, _ = self.vox[stack[:7]]
        return dx * dy

    # --- annotation
    def labels(self, stem):
        if stem not in self._labels:
            self._labels[stem] = rasterize(self.polygons.get(stem, []))
        return self._labels[stem]

    # --- images
    def _read(self, rel):
        if rel not in self._img:
            self._img[rel] = tifffile.imread(self.data_dir / rel)
        return self._img[rel]

    def neighbour(self, stem, dz):
        ss = self.by_stack[stem[:7]]
        i = ss.index(stem)
        return ss[min(max(i + dz, 0), len(ss) - 1)]

    def channel(self, stem, name):
        """'composite' (HxWx3) or one channel 'green' / 'grey' (HxW), uint8."""
        if name == "composite":
            return self._read(f"images/{stem}.tif")
        return self._read(f"channels/{name}/{stem}.tif")

    def input(self, stem, spec):
        """Network input HxWxC uint8. spec: tokens 'composite' (3 channels), 'green', 'grey', optionally with a
        z offset of a neighbouring slice of the same stack: 'green@-1', 'grey@+1' (clamped at the stack ends)."""
        chans = []
        for tok in spec:
            name, _, off = tok.partition("@")
            s = self.neighbour(stem, int(off)) if off else stem
            a = self.channel(s, name)
            chans += [a[..., i] for i in range(a.shape[-1])] if a.ndim == 3 else [a]
        return np.ascontiguousarray(np.stack(chans, -1))

    @staticmethod
    def n_channels(spec):
        return sum(3 if t.partition("@")[0] == "composite" else 1 for t in spec)


def splits(fold, use_val=True, train_low_dye=False, data=None):
    """Stacks of one model: fold 'f1'..'f4' = cross-validation (test = FOLDS[fold], val = VAL[fold] if use_val,
    train = the other stacks with normal staining); fold 'all' = final model (no test stacks, val = none)."""
    good = [s for f in FOLDS.values() for s in f]
    low = data.low_dye_stacks if data is not None else []
    test = FOLDS[fold] if fold in FOLDS else []
    val = VAL[fold] if (fold in VAL and use_val) else []
    train = [s for s in good if s not in test and s not in val] + (list(low) if train_low_dye else [])
    return dict(train=sorted(train), val=sorted(val), test=sorted(test))


# ------------------------------------------------------------------ normalisation and resampling
def percentiles(img, lo=0.5, hi=99.5):
    """Per-channel intensity range of a whole slice (HxWxC) -> (lo, hi) float32 arrays."""
    flat = img.reshape(-1, img.shape[-1]).astype(np.float32)
    a, b = np.percentile(flat, [lo, hi], axis=0)
    b = np.maximum(b, a + 1.0)
    return a.astype(np.float32), b.astype(np.float32)


def normalize(x_u8, lo, hi):
    """uint8 HxWxC -> float32 in ~[0, 1] per channel (percentile range of the slice)."""
    return (x_u8.astype(np.float32) - lo) / (hi - lo)


def _per_chunks(fn, img, max_c=4):
    """Apply an OpenCV function to an HxWxC image in chunks of <= 4 channels (some cv2 ops limit channels)."""
    if img.ndim == 2 or img.shape[-1] <= max_c:
        return fn(img)
    parts = [fn(np.ascontiguousarray(img[..., i:i + max_c])) for i in range(0, img.shape[-1], max_c)]
    parts = [p[..., None] if p.ndim == 2 else p for p in parts]
    return np.concatenate(parts, -1)


def resize(img, size_wh, down):
    """Resize HxW(xC) to (w, h): INTER_AREA when shrinking, INTER_LINEAR when enlarging."""
    interp = cv2.INTER_AREA if down else cv2.INTER_LINEAR
    out = _per_chunks(lambda a: cv2.resize(a, size_wh, interpolation=interp), img)
    if img.ndim == 3 and out.ndim == 2:
        out = out[..., None]
    return out


def model_size(H, W, dx, px):
    """Slice size at the model pixel size `px` (um/px); px=None keeps the native size."""
    if not px:
        return H, W
    return max(1, int(round(H * dx / px))), max(1, int(round(W * dx / px)))

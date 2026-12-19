"""Probability maps of full slices: native slice -> model pixel size -> percentile normalisation -> network
(+ dihedral test-time augmentation) -> sigmoid -> back to the native 512x512 grid (where the annotation lives)."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import model as M


def dihedral(t, k):
    """k in 0..7: rotate by 90*(k % 4) in the last two dims, then mirror the last dim if k >= 4."""
    t = torch.rot90(t, k % 4, dims=(-2, -1))
    return t.flip(-1) if k >= 4 else t


def dihedral_inv(t, k):
    t = t.flip(-1) if k >= 4 else t
    return torch.rot90(t, -(k % 4), dims=(-2, -1))


def to_model(img_u8, dx, px):
    """HxWxC uint8 native slice -> hxwxC uint8 at `px` um/px (None: native)."""
    H, W = img_u8.shape[:2]
    h, w = D.model_size(H, W, dx, px)
    if (h, w) == (H, W):
        return img_u8
    return D.resize(img_u8, (w, h), down=h < H)


@torch.no_grad()
def predict_prob(net, img_u8, dx, cfg, tta=1, device="cuda", scales=(1.0,)):
    """Full native slice (HxWxC uint8) -> float32 HxW probability of a dead zone at the native grid.
    scales: multi-scale TTA, the slice is also shown at pixel size px * f for every f (within the scale
    augmentation of training), the maps are averaged at the native grid."""
    if len(scales) > 1 or scales[0] != 1.0:
        return np.mean([predict_prob(net, img_u8, dx, dict(cfg, px=cfg["px"] * f), tta, device) for f in scales], 0)
    H, W = img_u8.shape[:2]
    lo, hi = D.percentiles(img_u8, *cfg["pct"])
    x = D.normalize(to_model(img_u8, dx, cfg["px"]), lo, hi)
    h, w = x.shape[:2]
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        mode = "reflect" if (ph < h and pw < w) else "replicate"
        t = F.pad(t, (0, pw, 0, ph), mode=mode)
    acc = torch.zeros((1, 1) + t.shape[-2:], device=device)
    use_amp = cfg.get("amp", True) and device != "cpu"
    for k in range(tta):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            y = net(dihedral(t, k))
        acc += torch.sigmoid(dihedral_inv(y.float(), k))
    prob = (acc / tta)[0, 0, :h, :w].cpu().numpy()
    if (h, w) != (H, W):
        prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_LINEAR)
    return np.clip(prob, 0, 1).astype(np.float32)


def to_u8(prob):
    return np.round(np.clip(prob, 0, 1) * 255).astype(np.uint8)


def save_probs(path, probs):
    """stem -> float prob map  ->  compressed npz of uint8 (prob * 255)."""
    np.savez_compressed(path, **{s: to_u8(p) for s, p in probs.items()})


def load_probs(path):
    """npz of uint8 maps -> dict stem -> uint8 array (lazy file handle kept by numpy)."""
    z = np.load(path)
    return {k: z[k] for k in z.files}


def load_model(ckpt_path, device="cpu"):
    """Checkpoint saved by train.py -> (network in eval mode, job config)."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)  # tensors and plain types only, no pickled code
    cfg = ck["cfg"]
    net = M.build(cfg, D.Data.n_channels(cfg["inputs"]), pretrained=False)
    net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    return net.to(device).eval(), cfg


def predict_stems(net, data, stems, cfg, tta=1, device="cuda", scales=(1.0,)):
    return {s: predict_prob(net, data.input(s, cfg["inputs"]), data.dx(s), cfg, tta, device, scales) for s in stems}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

"""Train one model (one cross-validation fold or a final model) and save its probability maps.

    python -m dzseg.train <job.json>

The job JSON overrides DEFAULTS. Output folder <out_dir>/<name>/: status.json, log.csv, probs_<set>.npz (uint8
probability maps of the slices of each requested set at the native 512x512 grid), model.pt (if save_ckpt).
"""
import copy
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import data as D
from . import infer as I
from . import metrics as MT
from . import model as M

DEFAULTS = dict(
    name="job", fold="f1", seed=42,
    # model
    encoder="resnet34", pretrained=True, full_res=16,
    # input
    inputs=["composite"], px=0.6, pct=[0.5, 99.5],
    # optimisation
    crop=384, batch=8, epochs=60, steps=50, lr=3e-4, enc_lr=1e-4, wd=1e-4, warmup_steps=100, amp=True,
    loss="bce_dice", dice_w=1.0, pos_weight=1.0, focal_gamma=2.0, tv_alpha=0.3, tv_beta=0.7, lovasz_w=0.5,
    # pixel weights (off by default): zone pixels x clip((inst_ref / zone area um^2) ^ inst_w, 1/inst_wmax, inst_wmax)
    # so small zones count as much as big ones; background within edge_um of a zone x (1 + edge_w) for sharper borders
    inst_w=0.0, inst_ref=200.0, inst_wmax=4.0, edge_w=0.0, edge_um=3.0,
    # sampling and augmentation
    pos_frac=0.5, p_zone=0.7, p_tissue=0.7, scale_aug=1.2, rotate=True,
    gain=0.2, bias=0.1, gamma=0.25, noise=0.04, blur_p=0.2,
    # resolution augmentation (off by default): with probability lowres_p the input crop is shrunk by a random factor
    # in [1, lowres_max] (log-uniform, area averaging) and enlarged back (bilinear); the target stays sharp. Stacks are
    # imaged at 0.59-2.49 um/px, so at the model pixel the same zone looks sharp in some stacks and blurred in others
    lowres_p=0.0, lowres_max=4.0,
    # model selection
    ema=0.995, val_every=1, min_epochs=15, patience=20, max_minutes=35.0,
    val_thresholds=[0.3, 0.4, 0.5, 0.6, 0.7], min_area=10.0,
    # data split
    train_low_dye=False, use_val=True,
    # outputs
    predict={"test": 8, "low_dye": 2}, save_ckpt=False,
    ms_scales=[0.83, 1.0, 1.2],  # multi-scale TTA of the prediction sets named <set>_ms (e.g. "test_ms": 8)
    # paths / misc
    data_dir=None, labels_dir=None, out_dir="out", smoke=False, max_slices=None,
)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ training items and crops
class Item:
    """One training slice on its 'base' grid: native, or pre-shrunk (INTER_AREA) when the model pixel is coarser
    than the native one, so the random affine warp never shrinks by more than the scale augmentation."""

    def __init__(self, data, stem, cfg):
        img = data.input(stem, cfg["inputs"])
        dx = data.dx(stem)
        self.stem = stem
        self.lo, self.hi = D.percentiles(img, *cfg["pct"])  # of the native slice, same as at inference
        lab = data.labels(stem)
        mask = (lab > 0).astype(np.float32)
        if cfg["inst_w"] or cfg["edge_w"]:  # 2 channels: target, pixel weight
            mask = np.dstack([mask, pixel_weights(lab, data.px_area(stem), dx, cfg)])
        tissue = D.tissue_mask(data.channel(stem, "green"), dx)
        H, W = mask.shape[:2]
        h, w = D.model_size(H, W, dx, cfg["px"])
        if h < H / 1.05:  # coarser model grid: shrink once with area averaging
            img = D.resize(img, (w, h), down=True)
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
            tissue = cv2.resize(tissue.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            self.um = dx * H / h
        else:
            self.um = dx
        self.img, self.mask = np.ascontiguousarray(img), np.ascontiguousarray(mask, np.float32)
        self.pos = bool(lab.max() > 0)
        self.zone_yx = np.argwhere((mask[..., 0] if mask.ndim == 3 else mask) > 0.5)
        ty = np.argwhere(tissue)
        self.tissue_yx = ty[:: max(1, len(ty) // 20000)]


def pixel_weights(lab, px_area, dx, cfg):
    """Loss weight per pixel (see DEFAULTS: inst_w, inst_ref, inst_wmax, edge_w, edge_um)."""
    w = np.ones(lab.shape, np.float32)
    if lab.max() == 0:
        return w
    if cfg["edge_w"]:
        from scipy import ndimage as ndi
        near = (ndi.distance_transform_edt(lab == 0) * dx <= cfg["edge_um"]) & (lab == 0)
        w[near] = 1.0 + cfg["edge_w"]
    if cfg["inst_w"]:
        area = np.bincount(lab.ravel()).astype(np.float64) * px_area
        lw = np.clip((cfg["inst_ref"] / np.maximum(area, 1e-6)) ** cfg["inst_w"], 1 / cfg["inst_wmax"],
                     cfg["inst_wmax"]).astype(np.float32)
        lw[0] = 1.0
        w = np.where(lab > 0, lw[lab], w)
    return w


def _warp(a, Mx, S):
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    f = lambda z: cv2.warpAffine(z, Mx, (S, S), flags=flags, borderMode=cv2.BORDER_REFLECT_101)  # noqa: E731
    out = D._per_chunks(f, a)
    if a.ndim == 3 and out.ndim == 2:
        out = out[..., None]
    return out


def make_crop(it, cfg, rng):
    S = cfg["crop"]
    s = (cfg["px"] or it.um) / it.um  # base px per model px
    if cfg["scale_aug"] and cfg["scale_aug"] > 1:
        s *= math.exp(rng.uniform(-math.log(cfg["scale_aug"]), math.log(cfg["scale_aug"])))
    th = rng.uniform(0, 2 * math.pi) if cfg["rotate"] else 0.0
    H, W = it.mask.shape[:2]
    if it.pos and len(it.zone_yx) and rng.random() < cfg["p_zone"]:
        y, x = it.zone_yx[rng.integers(len(it.zone_yx))]
        j = S * s / 4
        cy, cx = y + rng.uniform(-j, j), x + rng.uniform(-j, j)
    elif len(it.tissue_yx) and rng.random() < cfg["p_tissue"]:
        cy, cx = it.tissue_yx[rng.integers(len(it.tissue_yx))]
    else:
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
    c, sn = math.cos(th), math.sin(th)
    A = np.array([[c, -sn], [sn, c]]) * s
    b = np.array([cx, cy]) - A @ np.array([S / 2, S / 2])
    Mx = np.hstack([A, b[:, None]]).astype(np.float32)
    img = _warp(it.img, Mx, S)
    msk = _warp(it.mask, Mx, S)
    k = int(rng.integers(8)) if not cfg["rotate"] else int(rng.integers(2)) * 4  # rotation covers the rest
    img, msk = np.rot90(img, k % 4), np.rot90(msk, k % 4)
    if k >= 4:
        img, msk = img[:, ::-1], msk[:, ::-1]
    x = D.normalize(np.ascontiguousarray(img), it.lo, it.hi)
    C = x.shape[-1]
    if cfg["lowres_p"] and rng.random() < cfg["lowres_p"]:
        r = math.exp(rng.uniform(0, math.log(cfg["lowres_max"])))
        s2 = max(8, int(round(S / r)))
        x = D._per_chunks(lambda z: cv2.resize(cv2.resize(z, (s2, s2), interpolation=cv2.INTER_AREA), (S, S),
                                               interpolation=cv2.INTER_LINEAR), np.ascontiguousarray(x))
        x = x[..., None] if x.ndim == 2 else x
    if cfg["gamma"]:
        x = np.clip(x, 0, None) ** math.exp(rng.uniform(-cfg["gamma"], cfg["gamma"]))
    if cfg["gain"]:
        x = x * np.exp(rng.uniform(-cfg["gain"], cfg["gain"], C)).astype(np.float32)
    if cfg["bias"]:
        x = x + rng.uniform(-cfg["bias"], cfg["bias"], C).astype(np.float32)
    if cfg["blur_p"] and rng.random() < cfg["blur_p"]:
        sig = rng.uniform(0.3, 1.0)
        x = D._per_chunks(lambda z: cv2.GaussianBlur(z, (0, 0), sig), np.ascontiguousarray(x))
        x = x[..., None] if x.ndim == 2 else x
    if cfg["noise"]:
        x = x + rng.normal(0, rng.uniform(0, cfg["noise"]), x.shape).astype(np.float32)
    return np.ascontiguousarray(x, np.float32), np.ascontiguousarray(msk, np.float32)


class Feeder:
    """Background thread that builds batches (OpenCV releases the GIL) while the GPU trains."""

    def __init__(self, items, cfg, seed, ahead=6):
        self.pos = [i for i in items if i.pos]
        self.neg = [i for i in items if not i.pos]
        self.cfg, self.q, self.stop = cfg, queue.Queue(maxsize=ahead), False
        self.rng = np.random.default_rng(seed)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _batch(self):
        xs, ys = [], []
        for _ in range(self.cfg["batch"]):
            use_pos = self.pos and (not self.neg or self.rng.random() < self.cfg["pos_frac"])
            pool = self.pos if use_pos else self.neg
            x, y = make_crop(pool[self.rng.integers(len(pool))], self.cfg, self.rng)
            xs.append(x.transpose(2, 0, 1))
            ys.append(y.transpose(2, 0, 1) if y.ndim == 3 else y[None])  # (1 or 2, S, S): target [, weight]
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))

    def _run(self):
        while not self.stop:
            try:
                self.q.put(self._batch(), timeout=1)
            except queue.Full:
                continue
            except Exception:  # surface errors in the main thread
                self.q.put(traceback.format_exc())
                return

    def get(self):
        b = self.q.get()
        if isinstance(b, str):
            raise RuntimeError("batch builder failed:\n" + b)
        return b


# ------------------------------------------------------------------ loss, EMA, schedule
def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if len(gt_sorted) > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_hinge(logits, t):
    """Lovasz hinge (Berman et al. 2018), per image, averaged: a convex surrogate of 1 - IoU of the zone mask.
    logits, t: (B, 1, S, S); t is binarised at 0.5 (soft after the area-averaged resize)."""
    losses = []
    for lg, tg in zip(logits.flatten(1), (t.flatten(1) > 0.5).float()):
        signs = 2.0 * tg - 1.0
        errors = 1.0 - lg * signs
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(F.relu(errors_sorted), _lovasz_grad(tg[perm])))
    return torch.stack(losses).mean()


def loss_fn(logits, y, cfg):
    """y: (B, 1, S, S) target, or (B, 2, S, S) target + pixel weight (weighted BCE / focal and weighted Dice)."""
    name = cfg["loss"]
    t, w = (y[:, :1], y[:, 1:]) if y.shape[1] == 2 else (y, None)
    pw = torch.tensor(cfg["pos_weight"], device=logits.device) if cfg["pos_weight"] != 1 else None
    ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none", pos_weight=pw)
    p = torch.sigmoid(logits)
    if "focal" in name:
        pt = p * t + (1 - p) * (1 - t)
        ce = (1 - pt) ** cfg["focal_gamma"] * ce
    if w is None:
        base = ce.mean()
        tp, sp, st = (p * t).sum(), p.sum(), t.sum()
    else:  # weighted soft Dice / Tversky: sums of w p t, w p, w t
        base = (w * ce).sum() / w.sum()
        tp, sp, st = (w * p * t).sum(), (w * p).sum(), (w * t).sum()
    if "tversky" in name:
        fp, fn = sp - tp, st - tp
        region = 1 - (tp + 1) / (tp + cfg["tv_alpha"] * fp + cfg["tv_beta"] * fn + 1)
    else:
        region = 1 - (2 * tp + 1) / (sp + st + 1)
    if "lovasz" in name:  # e.g. bce_dice_lovasz: + lovasz_w * Lovasz hinge (directly targets the IoU of the masks)
        region = region + cfg["lovasz_w"] * lovasz_hinge(logits, t)
    return base + cfg["dice_w"] * region


class EMA:
    def __init__(self, net, decay):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone().float() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def update(self, net):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in net.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


# ------------------------------------------------------------------ validation
def validate(net, val, cfg, device):
    """val: list of (stem, img_u8, gt labels, dx, px_area). Best (F1@0.5 + Dice) / 2 over probability thresholds."""
    net.eval()
    rows = {t: [] for t in cfg["val_thresholds"]}
    for stem, img, gt, dx, pa in val:
        prob = I.predict_prob(net, img, dx, cfg, tta=1, device=device)
        for t in rows:
            rows[t].append(MT.slice_counts(gt, MT.labels_from_prob(prob, t, pa, cfg["min_area"]), (0.5,)))
    res = {t: MT.summarize(r, 0.5) for t, r in rows.items()}
    score = {t: float(np.nan_to_num(r["f1"]) + np.nan_to_num(r["dice"])) / 2 for t, r in res.items()}
    t = max(score, key=score.get)
    return score[t], t, res[t]


# ------------------------------------------------------------------ main
def run(cfg):
    t_start = time.time()
    out = Path(cfg["out_dir"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    cv2.setNumThreads(1)
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        cfg["amp"] = False
    torch.backends.cudnn.benchmark = True

    data = D.Data(cfg["data_dir"], cfg["labels_dir"])
    sp = D.splits(cfg["fold"], cfg["use_val"], cfg["train_low_dye"], data)
    stems = {k: [s for st in v for s in data.by_stack[st]] for k, v in sp.items()}
    if cfg["max_slices"]:  # smoke runs: a few slices per split, zone slices first
        stems = {k: sorted(v, key=lambda s: -data.labels(s).max())[: cfg["max_slices"]] for k, v in stems.items()}
    log(f"[{cfg['name']}] device {device} | train {len(stems['train'])} slices ({len(sp['train'])} stacks), "
        f"val {len(stems['val'])}, test {len(stems['test'])} | inputs {cfg['inputs']} px {cfg['px']}")

    items = [Item(data, s, cfg) for s in stems["train"]]
    val = [(s, data.input(s, cfg["inputs"]), data.labels(s), data.dx(s), data.px_area(s)) for s in stems["val"]]
    in_ch = D.Data.n_channels(cfg["inputs"])
    net = M.build(cfg, in_ch).to(device)
    ema_net = copy.deepcopy(net).eval()
    enc = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=cfg["enc_lr"]), dict(params=rest, lr=cfg["lr"])],
                            weight_decay=cfg["wd"])
    base_lrs = [cfg["enc_lr"], cfg["lr"]]
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    ema = EMA(net, cfg["ema"])
    feeder = Feeder(items, cfg, cfg["seed"])

    total = cfg["epochs"] * cfg["steps"]
    best = dict(score=-1.0, epoch=0, t=0.5, state=None)
    rows, step, stop = [], 0, "all epochs"
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        t0, losses = time.time(), []
        for _ in range(cfg["steps"]):
            f = lr_factor(step, total, cfg["warmup_steps"])
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * f
            x, y = feeder.get()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                logits = net(x)
            loss = loss_fn(logits.float(), y, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ema.update(net)
            losses.append(float(loss.detach()))
            step += 1
        r = dict(epoch=epoch, loss=float(np.mean(losses)), train_s=round(time.time() - t0, 1))
        if val and (epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]):
            ema_net.load_state_dict(ema.shadow)
            t1 = time.time()
            score, thr, res = validate(ema_net, val, cfg, device)
            r.update(val_score=score, val_t=thr, val_f1=res["f1"], val_p=res["precision"], val_r=res["recall"],
                     val_dice=res["dice"], val_s=round(time.time() - t1, 1))
            if score > best["score"]:
                best.update(score=score, epoch=epoch, t=thr,
                            state={k: v.detach().to("cpu", copy=True) for k, v in ema.shadow.items()})
                r["best"] = "*"
        rows.append(r)
        pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
        log(f"[{cfg['name']}] ep {epoch:3d} loss {r['loss']:.4f}" + (
            f" | val {r['val_score']:.3f} (F1 {r['val_f1']:.3f} P {r['val_p']:.2f} R {r['val_r']:.2f} "
            f"Dice {r['val_dice']:.3f} @t{r['val_t']}) {r.get('best', ' ')}" if "val_score" in r else "")
            + f" | {r['train_s'] + r.get('val_s', 0):.0f}s")
        minutes = (time.time() - t_start) / 60
        if val and epoch >= cfg["min_epochs"] and epoch - best["epoch"] >= cfg["patience"]:
            stop = f"early stop at epoch {epoch} (best {best['epoch']})"
            break
        if minutes > cfg["max_minutes"]:
            stop = f"time cap {cfg['max_minutes']} min at epoch {epoch}"
            break
    feeder.stop = True
    if best["state"] is None:  # no validation (final model): last EMA weights
        best.update(epoch=len(rows), state={k: v.detach().to("cpu", copy=True) for k, v in ema.shadow.items()})
    ema_net.load_state_dict(best["state"])
    ema_net.eval()
    train_min = (time.time() - t_start) / 60

    sets = dict(stems)
    sets["low_dye"] = [s for st in data.low_dye_stacks for s in data.by_stack[st]]
    sets["all"] = list(data.stems)
    if cfg["max_slices"]:
        sets = {k: v[: cfg["max_slices"]] for k, v in sets.items()}
    pred_files = {}
    for name, tta in (cfg["predict"] or {}).items():
        base = name[:-3] if name.endswith("_ms") else name  # <set>_ms: the same set with multi-scale TTA
        if not sets.get(base):
            continue
        scales = tuple(cfg["ms_scales"]) if name.endswith("_ms") else (1.0,)
        probs = I.predict_stems(ema_net, data, sets[base], cfg, tta=tta, device=device, scales=scales)
        I.save_probs(out / f"probs_{name}.npz", probs)
        pred_files[name] = len(probs)
    if cfg["save_ckpt"]:
        torch.save(dict(cfg=cfg, state_dict={k: v.half() for k, v in best["state"].items()}, epoch=best["epoch"],
                        val_score=best["score"], val_t=best["t"]), out / "model.pt")
    status = dict(name=cfg["name"], fold=cfg["fold"], seed=cfg["seed"], ok=True, stop=stop, epochs=len(rows),
                  best_epoch=best["epoch"], best_val_score=round(best["score"], 4), best_val_t=best["t"],
                  train_minutes=round(train_min, 1), total_minutes=round((time.time() - t_start) / 60, 1),
                  predictions=pred_files, device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
    I.write_json(out / "status.json", status)
    log(f"[{cfg['name']}] DONE {json.dumps(status)}")
    return status


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg = dict(DEFAULTS)
    unknown = set(job) - set(DEFAULTS)
    assert not unknown, f"unknown job keys: {unknown}"
    cfg.update(job)
    try:
        run(cfg)
    except Exception as e:
        traceback.print_exc()
        out = Path(cfg["out_dir"]) / cfg["name"]
        out.mkdir(parents=True, exist_ok=True)
        I.write_json(out / "status.json", dict(name=cfg["name"], ok=False, error=f"{type(e).__name__}: {e}"))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

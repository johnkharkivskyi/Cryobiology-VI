"""Metrics identical to the notebook (section 5: score_slice / summarize), plus the pooled cross-validation."""
import fastremap
import numpy as np
import pandas as pd
from stardist import matching as sd_matching

from . import common as C

# cross-validation folds of runs v6/v7: the held-out zone stack -> stacks scored for it in the pooled table
# (zst_004, held out by every model, is scored once, with the zst_023 fold, as in the notebook)
FOLDS = {"zst_023": ["zst_023", "zst_004"], "zst_001": ["zst_001"], "zst_007": ["zst_007"]}


def score_slice(gt, pr, stack, req=2.5, tile=160):
    px_area = C.px_area(stack)
    ign = gt < 0
    g = np.where(ign, 0, gt).astype(np.int32)
    p = pr.astype(np.int32).copy()
    for k in np.unique(p[p > 0]):
        mk = p == k
        if ign[mk].mean() > 0.5:
            p[mk] = 0
    p[ign] = 0
    g, p = fastremap.renumber(g)[0], fastremap.renumber(p)[0]
    m = sd_matching.matching(g, p, thresh=0.5)
    _, y, pad = C.to_model_space(np.zeros((*gt.shape, 3), np.uint8), gt, C.vox()[stack][0], req, tile)
    rt = C.from_model_space(y, pad, *gt.shape)
    gb, rb = g > 0, (rt > 0) & ~ign
    return dict(tp_px=int(((p > 0) & gb).sum()), fp_px=int(((p > 0) & ~gb).sum()), fn_px=int(((p == 0) & gb).sum()),
                ceil_inter=int((gb & rb).sum()), ceil_union=int((gb | rb).sum()),
                n_gt=m.n_true, n_pred=m.n_pred, tp_obj=m.tp, fp_obj=m.fp, fn_obj=m.fn,
                gt_area_um2=float(gb.sum() * px_area), pred_area_um2=float((p > 0).sum() * px_area),
                gt_has_zone=bool(gb.any()), pred_has_zone=bool(p.max() > 0))


def _div(a, b):
    return float(a / b) if b else float("nan")


def summarize(df):
    tp, fp, fn = df.tp_px.sum(), df.fp_px.sum(), df.fn_px.sum()
    to, fo, no = df.tp_obj.sum(), df.fp_obj.sum(), df.fn_obj.sum()
    pos, neg = df[df.gt_has_zone], df[~df.gt_has_zone]
    vol = df.assign(dz=[C.vox()[s][2] for s in df["stack"]])
    v = vol.groupby("stack").apply(lambda d: pd.Series(dict(g=(d.gt_area_um2 * d.dz).sum(),
                                                            p=(d.pred_area_um2 * d.dz).sum())), include_groups=False)
    v = v[v.g > 0]
    return {"slices": len(df), "with zone (GT)": int(df.gt_has_zone.sum()),
            "Dice": _div(2 * tp, 2 * tp + fp + fn), "IoU": _div(tp, tp + fp + fn),
            "obj P": _div(to, to + fo), "obj R": _div(to, to + no), "obj F1": _div(2 * to, 2 * to + fo + no),
            "detect TP": int((pos.pred_has_zone).sum()), "detect FN": int((~pos.pred_has_zone).sum()),
            "detect FP": int((neg.pred_has_zone).sum()), "detect TN": int((~neg.pred_has_zone).sum()),
            "area rel. error": float((abs(pos.pred_area_um2 - pos.gt_area_um2) / pos.gt_area_um2).mean())
            if len(pos) else float("nan"),
            "total area pred / GT": _div(df.pred_area_um2.sum(), df.gt_area_um2.sum()),
            "volume abs. rel. error": float((abs(v.p - v.g) / v.g).mean()) if len(v) else float("nan"),
            "FP area on slices without zone, um2": float(neg.pred_area_um2.sum())}


def score_rows(preds, gt, stems, tag):
    """preds: dict slice -> labels. Returns a DataFrame of per-slice scores for the given curated slices."""
    rows = []
    for s in stems:
        rows.append(dict(system=tag, slice=s, stack=s[:7], **score_slice(gt[s], preds[s], s[:7])))
    return pd.DataFrame(rows)


def fold_stems(gt, fold):
    return sorted(s for s in gt if s[:7] in FOLDS[fold])

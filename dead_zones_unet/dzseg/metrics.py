"""Instance metrics without stardist (training-time validation on Kaggle GPU sessions).

Same rule as dz_eval / stardist.matching: IoU matrix between annotated zones and predicted objects, one-to-one
Hungarian matching maximising the number of pairs with IoU >= threshold; TP / FP / FN summed over slices.
The final report uses dz_eval itself (evaluate.py), these functions only choose the training epoch.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from .data import renumber


def labels_from_prob(prob, thresh, px_area, min_area_um2=10.0):
    """Probability map -> connected components (4-connectivity, as dz_eval.union_labels) >= min_area_um2.
    thresh: t, or (t_low, t_high) = hysteresis: the shape is prob >= t_low, an object is kept only if its maximum
    probability is >= t_high (shape from the low threshold, existence from the high one)."""
    lo, hi = (thresh, None) if np.isscalar(thresh) else (thresh[0], thresh[1])
    prob = np.asarray(prob)
    if prob.dtype == np.uint8:  # saved maps: compare on the 0..255 scale
        lo, hi = lo * 255, (None if hi is None else hi * 255)
    lab = ndi.label(prob >= lo)[0]
    if lab.max() == 0:
        return lab.astype(np.int32)
    cnt = np.bincount(lab.ravel())
    drop = cnt * px_area < min_area_um2
    if hi is not None and hi > lo:
        mx = ndi.maximum(prob, lab, index=np.arange(len(cnt)))
        drop |= np.asarray(mx) < hi
    drop[0] = False
    if drop.any():
        lab[drop[lab]] = 0
    return renumber(lab)


def iou_matrix(gt, pr):
    gids, pids = np.unique(gt[gt > 0]), np.unique(pr[pr > 0])
    m = np.zeros((len(gids), len(pids)))
    if not len(gids) or not len(pids):
        return m
    both = (gt > 0) & (pr > 0)
    ga = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    pa = dict(zip(*np.unique(pr[pr > 0], return_counts=True)))
    gi, pi = {g: i for i, g in enumerate(gids)}, {p: i for i, p in enumerate(pids)}
    if both.any():
        pairs, inter = np.unique(np.stack([gt[both], pr[both]]), axis=1, return_counts=True)
        for (g, p), n in zip(pairs.T, inter):
            m[gi[g], pi[p]] = n / (ga[g] + pa[p] - n)
    return m


def match_tp(iou, thresh):
    n = min(iou.shape)
    if n == 0 or not np.any(iou >= thresh):
        return 0
    costs = -(iou >= thresh).astype(float) - iou / (2 * n)
    ti, pi = linear_sum_assignment(costs)
    return int(np.count_nonzero(iou[ti, pi] >= thresh))


def slice_counts(gt, pr, threshs=(0.5,)):
    """One slice -> dict: n_gt, n_pr, tp@t for each t, pixel tp / fp / fn."""
    m = iou_matrix(gt, pr)
    g, p = gt > 0, pr > 0
    out = dict(n_gt=m.shape[0], n_pr=m.shape[1], ptp=int((g & p).sum()), pfp=int((~g & p).sum()),
               pfn=int((g & ~p).sum()))
    for t in threshs:
        out[f"tp@{t}"] = match_tp(m, t)
    return out


def summarize(rows, t=0.5):
    tp = sum(r[f"tp@{t}"] for r in rows)
    npr = sum(r["n_pr"] for r in rows)
    ngt = sum(r["n_gt"] for r in rows)
    fp, fn = npr - tp, ngt - tp
    ptp, pfp, pfn = (sum(r[k] for r in rows) for k in ("ptp", "pfp", "pfn"))
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return dict(tp=tp, fp=fp, fn=fn, precision=div(tp, tp + fp), recall=div(tp, tp + fn),
                f1=div(2 * tp, 2 * tp + fp + fn), dice=div(2 * ptp, 2 * ptp + pfp + pfn))

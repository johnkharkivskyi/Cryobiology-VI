"""Learned object filter (post-processing): every connected component of the thresholded probability map is a
candidate zone; a small classifier on per-object features (probability statistics, z-support from the neighbouring
slices, green / grey contrast, live-tissue ring, shape, size) decides which candidates are kept.

Protocol (same spirit as dz_eval's nested choice of post-processing, one level deeper):
for every test fold f, everything is fitted on the other three folds only:
  - for each candidate setting (probability threshold, classifier type): out-of-fold scores on the three training
    folds (fit on two, score the third), the score cut tau with the best pooled F1 there;
  - the setting with the best inner F1 is refitted on the three folds and applied to fold f with its tau.
A candidate is a true zone iff its IoU with an annotated zone is >= 0.5 (one-to-one at that level, as the Hungarian
matching of dz_eval). The final labels are scored by dz_eval itself (evaluate.score_labels).
"""
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import dz_eval as E
from . import evaluate as EV

FEATURES = ["log_area", "p_mean", "p_max", "p_std", "p_ring", "z_mean", "z_max", "z_min", "z_end", "ring", "contrast",
            "border", "grey_contrast", "solidity", "elong", "tissue_frac", "edge_dist"]


def _stack_order(stems):
    by = defaultdict(list)
    for s in sorted(stems):
        by[s[:7]].append(s)
    prev, nxt = {}, {}
    for ss in by.values():
        for i, s in enumerate(ss):
            prev[s] = ss[i - 1] if i > 0 else None
            nxt[s] = ss[i + 1] if i + 1 < len(ss) else None
    return prev, nxt


def candidates(probs, data, thresh, stems):
    """slice -> (labels, feature table with columns id, FEATURES, tp). probs: float maps of all `stems` (whole
    stacks, for the z-support)."""
    labels = EV.labels_at({s: probs[s] for s in stems}, data, thresh)
    prev, nxt = _stack_order(stems)
    out = {}
    for s in stems:
        lab, p = labels[s], probs[s]
        green = data.channel(s, "green")
        dx = data.dx(s[:7])
        base = E.object_table(lab, green, dx)
        if not len(base):
            out[s] = (lab, pd.DataFrame(columns=["id"] + FEATURES + ["tp"]))
            continue
        grey = data.channel(s, "grey").astype(np.float32)
        tissue, _ = E.tissue_mask(np.asarray(green, np.float32), dx)
        edge = ndi.distance_transform_edt(tissue) * dx
        gt = data.labels[s]
        iou, _, pids = E._iou_matrix(gt, lab)
        best_iou = dict(zip(map(int, pids), iou.max(0) if iou.size else np.zeros(len(pids))))
        r = max(1, int(round(3.0 / dx)))
        rows = []
        for k in base.id.astype(int):
            m = lab == k
            ys, xs = np.nonzero(m)
            y0, y1 = max(0, ys.min() - r - 1), min(lab.shape[0], ys.max() + r + 2)
            x0, x1 = max(0, xs.min() - r - 1), min(lab.shape[1], xs.max() + r + 2)
            mm = m[y0:y1, x0:x1]
            ring = ndi.binary_dilation(mm, structure=E._disk(r)) & ~mm
            pm = p[y0:y1, x0:x1]
            zs = [float(probs[n][y0:y1, x0:x1][mm].mean()) for n in (prev[s], nxt[s]) if n is not None]
            gm = grey[y0:y1, x0:x1]
            cnt, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hull = cv2.contourArea(cv2.convexHull(max(cnt, key=cv2.contourArea))) if cnt else 0.0
            area_px = float(mm.sum())
            mu = cv2.moments(mm.astype(np.uint8), binaryImage=True)
            cov = np.array([[mu["mu20"], mu["mu11"]], [mu["mu11"], mu["mu02"]]]) / max(mu["m00"], 1.0)
            ev = np.sort(np.linalg.eigvalsh(cov))
            rows.append(dict(
                id=int(k), log_area=float(np.log(area_px * dx * dx)), p_mean=float(pm[mm].mean()),
                p_max=float(pm[mm].max()), p_std=float(pm[mm].std()),
                p_ring=float(pm[ring].mean()) if ring.any() else 0.0,
                z_mean=float(np.mean(zs)) if zs else 0.0, z_max=max(zs) if zs else 0.0, z_min=min(zs) if zs else 0.0,
                z_end=float(len(zs) < 2),
                grey_contrast=float(gm[mm].mean() / max(gm[ring].mean(), 1e-3)) if ring.any() else 1.0,
                solidity=float(min(1.0, area_px / max(hull, 1.0))) if hull > 0 else 1.0,
                elong=float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))),
                tissue_frac=float(tissue[y0:y1, x0:x1][ring].mean()) if ring.any() else 0.0,
                edge_dist=float(edge[ys, xs].mean()),
                tp=bool(best_iou.get(int(k), 0.0) >= 0.5)))
        t = pd.DataFrame(rows).merge(base[["id", "ring", "contrast", "border"]], on="id")
        t["border"] = t["border"].astype(float)
        out[s] = (lab, t[["id"] + FEATURES + ["tp"]])
    return out


def _model(kind, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=15,
                                              l2_regularization=1.0, random_state=seed)
    raise ValueError(kind)


def _table(cands, stems):
    parts = [cands[s][1].assign(slice=s) for s in stems if len(cands[s][1])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["slice", "id"] + FEATURES + ["tp"])


def _best_cut(score, tp, n_gt):
    """tau with the best pooled F1 when keeping objects with score >= tau (and that F1)."""
    if not len(score):
        return 1.0, 0.0
    order = np.argsort(-score)
    s, t = score[order], tp[order].astype(int)
    ctp = np.cumsum(t)
    k = np.arange(1, len(s) + 1)
    f1 = 2 * ctp / (k + n_gt)
    i = int(np.argmax(f1))
    return float(s[i]), float(f1[i])


def _oof(table, folds_of, kind):
    """Out-of-fold scores over the folds present in `table` (leave one fold out)."""
    sc = np.full(len(table), np.nan)
    fs = sorted(set(folds_of))
    for g in fs:
        tr, te = folds_of != g, folds_of == g
        if not te.any():
            continue
        y = table.tp.values[tr].astype(int)
        if y.min() == y.max():
            sc[te] = float(y.mean())
            continue
        m = _model(kind).fit(table[FEATURES].values[tr], y)
        sc[te] = m.predict_proba(table[FEATURES].values[te])[:, 1]
    return sc


def evaluate_filter(probs, data, thresholds=(0.3, 0.4, 0.5), kinds=("lr", "gbm"), stems=None, name="system",
                    verbose=True):
    """Nested evaluation of the learned filter. Returns dict(row, table, zone, chosen, labels) like
    evaluate.evaluate (row scored by dz_eval on the final labels)."""
    stems = stems or [s for s in data.stems if data.quality[s[:7]] == "good"]
    fold_of = {s: f for f, ss in E.FOLDS.items() for s in stems if s[:7] in ss}
    n_gt = {s: int(data.labels[s].max()) for s in stems}
    cands = {t: candidates(probs, data, t, stems) for t in thresholds}
    tabs = {t: _table(cands[t], stems) for t in thresholds}
    final, chosen = {}, {}
    for f in E.FOLDS:
        train = [s for s in stems if fold_of[s] != f]
        test = [s for s in stems if fold_of[s] == f]
        ngt_train = sum(n_gt[s] for s in train)
        best = None
        for t in thresholds:
            tab = tabs[t][tabs[t].slice.isin(train)].reset_index(drop=True)
            folds_arr = tab.slice.map(fold_of).values
            for kind in kinds:
                sc = _oof(tab, folds_arr, kind)
                tau, f1 = _best_cut(sc, tab.tp.values, ngt_train)
                if best is None or f1 > best[0]:
                    best = (f1, t, kind, tau)
        f1_in, t, kind, tau = best
        tab = tabs[t][tabs[t].slice.isin(train)]
        model = _model(kind).fit(tab[FEATURES].values, tab.tp.values.astype(int))
        chosen[f] = dict(thresh=t, model=kind, tau=round(tau, 4), inner_f1=round(f1_in, 4))
        for s in test:
            lab, ft = cands[t][s]
            if len(ft):
                keep = ft.id.values[model.predict_proba(ft[FEATURES].values)[:, 1] >= tau]
                lab = np.where(np.isin(lab, keep), lab, 0)
            final[s] = E.fastremap.renumber(lab.astype(np.int32))[0].astype(np.int32)
        if verbose:
            print(f"  {f}: {chosen[f]}", flush=True)
    res = EV.score_labels(final, data, stems, name)
    res.update(chosen=chosen, labels=final)
    return res

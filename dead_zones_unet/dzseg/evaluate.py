"""Cross-validation metrics of a system from saved probability maps, computed with the team's dz_eval.py: the same
282 slices of the 20 stacks with normal staining, the same Hungarian matching and tables, the same nested choice of
post-processing (for each test fold: the best setting on the other three folds). The probability threshold is one
more post-processing parameter chosen the same nested way.

Needs stardist + fastremap (dz_eval imports them): Kaggle CPU kernel after pip install, or a local env that has them.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import dz_eval as E
from . import infer as I
from . import metrics as MT

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
# plain thresholds + hysteresis pairs (t_low for the shape, t_high for the existence of an object)
THRESHOLDS_HYST = THRESHOLDS + ((0.3, 0.6), (0.3, 0.8), (0.4, 0.7), (0.4, 0.9), (0.5, 0.8), (0.5, 0.9))

# dz_eval.object_table recomputes the tissue mask of a slice for every scored system; memoise it by content
_tissue_orig = E.tissue_mask
_tissue_cache = {}


def _tissue_cached(green, dx, *a, **k):
    g = np.ascontiguousarray(green)
    key = (hashlib.md5(g.view(np.uint8)).hexdigest(), g.shape, float(dx), a, tuple(sorted(k.items())))
    if key not in _tissue_cache:
        _tissue_cache[key] = _tissue_orig(green, dx, *a, **k)
    return _tissue_cache[key]


E.tissue_mask = _tissue_cached


def load_data(roots):
    """dz_eval.Data from any folders / zips that hold the two Kaggle datasets."""
    roots = [Path(r) for r in roots]
    return E.Data(E.locate(roots, "images/zst_001_001.tif"), E.locate(roots, "slices_v2.csv"))


def job_dirs(run_dir):
    """Folders of trained jobs (status.json ok) under a downloaded run."""
    out = []
    for st in sorted(Path(run_dir).rglob("status.json")):
        s = json.loads(st.read_text(encoding="utf-8"))
        if s.get("ok"):
            out.append(st.parent)
    return out


def cv_probs(dirs, which="test"):
    """Mean probability map (float32) per slice over the given jobs' probs_<which>.npz (e.g. several seeds or
    configs of the same fold); every slice of a good stack is predicted by the fold model(s) that held it out."""
    acc, n = {}, defaultdict(int)
    for d in dirs:
        f = Path(d) / f"probs_{which}.npz"
        if not f.exists():
            continue
        for s, p in I.load_probs(f).items():
            acc[s] = acc.get(s, 0) + p.astype(np.float32) / 255.0
            n[s] += 1
    return {s: acc[s] / n[s] for s in acc}


def labels_at(probs, data, thresh, min_area=E.MIN_AREA_UM2):
    return {s: MT.labels_from_prob(p, thresh, data.px_area(s[:7]), min_area).astype(np.int32) for s, p in probs.items()}


def evaluate(probs, data, thresholds=THRESHOLDS, grid=None, stems=None, name="system", post=True, scorers=None):
    """probs: slice -> float prob map (at least all GOOD slices). Returns dict with the summary row (IoU 0.5),
    the table over IoU 0.50-0.95, the extra zone metrics, the chosen settings per fold, the final labels and the
    per-threshold scorers (pass them back as `scorers` to evaluate the same maps again without rebuilding)."""
    stems = stems or [s for s in data.stems if data.quality[s[:7]] == "good"]
    grid = grid if grid is not None else (E.post_grid() if post else [dict(E.POST_DEFAULT)])
    scorers = dict(scorers or {})
    for t in thresholds:
        if t not in scorers:
            scorers[t] = E.FastScorer(data, labels_at({s: probs[s] for s in stems}, data, t), stems)
    folds = {f: [s for s in stems if s[:7] in ss] for f, ss in E.FOLDS.items()}
    chosen, final = {}, {}
    for f, fs in folds.items():
        other = [s for g, ss in folds.items() if g != f for s in ss]
        best = max(((t, c) for t in thresholds for c in grid),
                   key=lambda tc: np.nan_to_num(scorers[tc[0]].score(tc[1], other)["f1"], nan=-1))
        chosen[f] = dict(thresh=best[0], **best[1])
        sc = scorers[best[0]]
        part = {s: sc.preds[s] for s in fs}
        final.update(E.postprocess(part, data, best[1], {s: sc.tables[s] for s in fs}))
    res = score_labels(final, data, stems, name)
    res.update(chosen=chosen, labels=final, scorers=scorers)
    return res


def score_labels(final, data, stems, name="system"):
    """dz_eval metrics of final labels (slice -> instance mask) on `stems`: dict(row, table, zone)."""
    pairs = [E.scoring_pair(data.labels[s], final[s]) for s in stems]
    table = E.instance_table(pairs)
    zm = E.zone_metrics(data, final, stems)
    r = table.iloc[0]
    row = dict(system=name, TP=int(r.TP), FP=int(r.FP), FN=int(r.FN), Precision=r.Precision, Recall=r.Recall,
               F1=r.F1, Accuracy=r.Accuracy, F1_50_95=float(table.F1.mean()),
               F1_at_0_3=_f1_at(pairs, 0.3), Dice=zm["Dice (пікселі)"],
               slices_found=zm["зрізи із зонами: знайдено"], slices_missed=zm["зрізи із зонами: пропущено"],
               neg_slices_with_fp=zm["зрізи без зон: хибні зони"], zones_model_vs_gt=zm["зон: модель / розмітка"],
               area_ratio=zm["площа: модель / розмітка"])
    return dict(row=row, table=table, zone=zm)


def _f1_at(pairs, t):
    tab = E.instance_table(pairs, [t])
    return float(tab.F1.iloc[0])


def fmt_row(row):
    return (f"{row['system']}: P {row['Precision']:.3f} R {row['Recall']:.3f} F1 {row['F1']:.3f} "
            f"Acc {row['Accuracy']:.3f} F1@50-95 {row['F1_50_95']:.3f} F1@0.3 {row['F1_at_0_3']:.3f} "
            f"Dice {row['Dice']:.3f} | TP {row['TP']} FP {row['FP']} FN {row['FN']} | slices found "
            f"{row['slices_found']}/{row['slices_found'] + row['slices_missed']}, neg slices with FP "
            f"{row['neg_slices_with_fp']} | zones {row['zones_model_vs_gt']}")


def per_stack(data, labels, stems=None):
    stems = stems or sorted(labels)
    t = E.per_group_table(data, labels, stems, lambda s: s[:7])
    t.insert(1, "annotator", [data.annotator[s] for s in t["Стек"]])
    return t


def results_frame(rows):
    return pd.DataFrame(rows)

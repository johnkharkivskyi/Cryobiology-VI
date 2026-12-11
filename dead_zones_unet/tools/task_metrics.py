"""Metrics of a system for the three tasks of the course (CPU), from cross-validated predictions:

1. classification: does a slice (and a spheroid) contain necrotic zones;
2. counting: number of zones and their total area / volume per slice and per stack; area / volume both from the
   post-processed masks and as the expected area under the probability map (sum of p x pixel area, "soft");
3. segmentation: instance metrics of dz_eval (IoU 0.5 etc.), pixel metrics, recall by zone size.

The system's labels are the official cross-validated labels: every good slice is predicted by the model(s) that never
saw its stack, then thresholded and post-processed with the setting chosen for its fold on the other three folds
(evaluate.evaluate, the team's protocol). The baseline (InstanSeg v8+v9 union, team's chosen system) is scored the
same way from its saved predictions (as tools/eval_baseline.py).

    python tools/task_metrics.py --data <kdata> --runs <run> [<run> ...] --systems a,b --name "shown name" --out <dir>
                                 [--which test] [--baseline [--baseline-runs v8]]

Writes <out>/<tag>_metrics.json (all numbers), <tag>_per_stack.csv, <tag>_per_slice.csv, <tag>_size_bins.csv and
<tag>_labels.npz (the scored instance labels of the good slices, for pictures).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import dz_eval as E  # noqa: E402
from dzseg import evaluate as EV  # noqa: E402
from dzseg import metrics as MT  # noqa: E402
from dzseg import report as R  # noqa: E402

SIZE_BINS = [0, 40, 80, 160, 320, np.inf]  # um^2


def _div(a, b):
    return float(a / b) if b else float("nan")


def binary_metrics(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    return dict(n=len(y), positives=int(y.sum()), TP=tp, FP=fp, FN=fn, TN=tn, accuracy=_div(tp + tn, len(y)),
                sensitivity=sens, specificity=spec, precision=_div(tp, tp + fp), f1=_div(2 * tp, 2 * tp + fp + fn),
                balanced_accuracy=(sens + spec) / 2)


def agreement(model, truth):
    """Agreement of a per-unit quantity (counts or areas) between the model and the annotation."""
    m, t = np.asarray(model, float), np.asarray(truth, float)
    out = dict(n=len(m), model_total=float(m.sum()), annotation_total=float(t.sum()),
               ratio_total=_div(m.sum(), t.sum()), mae=float(np.abs(m - t).mean()))
    if len(m) > 2 and m.std() > 0 and t.std() > 0:
        out.update(pearson_r=float(stats.pearsonr(m, t)[0]), spearman_rho=float(stats.spearmanr(m, t)[0]))
    pos = t > 0
    if pos.any():
        rel = np.abs(m[pos] - t[pos]) / t[pos]
        out.update(median_abs_rel_error=float(np.median(rel)), mean_abs_rel_error=float(rel.mean()))
    return out


def matched_gt(gt, pr, thresh=0.5):
    """Per annotated zone id: matched one-to-one at IoU >= thresh (dz_eval rule), and its best IoU."""
    m = MT.iou_matrix(gt, pr)
    gids = np.unique(gt[gt > 0])
    hit = np.zeros(len(gids), bool)
    if m.size and np.any(m >= thresh):
        n = min(m.shape)
        rows, cols = linear_sum_assignment(-(m >= thresh).astype(float) - m / (2 * n))
        ok = m[rows, cols] >= thresh
        hit[rows[ok]] = True
    best = m.max(1) if m.shape[1] else np.zeros(len(gids))
    return gids, hit, best


def system_metrics(name, labels, data, stems, probs=None, row=None, pairs=None):
    """All task metrics for post-processed labels of the good slices."""
    out = dict(system=name)
    # ---- 1. classification
    y = [data.labels[s].max() > 0 for s in stems]
    p = [labels[s].max() > 0 for s in stems]
    out["slice_classification"] = binary_metrics(y, p)
    if probs is not None:
        from sklearn.metrics import roc_auc_score
        score = [float(ndi.uniform_filter(np.asarray(probs[s], np.float32), 3).max()) for s in stems]
        out["slice_classification"]["roc_auc"] = float(roc_auc_score(y, score))
        out["_slice_scores"] = score
    stacks = sorted({s[:7] for s in stems})
    ys = [any(data.labels[s].max() > 0 for s in data.stack_stems(st)) for st in stacks]
    ps = [any(labels[s].max() > 0 for s in data.stack_stems(st)) for st in stacks]
    out["stack_classification"] = binary_metrics(ys, ps)
    # ---- 2. counting / area
    per_slice = pd.DataFrame([dict(slice=s, stack=s[:7], annotator=data.annotator[s[:7]],
                                   gt_zones=int(len(np.unique(data.labels[s][data.labels[s] > 0]))),
                                   model_zones=int(len(np.unique(labels[s][labels[s] > 0]))),
                                   gt_area_um2=float((data.labels[s] > 0).sum() * data.px_area(s[:7])),
                                   model_area_um2=float((labels[s] > 0).sum() * data.px_area(s[:7])))
                              for s in stems])
    if probs is not None:
        # expected area under the model: sum of the probability map times the pixel area (no threshold, no tuning)
        per_slice["model_soft_area_um2"] = [float(np.asarray(probs[s], np.float32).sum()
                                                  / (255.0 if probs[s].dtype == np.uint8 else 1.0) * data.px_area(s[:7]))
                                            for s in stems]
        out["slice_soft_area"] = agreement(per_slice.model_soft_area_um2, per_slice.gt_area_um2)
    out["slice_count"] = agreement(per_slice.model_zones, per_slice.gt_zones)
    out["slice_count"]["exact"] = float((per_slice.model_zones == per_slice.gt_zones).mean())
    out["slice_count"]["within_1"] = float(((per_slice.model_zones - per_slice.gt_zones).abs() <= 1).mean())
    out["slice_area"] = agreement(per_slice.model_area_um2, per_slice.gt_area_um2)
    rows = []
    for st in stacks:
        r = E.stack_report(data, labels, st)
        rows.append(dict(stack=st, annotator=data.annotator[st], dx_um=data.dx(st),
                         gt_zones_2d=r["annotation"]["zones_2d"], model_zones_2d=r["model"]["zones_2d"],
                         gt_zones_3d=r["annotation"]["zones_3d"], model_zones_3d=r["model"]["zones_3d"],
                         gt_area_um2=sum(r["annotation"]["area_um2"]), model_area_um2=sum(r["model"]["area_um2"]),
                         gt_volume_um3=r["annotation"]["volume_um3"], model_volume_um3=r["model"]["volume_um3"]))
    per_stack = pd.DataFrame(rows)
    keys = ["zones_2d", "zones_3d", "area_um2", "volume_um3"]
    if probs is not None:
        soft = per_slice.groupby("stack").model_soft_area_um2.sum()
        per_stack["model_soft_area_um2"] = per_stack["stack"].map(soft)
        per_stack["model_soft_volume_um3"] = per_stack.model_soft_area_um2 * per_stack["stack"].map(data.dz)
        per_stack["gt_soft_area_um2"], per_stack["gt_soft_volume_um3"] = per_stack.gt_area_um2, per_stack.gt_volume_um3
        keys += ["soft_area_um2", "soft_volume_um3"]
    for k in keys:
        out[f"stack_{k}"] = agreement(per_stack[f"model_{k}"], per_stack[f"gt_{k}"])
        out[f"stack_{k}"]["within_2x"] = float(((per_stack[f"model_{k}"] / per_stack[f"gt_{k}"]).between(0.5, 2)).mean())
    # ---- 3. segmentation
    if row is not None:
        out["instance"] = {k: row[k] for k in ("TP", "FP", "FN", "Precision", "Recall", "F1", "F1_50_95", "F1_at_0_3",
                                                "Dice") if k in row}
    if pairs is not None:
        out["instance"]["F1_at_0_1"] = EV._f1_at(pairs, 0.1)
    ptp = sum(int(((labels[s] > 0) & (data.labels[s] > 0)).sum()) for s in stems)
    pfp = sum(int(((labels[s] > 0) & (data.labels[s] == 0)).sum()) for s in stems)
    pfn = sum(int(((labels[s] == 0) & (data.labels[s] > 0)).sum()) for s in stems)
    dices = [2 * ((labels[s] > 0) & (data.labels[s] > 0)).sum() / ((labels[s] > 0).sum() + (data.labels[s] > 0).sum())
             for s in stems if data.labels[s].max() > 0]
    out["pixel"] = dict(dice=_div(2 * ptp, 2 * ptp + pfp + pfn), iou=_div(ptp, ptp + pfp + pfn),
                        precision=_div(ptp, ptp + pfp), recall=_div(ptp, ptp + pfn),
                        dice_per_zone_slice_mean=float(np.mean(dices)), dice_per_zone_slice_median=float(np.median(dices)))
    zrows = []
    for s in stems:
        gt = data.labels[s]
        if gt.max() == 0:
            continue
        gids, hit, best = matched_gt(gt, labels[s])
        areas = ndi.sum(np.ones_like(gt), gt, gids) * data.px_area(s[:7])
        for g, h, b, a in zip(gids, hit, best, areas):
            zrows.append(dict(slice=s, zone=int(g), area_um2=float(a), matched_iou05=bool(h), best_iou=float(b)))
    z = pd.DataFrame(zrows)
    z["size_bin"] = pd.cut(z.area_um2, SIZE_BINS, right=False,
                           labels=[f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}" for a, b in
                                   zip(SIZE_BINS[:-1], SIZE_BINS[1:])])
    bins = z.groupby("size_bin", observed=False).agg(zones=("zone", "size"), recall_iou05=("matched_iou05", "mean"),
                                                     found_iou01=("best_iou", lambda v: float((v >= 0.1).mean())))
    bins["share_of_zones"] = bins.zones / bins.zones.sum()
    bins["share_of_area"] = z.groupby("size_bin", observed=False).area_um2.sum() / z.area_um2.sum()
    out["area_weighted_recall_iou05"] = float(z.area_um2[z.matched_iou05].sum() / z.area_um2.sum())
    out["area_weighted_found_iou01"] = float(z.area_um2[z.best_iou >= 0.1].sum() / z.area_um2.sum())
    return out, per_slice, per_stack, bins.reset_index()


def baseline_labels(root, data, good, runs=("v8", "v9")):
    """Team's InstanSeg + nested post-processing (exactly as tools/eval_baseline.py). Default: the v8+v9 union
    (team's chosen system); runs=("v8",) gives one model per fold (base v8 + post)."""
    raws = {}
    for run in runs:
        infer = E.SavedPredictions(E.locate(sorted(root.rglob(f"infer_dead_zones_{run}")), f"base_f1/{good[0]}.npz"))
        jobs, _, _ = E.run_jobs(E.locate(sorted(root.rglob(f"models_only_dead_zones_{run}")), "jobs.json"))
        assign = E.cv_assignment(jobs, "base", data)
        raws[run] = {s: infer.get(assign[s], s) for s in good}
    if len(runs) == 1:
        raw = raws[runs[0]]  # as tools/eval_baseline.py: a single run is used as saved
    else:
        raw = {s: E.keep_big(E.union_labels(raws["v8"][s], raws["v9"][s]), data.px_area(s[:7])) for s in good}
    sc = E.FastScorer(data, raw, good)
    chosen, _ = E.nested_choice(sc, E.post_grid())
    post = {}
    for f, ss in E.FOLDS.items():
        part = {s: raw[s] for s in good if s[:7] in ss}
        post.update(E.postprocess(part, data, chosen[f], {s: sc.tables[s] for s in part}))
    pairs = [E.scoring_pair(data.labels[s], post[s]) for s in good]
    tab = E.instance_table(pairs)
    zm = E.zone_metrics(data, post, good)
    r = tab.iloc[0]
    row = dict(TP=int(r.TP), FP=int(r.FP), FN=int(r.FN), Precision=r.Precision, Recall=r.Recall, F1=r.F1,
               F1_50_95=float(tab.F1.mean()), F1_at_0_3=EV._f1_at(pairs, 0.3), Dice=zm["Dice (пікселі)"])
    return post, row, pairs


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--systems", default=None, help="comma-separated systems averaged into one prediction")
    ap.add_argument("--name", default=None)
    ap.add_argument("--which", default="test")
    ap.add_argument("--baseline", action="store_true", help="score the InstanSeg baseline instead")
    ap.add_argument("--baseline-runs", default="v8,v9", help="InstanSeg runs: v8,v9 (union, default) or one run, e.g. v8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = EV.load_data([Path(a.data)])
    good = R.good_stems(data)
    if a.baseline:
        runs = tuple(a.baseline_runs.split(","))
        name = a.name or f"InstanSeg {'+'.join(runs)} + post (baseline)"
        labels_of, row, pairs = baseline_labels(Path(a.data), data, good, runs)
        res = system_metrics(name, labels_of, data, good, row=row, pairs=pairs)
    else:
        systems = a.systems.split(",")
        name = a.name or "+".join(systems)
        dirs = [d for r in a.runs for d in EV.job_dirs(r) if R.system_of(d) in systems
                or d.name.split("__")[0] in systems]
        probs = EV.cv_probs(dirs, a.which)
        ev = EV.evaluate({s: probs[s] for s in good}, data, name=name, post=True)
        labels_of = ev["labels"]
        pairs = [E.scoring_pair(data.labels[s], labels_of[s]) for s in good]
        res = system_metrics(name, labels_of, data, good, probs=probs, row=ev["row"], pairs=pairs)
        res[0]["n_models"] = len(dirs)
        res[0]["chosen"] = ev["chosen"]
    tag = re.sub(r"[^A-Za-z0-9_.+-]", "_", name)[:80]
    metrics, per_slice, per_stack, bins = res
    if "_slice_scores" in metrics:
        per_slice["score"] = metrics["_slice_scores"]
    np.savez_compressed(out / f"{tag}_labels.npz", **{s: np.asarray(labels_of[s], np.uint16) for s in good})
    (out / f"{tag}_metrics.json").write_text(json.dumps(_jsonable(metrics), indent=1, default=str), encoding="utf-8")
    per_slice.to_csv(out / f"{tag}_per_slice.csv", index=False)
    per_stack.to_csv(out / f"{tag}_per_stack.csv", index=False)
    bins.to_csv(out / f"{tag}_size_bins.csv", index=False)
    print(json.dumps(_jsonable(metrics), indent=1, default=str))


if __name__ == "__main__":
    main()

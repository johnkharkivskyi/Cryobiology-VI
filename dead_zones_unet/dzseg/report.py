"""Final report of a dead-zone system from its training run(s) (CPU only; needs stardist + fastremap via dz_eval):

1. cross-validated metrics with the team's protocol (evaluate.evaluate: nested choice of threshold + post-processing);
2. the deployment setting: threshold + post-processing with the best pooled F1 over all folds (what is applied to new
   data; its honest quality estimate is the nested result of step 1);
3. labels of every slice (all 402, low-dye stacks included) from the mean probability map of all fold models
   (probs_all.npz of every job), with the deployment setting;
4. per-stack zone count (2D and linked 3D), area and Cavalieri volume, next to the annotation;
5. overlay pictures (annotation yellow, model magenta).
"""
# labels_all.npz: uint16 instance masks (0 = background) at the native 512 x 512 grid, keys = slice stems.
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import dz_eval as E
from . import evaluate as EV


def good_stems(data):
    return [s for s in data.stems if data.quality[s[:7]] == "good"]


def deploy_choice(probs, data, thresholds=EV.THRESHOLDS, grid=None, stems=None, scorers=None):
    """(setting, pooled F1) with the best F1 at IoU 0.5 over ALL good slices (ties: first in the order tried).
    scorers: threshold -> E.FastScorer already built on these slices (evaluate()['scorers']) to skip rebuilding."""
    stems = stems or good_stems(data)
    grid = grid if grid is not None else E.post_grid()
    best, best_f1 = None, -1.0
    for t in thresholds:
        sc = (scorers or {}).get(t) or E.FastScorer(data, EV.labels_at({s: probs[s] for s in stems}, data, t), stems)
        for c in grid:
            f1 = float(np.nan_to_num(sc.score(c, stems)["f1"], nan=-1))
            if f1 > best_f1:
                best, best_f1 = dict(thresh=t, **c), f1
    return best, best_f1


def apply_setting(probs, data, setting):
    """slice -> labels for every slice of `probs` with a threshold + post-processing setting (as deploy_choice)."""
    post = {k: v for k, v in setting.items() if k != "thresh"}
    t = setting["thresh"]
    t = tuple(t) if isinstance(t, list) else t
    return E.postprocess(EV.labels_at(probs, data, t), data, post)


def stack_table(data, labels):
    """One row per stack: zones (2D / linked 3D), slices with a zone, total area um^2, volume um^3 (dz * sum of
    areas) of the model and of the annotation v2."""
    rows = []
    for st in sorted({s[:7] for s in labels}):
        r = E.stack_report(data, labels, st)
        row = dict(stack=st, quality=data.quality[st], annotator=data.annotator[st], dx_um=data.dx(st),
                   dz_um=data.dz(st), slices=len(data.stack_stems(st)))
        for who in ("model", "annotation"):
            m = r[who]
            row.update({f"{who}_zones_2d": m["zones_2d"], f"{who}_zones_3d": m["zones_3d"],
                        f"{who}_slices_with_zone": m["slices_with_zone"],
                        f"{who}_area_um2": round(sum(m["area_um2"]), 1), f"{who}_volume_um3": round(m["volume_um3"])})
        rows.append(row)
    return pd.DataFrame(rows)


def slice_table(data, labels):
    rows = []
    for s in sorted(labels):
        lab, gt = labels[s], data.labels[s]
        rows.append(dict(slice=s, stack=s[:7], quality=data.quality[s[:7]], model_zones=len(np.unique(lab[lab > 0])),
                         model_area_um2=round(float((lab > 0).sum() * data.px_area(s[:7])), 1),
                         annotation_zones=int(gt.max()),
                         annotation_area_um2=round(float((gt > 0).sum() * data.px_area(s[:7])), 1)))
    return pd.DataFrame(rows)


def overlay_image(data, stem, lab, scale=2):
    """RGB composite with the annotation (yellow) and model (magenta) contours, upscaled for viewing."""
    img = cv2.resize(data.composite(stem), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    up = lambda m: cv2.resize((m > 0).astype(np.uint8), None, fx=scale, fy=scale,  # noqa: E731
                              interpolation=cv2.INTER_NEAREST)
    return E.overlay(img, [(up(data.labels[stem]), (255, 255, 0)), (up(lab), (255, 0, 255))], width=1)


def overlay_png(data, stem, lab, path, scale=2):
    """Write overlay_image to `path` (.png or .jpg)."""
    out = cv2.cvtColor(overlay_image(data, stem, lab, scale), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 90] if str(path).lower().endswith(".jpg") else [])


def save_labels(path, labels):
    np.savez_compressed(path, **{s: l.astype(np.uint16) for s, l in labels.items()})


def system_of(job_dir):
    """Job folder <system>[-s<seed>]__<fold> -> <system>."""
    return re.sub(r"-s\d+$", "", Path(job_dir).name.split("__")[0])


def full_report(run_dirs, data, out_dir, name="system", thresholds=EV.THRESHOLDS, overlays="zones", systems=None,
                which="test", which_all="all"):
    """Everything above for the jobs under `run_dirs` whose system is in `systems` (default: all), all their folds /
    seeds averaged. Writes to out_dir: metrics_cv.csv, metrics_cv_iou.csv, per_stack_cv.csv, per_annotator_cv.csv,
    deploy_setting.json, zones_per_stack.csv, zones_per_slice.csv, labels_all.npz, overlays/*.jpg (overlays:
    "zones" = slices where the model or the annotation has a zone, "all", or None). which / which_all: the prediction
    sets of the cross-validated maps and of the maps of all slices (test / all, or test_ms / all_ms for multi-scale
    TTA). Returns a dict of the tables."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [d for r in run_dirs for d in EV.job_dirs(r) if systems is None or system_of(d) in systems]
    assert dirs, f"no finished jobs of {systems} under {run_dirs}"
    good = good_stems(data)
    cv = EV.cv_probs(dirs, which)
    missing = [s for s in good if s not in cv]
    assert not missing, f"{len(missing)} good slices have no cross-validated prediction"
    res = EV.evaluate(cv, data, thresholds=thresholds, name=name, post=True)
    pd.DataFrame([res["row"]]).to_csv(out / "metrics_cv.csv", index=False)
    res["table"].to_csv(out / "metrics_cv_iou.csv", index=False)
    per_stack = EV.per_stack(data, res["labels"], good)
    per_stack.to_csv(out / "per_stack_cv.csv", index=False)
    per_ann = E.per_group_table(data, res["labels"], good, lambda s: data.annotator[s[:7]], name="annotator")
    per_ann.to_csv(out / "per_annotator_cv.csv", index=False)

    setting, f1_all = deploy_choice(cv, data, thresholds, scorers=res.pop("scorers"))
    (out / "deploy_setting.json").write_text(json.dumps(dict(setting=setting, f1_all_folds_in_sample=f1_all,
                                                             nested_choice_per_fold=res["chosen"]), indent=1,
                                                        default=str))
    full = EV.cv_probs(dirs, which_all)
    labels = apply_setting(full, data, setting) if full else {}
    tables = dict(row=res["row"], iou=res["table"], per_stack=per_stack, per_annotator=per_ann, setting=setting,
                  chosen=res["chosen"], cv_labels=res["labels"], jobs=[d.name for d in dirs])
    if labels:
        zs, zl = stack_table(data, labels), slice_table(data, labels)
        zs.to_csv(out / "zones_per_stack.csv", index=False)
        zl.to_csv(out / "zones_per_slice.csv", index=False)
        save_labels(out / "labels_all.npz", labels)
        tables.update(zones_per_stack=zs, zones_per_slice=zl, labels=labels)
        if overlays:
            od = out / "overlays"
            od.mkdir(exist_ok=True)
            pick = [s for s in sorted(labels) if overlays == "all" or labels[s].any() or data.labels[s].any()]
            for s in pick:
                overlay_png(data, s, labels[s], od / f"{s}.jpg")
    return tables

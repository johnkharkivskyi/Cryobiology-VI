"""Pixel-wise (semantic) metrics of the dead-zone systems, next to the instance metrics of the benchmarks.

A pixel is "zone" if it belongs to any annotated zone / to any predicted object; TP / FP / FN / TN are summed over all
scored slices (pooled, like the Dice column of the benchmarks) and give Precision, Recall, Dice (= pixel F1), IoU
(Jaccard), Accuracy and Specificity. Also: the same pooled metrics with every pixel weighted by its area in um2 (the
stacks have different pixel sizes, 0.586-2.486 um), and the mean per-slice Dice / IoU over slices that hold an
annotated zone.

1. Annotation v2 (runs v8-v10, cross-validation over 282 slices of the 20 normally stained stacks): the plain
   predictions saved by run_benchmark_v8.py (results/benchmark_v10, results/benchmark_v8: cv_predictions_<system>.npz)
   with the post-processing chosen per test fold by nested CV (post_choices.json, chosen by instance F1), the
   classical baseline (classical_k*.npz + its nested choice in systems.csv) and the final model of run v7.
2. Old annotation (runs v6 / v7 incl. the U-Net control, 27 slices of the pooled CV): pixel counts per slice saved
   by run_benchmark.py (results/benchmark/benchmark_<set>_slices.csv).

    python -I dead_zones_instanseg/src/pixel_metrics.py

Output: results/pixel_metrics/ (pixel_metrics_v2.csv, pixel_metrics_v2_slices.csv, pixel_metrics_old.csv).
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
RES = TASK / "results"
sys.path.insert(0, str(TASK / "notebooks"))
try:  # stardist (imported by dz_eval, not used here) needs pkg_resources, gone from recent setuptools
    import pkg_resources  # noqa: F401
except ImportError:
    _pr = types.ModuleType("pkg_resources")
    _pr.get_distribution = lambda name: types.SimpleNamespace(version="0")
    sys.modules["pkg_resources"] = _pr
import dz_eval as E  # noqa: E402

# systems of table 5.1 of the report (key, name in the report) + the rest of the benchmark
REPORT = [
    ("classical", "Класичний метод (без навчання)"),
    ("v7_final", "Модель першого етапу (великі темні ділянки)"),
    ("v8_base plain", "InstanSeg base, v8"),
    ("v8_base", "InstanSeg base, v8 + постобробка"),
    ("v8_ch2", "InstanSeg ch2, v8 + постобробка"),
    ("v8_all", "InstanSeg all, v8 + постобробка"),
    ("v8_px15", "InstanSeg px15, v8 + постобробка"),
    ("v9_base", "InstanSeg base, v9 + постобробка"),
    ("v10_base_s7", "InstanSeg base, v10, зерно 7 + постобробка"),
    ("v10_base_s13", "InstanSeg base, v10, зерно 13 + постобробка"),
    ("union_v8_base+v9_base", "Об'єднання base v8 і v9 + постобробка"),
    ("vote1of4", "Голосування >= 1 з 4 моделей base + постобробка"),
    ("vote2of4", "Голосування >= 2 з 4 моделей base + постобробка (обрана система)"),
    ("vote3of4", "Голосування >= 3 з 4 моделей base + постобробка"),
    ("vote4of4", "Голосування >= 4 з 4 моделей base + постобробка"),
]


def slice_counts(gt, pr, px_area):
    g, p = gt > 0, pr > 0
    tp = int((g & p).sum())
    fp, fn = int(p.sum()) - tp, int(g.sum()) - tp
    return dict(tp=tp, fp=fp, fn=fn, tn=int(g.size) - tp - fp - fn, px_area=px_area)


def div(a, b):
    return float(a / b) if b else float("nan")


def summary(df):
    """Pooled pixel metrics of per-slice counts (columns tp, fp, fn, tn, px_area, gt_zone)."""
    out = {}
    for unit, w in (("px", 1.0), ("um2", df.px_area)):
        tp, fp, fn, tn = ((df[c] * w).sum() for c in ("tp", "fp", "fn", "tn"))
        suf = "" if unit == "px" else "_um2"
        if unit == "px":
            out.update(TP_px=int(tp), FP_px=int(fp), FN_px=int(fn), TN_px=int(tn))
        out.update({f"Precision{suf}": div(tp, tp + fp), f"Recall{suf}": div(tp, tp + fn),
                    f"Dice{suf}": div(2 * tp, 2 * tp + fp + fn), f"IoU{suf}": div(tp, tp + fp + fn)})
        if unit == "px":
            out.update(Accuracy=div(tp + tn, tp + fp + fn + tn), Specificity=div(tn, tn + fp))
    pos = df[df.gt_zone]
    d = 2 * pos.tp / (2 * pos.tp + pos.fp + pos.fn)
    j = pos.tp / (pos.tp + pos.fp + pos.fn)
    out.update(mean_slice_Dice=float(d.mean()), mean_slice_IoU=float(j.mean()), slices=len(df),
               gt_slices=int(df.gt_zone.sum()), zone_share_gt=div(df.tp.sum() + df.fn.sum(),
                                                                   (df.tp + df.fp + df.fn + df.tn).sum()),
               area_pred_to_gt=div(((df.tp + df.fp) * df.px_area).sum(), ((df.tp + df.fn) * df.px_area).sum()))
    return out


def load_npz(path, stems):
    with np.load(path) as z:
        return {s: z[s].astype(np.int32) for s in stems}


def object_tables(data, preds, stems):
    return {s: E.object_table(preds[s], data.channel(s, "green"), data.dx(s[:7])) for s in stems}


def score_system(data, preds, tables, cfg_of_fold, good):
    """Post-process the plain predictions fold by fold (cfg_of_fold: fold -> setting) and count pixels per slice."""
    rows = []
    for f, stacks in E.FOLDS.items():
        stems = [s for s in good if s[:7] in stacks]
        post = E.postprocess({s: preds[s] for s in stems}, data, cfg_of_fold[f], tables)
        for s in stems:
            r = slice_counts(data.labels[s], post[s], data.px_area(s[:7]))
            rows.append(dict(slice=s, stack=s[:7], fold=f, gt_zone=bool((data.labels[s] > 0).any()), **r))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = RES / "pixel_metrics"
    out.mkdir(parents=True, exist_ok=True)
    up = TASK / "InstanSeg_training" / "kaggle_upload"
    data = E.Data(E.Source(up / "cryo6_dead_zones.zip", "voxel_sizes.csv"),
                  E.Source(up / "cryo6_dead_zones_labels_v2.zip", "slices_v2.csv"))
    good = [s for s in data.stems if data.quality[s[:7]] == "good"]

    # ---------------------------------------------------------------- systems of the v2 benchmarks
    specs = []  # (key, folder of predictions, setting per fold, instance-benchmark row to check the Dice against)
    for bench in ("benchmark_v10", "benchmark_v8"):
        b = RES / bench
        choices = json.loads((b / "post_choices.json").read_text(encoding="utf-8"))
        sysrows = pd.read_csv(b / "systems.csv")
        for key, ch in choices.items():
            if any(k == key for k, *_ in specs) or key == "union":  # v8_base twice; union = union_v8_base+v9_base
                continue
            npz = b / f"cv_predictions_{key}.npz"
            rows = sysrows[sysrows.variant == key]
            specs.append((key, npz, ch["per_fold"], rows[rows.post == "nested CV"].dice.iloc[0]))
            specs.append((f"{key} plain", npz, {f: E.POST_DEFAULT for f in E.FOLDS},
                          rows[rows.post != "nested CV"].dice.iloc[0]))
    b8 = pd.read_csv(RES / "benchmark_v8" / "systems.csv")
    cl = b8[b8.variant == "classical"].iloc[0]
    cl_choice = json.loads(cl.post.split(":", 1)[1])
    old_dice = b8[b8.variant == "v7_final"].dice.iloc[0]

    per_slice, table = [], []

    def add(key, df, ref_dice):
        s = summary(df)
        name = dict(REPORT).get(key, key)
        table.append(dict(key=key, system=name, in_report=key in dict(REPORT), **s, dice_benchmark=ref_dice))
        per_slice.append(df.assign(key=key))
        print(f"{key:40s} P {s['Precision']:.3f} R {s['Recall']:.3f} Dice {s['Dice']:.3f} IoU {s['IoU']:.3f} "
              f"Acc {s['Accuracy']:.5f} | um2: Dice {s['Dice_um2']:.3f} | mean slice Dice {s['mean_slice_Dice']:.3f} "
              f"| benchmark Dice {ref_dice:.3f}", flush=True)

    loaded = (None, None, None)  # (npz, predictions, object tables): plain and post-processed share them
    for key, npz, cfgs, ref in specs:
        if loaded[0] != npz:
            preds = load_npz(npz, good)
            loaded = (npz, preds, object_tables(data, preds, good))
        add(key, score_system(data, loaded[1], loaded[2], cfgs, good), ref)
    loaded = None

    # classical: own predictions per threshold k, (k, min_area) chosen per fold
    rows = []
    for f, stacks in E.FOLDS.items():
        c = cl_choice[f]
        stems = [s for s in good if s[:7] in stacks]
        preds = load_npz(RES / "benchmark_v8" / f"classical_k{c['k']}.npz", stems)
        post = E.postprocess(preds, data, dict(min_area=c["min_area"]), object_tables(data, preds, stems))
        for s in stems:
            rows.append(dict(slice=s, stack=s[:7], fold=f, gt_zone=bool((data.labels[s] > 0).any()),
                             **slice_counts(data.labels[s], post[s], data.px_area(s[:7]))))
    add("classical", pd.DataFrame(rows), cl.dice)

    # final model of run v7 (large dark cores, old annotation), as is
    old_dir = RES / "infer" / "dead_zones_v7_final" / "final_base_s42"
    rows = []
    for s in good:
        pr = np.load(old_dir / f"{s}.npz")["lab0"].astype(np.int32)
        rows.append(dict(slice=s, stack=s[:7], fold=E.FOLD_OF[s[:7]], gt_zone=bool((data.labels[s] > 0).any()),
                         **slice_counts(data.labels[s], pr, data.px_area(s[:7]))))
    add("v7_final", pd.DataFrame(rows), old_dice)

    df = pd.DataFrame(table)
    order = {k: i for i, (k, _) in enumerate(REPORT)}
    df["order"] = df.key.map(order).fillna(len(order))
    df = df.sort_values(["order", "key"]).drop(columns="order")
    df.to_csv(out / "pixel_metrics_v2.csv", index=False)
    pd.concat(per_slice).to_csv(out / "pixel_metrics_v2_slices.csv", index=False)

    # ---------------------------------------------------------------- old annotation (v6 / v7, incl. U-Net)
    old = []
    for st in ("v6", "classical", "v7", "mix"):
        f = RES / "benchmark" / f"benchmark_{st}_slices.csv"
        if not f.exists():
            continue
        sl = pd.read_csv(f)
        for name, d in sl.groupby("system", sort=False):
            tp, fp, fn = d.tp_px.sum(), d.fp_px.sum(), d.fn_px.sum()
            old.append(dict(set=st, system=name, slices=len(d), gt_slices=int(d.gt_has_zone.sum()),
                            TP_px=int(tp), FP_px=int(fp), FN_px=int(fn), Precision=div(tp, tp + fp),
                            Recall=div(tp, tp + fn), Dice=div(2 * tp, 2 * tp + fp + fn), IoU=div(tp, tp + fp + fn),
                            mean_slice_Dice=float((2 * d.tp_px / (2 * d.tp_px + d.fp_px + d.fn_px))[d.gt_has_zone].mean())))
    pd.DataFrame(old).to_csv(out / "pixel_metrics_old.csv", index=False)

    cols = ["system", "Precision", "Recall", "Dice", "IoU", "Accuracy", "Specificity", "Dice_um2", "mean_slice_Dice",
            "area_pred_to_gt"]
    print("\nannotation v2, report systems:")
    print(df[df.in_report][cols].round(3).to_string(index=False))
    print("\nold annotation:")
    print(pd.DataFrame(old)[["set", "system", "Precision", "Recall", "Dice", "IoU", "mean_slice_Dice"]].round(3)
          .to_string(index=False))
    print("saved", out)


if __name__ == "__main__":
    main()

"""Does smoothing the probability map with one convolution before the threshold help? And 8-connectivity?

For each system (job prefix <system>__<fold>, e.g. r34-comp-px06-fix-s7) of the downloaded runs, the saved
cross-validated maps (probs_test.npz) are smoothed, then scored with the team's protocol (dzseg.evaluate: dz_eval,
282 good slices, Hungarian matching at IoU 0.5, nested choice of threshold + post-processing). Pixel metrics are
pooled over the slices.

Variants: none; box3 (3x3 mean); g1, g2 (Gaussian, sigma in pixels of the 512 x 512 grid); g1um, g2um (sigma in um,
i.e. divided by the pixel size of the stack); conn8 (no smoothing, 8-connected components instead of 4).

    python tools/smoothing_check.py --data <folder with the Kaggle datasets> --runs <unzipped run dirs> \
        --systems r34-comp-px06-fix-s7 [r34-comp-px06-fix ...] [--variants none box3 ...] [--workers 4]

Results of 18.12.2026 (Kaggle CPU kernel cryo6-dzseg-smooth, three seeds of the base recipe): experiments/smoothing_check.csv.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import evaluate as EV  # noqa: E402
from dzseg import metrics as MT  # noqa: E402

VARIANTS = ["none", "box3", "g1", "g2", "g1um", "g2um", "conn8"]
ORIG_LABELS = MT.labels_from_prob
DATA, GOOD, PROBS = None, None, {}


def labels_conn8(prob, thresh, px_area, min_area_um2=10.0):
    """MT.labels_from_prob (plain threshold) with 8-connected components."""
    lab = ndi.label(np.asarray(prob) >= thresh, structure=np.ones((3, 3), bool))[0]
    if lab.max() == 0:
        return lab.astype(np.int32)
    cnt = np.bincount(lab.ravel())
    drop = cnt * px_area < min_area_um2
    drop[0] = False
    if drop.any():
        lab[drop[lab]] = 0
    return MT.renumber(lab)


def smooth(p, variant, dx):
    if variant in ("none", "conn8"):
        return p
    if variant.startswith("box"):
        return ndi.uniform_filter(p, int(variant[3:]), mode="nearest")
    if variant.endswith("um"):
        return ndi.gaussian_filter(p, float(variant[1:-2]) / dx, mode="nearest")
    return ndi.gaussian_filter(p, float(variant[1:]), mode="nearest")


def pixel_metrics(labels):
    tp = fp = fn = 0
    for s in GOOD:
        g, p = DATA.labels[s] > 0, labels[s] > 0
        tp += int((g & p).sum())
        fp += int((~g & p).sum())
        fn += int((g & ~p).sum())
    d = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return dict(px_TP=tp, px_FP=fp, px_FN=fn, px_Precision=d(tp, tp + fp), px_Recall=d(tp, tp + fn),
                px_Dice=d(2 * tp, 2 * tp + fp + fn), px_IoU=d(tp, tp + fp + fn))


def score(task):
    system, variant = task
    t0 = time.time()
    MT.labels_from_prob = labels_conn8 if variant == "conn8" else ORIG_LABELS
    probs = {s: smooth(p, variant, DATA.dx(s[:7])).astype(np.float32) for s, p in PROBS[system].items()}
    res = EV.evaluate(probs, DATA, thresholds=EV.THRESHOLDS, name=variant, post=True)
    return dict(system=system, variant=variant, **res["row"], **pixel_metrics(res["labels"]),
                chosen=json.dumps(res["chosen"]), seconds=round(time.time() - t0))


def main():
    global DATA, GOOD
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--systems", nargs="+", required=True, help="job prefixes <system> of <system>__<fold>")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--workers", type=int, default=1, help="> 1 needs the fork start method (Linux)")
    ap.add_argument("--csv", default=str(ROOT / "experiments" / "smoothing_check.csv"))
    a = ap.parse_args()
    DATA = EV.load_data([Path(a.data)])
    GOOD = [s for s in DATA.stems if DATA.quality[s[:7]] == "good"]
    for system in a.systems:
        dirs = [d for run in a.runs for d in EV.job_dirs(run) if d.name.split("__")[0] == system]
        cv = EV.cv_probs(dirs, "test")
        missing = [s for s in GOOD if s not in cv]
        assert not missing, f"{system}: {len(missing)} evaluation slices without a map"
        PROBS[system] = {s: cv[s].astype(np.float32) for s in GOOD}
    tasks = [(s, v) for s in a.systems for v in a.variants]
    rows = []
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            it = pool.imap_unordered(score, tasks, chunksize=1)
            for row in it:
                rows.append(row)
                print(row["system"], row["variant"], f"F1 {row['F1']:.3f} px Dice {row['px_Dice']:.3f}", flush=True)
    else:
        for t in tasks:
            rows.append(score(t))
            print(t[0], t[1], f"F1 {rows[-1]['F1']:.3f} px Dice {rows[-1]['px_Dice']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.csv, index=False)
    piv = df.pivot(index="variant", columns="system", values="F1").reindex(a.variants)
    piv["mean"] = piv.mean(axis=1)
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()

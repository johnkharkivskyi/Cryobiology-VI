"""Sensitivity of the instance metric to the smallest zone size (CPU, fixed post-processing, not the nested protocol).

For each X (um^2): A) predicted objects < X are dropped, the annotation is unchanged (the team's metric);
B) annotated zones < X are dropped as well, i.e. a dead zone is redefined as an object of at least X um^2.
Post-processing is the same for every system: probability >= --thresh (U-Net only), objects < X dropped, 3D
consistency on, no ring filter.

    python tools/min_zone_area.py --data <kdata> --runs <run> --systems a[,b] [--baseline] --out <csv>
                                  [--areas 20 40 80 160] [--thresh 0.5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import dz_eval as E  # noqa: E402
from dzseg import evaluate as EV  # noqa: E402
from dzseg import report as R  # noqa: E402


def drop_small(lab, px_area, x):
    ids, cnt = np.unique(lab[lab > 0], return_counts=True)
    small = ids[cnt * px_area < x]
    return np.where(np.isin(lab, small), 0, lab) if len(small) else lab


def baseline_raw(root, data, good):
    """InstanSeg v8+v9 union before post-processing (as tools/eval_baseline.py)."""
    raws = {}
    for run in ("v8", "v9"):
        infer = E.SavedPredictions(E.locate(sorted(root.rglob(f"infer_dead_zones_{run}")), f"base_f1/{good[0]}.npz"))
        jobs, _, _ = E.run_jobs(E.locate(sorted(root.rglob(f"models_only_dead_zones_{run}")), "jobs.json"))
        assign = E.cv_assignment(jobs, "base", data)
        raws[run] = {s: infer.get(assign[s], s) for s in good}
    return {s: E.keep_big(E.union_labels(raws["v8"][s], raws["v9"][s]), data.px_area(s[:7])) for s in good}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--systems", default=None, help="comma-separated systems averaged into one prediction")
    ap.add_argument("--baseline", action="store_true", help="also score the InstanSeg baseline")
    ap.add_argument("--areas", nargs="+", type=float, default=[20, 40, 80, 160])
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = EV.load_data([Path(a.data)])
    good = R.good_stems(data)
    systems = []
    if a.systems:
        names = a.systems.split(",")
        dirs = [d for r in a.runs for d in EV.job_dirs(r) if d.name.split("__")[0] in names]
        probs = EV.cv_probs(dirs, "test")
        systems.append(("+".join(names), EV.labels_at({s: probs[s] for s in good}, data, a.thresh)))
    if a.baseline:
        systems.append(("InstanSeg v8+v9 (baseline)", baseline_raw(Path(a.data), data, good)))
    rows = []
    for name, raw in systems:
        tables = {s: E.object_table(raw[s], data.channel(s, "green"), data.dx(s[:7])) for s in good}
        for x in a.areas:
            pred = E.postprocess(raw, data, dict(min_area=float(x), max_area=None, ring=None, z3d=True), tables)
            for scen in ("A", "B"):
                gts = {s: drop_small(data.labels[s], data.px_area(s[:7]), x) if scen == "B" else data.labels[s]
                       for s in good}
                r = E.instance_table([E.scoring_pair(gts[s], pred[s]) for s in good], thresholds=[0.5]).iloc[0]
                rows.append(dict(system=name, min_area_um2=x, scenario=scen,
                                 gt_zones=sum(len(np.unique(g[g > 0])) for g in gts.values()), TP=int(r.TP),
                                 FP=int(r.FP), FN=int(r.FN), P=round(float(r.Precision), 3),
                                 R=round(float(r.Recall), 3), F1=round(float(r.F1), 3)))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

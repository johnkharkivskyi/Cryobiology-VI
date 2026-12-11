"""Evaluate downloaded Kaggle experiment runs with dz_eval (CPU): cross-validation metrics of every system found
(job name <system>__<fold>), of seed ensembles (<system>-s<seed>__<fold> averaged with <system>__<fold>) and of
explicit ensembles, with and without post-processing; appends the rows to experiments/results.csv.

    python tools/eval_run.py --data <folder with the Kaggle datasets> --runs <unzipped run dir> [...]
                             [--ensemble sysA+sysB] [--only sysA,sysB] [--no-post]
"""
import argparse
import datetime as dt
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import evaluate as EV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ensemble", nargs="*", default=[], help="system names joined with '+'")
    ap.add_argument("--only", default=None, help="comma-separated systems to evaluate (default: all)")
    ap.add_argument("--no-post", action="store_true", help="skip the post-processing grid (threshold only)")
    ap.add_argument("--hyst", action="store_true", help="also try hysteresis threshold pairs")
    ap.add_argument("--which", default="test", help="prediction set: test (default) or test_ms (multi-scale TTA)")
    ap.add_argument("--csv", default=str(ROOT / "experiments" / "results.csv"))
    a = ap.parse_args()
    data = EV.load_data([Path(a.data)])
    good = [s for s in data.stems if data.quality[s[:7]] == "good"]
    by_sys = defaultdict(list)
    for run in a.runs:
        for d in EV.job_dirs(run):
            by_sys[d.name.split("__")[0]].append(d)
    seeds = defaultdict(list)
    for s, dirs in list(by_sys.items()):
        seeds[re.sub(r"-s\d+$", "", s)] += dirs
    systems = dict(by_sys)
    systems.update({f"{b} (seeds x{len(set(d.name.split('__')[0] for d in ds))})": ds
                    for b, ds in seeds.items() if len(set(d.name.split("__")[0] for d in ds)) > 1})
    for e in a.ensemble:
        systems[e] = [d for part in e.split("+") for d in systems[part]]
    if a.only:
        keep = set(a.only.split(","))
        systems = {k: v for k, v in systems.items() if k in keep or k in a.ensemble}
    rows = []
    for name, dirs in systems.items():
        probs = EV.cv_probs(dirs, a.which)
        missing = [s for s in good if s not in probs]
        if missing:
            print(f"skip {name}: {len(missing)} of {len(good)} evaluation slices have no prediction "
                  f"(folds present: {sorted({d.name.split('__')[1] for d in dirs})})")
            continue
        scorers = None
        for post in ([False] if a.no_post else [False, True]):
            res = EV.evaluate(probs, data, thresholds=EV.THRESHOLDS_HYST if a.hyst else EV.THRESHOLDS,
                              name=name + ("" if a.which == "test" else f" [{a.which}]") + (" + post" if post else "")
                              + (" + hyst" if a.hyst else ""), post=post, scorers=scorers)
            scorers = res.pop("scorers")
            row = dict(res["row"], runs=" ".join(Path(r).name for r in a.runs), n_models=len(dirs),
                       chosen=str(res["chosen"]), when=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
            rows.append(row)
            print(EV.fmt_row(row), flush=True)
            if post:
                print("   chosen:", res["chosen"], flush=True)
                out = Path(a.runs[0]) / f"per_stack_{re.sub(r'[^A-Za-z0-9_.+-]', '_', name)}.csv"
                EV.per_stack(data, res["labels"], good).to_csv(out, index=False)
    if rows:
        df = pd.DataFrame(rows)
        p = Path(a.csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, mode="a", header=not p.exists(), index=False)
        print("appended", len(rows), "rows to", p)


if __name__ == "__main__":
    main()

"""Final report of a system from downloaded training runs, locally on CPU (the same report.full_report as the Kaggle
report notebook built by tools/build_report.py): cross-validated metrics (nested choice of threshold +
post-processing), the deployment setting, labels of all 402 slices from the fold-model ensemble, zones / area /
volume per stack and per slice, overlays.

    python tools/report_run.py --data <kdata> --runs <run> [<run> ...] --systems sysA,sysB --out <folder>
                               [--name "shown name"] [--which test] [--which-all all] [--overlays zones|all|none]

A system's jobs are the folders <system>[-s<seed>]__<fold> under the runs; all their folds and seeds are averaged.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import evaluate as EV  # noqa: E402
from dzseg import report as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--systems", required=True, help="comma-separated systems that form the ensemble")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--which", default="test", help="cross-validated prediction set: test or test_ms")
    ap.add_argument("--which-all", default="all", help="prediction set of all slices: all or all_ms")
    ap.add_argument("--overlays", default="zones", choices=["zones", "all", "none"])
    a = ap.parse_args()
    systems = a.systems.split(",")
    data = EV.load_data([Path(a.data)])
    t = R.full_report(a.runs, data, a.out, name=a.name or "+".join(systems), systems=systems, which=a.which,
                      which_all=a.which_all, overlays=None if a.overlays == "none" else a.overlays)
    print(EV.fmt_row(t["row"]))
    print("deployment setting:", json.dumps(t["setting"]))
    print("jobs:", len(t["jobs"]), "| written to", a.out)


if __name__ == "__main__":
    main()

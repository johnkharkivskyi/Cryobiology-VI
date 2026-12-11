"""Smoke-test a generated Kaggle notebook locally before pushing it (no GPU quota is burned on a broken notebook):
executes its cells in order (%%writefile cells write files, code cells run with exec) in a scratch folder with
DZ_SMOKE=1, which cuts the job list to 2 tiny jobs.

    python tools/smoke_kernel.py kaggle/<slug>/<slug>.ipynb --data <folder with the Kaggle datasets> --work <scratch>
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--env", nargs="*", default=[], metavar="KEY=VALUE",
                    help="extra environment, e.g. DZ_RUN=<training output> for a report notebook")
    a = ap.parse_args()
    nb = json.loads(Path(a.notebook).read_text(encoding="utf-8"))
    work = Path(a.work).resolve()
    (work / "work").mkdir(parents=True, exist_ok=True)
    os.chdir(work / "work")
    os.environ.update(DZ_SMOKE="1", DZ_DATA=str(Path(a.data).resolve()), MPLBACKEND="Agg")
    os.environ.update(kv.split("=", 1) for kv in a.env)
    sys.path.insert(0, str(work / "work"))
    ns = {"__name__": "__main__"}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if src.startswith("%%writefile"):
            first, _, body = src.partition("\n")
            path = Path(first.split(maxsplit=1)[1])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
            continue
        print(f"--- cell {i}", flush=True)
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    print("notebook smoke test OK")


if __name__ == "__main__":
    main()

"""Predict dead zones on slices with trained models of a run, with test-time augmentation.

Writes results/infer/<run>/<job>/<slice>.npz with lab0 (int16 labels of the plain prediction) and
votes (uint8, how many of the --tta dihedral variants mark the pixel). Existing files are skipped.

Usage (workspace root, env with the pinned InstanSeg fork):
  python -I dead_zones_instanseg/src/run_infer.py --run dead_zones_v6 --jobs main,cv_001 --tta 8 [--stacks zst_001,zst_023]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dz import common as C  # noqa: E402
from dz.infer import InstanSegPredictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dead_zones_v6")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--stacks", default="", help="comma-separated; default all 30 stacks")
    args = ap.parse_args()
    stems = [s for s in C.all_stems() if not args.stacks or s[:7] in args.stacks.split(",")]
    for job in args.jobs.split(","):
        out = C.RESULTS / "infer" / args.run / job
        out.mkdir(parents=True, exist_ok=True)
        todo = [s for s in stems if not (out / f"{s}.npz").exists()]
        if not todo:
            continue
        pred = InstanSegPredictor(args.run, job)
        t0 = time.time()
        for i, s in enumerate(todo):
            dx = C.vox()[s[:7]][0]
            lab0, votes = pred.predict(C.build_input(s, pred.input_kind), dx, C.px_area(s[:7]), args.tta)
            np.savez_compressed(out / f"{s}.npz", lab0=lab0.astype(np.int16), votes=votes)
            if i % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"{job}: {i + 1}/{len(todo)} slices, {el / (i + 1):.2f} s/slice", flush=True)


if __name__ == "__main__":
    main()

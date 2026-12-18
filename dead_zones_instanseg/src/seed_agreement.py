"""Agreement between models that differ only in the random seed (final models): where is the result unstable?

Each model goes through the same post-processing as in run_benchmark.py (single model, no TTA unless --tta).
Per slice: how many models predict a zone, pairwise IoU of the zone masks, area spread. Slices where the models
disagree are the first ones to check in CVAT.

Usage:
  python -I dead_zones_instanseg/src/seed_agreement.py --models dead_zones_v7_final:final_base_s42,... \
      --shape --z3d --out dead_zones_instanseg/results/final/seed_agreement.csv
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dz import common as C  # noqa: E402
from run_benchmark import run_stack, thr_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="run:job,run:job,...")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--shape", action="store_true")
    ap.add_argument("--z3d", action="store_true")
    ap.add_argument("--stacks", default="", help="comma-separated, default: all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    models = [tuple(m.split(":")) for m in args.models.split(",")]
    spec = dict(tta=args.tta, shape=args.shape, z3d=args.z3d)
    stacks = args.stacks.split(",") if args.stacks else sorted({s[:7] for s in C.all_stems()})
    per_model = {}
    for m in models:
        thr = thr_of(spec, [m], args.frac)
        for stack in stacks:
            for stem, lab in run_stack(spec, [m], stack, thr, 0.0).items():
                per_model[(m[1], stem)] = lab > 0
    rows = []
    for stem in [s for s in C.all_stems() if s[:7] in stacks]:
        masks = [per_model[(m[1], stem)] for m in models]
        has = [bool(x.any()) for x in masks]
        areas = [float(x.sum() * C.px_area(stem[:7])) for x in masks]
        ious = [(a & b).sum() / (a | b).sum() for a, b in itertools.combinations(masks, 2) if (a | b).any()]
        rows.append(dict(slice=stem, stack=stem[:7], models_with_zone=sum(has), n_models=len(models),
                         agree=sum(has) in (0, len(models)),
                         mean_pairwise_iou=round(float(np.mean(ious)), 3) if ious else np.nan,
                         area_min_um2=round(min(areas)), area_max_um2=round(max(areas)),
                         **{f"area_{m[1]}": round(a) for m, a in zip(models, areas)}))
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    any_zone = df[df.models_with_zone > 0]
    print(f"slices with a zone in >= 1 model: {len(any_zone)}; all models agree on presence: "
          f"{int(any_zone.agree.sum())}; mean pairwise IoU where both see a zone: "
          f"{any_zone.mean_pairwise_iou.mean():.3f}")
    print(any_zone[~any_zone.agree].groupby("stack").size().to_string())


if __name__ == "__main__":
    main()

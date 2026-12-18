"""Write instance masks of one dead-zone system for every slice (input for export_cvat_preannotation.py).

The system = models (run:job, ...) + TTA vote share + shape clean-up + 3D filter + boundary shift, applied stack by
stack exactly as in run_benchmark.py. Predictions must exist in results/infer/<run>/<job>/<slice>.npz.

Usage:
  python -I dead_zones_instanseg/src/export_masks.py --models dead_zones_v7_final:final_base_s42,... --tta --frac 0.5 \
      --shape --z3d --out dead_zones_instanseg/results/masks/<tag>
Writes <out>/<slice>.tif (int16, 0 = background), <out>/zones.csv (one row per 2D object), <out>/zones_3d.csv
(objects linked across neighbouring slices, volume = dz * sum of areas), <out>/stacks.csv (per stack: zone yes / no,
number of 3D zones, volume) and <out>/system.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dz import common as C  # noqa: E402
from dz import post as P  # noqa: E402
from run_benchmark import run_stack, thr_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="run:job,run:job,...")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--frac", type=float, default=0.5, help="vote share (models x TTA variants)")
    ap.add_argument("--shape", action="store_true")
    ap.add_argument("--z3d", action="store_true")
    ap.add_argument("--grow_um", type=float, default=0.0)
    ap.add_argument("--stacks", default="", help="comma-separated, default: all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    models = [tuple(m.split(":")) for m in args.models.split(",")]
    spec = dict(tta=args.tta, shape=args.shape, z3d=args.z3d)
    thr = thr_of(spec, models, args.frac)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stacks = args.stacks.split(",") if args.stacks else sorted({s[:7] for s in C.all_stems()})
    rows, rows3d, rows_stack = [], [], []
    for stack in stacks:
        labs = run_stack(spec, models, stack, thr, args.grow_um)
        px, dz = C.px_area(stack), C.vox()[stack][2]
        stems = list(labs)
        for stem, lab in labs.items():
            tifffile.imwrite(out / f"{stem}.tif", lab.astype(np.int16), compression="zlib")
            for k in np.unique(lab[lab > 0]):
                rows.append(dict(slice=stem, stack=stack, object=int(k), area_um2=float((lab == k).sum() * px)))
        _, objects = P.filter_3d([labs[s] for s in stems], min_slices=1)
        vols = []
        for i, o in enumerate(sorted(objects, key=lambda o: o["nodes"][0])):
            areas = {}
            for z, k in o["nodes"]:
                areas[z] = areas.get(z, 0.0) + float((labs[stems[z]] == k).sum() * px)
            vols.append(dz * sum(areas.values()))
            rows3d.append(dict(stack=stack, zone_3d=i + 1, first_slice=stems[min(areas)], last_slice=stems[max(areas)],
                               n_slices=len(areas), max_area_um2=max(areas.values()), volume_um3=vols[-1]))
        n_zone_slices = sum(int(labs[s].max() > 0) for s in stems)
        rows_stack.append(dict(stack=stack, slices=len(stems), dz_um=dz, has_zone=bool(objects), zones_3d=len(objects),
                               slices_with_zone=n_zone_slices, volume_um3=float(sum(vols)),
                               largest_zone_volume_um3=float(max(vols, default=0.0))))
    pd.DataFrame(rows, columns=["slice", "stack", "object", "area_um2"]).to_csv(out / "zones.csv", index=False)
    pd.DataFrame(rows3d, columns=["stack", "zone_3d", "first_slice", "last_slice", "n_slices", "max_area_um2",
                                  "volume_um3"]).to_csv(out / "zones_3d.csv", index=False)
    pd.DataFrame(rows_stack).to_csv(out / "stacks.csv", index=False)
    (out / "system.json").write_text(json.dumps(dict(models=[":".join(m) for m in models], thr=thr, **spec,
                                                     frac=args.frac, grow_um=args.grow_um), indent=1),
                                     encoding="utf-8")
    print(f"{len(rows)} zones on {len({r['slice'] for r in rows})} slices of {len(stacks)} stacks -> {out}")


if __name__ == "__main__":
    main()

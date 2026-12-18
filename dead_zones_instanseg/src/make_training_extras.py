"""Hard negatives and pseudo labels for run v7 (written to results/training_extras/, packed by prepare_dataset.py).

Hard negatives: slices of the visual audit (notes/audit_slices_v6.csv) with verdict "no_zone" on which model v6
predicted a zone, only from the stacks in HARD_NEG_STACKS (the other half of the audit stays for evaluation;
the cross-validation stacks 001 / 004 / 007 / 023 are never used).

Pseudo labels: slices with verdict "zone" that are not annotated. For every cross-validation fold the mask comes
from the v6 model of that fold (it never saw the fold's held-out stacks): TTA vote >= --thr of 8, shape clean-up,
then a band of +/- --band_um around the boundary is set to -1 (ignore). Slices of a fold's held-out stacks are
skipped for that fold.

Usage: python -I dead_zones_instanseg/src/make_training_extras.py [--thr 4] [--band_um 6]
"""
import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dz import common as C  # noqa: E402
from dz import post as P  # noqa: E402
from dz.infer import keep_big  # noqa: E402
from run_benchmark import HARD_NEG_STACKS  # noqa: E402

V6 = "dead_zones_v6"
FOLD_MODEL = {"zst_023": [(V6, "main")], "zst_001": [(V6, "cv_001")], "zst_007": [(V6, "cv_007")]}
FOLD_HOLDOUT = {"zst_023": {"zst_023", "zst_004"}, "zst_001": {"zst_001", "zst_004"},
                "zst_007": {"zst_007", "zst_004"}, "all": set()}


def edge(m):
    e = m & ~ndi.binary_erosion(m)
    return ndi.binary_dilation(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=int, default=4)
    ap.add_argument("--band_um", type=float, default=6.0)
    ap.add_argument("--placeholder", action="store_true",
                    help="pipeline test only: pseudo labels of every fold from the main model (leaks folds 001/007)")
    ap.add_argument("--out", default=str(C.RESULTS / "training_extras"))
    ap.add_argument("--final_models", default="",
                    help="final models only: run:job,run:job,... -> pseudo/all (TTA vote share --final_frac) and "
                         "hard_negatives_final.csv (every no_zone slice of the audit); per-fold files are kept")
    ap.add_argument("--final_frac", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out)
    if args.final_models:
        fold_model = {"all": [tuple(m.split(":")) for m in args.final_models.split(",")]}
    elif args.placeholder:
        fold_model = {f: [(V6, "main")] for f in FOLD_MODEL}
    else:
        fold_model = FOLD_MODEL
    audit = pd.read_csv(C.TASK / "notes" / "audit_slices_v6.csv")
    gt = C.gt_masks("dead_zones_v6")

    if args.final_models:
        hn = [s for s in audit[audit.verdict == "no_zone"].slice if s not in gt]
    else:
        hn = audit[(audit.verdict == "no_zone") & audit.slice.str[:7].isin(HARD_NEG_STACKS)].slice.tolist()
        hn = [s for s in hn if s not in gt]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ("hard_negatives_final.csv" if args.final_models else "hard_negatives.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slice", "reason"])
        for s in sorted(hn):
            w.writerow([s, "model v6 predicted a zone; visual check: no dark core inside a ring of live cells"])
    print(f"hard negatives: {len(hn)} slices from stacks {sorted({s[:7] for s in hn})}")

    # zst_014_007: several small spheroids, the fold models outline different ones -> a real core could end up as
    # background in a pseudo label; left out of the pseudo labels
    skip = {"zst_014_007"}
    zone = [s for s in audit[audit.verdict == "zone"].slice if s not in gt and s not in skip]
    summary = []
    for fold, models in fold_model.items():
        d = out / "pseudo" / fold
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.tif"):
            f.unlink()
        tiles = []
        for s in zone:
            if s[:7] in FOLD_HOLDOUT[fold]:
                continue
            votes = sum(np.load(C.RESULTS / "infer" / r / j / f"{s}.npz")["votes"].astype(np.int32) for r, j in models)
            thr = (max(1, int(np.ceil(args.final_frac * 8 * len(models) - 1e-9))) if args.final_models
                   else args.thr * len(models))
            px = C.px_area(s[:7])
            lab = P.clean_shape(keep_big(P.votes_to_labels(votes, thr), px), px)
            if lab.max() == 0:
                summary.append(dict(fold=fold, slice=s, zones=0, area_um2=0.0))
                continue
            r = args.band_um / C.vox()[s[:7]][0]
            inside = ndi.distance_transform_edt(lab > 0)
            outside = ndi.distance_transform_edt(lab == 0)
            band = ((lab > 0) & (inside <= r)) | ((lab == 0) & (outside <= r))
            y = lab.astype(np.int16)
            y[band] = -1
            tifffile.imwrite(d / f"{s}.tif", y, compression="zlib")
            summary.append(dict(fold=fold, slice=s, zones=int(lab.max()), area_um2=float((lab > 0).sum() * px)))
            im = C.composite(s).copy()
            im[edge(y < 0)] = (255, 220, 0)
            im[edge(lab > 0)] = (255, 0, 255)
            t = Image.fromarray(im).resize((256, 256))
            ImageDraw.Draw(t).text((3, 2), s, fill=(255, 255, 255))
            tiles.append(t)
        cols = 6
        rows = max(1, (len(tiles) + cols - 1) // cols)
        sheet = Image.new("RGB", (cols * 258, rows * 258), (40, 40, 40))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 258, (i // cols) * 258))
        sheet.save(out / f"qc_pseudo_{fold}.png")
    df = pd.DataFrame(summary)
    df.to_csv(out / ("pseudo_summary_final.csv" if args.final_models else "pseudo_summary.csv"), index=False)
    print(df.groupby("fold").agg(slices=("slice", "size"), empty=("zones", lambda v: int((v == 0).sum())),
                                 mean_area_um2=("area_um2", "mean")).to_string())


if __name__ == "__main__":
    main()

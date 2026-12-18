"""Audit of a dead-zone InstanSeg run against the CVAT annotation (read-only).

Prints three tables:
  1. annotation classes on the given slices (default: zst_001_024..029, where the
     core continues but "Dead zone" is not annotated);
  2. mean red / green / grey intensity inside annotated zones vs. the rest of the
     spheroid vs. background (is PI a useful cue? -> no, see AGENTS.md);
  3. every predicted object of the main model on all 402 slices: area, fraction
     inside the annotated "Spheroid" polygons, overlap with an annotated zone.

Usage (from the workspace root):
  python -I dead_zones_instanseg/src/analysis/audit_predictions.py [--run dead_zones_v6]
Needs numpy, pillow, tifffile.
"""
import argparse
import collections
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "dead_zones_instanseg" / "InstanSeg_training"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dead_zones_v6")
    ap.add_argument("--check_slices", default=",".join(f"zst_001_{z:03d}" for z in range(24, 30)))
    args = ap.parse_args()

    res = zipfile.ZipFile(TASK / "runs" / args.run / f"dead_zones_results_{args.run}.zip")
    pre = f"results/{args.run}"
    coco = json.loads((TASK / "instances_default.json").read_text(encoding="utf-8"))
    sph = zipfile.ZipFile(ROOT / "Data" / "Spheroids.zip")
    png_index = {n.split("/")[-2] + "/" + n.rsplit("/", 1)[-1][:-4]: n
                 for n in sph.namelist() if "processed_data/png/" in n and n.endswith(".png")}

    cats = {c["id"]: c["name"] for c in coco["categories"]}
    stem2img = {Path(i["file_name"]).stem: i["id"] for i in coco["images"]}
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)

    def anns(s):
        return by_img.get(stem2img.get(s), [])

    def poly_mask(s, cname, h, w):
        m = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(m)
        for a in anns(s):
            if cats[a["category_id"]] == cname:
                for seg in a["segmentation"]:
                    d.polygon([(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)], fill=1)
        return np.array(m, bool)

    def png(ch, s):
        n = png_index.get(f"{ch}/{s}")
        return None if n is None else np.array(Image.open(io.BytesIO(sph.read(n))).convert("L"), float)

    print("== 1. annotation classes")
    for s in args.check_slices.split(","):
        print(s, dict(collections.Counter(cats[a["category_id"]] for a in anns(s))))

    print("\n== 2. mean intensity 0-255: zone | spheroid outside zone | background")
    for n in sorted(res.namelist()):
        if "/gt_masks/" not in n or not n.endswith(".tif"):
            continue
        s = n.rsplit("/", 1)[-1].replace("_gt.tif", "")
        gt = tifffile.imread(io.BytesIO(res.read(n))) > 0
        if not gt.any():
            continue
        sp = poly_mask(s, "Spheroid", *gt.shape) | gt
        cols = []
        for ch in ("red", "green", "grey"):
            im = png(ch, s)
            ring = im[sp & ~gt].mean() if (sp & ~gt).any() else float("nan")
            cols.append(f"{ch}: {im[gt].mean():5.1f}|{ring:5.1f}|{im[~sp].mean():5.1f}")
        print(s, "  ".join(cols))

    print("\n== 3. predicted objects (main model, all slices)")
    print("slice used_in area_px frac_inside_spheroid_polygons overlaps_annotated_zone")
    rows = csv.DictReader(io.StringIO(res.read(f"{pre}/full_inference_slices.csv").decode()))
    for r in rows:
        if int(r["n_zones"]) == 0:
            continue
        s = r["slice"]
        pm = tifffile.imread(io.BytesIO(res.read(f"{pre}/pred_masks/{s}_pred.tif")))
        sp = poly_mask(s, "Spheroid", *pm.shape)
        gz = poly_mask(s, "Dead zone", *pm.shape)
        for lab in np.unique(pm[pm > 0]):
            o = pm == lab
            frac = f"{(o & sp).sum() / o.sum():.2f}" if sp.any() else "no-spheroid"
            print(s, r["used_in"] or "-", int(o.sum()), frac, bool((o & gz).any()))


if __name__ == "__main__":
    main()

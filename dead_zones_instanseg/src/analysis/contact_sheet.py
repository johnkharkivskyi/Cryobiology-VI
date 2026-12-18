"""Contact sheet: combined image + predicted zone contour (red) + annotated "Dead zone" (cyan, raw CVAT polygons).

Usage (from the workspace root):
  python -I dead_zones_instanseg/src/analysis/contact_sheet.py OUT.png zst_001_025,zst_001_026 [--run dead_zones_v6]
  python -I dead_zones_instanseg/src/analysis/contact_sheet.py OUT.png zst_023_008,zst_001_022@cv_001 \
      --pred_dir dead_zones_instanseg/results/v6_examples/pred_masks --scores --title "..."

A slice without "@job" uses the main model's masks from the run's results zip; "slice@job" reads
<pred_dir>/<job>/<slice>_pred.tif (made by predict_slices.py).
--scores adds a second label line: model, whether it saw the stack in training, and Dice against the cleaned
annotation (gt_masks of the run; ignore pixels excluded) when the slice is in the curated set.
Figures made this way are in dead_zones_instanseg/notes/figures/. Needs numpy, pillow, tifffile.
"""
import argparse
import collections
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "dead_zones_instanseg" / "InstanSeg_training"
TILE = 300


def edge(m):
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return e | np.roll(e, 1, 0) | np.roll(e, 1, 1)


def label(dr, xy, text):
    x, y = xy
    l, t, r, b = dr.textbbox((x + 3, y + 2), text)
    dr.rectangle([x, y, r + 3, b + 2], fill=(0, 0, 0))
    dr.text((x + 3, y + 2), text, fill=(255, 255, 255))
    return b + 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("slices", help="comma-separated zst_XXX_YYY or zst_XXX_YYY@job")
    ap.add_argument("--run", default="dead_zones_v6")
    ap.add_argument("--pred_dir", help="folder with <job>/<slice>_pred.tif for slice@job items")
    ap.add_argument("--scores", action="store_true", help="add model / seen-or-unseen / Dice line")
    ap.add_argument("--title", default="", help="ASCII header line above the tiles")
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    res = zipfile.ZipFile(TASK / "runs" / args.run / f"dead_zones_results_{args.run}.zip")
    pre = f"results/{args.run}"
    info = json.loads(res.read(f"{pre}/run_info.json"))
    holdout = {j["name"]: set(j["holdout"]) for j in info["jobs"]}
    main_job = info["main_job"]
    names = set(res.namelist())
    coco = json.loads((TASK / "instances_default.json").read_text(encoding="utf-8"))
    sph = zipfile.ZipFile(ROOT / "Data" / "Spheroids.zip")
    combined = {n.rsplit("/", 1)[-1][:-4]: n for n in sph.namelist()
                if "processed_data/png/combined/" in n and n.endswith(".png")}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    stem2img = {Path(i["file_name"]).stem: i["id"] for i in coco["images"]}
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)

    tiles = []
    for item in args.slices.split(","):
        s, _, job = item.partition("@")
        if job:
            pm = tifffile.imread(Path(args.pred_dir) / job / f"{s}_pred.tif")
        else:
            job = main_job
            pm = tifffile.imread(io.BytesIO(res.read(f"{pre}/pred_masks/{s}_pred.tif")))
        im = np.array(Image.open(io.BytesIO(sph.read(combined[s]))).convert("RGB"))
        h, w = im.shape[:2]
        z = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(z)
        for a in by_img.get(stem2img.get(s), []):
            if cats[a["category_id"]] == "Dead zone":
                for seg in a["segmentation"]:
                    d.polygon([(seg[i], seg[i + 1]) for i in range(0, len(seg), 2)], fill=1)
        im[edge(np.array(z, bool))] = (0, 255, 255)
        im[edge(pm > 0)] = (255, 40, 40)

        t = Image.fromarray(im).resize((TILE, TILE))
        dr = ImageDraw.Draw(t)
        y = label(dr, (0, 0), s)
        if args.scores:
            gname = f"{pre}/gt_masks/{s}_gt.tif"
            curated = gname in names  # slice is in the cleaned training/evaluation set
            if s[:7] in holdout[job]:
                seen = "unseen stack"
            else:
                seen = "training slice" if curated else "slice not in training set"
            line = f"{job} | {seen}"
            if curated:
                gt = tifffile.imread(io.BytesIO(res.read(gname)))
                g, p = gt > 0, (pm > 0) & (gt >= 0)
                if g.any() or p.any():
                    line += f" | Dice {2 * (g & p).sum() / (g.sum() + p.sum()):.2f}"
                else:
                    line += " | no zone, correct"
            else:
                line += " | no zone predicted" if not (pm > 0).any() else " | zone predicted, not annotated"
            label(dr, (0, y), line)
        tiles.append(t)

    head = 24 if args.title else 0
    rows = (len(tiles) + args.cols - 1) // args.cols
    sheet = Image.new("RGB", (args.cols * (TILE + 2), head + rows * (TILE + 2)), (40, 40, 40))
    if args.title:
        ImageDraw.Draw(sheet).text((6, 6), args.title, fill=(255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % args.cols) * (TILE + 2), head + (i // args.cols) * (TILE + 2)))
    sheet.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

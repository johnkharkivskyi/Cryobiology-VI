"""Pre-annotation for CVAT: the original COCO annotation + model polygons as a separate label "Dead zone (model)".

Annotators import the file into the CVAT task (add the label "Dead zone (model)" to the task first, or create a
new task with all five labels), then for every model polygon either change its label to "Dead zone" (and fix the
contour) or delete it. Human annotations are untouched; model polygons are added on every slice where the system
predicts a zone, so they can also be compared with the existing "Dead zone" polygons.

Usage: python -I dead_zones_instanseg/src/export_cvat_preannotation.py --masks <dir with zst_XXX_YYY.tif> --tag v7
Writes results/cvat_preannotation/instances_preannotation_<tag>.json and model_polygons_<tag>.csv.
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dz import common as C  # noqa: E402

LABEL = "Dead zone (model)"


def polygons(mask, eps_px=1.0):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = cv2.approxPolyDP(c, eps_px, True)
        if len(c) >= 3:
            out.append(c.reshape(-1, 2).astype(float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, help="folder with <slice>.tif instance masks (0 = background)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    coco = json.loads((C.TRAINING / "instances_default.json").read_text(encoding="utf-8"))
    out_coco = copy.deepcopy(coco)
    cat_id = max(c["id"] for c in coco["categories"]) + 1
    out_coco["categories"].append({"id": cat_id, "name": LABEL, "supercategory": ""})
    img_id = {Path(i["file_name"]).stem: i["id"] for i in coco["images"]}
    next_id = max(a["id"] for a in coco["annotations"]) + 1
    rows = []
    for f in sorted(Path(args.masks).glob("zst_*.tif")):
        stem = f.stem.replace("_pred", "")
        lab = tifffile.imread(f)
        px = C.px_area(stem[:7])
        for k in np.unique(lab[lab > 0]):
            for poly in polygons(lab == k):
                x0, y0 = poly.min(0)
                x1, y1 = poly.max(0)
                area = float(cv2.contourArea(poly.astype(np.float32)))
                out_coco["annotations"].append({
                    "id": next_id, "image_id": img_id[stem], "category_id": cat_id,
                    "segmentation": [poly.round(2).ravel().tolist()], "area": round(area, 1),
                    "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
                    "iscrowd": 0, "attributes": {"occluded": False}})
                rows.append(dict(annotation_id=next_id, slice=stem, area_px=round(area, 1),
                                 area_um2=round(area * px, 1), vertices=len(poly)))
                next_id += 1
    out = C.RESULTS / "cvat_preannotation"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"instances_preannotation_{args.tag}.json").write_text(json.dumps(out_coco), encoding="utf-8")
    with open(out / f"model_polygons_{args.tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["slice"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} model polygons on {len({r['slice'] for r in rows})} slices -> {out}")


if __name__ == "__main__":
    main()

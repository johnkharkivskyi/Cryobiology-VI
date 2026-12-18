"""Build the second-generation dead-zone annotation (team annotation of 25.11.2026) for training.

Input  (default: ../labels_v2/raw/dead_zones, extracted from Data/Мёртвые зоны.rar):
    labels/zst_XXX_YYY.txt   YOLO segmentation polygons, class 0 = dead_zone, coordinates normalised to 512x512
                             (empty file = the slice was checked and has no zone)
    annotators.csv           image, stack, annotator, objects
    Плохие фото.txt          stacks with too little dye (low quality), listed by the annotation team
Output (default: kaggle_upload/cryo6_dead_zones_labels_v2.zip, folder cryo6_dead_zones_labels_v2/):
    instances_dead_zones_v2.json   COCO: 402 images, category "Dead zone", polygons in pixels
    slices_v2.csv                  slice, stack, z, annotator, n_zones, zone_area_um2, stack_quality (good / low_dye)
    README.txt

Images are not included: they are byte-identical to images/ of the dataset cryo6_dead_zones (checked 25.11.2026).

    python -I dead_zones_instanseg/InstanSeg_training/prepare_labels_v2.py [--src DIR] [--out ZIP]
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = 512
README = """cryo6_dead_zones_labels_v2 - second annotation of necrotic ("Dead zone") regions, 25.11.2026
Project: Cryobiology VI (NTU KhPI, autumn 2026). Annotated by the team following the annotation guide:
a necrotic zone is a small compact dark hole with a clear edge among live (green) cells; a large dark area
(half of the spheroid or more) is a microscope artefact and is NOT annotated.

instances_dead_zones_v2.json  COCO, 402 images zst_XXX_YYY.png (same stems as images/*.tif of the dataset
                              cryo6_dead_zones), one category "Dead zone", polygons in pixels of the 512x512 slice.
                              Every slice was checked: a slice without annotations has no zone.
slices_v2.csv                 per slice: annotator, number of zones, zone area (um2, from voxel_sizes.csv),
                              stack_quality = low_dye for the stacks the annotators marked as too weakly stained.
"""


def parse_bad_stacks(path):
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"\s*(zst_\d{3})\s+(\S+)\s+(\d+)\s+(\d+)", line)
        if m:
            out[m.group(1)] = dict(annotator=m.group(2), slices=int(m.group(3)), annotated=int(m.group(4)))
    return out


def read_vox(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith("voxel_sizes.csv"))
        rows = list(csv.DictReader(io.StringIO(z.read(name).decode())))
    return {r["stack"]: float(r["dx_um"]) * float(r["dy_um"]) for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parent / "labels_v2" / "raw" / "dead_zones"))
    ap.add_argument("--data-zip", default=str(HERE / "kaggle_upload" / "cryo6_dead_zones.zip"))
    ap.add_argument("--out", default=str(HERE / "kaggle_upload" / "cryo6_dead_zones_labels_v2.zip"))
    a = ap.parse_args()
    src = Path(a.src)
    px_area = read_vox(a.data_zip)
    bad = parse_bad_stacks(src / "Плохие фото.txt")
    annot = {r["image"][:-4]: r for r in csv.DictReader(open(src / "annotators.csv", encoding="utf-8-sig"))}
    stems = sorted(p.stem for p in (src / "labels").glob("zst_*.txt"))
    assert len(stems) == 402 and set(stems) == set(annot), "labels and annotators.csv do not match"

    coco = dict(info=dict(description="Cryobiology VI dead zones, annotation v2 (25.11.2026)"),
                categories=[dict(id=1, name="Dead zone", supercategory="")], images=[], annotations=[])
    rows, overlaps = [], []
    aid = 0
    for iid, stem in enumerate(stems, 1):
        stack = stem[:7]
        coco["images"].append(dict(id=iid, file_name=f"{stem}.png", width=SIZE, height=SIZE))
        polys = []
        for line in (src / "labels" / f"{stem}.txt").read_text().splitlines():
            v = line.split()
            if not v:
                continue
            assert v[0] == "0", f"{stem}: unexpected class {v[0]}"
            p = np.asarray(v[1:], float).reshape(-1, 2) * SIZE
            assert len(p) >= 3, f"{stem}: polygon with {len(p)} points"
            polys.append(p)
        lab = np.zeros((SIZE, SIZE), np.int32)
        area_px = 0
        for k, p in enumerate(polys, 1):
            m = np.zeros((SIZE, SIZE), np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            if (lab[m > 0] > 0).any():
                overlaps.append(stem)
            lab[m > 0] = k
            aid += 1
            x0, y0 = p.min(0)
            x1, y1 = p.max(0)
            coco["annotations"].append(dict(
                id=aid, image_id=iid, category_id=1, iscrowd=0, segmentation=[np.round(p.ravel(), 2).tolist()],
                area=int(m.sum()), bbox=[round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2),
                                         round(float(y1 - y0), 2)],
                attributes=dict(annotator=annot[stem]["annotator"])))
            area_px += int(m.sum())
        assert len(polys) == int(annot[stem]["objects"]), f"{stem}: count differs from annotators.csv"
        rows.append(dict(slice=stem, stack=stack, z=int(stem[8:]), annotator=annot[stem]["annotator"],
                         n_zones=len(polys), zone_area_um2=round(float((lab > 0).sum() * px_area[stack]), 1),
                         stack_quality="low_dye" if stack in bad else "good"))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    root = "cryo6_dead_zones_labels_v2"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{root}/instances_dead_zones_v2.json", json.dumps(coco))
        z.writestr(f"{root}/slices_v2.csv", buf.getvalue())
        z.writestr(f"{root}/README.txt", README)
    sys.stdout.reconfigure(encoding="utf-8")
    good = [r for r in rows if r["stack_quality"] == "good"]
    print(f"{out}: {len(coco['annotations'])} polygons on {sum(r['n_zones'] > 0 for r in rows)} slices; "
          f"low-dye stacks {sorted(bad)}; good stacks: {len({r['stack'] for r in good})} stacks, {len(good)} slices, "
          f"{sum(r['n_zones'] > 0 for r in good)} with a zone, {sum(r['n_zones'] for r in good)} zones")
    print("slices with overlapping polygons:", sorted(set(overlaps)) or "none")


if __name__ == "__main__":
    main()

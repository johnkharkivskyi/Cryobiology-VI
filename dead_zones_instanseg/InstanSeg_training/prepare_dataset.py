"""Build the upload archive for the InstanSeg dead-zone notebook (Kaggle / Colab).

Input (read-only):
  dead_zones_data.zip       - green_grey_tiff/zst_XXX_YYY.tif (402 RGB composites) + raw_data/zst_XXX.lsm
  instances_default.json    - COCO annotation (all 4 classes; the notebook selects "Dead zone")

Output:
  kaggle_upload/cryo6_dead_zones.zip with
    cryo6_dead_zones/images/zst_XXX_YYY.tif   (unchanged copies of green_grey_tiff)
    cryo6_dead_zones/instances_default.json  (unchanged copy)
    cryo6_dead_zones/voxel_sizes.csv         (dx, dy, dz in um, read from the .lsm metadata)
    cryo6_dead_zones/README.txt
  with --channels (dataset v2, run v7+):
    cryo6_dead_zones/channels/{green,grey}/zst_XXX_YYY.tif  (single-channel uint8, from Spheroids.zip
                                                              processed_data/tiff; green = G of the RGB file,
                                                              grey = R = G = B)
  with --extra_dir DIR (made by dead_zones_instanseg/src/make_training_extras.py):
    cryo6_dead_zones/extra/hard_negatives.csv, extra/pseudo/<fold>/zst_XXX_YYY.tif

Image layout (verified against Data/Spheroids.zip): R = B = grey (transmitted light),
G = max(green FDA, grey). Images are 512x512 uint8, same pixel grid as the .lsm.

Usage (from this folder):
  python prepare_dataset.py [--zip dead_zones_data.zip] [--coco instances_default.json]
                            [--out kaggle_upload] [--spheroids_zip ../../Data/Spheroids.zip]
                            [--channels] [--extra_dir ../results/training_extras]
"""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile

README = """cryo6_dead_zones - data for training InstanSeg on necrotic ("Dead zone") regions
Project: Cryobiology VI (NTU KhPI, autumn 2026).

images/zst_XXX_YYY.tif  RGB composite, 512x512 uint8: R = B = grey (transmitted light),
                        G = max(green FDA channel, grey). XXX = stack, YYY = slice (from 001).
instances_default.json  COCO export from CVAT: Spheroid, Dead Cell, Dead zone, Cell SK-N-DZ.
                        File names in it are zst_XXX_YYY.png -> same stem as images/*.tif.
voxel_sizes.csv         dx, dy, dz in micrometers per stack, from the .lsm metadata.
channels/green, grey    (v2) the two channels separately, 512x512 uint8 (green FDA, transmitted light).
extra/                  (v2) hard_negatives.csv: slices without a dead zone on which model v6 saw one (visual
                        check); pseudo/<fold>/: masks of unannotated cores predicted by the v6 model of that
                        cross-validation fold (1..n = zone, -1 = uncertain boundary band). Training only.
"""


def lsm_voxel_um(data: bytes):
    with tifffile.TiffFile(io.BytesIO(data)) as tf:
        md = tf.lsm_metadata
        return [md["VoxelSizeX"] * 1e6, md["VoxelSizeY"] * 1e6, md["VoxelSizeZ"] * 1e6]


def txt_voxel_um(text: str):
    vals = [float(x) for x in text.splitlines() if x.strip() and not x.lstrip().startswith("#")]
    return vals[:3]


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(here / "dead_zones_data.zip"))
    ap.add_argument("--coco", default=str(here / "instances_default.json"))
    ap.add_argument("--out", default=str(here / "kaggle_upload"))
    ap.add_argument("--spheroids_zip", default=str(here.parents[1] / "Data" / "Spheroids.zip"),
                    help="optional cross-check of voxel sizes against voxel_size_zst_XXX.txt")
    ap.add_argument("--channels", action="store_true", help="add channels/green and channels/grey (dataset v2)")
    ap.add_argument("--extra_dir", default="", help="folder with hard_negatives.csv and pseudo/<fold>/*.tif")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / "cryo6_dead_zones.zip"
    root = "cryo6_dead_zones"

    src = zipfile.ZipFile(args.zip)
    names = src.namelist()
    tifs = sorted(n for n in names if n.startswith("green_grey_tiff/") and n.endswith(".tif"))
    lsms = sorted(n for n in names if n.startswith("raw_data/") and n.endswith(".lsm"))
    print(f"{len(tifs)} composites, {len(lsms)} .lsm stacks in {Path(args.zip).name}")

    coco = json.loads(Path(args.coco).read_text(encoding="utf-8"))
    coco_stems = {Path(im["file_name"]).stem for im in coco["images"]}
    tif_stems = {Path(n).stem for n in tifs}
    missing = sorted(coco_stems - tif_stems)
    if missing:
        raise SystemExit(f"COCO images without a composite: {missing[:10]} ...")
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    n_dz = sum(1 for a in coco["annotations"] if cats[a["category_id"]] == "Dead zone")
    print(f"COCO: {len(coco['images'])} images, {len(coco['annotations'])} polygons, {n_dz} 'Dead zone'")

    # sanity check of the composite layout on one image
    a = tifffile.imread(io.BytesIO(src.read(tifs[0])))
    assert a.shape == (512, 512, 3) and a.dtype == np.uint8, (a.shape, a.dtype)
    assert np.array_equal(a[..., 0], a[..., 2]), "expected R == B == grey"

    # voxel sizes from .lsm metadata
    rows = []
    ref = None
    if Path(args.spheroids_zip).exists():
        ref = zipfile.ZipFile(args.spheroids_zip)
    for n in lsms:
        stack = Path(n).stem
        dx, dy, dz = lsm_voxel_um(src.read(n))
        note = ""
        if ref is not None:
            t = f"processed_data/tiff/voxel_size_{stack}.txt"
            if t in ref.namelist():
                r = txt_voxel_um(ref.read(t).decode())
                if not np.allclose([dx, dy, dz], r, rtol=1e-3):
                    note = f"MISMATCH vs {t}: {r}"
                    print(stack, note)
        rows.append({"stack": stack, "dx_um": round(dx, 5), "dy_um": round(dy, 5), "dz_um": round(dz, 5)})
    stacks_with_images = {s[:7] for s in tif_stems}
    assert stacks_with_images <= {r["stack"] for r in rows}, "a stack has images but no .lsm"
    print(f"voxel sizes read for {len(rows)} stacks" + (" (cross-checked with Spheroids.zip)" if ref else ""))

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["stack", "dx_um", "dy_um", "dz_um"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(f"{root}/README.txt", README)
        z.writestr(f"{root}/voxel_sizes.csv", buf.getvalue())
        z.write(args.coco, f"{root}/instances_default.json")
        for n in tifs:
            z.writestr(f"{root}/images/{Path(n).name}", src.read(n))
        if args.channels:
            assert ref is not None, "--channels needs --spheroids_zip"
            index = {n.split("/")[-2] + "/" + Path(n).stem: n for n in ref.namelist()
                     if "processed_data/tiff/" in n and n.endswith(".tif")}
            for n in tifs:
                stem = Path(n).stem
                comp = tifffile.imread(io.BytesIO(src.read(n)))
                ch = {}
                for name, k in (("green", 1), ("grey", 0)):
                    a = tifffile.imread(io.BytesIO(ref.read(index[f"{name}/{stem}"])))
                    ch[name] = a[..., k] if a.ndim == 3 else a
                    b = io.BytesIO()
                    tifffile.imwrite(b, np.ascontiguousarray(ch[name]), compression="zlib")
                    z.writestr(f"{root}/channels/{name}/{stem}.tif", b.getvalue())
                # the composite must be reproducible from the two channels
                assert np.array_equal(comp[..., 0], ch["grey"]), stem
                assert np.array_equal(comp[..., 1], np.maximum(ch["green"], ch["grey"])), stem
            print(f"channels: green + grey for {len(tifs)} slices (composite reproduced exactly)")
        if args.extra_dir:
            extra = Path(args.extra_dir)
            files = sorted(p for p in extra.rglob("*") if p.is_file() and p.suffix in (".csv", ".tif"))
            for f in files:
                z.write(f, f"{root}/extra/{f.relative_to(extra).as_posix()}")
            print(f"extra: {len(files)} files from {extra}")
    print(f"wrote {out_zip} ({out_zip.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

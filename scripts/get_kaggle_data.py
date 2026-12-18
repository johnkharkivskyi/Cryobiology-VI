"""Download the project's Kaggle datasets into the layout the code expects.

    python scripts/get_kaggle_data.py                 # sections + annotation v2 -> kaggle_data/ (about 0.8 GB)
    python scripts/get_kaggle_data.py --instanseg     # also put the two zips where dead_zones_instanseg expects them
    python scripts/get_kaggle_data.py --models        # also the InstanSeg runs v7-v9 (weights, CV predictions)
    python scripts/get_kaggle_data.py --list          # what each dataset holds; downloads nothing

Afterwards `--data kaggle_data` works for the tools of dead_zones_unet (they find the folders at any depth).

The datasets are public (owner dmytrokoziuk, since 2026-12-18): no Kaggle account, token or CLI is needed, the
script downloads them over HTTPS with the standard library. Raw .lsm stacks are not on Kaggle; the pipeline in
Spheroids_processing needs them in data/raw_data/.
"""
import argparse
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "dmytrokoziuk"
DATASETS = {
    "cryo6-dead-zones": "402 sections: composite images/, channels/{green,grey}/, voxel_sizes.csv",
    "cryo6-dead-zones-labels-v2": "annotation v2 of dead zones: instances_dead_zones_v2.json (COCO), slices_v2.csv",
    "cryo6-dead-zones-models": "InstanSeg runs v7-v9: weights and saved cross-validation predictions (the baseline)",
}
DEFAULT = ["cryo6-dead-zones", "cryo6-dead-zones-labels-v2"]
# file names under which the dead_zones_instanseg scripts look for the two datasets
INSTANSEG_UPLOAD = ROOT / "dead_zones_instanseg" / "InstanSeg_training" / "kaggle_upload"
INSTANSEG_NAMES = {"cryo6-dead-zones": "cryo6_dead_zones.zip",
                   "cryo6-dead-zones-labels-v2": "cryo6_dead_zones_labels_v2.zip"}


URL = "https://www.kaggle.com/api/v1/datasets/download/{owner}/{name}"


def download(name, dest, force):
    zpath = dest / f"{name}.zip"
    if zpath.exists() and not force:
        print(f"{name}: {zpath} already there (--force to download again)")
        return zpath
    url = URL.format(owner=OWNER, name=name)
    part = zpath.with_name(zpath.name + ".part")
    print(f"{name}: {url}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cryo6-get-kaggle-data"})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            total, done = int(r.headers.get("Content-Length") or 0), 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total >= 2**20:
                    print(f"\r  {done / 2**20:.0f} / {total / 2**20:.0f} MB", end="", flush=True)
        print()
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        sys.exit(f"{name}: download failed, HTTP {e.code}. The dataset may have been renamed or made private again.")
    except (urllib.error.URLError, TimeoutError) as e:
        part.unlink(missing_ok=True)
        sys.exit(f"{name}: no connection to kaggle.com ({getattr(e, 'reason', e)}); try again later.")
    if not zipfile.is_zipfile(part):
        part.unlink(missing_ok=True)
        sys.exit(f"{name}: the download is not a zip archive; try again later.")
    part.replace(zpath)
    print(f"{name}: {zpath.stat().st_size / 2**20:.1f} MB")
    return zpath


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(ROOT / "kaggle_data"), help="target folder (default: kaggle_data/)")
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), help=f"default: {' '.join(DEFAULT)}")
    ap.add_argument("--models", action="store_true", help="also cryo6-dead-zones-models")
    ap.add_argument("--instanseg", action="store_true",
                    help=f"also copy the zips to {INSTANSEG_UPLOAD.relative_to(ROOT).as_posix()}/")
    ap.add_argument("--no-extract", action="store_true", help="keep only the zips")
    ap.add_argument("--force", action="store_true", help="download again even if the zip is there")
    ap.add_argument("--list", action="store_true", help="describe the datasets and exit")
    a = ap.parse_args()

    if a.list:
        for name, what in DATASETS.items():
            print(f"{OWNER}/{name}{' (default)' if name in DEFAULT else ''}\n    {what}")
        return
    names = a.datasets or DEFAULT + (["cryo6-dead-zones-models"] if a.models else [])
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        zpath = download(name, dest, a.force)
        if not a.no_extract:
            target = dest / name
            if not target.exists() or a.force:
                print(f"{name}: extracting to {target}", flush=True)
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(target)
        if a.instanseg and name in INSTANSEG_NAMES:
            INSTANSEG_UPLOAD.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(zpath, INSTANSEG_UPLOAD / INSTANSEG_NAMES[name])
            print(f"{name}: copied to {INSTANSEG_UPLOAD / INSTANSEG_NAMES[name]}")
    print(f"\ndone. dead_zones_unet tools: --data {dest}")


if __name__ == "__main__":
    main()

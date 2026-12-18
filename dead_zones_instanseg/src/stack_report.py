"""Dead-zone report for Z-stacks (task 2, annotation v2): is there a necrotic zone, how many, how large, what volume.

Pipeline (the final system of results/final_system/final_system.json):
  every slice -> RGB composite (R = B = grey, G = max(green FDA, grey), as in training) -> each final InstanSeg model
  -> zone pixels combined (vote: a pixel is a zone if >= `vote` models mark it) -> connected components >= 10 um2 ->
  post-processing (area >= min_area, ring of live tissue >= ring, a neighbouring slice has an overlapping zone) ->
  3D zones (objects of neighbouring slices linked by overlap >= 10% of the smaller one) -> areas, Cavalieri volume.

Input (one of):
  --lsm FILE [FILE ...]           Zeiss .lsm stacks (channel 0 = green FDA, 1 = grey / transmitted light; voxel size
                                  from the file metadata)
  --tiff-dir DIR --stacks IDS     processed_data/tiff of Spheroids.zip: green/, grey/ zst_XXX_YYY.tif (RGB or single
                                  channel) + voxel_size_zst_XXX.txt (dx, dy, dz in um; '#' lines are comments)
  --dataset ZIP|DIR [--stacks IDS]  Kaggle dataset cryo6_dead_zones (images/, channels/green/, voxel_sizes.csv);
                                  with --labels (cryo6_dead_zones_labels_v2.zip) the annotation v2 is reported alongside

Output in --out: summary.csv (one row per stack) and <stack>/slices.csv, <stack>/zones.csv, <stack>/sheet.png
(slices with predicted zones outlined; --no-png to skip), optionally <stack>/masks/*.tif (--masks; uint16 labels of
the final zones, 0 = background).

Reliability flags (column `reliable`, `warning`): stacks listed as weakly stained by the annotation team, and stacks
whose green signal is weak (max over slices of the 99th percentile of green < staining_p99_min of the config): on such
stacks the models find many false zones (all 10 weakly stained stacks are below the threshold; so are 5 normal stacks -
zst_014, 015, 016, 018, 025 - on which the cross-validation F1 was lower than on the other 15). The quality of the
system on normal stacks: see final_system.json ("cv" - cross-validation numbers).

Usage (repository root; environment with the pinned InstanSeg fork, e.g. the one of the report notebook).
The four models are read from InstanSeg_training/runs/dead_zones_v10/models_only_dead_zones_v10.zip, an output
of the Kaggle kernel cryo6-instanseg-dead-zones (run v10); it is not stored in the repository.
  python -I dead_zones_instanseg/src/stack_report.py --lsm Spheroids_processing/data/raw_data/zst_001.lsm --out work/dz_report
  python -I dead_zones_instanseg/src/stack_report.py --dataset dead_zones_instanseg/InstanSeg_training/kaggle_upload/cryo6_dead_zones.zip \
      --labels dead_zones_instanseg/InstanSeg_training/kaggle_upload/cryo6_dead_zones_labels_v2.zip --stacks zst_004,zst_023 --out work/dz_report
"""
import argparse
import csv
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK / "notebooks"))
import dz_eval as E  # noqa: E402  (model wrapper, post-processing, 3D linking - the same code as the report notebook)

CONFIG = TASK / "results" / "final_system" / "final_system.json"


# ------------------------------------------------------------------ input stacks
class Stack:
    """One Z-stack in memory: green and grey uint8 slices (z order), voxel size in um, slice names."""

    def __init__(self, name, green, grey, voxel, stems=None, labels=None):
        self.name, self.green, self.grey = name, list(green), list(grey)
        self.dx, self.dy, self.dz = (float(v) for v in voxel)
        self.stems = stems or [f"{name}_{i + 1:03d}" for i in range(len(self.green))]
        self.labels = labels  # optional annotation (list of label arrays)

    def composite(self, z):
        g, r = self.green[z], self.grey[z]
        return np.stack([r, np.maximum(g, r), r], -1).astype(np.uint8)


def _u8(a):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        raise ValueError(f"expected 8-bit slices, got {a.dtype}")
    return a


def read_lsm(path):
    import tifffile
    with tifffile.TiffFile(path) as tf:
        if not tf.is_lsm:
            raise ValueError(f"{path}: not an LSM file")
        md = tf.lsm_metadata
        a = tf.series[0].asarray()
        axes = tf.series[0].axes
    if axes != "ZCYX":
        raise ValueError(f"{path}: unexpected axes {axes} (expected ZCYX)")
    voxel = [md["VoxelSizeX"] * 1e6, md["VoxelSizeY"] * 1e6, md["VoxelSizeZ"] * 1e6]
    return Stack(Path(path).stem, [_u8(s[0]) for s in a], [_u8(s[1]) for s in a], voxel)


def _channel(img, kind):
    a = np.asarray(img)
    if a.ndim == 2:
        return _u8(a)
    return _u8(a[..., 1] if kind == "green" else a[..., 0])  # colourised RGB: green in G, grey R = G = B


def read_tiff_dir(root, stack):
    import tifffile
    root = Path(root)
    vox = [float(x) for x in (root / f"voxel_size_{stack}.txt").read_text().splitlines()
           if x.strip() and not x.lstrip().startswith("#")][:3]
    files = sorted((root / "green").glob(f"{stack}_*.tif"))
    if not files:
        raise FileNotFoundError(f"no {stack}_*.tif in {root / 'green'}")
    green = [_channel(tifffile.imread(f), "green") for f in files]
    grey = [_channel(tifffile.imread(root / "grey" / f.name), "grey") for f in files]
    return Stack(stack, green, grey, vox, [f.stem for f in files])


def read_dataset(path, stacks, labels_path=None):
    src = E.Source(path, "voxel_sizes.csv")
    lab_src = E.Source(labels_path, "slices_v2.csv") if labels_path else None
    if lab_src is not None:
        data = E.Data(src, lab_src)
        vox, stems = data.vox, data.stems
    else:
        rows = csv.DictReader(io.StringIO(src.read("voxel_sizes.csv").decode()))
        vox = {r["stack"]: (float(r["dx_um"]), float(r["dy_um"]), float(r["dz_um"])) for r in rows}
        stems = sorted(Path(n).stem for n in src.names("images/") if n.endswith(".tif"))
    import tifffile
    out = []
    for st in stacks or sorted(vox):
        ss = [s for s in stems if s[:7] == st]
        comp = [tifffile.imread(io.BytesIO(src.read(f"images/{s}.tif"))) for s in ss]
        green = [tifffile.imread(io.BytesIO(src.read(f"channels/green/{s}.tif"))) for s in ss]
        grey = [c[..., 0] for c in comp]  # R = grey
        labels = [data.labels[s] for s in ss] if lab_src is not None else None
        out.append(Stack(st, green, grey, vox[st], ss, labels))
    return out


# ------------------------------------------------------------------ the final system
def model_source(cfg, run):
    """models_only_<run>.zip: next to the config's run folder (workspace) or a Kaggle input folder of that name."""
    name = f"models_only_dead_zones_{run}"
    cands = [TASK / "InstanSeg_training" / "runs" / f"dead_zones_{run}" / f"{name}.zip"]
    cands += sorted(p for p in Path("/kaggle/input").rglob(name) if p.is_dir()) if Path("/kaggle/input").exists() else []
    return E.locate(cands, "jobs.json")


class FinalSystem:
    def __init__(self, cfg, device="cpu"):
        self.cfg = cfg
        self.models = []
        for m in cfg["models"]:
            src = model_source(cfg, m["run"])
            jobs, _, _ = E.run_jobs(src)
            self.models.append((m["job"], E.InstanSegModel(src, m["job"], jobs[m["job"]], device=device)))
        self.vote = int(cfg["vote"])
        self.post = cfg["post"]

    def slice_votes(self, img, dx):
        votes = np.zeros(img.shape[:2], np.uint8)
        for _, model in self.models:
            votes += model.predict(img, dx) > 0
        return votes

    def run(self, stack, log=print):
        """-> list of final label arrays (z order), per-slice vote maps are not kept."""
        px = stack.dx * stack.dy
        raw = {}
        t0 = time.time()
        for z in range(len(stack.green)):
            v = self.slice_votes(stack.composite(z), stack.dx)
            lab = E.ndi.label(v >= self.vote)[0].astype(np.int32)
            raw[stack.stems[z]] = E.keep_big(lab, px)
            log(f"  {stack.stems[z]}: {int(raw[stack.stems[z]].max())} object(s) before post-processing "
                f"[{time.time() - t0:.0f} s]")
        post = E.postprocess(raw, _StackData(stack), self.post)
        return [post[s] for s in stack.stems]


class _StackData:
    """The two methods of dz_eval.Data that dz_eval.postprocess needs."""

    def __init__(self, stack):
        self.stack = stack
        self._g = dict(zip(stack.stems, stack.green))

    def dx(self, _):
        return self.stack.dx

    def channel(self, stem, name):
        assert name == "green"
        return self._g[stem]


# ------------------------------------------------------------------ 3D zones and the report
def zones_3d(labs, min_overlap=0.1):
    """(z, id) objects of neighbouring slices linked by overlap -> list of 3D zones, each a list of (z, id)."""
    links = E.z_links(labs, min_overlap)
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for z, lab in enumerate(labs):
        for k in np.unique(lab[lab > 0]):
            parent[(z, int(k))] = (z, int(k))
    for a, bs in links.items():
        for b in bs:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for n in parent:
        groups[find(n)].append(n)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def staining(stack):
    return float(max(np.percentile(g, 99) for g in stack.green))


def report(stack, labs, cfg, out_dir, png=True, masks=False):
    px, dz = stack.dx * stack.dy, stack.dz
    d = out_dir / stack.name
    d.mkdir(parents=True, exist_ok=True)
    tissue = [E.tissue_mask(g, stack.dx)[0] for g in stack.green]
    zs = zones_3d(labs)
    zone_of = {n: i + 1 for i, g in enumerate(zs) for n in g}
    # per-slice table
    rows = []
    for z, (s, lab) in enumerate(zip(stack.stems, labs)):
        ids, cnt = np.unique(lab[lab > 0], return_counts=True)
        r = dict(slice=s, z=z + 1, n_zones=len(ids), zone_area_um2=round(float(cnt.sum() * px), 1),
                 zone_ids_3d=" ".join(str(zone_of[(z, int(k))]) for k in ids),
                 spheroid_area_um2=round(float(tissue[z].sum() * px), 1))
        if stack.labels is not None:
            g = stack.labels[z]
            r.update(ann_n_zones=int(len(np.unique(g[g > 0]))), ann_zone_area_um2=round(float((g > 0).sum() * px), 1))
        rows.append(r)
    _write_csv(d / "slices.csv", rows)
    # per-zone table
    zrows = []
    for i, g in enumerate(zs, 1):
        areas = {z: float((labs[z] == k).sum() * px) for z, k in g}
        zl = sorted({z for z, _ in g})
        zrows.append(dict(zone=i, first_slice=stack.stems[zl[0]], last_slice=stack.stems[zl[-1]], n_slices=len(zl),
                          max_area_um2=round(max(areas.values()), 1),
                          max_diameter_um=round(2 * np.sqrt(max(areas.values()) / np.pi), 1),
                          volume_um3=round(dz * sum(areas.values()), 1)))
    _write_csv(d / "zones.csv", zrows, ["zone", "first_slice", "last_slice", "n_slices", "max_area_um2", "max_diameter_um",
                                        "volume_um3"])
    # summary row
    p99 = staining(stack)
    weak_list = stack.name in cfg.get("weak_staining_stacks", [])
    weak_signal = p99 < cfg["staining_p99_min"]
    warn = []
    if weak_list:
        warn.append("stack listed as weakly stained by the annotation team")
    if weak_signal:
        warn.append(f"weak green signal (p99 {p99:.0f} < {cfg['staining_p99_min']})")
    vol = dz * sum(r["zone_area_um2"] for r in rows)
    sph = dz * sum(r["spheroid_area_um2"] for r in rows)
    summ = dict(stack=stack.name, slices=len(labs), dx_um=round(stack.dx, 4), dz_um=round(dz, 3),
                has_zone=bool(zs), zones_3d=len(zs), zones_2d=sum(r["n_zones"] for r in rows),
                slices_with_zone=sum(r["n_zones"] > 0 for r in rows),
                total_area_um2=round(sum(r["zone_area_um2"] for r in rows), 1), volume_um3=round(vol, 1),
                spheroid_volume_um3=round(sph, 1), volume_fraction=round(vol / sph, 5) if sph else np.nan,
                median_zone_area_um2=round(float(np.median([a for lab in labs for a in
                                                           np.unique(lab[lab > 0], return_counts=True)[1] * px])), 1)
                if any(lab.max() for lab in labs) else np.nan,
                green_p99=round(p99, 1), reliable=not warn, warning="; ".join(warn))
    if stack.labels is not None:
        ann = [np.asarray(g) for g in stack.labels]
        summ.update(ann_zones_3d=len(zones_3d(ann)), ann_zones_2d=sum(r["ann_n_zones"] for r in rows),
                    ann_slices_with_zone=sum(r["ann_n_zones"] > 0 for r in rows),
                    ann_volume_um3=round(dz * sum(r["ann_zone_area_um2"] for r in rows), 1))
    if png:
        _sheet(stack, labs, d / "sheet.png", summ)
    if masks:
        import tifffile
        (d / "masks").mkdir(exist_ok=True)
        for s, lab in zip(stack.stems, labs):
            tifffile.imwrite(d / "masks" / f"{s}_zones.tif", lab.astype(np.uint16), compression="zlib")
    return summ


def _write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _sheet(stack, labs, path, summ, ncol=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zz = [z for z, lab in enumerate(labs) if lab.max() > 0] or [len(labs) // 2]
    zz = zz[:: max(1, int(np.ceil(len(zz) / 18)))]
    nrow = int(np.ceil(len(zz) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 2.6, nrow * 2.8), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, z in zip(axs.ravel(), zz):
        img = stack.composite(z)
        layers = [(labs[z] > 0, (0, 200, 255))]
        if stack.labels is not None:
            layers.insert(0, (stack.labels[z] > 0, (255, 0, 255)))
        ax.imshow(E.overlay(img, layers))
        ax.set_title(f"{stack.stems[z]}: {int(labs[z].max())}", fontsize=8)
    t = f"{stack.name}: {summ['zones_3d']} zone(s) 3D, {summ['zones_2d']} on slices, {summ['volume_um3'] / 1e3:.1f}k um3"
    if stack.labels is not None:
        t += f" | annotation (magenta): {summ['ann_zones_2d']} on slices"
    if summ["warning"]:
        t += "\nUNRELIABLE: " + summ["warning"]
    fig.suptitle(t + "   (cyan = system)", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    plt.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lsm", nargs="+")
    g.add_argument("--tiff-dir")
    g.add_argument("--dataset")
    ap.add_argument("--labels", help="annotation v2 (cryo6_dead_zones_labels_v2.zip), only with --dataset")
    ap.add_argument("--stacks", default="", help="comma-separated stack ids (zst_001,...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--device", default="cuda" if E.torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--masks", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    stacks_ids = [s for s in args.stacks.split(",") if s]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    E.torch.set_grad_enabled(False)
    system = FinalSystem(cfg, args.device)
    print(f"final system: {cfg['name']} | {len(system.models)} models, zone = pixels of >= {system.vote} | post {system.post}")
    if args.lsm:
        sources = (lambda p=p: read_lsm(p) for p in args.lsm)
    elif args.tiff_dir:
        if not stacks_ids:
            ap.error("--tiff-dir needs --stacks")
        sources = (lambda s=s: read_tiff_dir(args.tiff_dir, s) for s in stacks_ids)
    else:
        loaded = read_dataset(args.dataset, stacks_ids, args.labels)
        sources = (lambda s=s: s for s in loaded)
    rows = []
    for load in sources:
        st = load()
        print(f"{st.name}: {len(st.green)} slices, voxel {st.dx:.3f} x {st.dy:.3f} x {st.dz:.2f} um")
        labs = system.run(st)
        r = report(st, labs, cfg, out, png=not args.no_png, masks=args.masks)
        rows.append(r)
        print(f"  -> zones 3D {r['zones_3d']}, on slices {r['zones_2d']} ({r['slices_with_zone']} slices), volume "
              f"{r['volume_um3']:.0f} um3 ({100 * r['volume_fraction']:.2f}% of the visible spheroid)"
              + (f" | annotation: 3D {r['ann_zones_3d']}, on slices {r['ann_zones_2d']}" if "ann_zones_3d" in r else "")
              + ("" if r["reliable"] else f" | UNRELIABLE: {r['warning']}"))
    old = []
    if (out / "summary.csv").exists():  # keep rows of stacks reported earlier
        with open(out / "summary.csv", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["stack"] not in {x["stack"] for x in rows}]
    allrows = sorted(old + rows, key=lambda r: r["stack"])
    fields = list(dict.fromkeys(k for r in rows + old for k in r))
    _write_csv(out / "summary.csv", allrows, fields)
    print("written", out / "summary.csv")


if __name__ == "__main__":
    main()

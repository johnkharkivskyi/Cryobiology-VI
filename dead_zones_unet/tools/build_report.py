"""Build the CPU report notebook of a trained system: it takes the output of a training kernel (kernel source),
computes the cross-validated metrics with the team's dz_eval protocol, compares them with the InstanSeg baseline,
labels every slice with the fold-model ensemble and reports zone count / area / volume per stack. No GPU quota.

    python tools/build_report.py configs/report.json     # -> kaggle/<slug>/{kernel-metadata.json, <slug>.ipynb}
    kaggle kernels push -p kaggle/<slug>

Report JSON: {"slug": "cryo6-dead-zones-unet-report", "train_slugs": ["cryo6-dzseg-e3", "cryo6-dzseg-final"],
              "systems": ["r34-comp-px06-fix"] (job folders <system>[-s<seed>]__<fold> that form the system; omit = all),
              "system": "name shown", "title": "...", "description": "markdown"}   ("train_slug": "x" also accepted)
Local check: python tools/smoke_kernel.py kaggle/<slug>/<slug>.ipynb --data <kdata> --work <tmp> --env "DZ_RUN=<run>"
(DZ_RUN = unzipped training output or its zip; several runs separated by ';', in the order of train_slugs).
"""
import argparse
import json
from pathlib import Path

from build_kernel import DATASETS, OWNER, ROOT, cell

MODULES = ["__init__.py", "data.py", "model.py", "metrics.py", "infer.py", "dz_eval.py", "evaluate.py", "report.py"]

SETUP = r'''import importlib, importlib.util, json, os, shutil, subprocess, sys, warnings, zipfile
from pathlib import Path
warnings.filterwarnings("ignore")
IN_KAGGLE = Path("/kaggle/input").exists()
WORK = Path("/kaggle/working") if IN_KAGGLE else Path.cwd()
os.chdir(WORK)
sys.path.insert(0, str(WORK))
if IN_KAGGLE and importlib.util.find_spec("stardist") is None:  # dz_eval needs stardist.matching + fastremap
    import importlib.metadata as ilm
    keep = [f"{p}=={ilm.version(p)}" for p in ("torch", "torchvision", "numpy")]  # pip must not touch these
    Path("pip_constraints.txt").write_text("\n".join(keep) + "\n")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "pip_constraints.txt", "stardist==0.9.2",
                    "fastremap==1.21.0"], check=True)
    importlib.invalidate_caches()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from dzseg import dz_eval as E, evaluate as EV, report as R
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
INPUT = [Path("/kaggle/input")] if IN_KAGGLE else [Path(os.environ["DZ_DATA"])]
data = EV.load_data(INPUT)
# training outputs: the zip of every training kernel (attached as kernel sources), or DZ_RUN locally
# (';'-separated unzipped folders or zips)
TRAIN = __TRAIN__
SYSTEMS = __SYSTEMS__  # systems of the final ensemble (job folders <system>[-s<seed>]__<fold>); None = all
RUNS = []
for i, slug in enumerate(TRAIN):
    if IN_KAGGLE:
        src = next(Path("/kaggle/input").rglob(f"{slug}.zip"), None)
        if src is None:  # outputs mounted already unpacked
            src = next((p.parent for p in Path("/kaggle/input").rglob("experiment.json")
                        if json.loads(p.read_text()).get("slug") == slug), None)
    else:
        src = Path(os.environ["DZ_RUN"].split(";")[i])
    assert src is not None, f"training output of {slug} not found in the inputs"
    if src.is_file():
        dst = WORK / "run" / slug
        shutil.rmtree(dst, ignore_errors=True)
        zipfile.ZipFile(src).extractall(dst)
        src = dst
    RUNS.append(src)
jobs = [d for r in RUNS for d in EV.job_dirs(r) if SYSTEMS is None or R.system_of(d) in SYSTEMS]
THRESHOLDS = EV.THRESHOLDS  # plain thresholds: hysteresis pairs overfit the nested choice (E1: F1 0.304 vs 0.351)
print(len(data.stems), "slices |", len(jobs), "trained jobs of the ensemble:", [d.name for d in jobs])
'''

REPORT = r'''OUT = WORK / "report"
T = R.full_report(RUNS, data, OUT, name="__SYSTEM__", thresholds=THRESHOLDS, systems=SYSTEMS)
base = pd.DataFrame([__BASELINE__])
cmp = pd.concat([base, pd.DataFrame([T["row"]])], ignore_index=True)
cols = ["system", "Precision", "Recall", "F1", "Accuracy", "F1_50_95", "F1_at_0_3", "Dice", "TP", "FP", "FN",
        "slices_found", "neg_slices_with_fp", "zones_model_vs_gt"]
display(cmp[cols].round(3))
print("post-processing chosen per test fold (on the other folds):")
for f, c in T["chosen"].items():
    print(" ", f, c)
print("deployment setting (best on all folds, used for the labels of all slices):", T["setting"])
'''

TABLES = r'''print("F1 over IoU thresholds (cross-validated):")
display(T["iou"].round(3))
print("per stack (cross-validated, IoU 0.5):")
display(T["per_stack"].round(3))
print("per annotator:")
display(T["per_annotator"].round(3))
'''

ZONES = r'''zs = T["zones_per_stack"]
print("zones per stack on all 402 slices (model = ensemble of the fold models, deployment setting; low-dye stacks"
      " included but unreliable):")
display(zs)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
g = zs[zs.quality == "good"]
for a, col, lab in ((ax[0], "area_um2", "total zone area, um^2"), (ax[1], "zones_2d", "zones (2D)")):
    a.scatter(g[f"annotation_{col}"], g[f"model_{col}"])
    m = max(g[f"annotation_{col}"].max(), g[f"model_{col}"].max()) * 1.05
    a.plot([0, m], [0, m], "k--", lw=1)
    for _, r in g.iterrows():
        a.annotate(r.stack[4:], (r[f"annotation_{col}"], r[f"model_{col}"]), fontsize=7)
    a.set_xlabel("annotation"); a.set_ylabel("model"); a.set_title(lab + " per stack (20 good stacks)")
plt.tight_layout(); plt.show()
'''

PICTURES = r'''# examples: cross-validated labels (each slice by the model that never saw its stack); yellow = annotation,
# magenta = model
cvl = T["cv_labels"]
rng = np.random.default_rng(0)
has_gt = [s for s in sorted(cvl) if data.labels[s].any()]
no_gt_fp = [s for s in sorted(cvl) if not data.labels[s].any() and cvl[s].any()]
pick = list(rng.choice(has_gt, min(9, len(has_gt)), replace=False)) + list(
    rng.choice(no_gt_fp, min(3, len(no_gt_fp)), replace=False))
fig, axs = plt.subplots(3, 4, figsize=(20, 15))
for a, s in zip(axs.ravel(), pick):
    img = R.overlay_image(data, s, cvl[s], scale=1)
    box = E.crop_box([data.labels[s], cvl[s]], pad=50, min_size=220)
    a.imshow(img[box]); a.set_title(f"{s}: annotation {int(data.labels[s].max())}, model "
                                    f"{len(np.unique(cvl[s][cvl[s] > 0]))}"); a.axis("off")
for a in axs.ravel()[len(pick):]:
    a.axis("off")
plt.tight_layout(); plt.show()
'''

PACK = r'''# models (fold models of the run) + report files in one archive
md = OUT / "models"
md.mkdir(exist_ok=True)
for d in jobs:
    if (d / "model.pt").exists():
        shutil.copy(d / "model.pt", md / f"{d.name}.pt")
    for f in ("status.json", "log.csv"):
        if (d / f).exists():
            shutil.copy(d / f, md / f"{d.name}.{f}")
arc = shutil.make_archive(str(WORK / "__SLUG__"), "zip", OUT)
print("saved", arc, f"{Path(arc).stat().st_size / 1e6:.1f} MB")
if IN_KAGGLE:
    for p in (WORK / "run", WORK / "dzseg", OUT):
        shutil.rmtree(p, ignore_errors=True)
print(sorted(p.name for p in WORK.iterdir()))
'''


def baseline_row():
    import csv
    rows = list(csv.DictReader((ROOT / "experiments" / "baseline_instanseg_v8_v9.csv").open(encoding="utf-8")))
    r = next(r for r in rows if r["system"] == "InstanSeg base v8+v9 union + post")
    out = {"system": "baseline: InstanSeg v8+v9 union + post (team)"}
    for k, v in r.items():
        if k == "system":
            continue
        try:
            out[k] = int(v) if v.isdigit() else float(v)
        except ValueError:
            out[k] = v
    return out


def build(cfg_path, out_root=None):
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    slug = cfg["slug"]
    train = cfg["train_slugs"] if "train_slugs" in cfg else [cfg["train_slug"]]
    systems = cfg.get("systems")
    out = Path(out_root or ROOT / "kaggle") / slug
    out.mkdir(parents=True, exist_ok=True)
    kernels = ", ".join(f"`{OWNER}/{t}`" for t in train)
    ens = (f"the jobs of the system(s) {', '.join(f'`{s}`' for s in systems)} (all their folds and seeds averaged)"
           if systems else "all jobs")
    md = (f"# {cfg.get('title', slug)}\n\n{cfg.get('description', '')}\n\n"
          f"Input: the output of the training kernel(s) {kernels}, of which {ens} form the system "
          "(cross-validated probability maps of every fold model, maps of all 402 slices, weights), and the datasets "
          "`cryo6-dead-zones` + "
          "`cryo6-dead-zones-labels-v2`. Metrics: the team's `dz_eval.py` (embedded verbatim below), the same 282 "
          "slices of the 20 stacks with normal staining, the same 4 folds, one-to-one Hungarian matching at IoU 0.5, "
          "post-processing and probability threshold chosen for every test fold on the other three folds. "
          "CPU only.\n\nOutput: one zip with the metric tables (CSV), `deploy_setting.json`, `zones_per_stack.csv`, "
          "`zones_per_slice.csv`, `labels_all.npz` (uint16 instance masks of all 402 slices), overlay pictures and "
          "the fold models (`models/*.pt`, load with `dzseg.infer.load_model`).")
    cells = [cell(md, "markdown"), cell("import os\nos.makedirs('dzseg', exist_ok=True)")]
    for m in MODULES:
        src = (ROOT / "dzseg" / m).read_text(encoding="utf-8")
        cells.append(cell(f"%%writefile dzseg/{m}\n" + src))
    cells.append(cell(SETUP.replace("__TRAIN__", json.dumps(train)).replace("__SYSTEMS__", repr(systems))))
    cells.append(cell("## Metrics vs the baseline", "markdown"))
    cells.append(cell(REPORT.replace("__SYSTEM__", cfg.get("system", " + ".join(systems or train)))
                      .replace("__BASELINE__", json.dumps(baseline_row()))))
    cells.append(cell(TABLES))
    cells.append(cell("## Zones per stack (all slices)", "markdown"))
    cells.append(cell(ZONES))
    cells.append(cell("## Examples", "markdown"))
    cells.append(cell(PICTURES))
    cells.append(cell(PACK.replace("__SLUG__", slug)))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"{OWNER}/{slug}", "title": cfg.get("kaggle_title", slug.replace("-", " ")),
            "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": DATASETS,
            "kernel_sources": [f"{OWNER}/{t}" for t in train], "competition_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{out}: report of {kernels}, systems {systems or 'all'}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.config, a.out)

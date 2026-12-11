"""Build a Kaggle notebook kernel that trains a list of jobs (an experiment) on 2 x T4 and leaves one zip with the
probability maps, logs and statuses in /kaggle/working.

    python tools/build_kernel.py configs/e1.json            # -> kaggle/<slug>/{kernel-metadata.json, <slug>.ipynb}
    kaggle kernels push -p kaggle/<slug>

Experiment JSON: {"slug": "cryo6-dzseg-e1", "title": "...", "description": "markdown", "jobs_per_gpu": 2,
                  "common": {job keys shared by all jobs}, "systems": {"<system>": {job keys}},
                  "folds": ["f1", "f2", "f3", "f4"], "seeds": [42], "hard_cap_min": 60, "save_ckpt": false}
Job names: <system>__<fold> (seed 42) or <system>-s<seed>__<fold>. The package source is embedded with %%writefile
cells, so the notebook alone reproduces the run.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "dmytrokoziuk"
DATASETS = [f"{OWNER}/cryo6-dead-zones", f"{OWNER}/cryo6-dead-zones-labels-v2"]
MODULES = ["__init__.py", "data.py", "model.py", "metrics.py", "infer.py", "train.py", "run.py"]


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def expand_jobs(exp):
    """systems x seeds x folds; a system may set its own "seeds" (e.g. a seed replicate of an earlier run's system:
    its jobs <system>-s<seed>__<fold> are averaged with <system>__<fold> by tools/eval_run.py)."""
    jobs = []
    for system, over in exp["systems"].items():
        over = dict(over)
        seeds = over.pop("seeds", exp.get("seeds", [42]))
        for seed in seeds:
            for fold in exp.get("folds", ["f1", "f2", "f3", "f4"]):
                name = (system if seed == 42 else f"{system}-s{seed}") + f"__{fold}"
                job = dict(exp.get("common", {}))
                job.update(over)
                job.update(name=name, fold=fold, seed=seed)
                jobs.append(job)
    return jobs


SETUP = r'''import json, os, shutil, sys, time
from pathlib import Path
WORK = Path("/kaggle/working") if Path("/kaggle/input").exists() else Path.cwd()
os.chdir(WORK)
sys.path.insert(0, str(WORK))
import torch, torchvision
from dzseg import data as D
from dzseg.run import run_all
INPUT = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else [Path(os.environ.get("DZ_DATA", "."))]
DATA_DIR = D.find_root(INPUT, "images/zst_001_001.tif")
LABELS_DIR = D.find_root(INPUT, "slices_v2.csv")
OUT = WORK / "out"
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
      "| CPUs", os.cpu_count(), "| data", DATA_DIR, "| labels", LABELS_DIR, flush=True)
JOBS = json.loads(r"""__JOBS__""")
for j in JOBS:
    j.update(data_dir=str(DATA_DIR), labels_dir=str(LABELS_DIR), out_dir=str(OUT))
if os.environ.get("DZ_SMOKE") == "1":  # local pipeline check of this notebook (tools/smoke_kernel.py)
    JOBS = JOBS[:2]
    for j in JOBS:
        j.update(epochs=1, steps=2, batch=2, crop=256, max_slices=4, min_epochs=1,
                 predict={k: 1 for k in j.get("predict", {"test": 1})})
# download the ImageNet weights once, before the parallel jobs (they would race on the same cache file)
from dzseg import model as M
for enc in sorted({j.get("encoder", "resnet34") for j in JOBS}):
    if any(j.get("pretrained", True) for j in JOBS if j.get("encoder", "resnet34") == enc):
        M.make_encoder(enc, 3, True)
print(len(JOBS), "jobs:", [j["name"] for j in JOBS], flush=True)
'''

RUN = r'''t0 = time.time()
STATUS = run_all(JOBS, WORK, WORK, jobs_per_gpu=__JPG__, poll=60, hard_cap_min=__CAP__)
print(json.dumps(STATUS, indent=1))
print(f"training + prediction: {(time.time() - t0) / 60:.1f} min")
'''

PACK = r'''# one archive with everything needed for the evaluation: out/<job>/{status.json, log.csv, train.log, probs_*.npz}
(OUT / "experiment.json").write_text(json.dumps(dict(slug="__SLUG__", jobs=JOBS, status=STATUS), indent=1, default=str))
arc = shutil.make_archive(str(WORK / "__SLUG__"), "zip", OUT)
print("saved", arc, f"{Path(arc).stat().st_size / 1e6:.1f} MB")
if Path("/kaggle/input").exists():
    for d in (OUT, WORK / "jobs", WORK / "dzseg"):
        shutil.rmtree(d, ignore_errors=True)
print(sorted(p.name for p in WORK.iterdir()))
'''


def build(exp_path, out_root=None):
    exp = json.loads(Path(exp_path).read_text(encoding="utf-8"))
    slug = exp["slug"]
    jobs = expand_jobs(exp)
    if exp.get("save_ckpt"):
        for j in jobs:
            j["save_ckpt"] = True
    out = Path(out_root or ROOT / "kaggle") / slug
    out.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"| `{s}` | " + ", ".join(f"`{k}`={json.dumps(v)}" for k, v in o.items()) + " |"
                     for s, o in exp["systems"].items())
    md = (f"# {exp.get('title', slug)}\n\n{exp.get('description', '')}\n\n"
          f"Common settings: `{json.dumps(exp.get('common', {}))}`\n\n| system | overrides |\n| --- | --- |\n{rows}\n\n"
          f"Folds {exp.get('folds', ['f1', 'f2', 'f3', 'f4'])}, seeds {exp.get('seeds', [42])}: {len(jobs)} models. "
          "Code: package `dzseg` (written by the cells below; source of truth: `Dead zones/dz_seg/dzseg/` of the "
          "project). Output: one zip with `out/<job>/` = status.json, log.csv, train.log, probs_<set>.npz "
          "(uint8 probability maps at the native 512x512 grid). Metrics are computed outside the GPU session "
          "(`tools/eval_run.py`).")
    cells = [cell(md, "markdown"), cell("import os\nos.makedirs('dzseg', exist_ok=True)")]
    for m in MODULES:
        src = (ROOT / "dzseg" / m).read_text(encoding="utf-8")
        cells.append(cell(f"%%writefile dzseg/{m}\n" + src))
    cells.append(cell(SETUP.replace("__JOBS__", json.dumps(jobs, indent=1))))
    cells.append(cell(RUN.replace("__JPG__", str(exp.get("jobs_per_gpu", 2)))
                      .replace("__CAP__", str(exp.get("hard_cap_min", 75)))))
    cells.append(cell(PACK.replace("__SLUG__", slug)))
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"{OWNER}/{slug}", "title": exp.get("kaggle_title", slug.replace("-", " ")),
            "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": DATASETS,
            "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{out}: {len(jobs)} jobs ->", ", ".join(j["name"] for j in jobs))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", default=None)
    build(ap.parse_args().experiment, ap.parse_args().out)

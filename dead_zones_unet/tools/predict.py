"""Find dead zones in new (or old) confocal slices with a trained ensemble: inference only, CPU or GPU.

    python tools/predict.py --data <folder> --models <folder(s) with *.pt> --setting <deploy_setting.json> --out <folder>
                            [--tta 4] [--device cuda|cpu] [--no-overlays]

--data: the layout of the Kaggle dataset cryo6-dead-zones (no annotation needed):
    images/<stack>_<z>.tif         composite RGB, uint8 (R = B = grey, G = max(green, grey)); stack id of 7 characters,
                                   z = slice number (e.g. zst_031_005.tif)
    channels/green/<same>.tif      always: the post-processing reads it (object table), and models with green inputs
    channels/grey/<same>.tif       only if a model uses grey input tokens
    voxel_sizes.csv                stack, dx_um, dy_um, dz_um
--models: the fold models of the report zip (models/*.pt) or run folders with out/<job>/model.pt; all are averaged.
--setting: deploy_setting.json of the report (probability threshold + post-processing chosen on all folds).

Writes to --out: probs.npz (uint8 maps), labels.npz (uint16 instance masks), zones_per_slice.csv, zones_per_stack.csv
(zones 2D / linked 3D, slices with a zone, total area um^2, Cavalieri volume dz * sum of areas um^3), overlays/*.jpg.
soft_area_um2 / soft_volume_um3: the same from the probability map without a threshold (sum of p x pixel area). In
cross-validation this estimate agrees better with the annotated area / volume per stack than the masks do
(report/preliminary_report.md, task 2).
Needs the evaluation environment (the post-processing of dz_eval imports stardist + fastremap).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import data as D  # noqa: E402
from dzseg import dz_eval as E  # noqa: E402
from dzseg import infer as I  # noqa: E402
from dzseg import report as R  # noqa: E402


def zones_3d(labs):
    """Number of 3D zones: objects of neighbouring slices linked by overlap (as dz_eval.stack_report)."""
    links = E.z_links(labs)
    parent = {(z, int(k)): (z, int(k)) for z, lab in enumerate(labs) for k in np.unique(lab[lab > 0])}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, bs in links.items():
        for b in bs:
            parent[find(a)] = find(b)
    return len({find(n) for n in parent})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-overlays", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = D.Data(a.data)
    paths = sorted(p for m in a.models for p in (Path(m).rglob("*.pt") if Path(m).is_dir() else [Path(m)]))
    assert paths, "no model files (*.pt)"
    models = [I.load_model(p, a.device) for p in paths]
    print(f"{len(data.stems)} slices of {len(data.stacks)} stacks | {len(models)} models | TTA {a.tta} | {a.device}",
          flush=True)
    probs = {}
    with torch.no_grad():
        for i, s in enumerate(data.stems):
            acc = sum(I.predict_prob(net, data.input(s, cfg["inputs"]), data.dx(s), cfg, a.tta, a.device)
                      for net, cfg in models)
            probs[s] = acc / len(models)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1} / {len(data.stems)}", flush=True)
    I.save_probs(out / "probs.npz", probs)
    setting = json.loads(Path(a.setting).read_text(encoding="utf-8"))
    setting = setting.get("setting", setting)
    labels = R.apply_setting(probs, data, setting)
    R.save_labels(out / "labels.npz", labels)
    rows = [dict(slice=s, stack=s[:7], zones=len(np.unique(l[l > 0])),
                 area_um2=round(float((l > 0).sum() * data.px_area(s)), 1),
                 soft_area_um2=round(float(np.asarray(probs[s], np.float32).sum() * data.px_area(s)), 1))
            for s, l in sorted(labels.items())]
    per_slice = pd.DataFrame(rows)
    per_slice.to_csv(out / "zones_per_slice.csv", index=False)
    stacks = []
    for st in data.stacks:
        ss = data.by_stack[st]
        area = per_slice.set_index("slice").loc[ss, "area_um2"]
        soft = per_slice.set_index("slice").loc[ss, "soft_area_um2"]
        stacks.append(dict(stack=st, slices=len(ss), dx_um=data.dx(st), dz_um=data.dz(st),
                           zones_2d=int(per_slice.set_index("slice").loc[ss, "zones"].sum()),
                           zones_3d=zones_3d([labels[s] for s in ss]), slices_with_zone=int((area > 0).sum()),
                           area_um2=round(float(area.sum()), 1), volume_um3=round(float(area.sum() * data.dz(st))),
                           soft_area_um2=round(float(soft.sum()), 1),
                           soft_volume_um3=round(float(soft.sum() * data.dz(st)))))
    per_stack = pd.DataFrame(stacks)
    per_stack.to_csv(out / "zones_per_stack.csv", index=False)
    print(per_stack.to_string(index=False))
    if not a.no_overlays:
        od = out / "overlays"
        od.mkdir(exist_ok=True)
        for s, lab in labels.items():
            if lab.any():
                img = cv2.resize(data.channel(s, "composite"), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                m = cv2.resize((lab > 0).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                img = E.overlay(img, [(m, (255, 0, 255))], width=1)
                cv2.imwrite(str(od / f"{s}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("written to", out)


if __name__ == "__main__":
    main()

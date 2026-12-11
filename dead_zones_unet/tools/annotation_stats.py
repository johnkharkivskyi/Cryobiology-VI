"""Properties of annotation v2 that limit any instance metric (CPU, no model needed):

1. per annotator: stacks, slices, slices with zones, zones per slice with zones, zone size;
2. boundary sensitivity: IoU of every annotated zone with itself moved by one or two pixels (eroded / dilated / shifted).
   If a 1-pixel change of the outline already drops IoU below 0.5, the IoU >= 0.5 criterion can fail even for a
   prediction that differs from the annotation only by the annotator's own drawing precision.

    python tools/annotation_stats.py --data <kdata> --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import evaluate as EV  # noqa: E402
from dzseg import report as R  # noqa: E402


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = EV.load_data([Path(a.data)])
    good = R.good_stems(data)
    st = ndi.generate_binary_structure(2, 1)
    zones = []
    for s in good:
        gt = data.labels[s]
        for k in np.unique(gt[gt > 0]):
            m = gt == k
            pad = np.pad(m, 4)
            r = dict(slice=s, stack=s[:7], annotator=data.annotator[s[:7]], dx_um=data.dx(s[:7]),
                     area_px=int(m.sum()), area_um2=float(m.sum() * data.px_area(s[:7])))
            for n in (1, 2):
                r[f"iou_erode{n}"] = iou(pad, ndi.binary_erosion(pad, st, iterations=n))
                r[f"iou_dilate{n}"] = iou(pad, ndi.binary_dilation(pad, st, iterations=n))
                r[f"iou_shift{n}"] = iou(pad, np.roll(pad, n, axis=1))
            zones.append(r)
    z = pd.DataFrame(zones)
    z.to_csv(out / "annotation_zones.csv", index=False)
    sl = pd.DataFrame([dict(slice=s, annotator=data.annotator[s[:7]], zones=int(len(np.unique(data.labels[s][data.labels[s] > 0]))))
                       for s in good])
    ann = []
    for who, g in z.groupby("annotator"):
        sg = sl[sl.annotator == who]
        ann.append(dict(annotator=who, stacks=sg["slice"].str[:7].nunique(), slices=len(sg),
                        slices_with_zones=int((sg.zones > 0).sum()), zones=len(g),
                        zones_per_slice_with_zones=float(sg.zones[sg.zones > 0].mean()),
                        median_area_um2=float(g.area_um2.median()), median_area_px=float(g.area_px.median()),
                        share_below_40um2=float((g.area_um2 < 40).mean()),
                        share_below_80um2=float((g.area_um2 < 80).mean())))
    ann = pd.DataFrame(ann)
    ann.to_csv(out / "annotation_per_annotator.csv", index=False)
    sens = {}
    for c in [c for c in z.columns if c.startswith("iou_")]:
        sens[c] = dict(share_below_0_5=float((z[c] < 0.5).mean()), median=float(z[c].median()))
    sens["zones"] = len(z)
    sens["median_area_px"] = float(z.area_px.median())
    sens["median_area_um2"] = float(z.area_um2.median())
    sens["share_zones_below_100px"] = float((z.area_px < 100).mean())
    (out / "boundary_sensitivity.json").write_text(json.dumps(sens, indent=1), encoding="utf-8")
    print(ann.round(3).to_string(index=False))
    print(json.dumps(sens, indent=1))


if __name__ == "__main__":
    main()

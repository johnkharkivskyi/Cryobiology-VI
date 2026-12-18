"""Compare dead-zone systems (models + post-processing) on the same evaluation.

Two evaluations:
  1. Pooled leave-one-stack-out cross-validation against the manual annotation (same slices as the notebook's
     "CV pooled": zst_023 + zst_004 judged by the fold-023 model, zst_001 by the fold-001 model, zst_007 by the
     fold-007 model).
  2. Audit on all slices outside the annotated set (notes/audit_slices_v6.csv, visual slice-level verdicts made
     before the experiments): share of "no_zone" slices with a predicted zone, share of "zone" slices found.
     Uses the fold-023 model of a system (it never saw zst_023 / zst_004).

Tunable parameters (TTA/ensemble vote threshold, boundary shift) are chosen by nested cross-validation: for each
fold the value that maximises (Dice + object F1) / 2 on the two other folds.

Usage: python -I dead_zones_instanseg/src/run_benchmark.py --set v6   (see SETS below)
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dz import classical  # noqa: E402
from dz import common as C  # noqa: E402
from dz import metrics as M  # noqa: E402
from dz import post as P  # noqa: E402
from dz.infer import keep_big  # noqa: E402

AUDIT = pd.read_csv(C.TASK / "notes" / "audit_slices_v6.csv")
HARD_NEG_STACKS = {"zst_002", "zst_003", "zst_008", "zst_009", "zst_016"}  # used as hard negatives in run v7
GT = C.gt_masks("dead_zones_v6")
TTA_N = 8


def npz(run, job, stem):
    f = C.RESULTS / "infer" / run / job / f"{stem}.npz"
    return np.load(f) if f.exists() else None


def base_labels(models, stem, tta, thr):
    """models: list of (run, job). Without TTA and with one model: its plain prediction. Otherwise a pixel
    vote over models (x TTA variants), kept if >= thr votes, then connected components."""
    data = [npz(r, j, stem) for r, j in models]
    if any(d is None for d in data):
        raise FileNotFoundError(f"{stem}: missing predictions for {models}")
    if not tta and len(models) == 1:
        return data[0]["lab0"].astype(np.int32)
    votes = sum(d["votes"].astype(np.int32) if tta else (d["lab0"] > 0).astype(np.int32) for d in data)
    return keep_big(P.votes_to_labels(votes, thr), C.px_area(stem[:7]))


def run_stack(spec, models, stack, thr, grow_um):
    stems = C.stack_stems(stack)
    if spec.get("classical"):
        labs = [classical.zones(s) for s in stems]
    else:
        labs = [base_labels(models, s, spec.get("tta", False), thr) for s in stems]
    if spec.get("shape"):
        labs = [P.clean_shape(l, C.px_area(stack)) for l in labs]
    if spec.get("z3d"):
        labs, _ = P.filter_3d(labs, min_slices=2)
    if grow_um:
        dx = C.vox()[stack][0]
        labs = [P.clean_shape(P.grow(l, grow_um / dx), C.px_area(stack), drop_border=False, largest=False)
                for l in labs]
    return dict(zip(stems, labs))


def n_votes(spec, models):
    return len(models) * (TTA_N if spec.get("tta") else 1)


# vote threshold as a share of all votes (models x TTA variants); order = preference on ties (majority first)
FRACS = [k / 8 for k in (4, 3, 5, 2, 6, 1, 7, 8)]


def thr_of(spec, models, frac):
    n = n_votes(spec, models)
    return None if n <= 1 else max(1, math.ceil(frac * n - 1e-9))


def fold_rows(spec, fold, thr, grow_um, cache):
    models = spec["models"][fold]
    key = (spec["name"], fold, thr, grow_um)
    if key not in cache:
        preds = {}
        for stack in M.FOLDS[fold]:
            preds.update(run_stack(spec, models, stack, thr, grow_um))
        stems = M.fold_stems(GT, fold)
        cache[key] = M.score_rows(preds, GT, stems, spec["name"]).assign(fold=fold, thr=thr, grow_um=grow_um)
    return cache[key]


def objective(df):
    s = M.summarize(df)
    return np.nanmean([s["Dice"], s["obj F1"]])


def evaluate(spec, cache):
    folds = [f for f in M.FOLDS if f in spec["models"]]
    voting = any(n_votes(spec, spec["models"][f]) > 1 for f in folds)
    grid_frac = FRACS if voting and "thr" not in spec else [spec.get("thr_frac", 0.5)]
    grid_grow = spec.get("grow_grid", [0.0])
    chosen, rows = {}, []
    for f in folds:
        others = [o for o in folds if o != f]
        if (len(grid_frac) > 1 or len(grid_grow) > 1) and others:
            # nested: choose the vote share and boundary shift on the two other folds
            best, best_obj = None, -1.0
            for frac, g in itertools.product(grid_frac, grid_grow):
                d = pd.concat([fold_rows(spec, o, thr_of(spec, spec["models"][o], frac), g, cache) for o in others])
                ob = objective(d)
                if ob > best_obj + 1e-9:
                    best, best_obj = (frac, g), ob
            frac, g = best
        else:
            frac, g = grid_frac[0], grid_grow[0]
        thr = spec["thr"] if "thr" in spec else thr_of(spec, spec["models"][f], frac)
        chosen[f] = (thr, g)
        rows.append(fold_rows(spec, f, thr, g, cache))
    return pd.concat(rows), chosen


def audit(spec, chosen):
    fold = "zst_023"
    if fold not in spec["models"]:
        return {}
    models = spec["models"][fold]
    thr, g = chosen[fold]
    a = AUDIT[AUDIT.verdict != "unclear"]
    preds = {}
    for stack in sorted({s[:7] for s in a.slice}):
        try:
            preds.update(run_stack(spec, models, stack, thr, g))
        except FileNotFoundError:
            return {}
    found = a.slice.map(lambda s: bool(preds[s].max() > 0))
    neg, pos = a.verdict == "no_zone", a.verdict == "zone"
    held = a.slice.str[:7].isin(HARD_NEG_STACKS)
    return {"audit FP slices (no_zone)": f"{int(found[neg].sum())}/{int(neg.sum())}",
            "audit FP excl. hard-neg stacks": f"{int(found[neg & ~held].sum())}/{int((neg & ~held).sum())}",
            "audit zones found": f"{int(found[pos].sum())}/{int(pos.sum())}"}


V6 = {"zst_023": [("dead_zones_v6", "main")], "zst_001": [("dead_zones_v6", "cv_001")],
      "zst_007": [("dead_zones_v6", "cv_007")]}
V6_ENS = {"zst_023": [("dead_zones_v6", "main"), ("dead_zones_v6", "main_seed2")]}
GROW = [0.0, -2.0, 2.0, -4.0, 4.0, -6.0, 6.0, 8.0]  # um; order = preference on ties
SETS = {
    "v6": [
        dict(name="v6 as is", models=V6),
        dict(name="+ shape", models=V6, shape=True),
        dict(name="+ shape + 3D", models=V6, shape=True, z3d=True),
        dict(name="+ TTA + shape + 3D", models=V6, tta=True, shape=True, z3d=True),
        dict(name="+ TTA + shape + 3D + boundary", models=V6, tta=True, shape=True, z3d=True, grow_grid=GROW),
        dict(name="TTA only", models=V6, tta=True),
    ],
    "classical": [  # no training: every fold uses the same fixed rule
        dict(name="classical (green ring + fill holes)", classical=True, models={f: [] for f in V6}),
        dict(name="classical + shape + 3D", classical=True, models={f: [] for f in V6}, shape=True, z3d=True),
    ],
    "v6_ens": [  # fold zst_023 only (the only fold with two seeds of the same model)
        dict(name="main", models={"zst_023": V6_ENS["zst_023"][:1]}),
        dict(name="main_seed2", models={"zst_023": V6_ENS["zst_023"][1:]}),
        dict(name="main + shape + 3D", models={"zst_023": V6_ENS["zst_023"][:1]}, shape=True, z3d=True),
        dict(name="main + seed2 (union) + shape + 3D", models=V6_ENS, thr=1, shape=True, z3d=True),
        dict(name="main + seed2 (both) + shape + 3D", models=V6_ENS, thr=2, shape=True, z3d=True),
        dict(name="main + seed2, TTA 8/16 + shape + 3D", models=V6_ENS, tta=True, thr=8, shape=True, z3d=True),
    ],
}

def v7(*variants, run="dead_zones_v7"):
    return {f: [(run, f"{v}_{f[-3:]}") for v in variants] for f in M.FOLDS}


V7_VARIANTS = ["hn", "ch2", "pseudo", "z", "unet"]
SETS["v7"] = (
    [dict(name=f"v7 {v}", models=v7(v)) for v in V7_VARIANTS]
    + [dict(name=f"v7 {v} + TTA + shape + 3D", models=v7(v), tta=True, shape=True, z3d=True) for v in V7_VARIANTS]
    + [dict(name="v7 ensemble hn+ch2+pseudo+z, TTA + shape + 3D", models=v7("hn", "ch2", "pseudo", "z"), tta=True,
            shape=True, z3d=True),
       dict(name="v7 ensemble ch2+pseudo+z, TTA + shape + 3D", models=v7("ch2", "pseudo", "z"), tta=True,
            shape=True, z3d=True),
       dict(name="v7 ensemble all 5, TTA + shape + 3D", models=v7(*V7_VARIANTS), tta=True, shape=True, z3d=True)]
)

def mix(*members):
    """members: "v6" or a v7 variant name -> per-fold model lists combining them."""
    return {f: sum((V6[f] if m == "v6" else v7(m)[f] for m in members), []) for f in M.FOLDS}


SETS["mix"] = (  # v7 variants without TTA, and v6 + v7 ensembles (added after seeing the v7 results)
    [dict(name="v6 + shape + 3D", models=V6, shape=True, z3d=True)]
    + [dict(name=f"v7 {v} + shape + 3D", models=v7(v), shape=True, z3d=True) for v in ("hn", "ch2", "pseudo")]
    + [dict(name="v6 + v7 pseudo, vote + shape + 3D", models=mix("v6", "pseudo"), shape=True, z3d=True),
       dict(name="v6 + v7 hn + v7 pseudo, vote + shape + 3D", models=mix("v6", "hn", "pseudo"), shape=True, z3d=True),
       dict(name="v6 + v7 pseudo, TTA + shape + 3D", models=mix("v6", "pseudo"), tta=True, shape=True, z3d=True),
       dict(name="v6 + v7 hn + v7 pseudo, TTA + shape + 3D", models=mix("v6", "hn", "pseudo"), tta=True, shape=True,
            z3d=True)]
)

COLS = ["Dice", "IoU", "obj P", "obj R", "obj F1", "detect TP", "detect FN", "detect FP", "detect TN",
        "area rel. error", "volume abs. rel. error", "FP area on slices without zone, um2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v6")
    ap.add_argument("--no_audit", action="store_true")
    args = ap.parse_args()
    out = C.RESULTS / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    cache, table, per_slice = {}, [], []
    for spec in SETS[args.set]:
        rows, chosen = evaluate(spec, cache)
        r = dict(system=spec["name"], **{k: v for k, v in M.summarize(rows).items() if k in COLS})
        r["chosen (fold: thr, grow um)"] = "; ".join(f"{f[-3:]}: {t}, {g:g}" for f, (t, g) in chosen.items())
        if not args.no_audit:
            r.update(audit(spec, chosen))
        table.append(r)
        per_slice.append(rows)
        print(f"{spec['name']:40s} Dice {r['Dice']:.3f}  P/R {r['obj P']:.2f}/{r['obj R']:.2f}  "
              f"det FN {r['detect FN']} FP {r['detect FP']}  {r.get('audit FP slices (no_zone)', '')}  "
              f"{r.get('audit zones found', '')}  [{r['chosen (fold: thr, grow um)']}]", flush=True)
    pd.DataFrame(table).to_csv(out / f"benchmark_{args.set}.csv", index=False)
    pd.concat(per_slice).to_csv(out / f"benchmark_{args.set}_slices.csv", index=False)
    print("saved", out / f"benchmark_{args.set}.csv")


if __name__ == "__main__":
    main()

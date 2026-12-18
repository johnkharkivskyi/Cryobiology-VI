"""Compare dead-zone systems of runs v8 and v9 (annotation v2) on the 4-fold cross-validation, on CPU, from saved
predictions.

Systems: every InstanSeg variant of the given runs (v8: 4 variants, ~40 epochs; v9: variant base trained longer), each
plain (objects >= 10 um2) and + post-processing whose parameters are chosen by nested cross-validation (for each test
fold the setting that is best on the other three folds); optionally the union of several of them (--ensemble: a zone =
pixels marked by any model); the classical baseline (dark spots in live tissue, parameters chosen the same way) and the
final model of run v7 (trained on large dark cores of the old annotation) as a reference. Every stack with normal
staining is scored by the model that did not see it; weakly stained stacks are reported separately.

    python -I dead_zones_instanseg/src/run_benchmark_v8.py --run dead_zones_v8 dead_zones_v9 --classical --old \
        --ensemble v8_base v9_base --chosen union

Run v10 (27.11.2026, 2 more seeds of base per fold -> 4 models per fold): votes of the 4 models (--votes K: a zone =
pixels marked by >= K of the --ensemble models; K = 1 is the union), only the listed systems (--only), own folder:

    python -I dead_zones_instanseg/src/run_benchmark_v8.py --run dead_zones_v8 dead_zones_v9 dead_zones_v10 \
        --only v8_base v9_base v10_base_s7 v10_base_s13 --ensemble v8_base v9_base v10_base_s7 v10_base_s13 \
        --votes 1 2 3 4 --pairs --out dead_zones_instanseg/results/benchmark_v10

Variants without held-out stacks (final models, e.g. final_base of v10) are not systems of the cross-validation.

A system is named by run and variant ("v8_base", "v9_base"; the ensemble - "union"). Inputs:
InstanSeg_training/runs/<run>/{models_only,infer}_<run>.zip, kaggle_upload/cryo6_dead_zones.zip,
kaggle_upload/cryo6_dead_zones_labels_v2.zip. Output: results/benchmark_v8/ (systems.csv, low_dye_stacks.csv,
post_choices.json, chosen.json, cv_predictions_<system>.npz).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK / "notebooks"))
import dz_eval as E  # noqa: E402

COUNT_KEYS = ("tp", "fp", "fn", "precision", "recall", "f1", "accuracy", "dice", "gt_slices", "found_slices",
              "false_slices", "slices")


def row(name, r, extra=None):
    d = {"system": name, **{k: r[k] for k in COUNT_KEYS}}
    d.update(extra or {})
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", default=["dead_zones_v8"])
    ap.add_argument("--classical", action="store_true", help="also the classical baseline (~10 min)")
    ap.add_argument("--old", action="store_true", help="also the final model of run v7 (reference)")
    ap.add_argument("--out", default=str(TASK / "results" / "benchmark_v8"))
    ap.add_argument("--chosen", help="system key <run label>_<variant>, e.g. v9_base, or union (default: best F1 with "
                                     "post-processing)")
    ap.add_argument("--ensemble", nargs="*", default=[],
                    help="system keys united into one more system 'union' (zone = pixels of any model), e.g. v8_base v9_base")
    ap.add_argument("--votes", nargs="*", type=int, default=[],
                    help="instead of the union: systems voteKofN (zone = pixels of >= K of the N --ensemble models)")
    ap.add_argument("--pairs", action="store_true", help="also the union of every pair of --ensemble systems")
    ap.add_argument("--only", nargs="*", default=[], help="evaluate only these single systems (memory)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    up = TASK / "InstanSeg_training" / "kaggle_upload"
    data = E.Data(E.Source(up / "cryo6_dead_zones.zip", "voxel_sizes.csv"),
                  E.Source(up / "cryo6_dead_zones_labels_v2.zip", "slices_v2.csv"))
    good = [s for s in data.stems if data.quality[s[:7]] == "good"]
    low = [s for s in data.stems if data.quality[s[:7]] != "good"]
    grid = E.post_grid()
    rows, choices, low_rows, per_slice = [], {}, [], {}
    systems = {}  # key "v8_base" -> (run, variant, jobs, saved predictions)
    for run in a.run:
        run_dir = TASK / "InstanSeg_training" / "runs" / run
        if not (run_dir / f"models_only_{run}.zip").exists():
            print("no run", run, "- skipped")
            continue
        jobs, status, _ = E.run_jobs(E.Source(run_dir / f"models_only_{run}.zip", "jobs.json"))
        first = sorted(jobs)[0]
        saved = E.SavedPredictions(E.Source(run_dir / f"infer_{run}.zip", f"{first}/{data.stems[0]}.npz"))
        label = run.replace("dead_zones_", "")
        for v in sorted({j["variant"] for j in jobs.values()}):
            if any(not j["holdout"] for j in jobs.values() if j["variant"] == v):
                continue  # final models: no held-out stacks
            if a.only and f"{label}_{v}" not in a.only:
                continue
            systems[f"{label}_{v}"] = (run, v, jobs, saved)
    variants = list(systems)

    def evaluate(key, name, preds):
        sc = E.FastScorer(data, preds, [s for s in good])
        plain = sc.score(E.POST_DEFAULT)
        chosen, nested = E.nested_choice(sc, grid)
        best_all = max(grid, key=lambda c: (np.nan_to_num(sc.score(c)["f1"], nan=-1), -grid.index(c)))
        rows.append(row(name, plain, dict(variant=key, post="none (objects >= 10 um2)")))
        rows.append(row(f"{name} + post", nested, dict(variant=key, post="nested CV")))
        choices[key] = dict(per_fold=chosen, on_all_folds=best_all, on_all_folds_score=sc.score(best_all))
        per_slice[key] = {s: np.asarray(x).astype(np.uint16) for s, x in preds.items()}  # memory: ~0.5 MB per slice
        if all(s in preds for s in low):
            scl = E.FastScorer(data, preds, low)
            for kind, cfg in (("plain", E.POST_DEFAULT), ("post (all folds)", best_all)):
                low_rows.append(row(f"{name} {kind}", scl.score(cfg), dict(variant=key)))
        n_pred = sum(len(k) for s, k in sc.kept(best_all).items())
        choices[key]["zones_on_all_folds_post"] = n_pred
        print(f"{key:8s} zones (post on all folds) {n_pred} | plain F1 {plain['f1']:.3f} (P {plain['precision']:.2f} R {plain['recall']:.2f}) | "
              f"+post nested F1 {nested['f1']:.3f} (P {nested['precision']:.2f} R {nested['recall']:.2f}, Dice "
              f"{nested['dice']:.2f}) | best on all folds {best_all}", flush=True)

    for key in variants:
        run, v, jobs, saved = systems[key]
        assign = E.cv_assignment(jobs, v, data)
        evaluate(key, f"InstanSeg {key.replace('_', ' ', 1)}", {s: saved.get(job, s) for s, job in assign.items()})
    if a.ensemble and a.votes:  # votes of the given systems: a zone = pixels marked by >= k of the models
        parts = [per_slice[k] for k in a.ensemble]
        common = [s for s in parts[0] if all(s in p for p in parts)]
        n = len(parts)
        for k in a.votes:
            key = f"vote{k}of{n}"
            evaluate(key, f"InstanSeg vote >= {k} of " + " + ".join(x.replace("_", " ", 1) for x in a.ensemble),
                     {s: E.keep_big(E.ndi.label(sum((p[s] > 0).astype(np.uint8) for p in parts) >= k)[0].astype(np.int32),
                                    data.px_area(s[:7])) for s in common})
            variants.append(key)
            systems[key] = ("+".join(systems[x][0] for x in a.ensemble), f"vote {k} of " + "+".join(a.ensemble), None, None)
        if a.pairs:
            for i, x in enumerate(a.ensemble):
                for y in a.ensemble[i + 1:]:
                    key = f"union_{x}+{y}"
                    evaluate(key, f"InstanSeg union of {x.replace('_', ' ', 1)} + {y.replace('_', ' ', 1)}",
                             {s: E.keep_big(E.union_labels(per_slice[x][s], per_slice[y][s]), data.px_area(s[:7]))
                              for s in common})
                    variants.append(key)
                    systems[key] = (systems[x][0] + "+" + systems[y][0], f"{x}+{y}", None, None)
    elif a.ensemble:  # union of the given systems: a zone = pixels marked by any of the models
        parts = [per_slice[k] for k in a.ensemble]
        common = [s for s in parts[0] if all(s in p for p in parts)]
        evaluate("union", "InstanSeg union of " + " + ".join(k.replace("_", " ", 1) for k in a.ensemble),
                 {s: E.union_labels(*[p[s] for p in parts]) for s in common})
        variants.append("union")
        systems["union"] = ("+".join(systems[k][0] for k in a.ensemble), "+".join(a.ensemble), None, None)

    if a.classical:
        ks = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
        cl_grid = [dict(k=k, min_area=m) for k in ks for m in (10.0, 20.0, 40.0, 80.0, 160.0)]
        by_k = {}
        for k in ks:
            cache = out / f"classical_k{k}.npz"
            if cache.exists():
                with np.load(cache) as z:
                    by_k[k] = {s: z[s].astype(np.int32) for s in good}
                continue
            cm = E.ClassicalModel(k=k, min_area=10.0)
            by_k[k] = {s: cm.predict(data.channel(s, "green"), data.dx(s[:7])) for s in good}
            np.savez_compressed(cache, **{s: v.astype(np.int16) for s, v in by_k[k].items()})
        scorers = {k: E.FastScorer(data, p, good) for k, p in by_k.items()}

        def score(c, stems=None):
            return scorers[c["k"]].score(dict(min_area=c["min_area"]), stems)

        total, chosen = {}, {}
        for f, ss in E.FOLDS.items():
            other = [s for s in good if s[:7] not in ss]
            best = max(cl_grid, key=lambda c: np.nan_to_num(score(c, other)["f1"], nan=-1))
            chosen[f] = best
            r = score(best, [s for s in good if s[:7] in ss])
            for key in ("tp", "fp", "fn", "ptp", "pfp", "pfn", "slices", "gt_slices", "found_slices", "false_slices"):
                total[key] = total.get(key, 0) + r[key]
        rows.append(row("classical (dark spots in live tissue)", E.summarize_counts(total),
                        dict(variant="classical", post="nested CV: " + json.dumps(chosen))))
        print("classical", {k: round(v, 3) if isinstance(v, float) else v for k, v in E.summarize_counts(total).items()})

    if a.old:  # final model of run v7: trained on large dark cores (old annotation), 2.5 um/px, objects >= 1500 um2
        old_dir = TASK / "results" / "infer" / "dead_zones_v7_final" / "final_base_s42"
        preds = {s: np.load(old_dir / f"{s}.npz")["lab0"].astype(np.int32) for s in good}
        r = E.FastScorer(data, preds, good).score(dict(min_area=0.0))
        rows.append(row("v7 final model (large cores, old annotation)", r, dict(variant="v7_final", post="none")))
        print("v7 final", round(r["f1"], 3), r["tp"], r["fp"], r["fn"])

    df = pd.DataFrame(rows)
    df.to_csv(out / "systems.csv", index=False)
    pd.DataFrame(low_rows).to_csv(out / "low_dye_stacks.csv", index=False)
    (out / "post_choices.json").write_text(json.dumps(choices, indent=2, default=str), encoding="utf-8")
    if variants:  # the chosen system: variant + post-processing per test fold (nested) and on all folds (final)
        post_rows = df[df.post == "nested CV"]
        ch = a.chosen or post_rows.loc[post_rows.f1.idxmax(), "variant"]
        (out / "chosen.json").write_text(json.dumps(dict(
            variant=ch, run=systems[ch][0], model_variant=systems[ch][1], post_per_fold=choices[ch]["per_fold"], post_final=choices[ch]["on_all_folds"],
            nested_cv=post_rows.set_index("variant").loc[ch, list(COUNT_KEYS)].to_dict()), indent=2, default=float),
            encoding="utf-8")
        print("chosen:", ch)
    for v, preds in per_slice.items():  # slice -> labels of every variant (plain), for figures
        np.savez_compressed(out / f"cv_predictions_{v}.npz", **{s: x.astype(np.int16) for s, x in preds.items()})
    print(df[["system", "tp", "fp", "fn", "precision", "recall", "f1", "accuracy", "dice"]].round(3).to_string())


if __name__ == "__main__":
    main()

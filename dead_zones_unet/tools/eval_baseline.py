"""Sanity check of the evaluation harness: re-compute the metrics of the team's InstanSeg systems (runs v8, v9; saved
predictions of the dataset cryo6-dead-zones-models) exactly as the report notebook cryo6-dead-zones-metrics does.
Expected (report, table 6.1): union v8+v9 base + post-processing -> P 0.15, R 0.27, F1 0.20 (0.195), Dice 0.32.

    python tools/eval_baseline.py --data <folder with the Kaggle datasets incl. cryo6-dead-zones-models>
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import evaluate as EV  # noqa: E402
from dzseg import dz_eval as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None, help="CSV with the summary rows")
    a = ap.parse_args()
    root = Path(a.data)
    data = EV.load_data([root])
    good = [s for s in data.stems if data.quality[s[:7]] == "good"]
    raws = {}
    for run in ("v8", "v9"):
        infer = E.SavedPredictions(E.locate(sorted(root.rglob(f"infer_dead_zones_{run}")), f"base_f1/{good[0]}.npz"))
        jobs, _, _ = E.run_jobs(E.locate(sorted(root.rglob(f"models_only_dead_zones_{run}")), "jobs.json"))
        assign = E.cv_assignment(jobs, "base", data)
        raws[f"InstanSeg base {run}"] = {s: infer.get(assign[s], s) for s in good}
    raws["InstanSeg base v8+v9 union"] = {
        s: E.keep_big(E.union_labels(raws["InstanSeg base v8"][s], raws["InstanSeg base v9"][s]), data.px_area(s[:7]))
        for s in good}
    rows = []
    for name, raw in raws.items():
        sc = E.FastScorer(data, raw, good)
        chosen, _ = E.nested_choice(sc, E.post_grid())
        post = {}
        for f, ss in E.FOLDS.items():
            part = {s: raw[s] for s in good if s[:7] in ss}
            post.update(E.postprocess(part, data, chosen[f], {s: sc.tables[s] for s in part}))
        for label, preds in ((name, raw), (name + " + post", post)):
            pairs = [E.scoring_pair(data.labels[s], preds[s]) for s in good]
            tab = E.instance_table(pairs)
            zm = E.zone_metrics(data, preds, good)
            r = tab.iloc[0]
            row = dict(system=label, TP=int(r.TP), FP=int(r.FP), FN=int(r.FN), Precision=r.Precision, Recall=r.Recall,
                       F1=r.F1, Accuracy=r.Accuracy, F1_50_95=float(tab.F1.mean()),
                       F1_at_0_3=EV._f1_at(pairs, 0.3), Dice=zm["Dice (пікселі)"],
                       slices_found=zm["зрізи із зонами: знайдено"], slices_missed=zm["зрізи із зонами: пропущено"],
                       neg_slices_with_fp=zm["зрізи без зон: хибні зони"],
                       zones_model_vs_gt=zm["зон: модель / розмітка"], area_ratio=zm["площа: модель / розмітка"])
            rows.append(row)
            print(EV.fmt_row(row), flush=True)
        print("   chosen post-processing:", json.dumps(chosen), flush=True)
    if a.out:
        EV.results_frame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

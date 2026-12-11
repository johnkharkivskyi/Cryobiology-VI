"""Figures and tables of the preliminary report (report/), from the outputs of tools/task_metrics.py,
tools/annotation_stats.py and tools/bench_infer.py (all in one folder --src). CPU only.

    python tools/report_figures.py --src <folder with *_metrics.json etc.> --data <kdata> --out report
                                   [--single unet_single_s7] [--ens unet_ens16] [--base baseline_instanseg]

Writes <out>/fig/*.png and <out>/tables/*.csv (copies of the inputs the report quotes).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import dz_eval as DE  # noqa: E402
from dzseg import evaluate as EV  # noqa: E402

# light-mode chart palette (fixed slot order) and inks
C_SINGLE, C_ENS, C_BASE = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"single": "U-Net, одна модель", "ens": "U-Net, ансамбль 16 моделей", "base": "InstanSeg (базовая линия)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(src, tag):
    m = json.loads((src / f"{tag}_metrics.json").read_text(encoding="utf-8"))
    return dict(m=m, slices=pd.read_csv(src / f"{tag}_per_slice.csv"), stacks=pd.read_csv(src / f"{tag}_per_stack.csv"),
                bins=pd.read_csv(src / f"{tag}_size_bins.csv"))


def fig_roc(S, E, B, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    for key, d, c in (("single", S, C_SINGLE), ("ens", E, C_ENS)):
        y = d["slices"].gt_zones > 0
        fpr, tpr, _ = roc_curve(y, d["slices"].score)
        auc = d["m"]["slice_classification"]["roc_auc"]
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{NAMES[key]} (AUC {auc:.2f})")
    for key, d, c, mk in (("single", S, C_SINGLE, "o"), ("ens", E, C_ENS, "s"), ("base", B, C_BASE, "D")):
        sc = d["m"]["slice_classification"]
        ax.plot(1 - sc["specificity"], sc["sensitivity"], mk, ms=9, color=c, mec="white", mew=2,
                label=f"рабочая точка: {NAMES[key]} (точность {sc['accuracy']:.2f})")
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="Доля пустых срезов, ошибочно отмеченных (1 − специфичность)",
           ylabel="Доля срезов с зонами, найденных (чувствительность)")
    ax.set_title("Классификация срезов: есть ли некротические зоны")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "fig1_slice_classification_roc.png")
    plt.close(fig)


def fig_volume(S, B, out):
    """Per-stack necrotic volume, model vs annotation: U-Net as expected volume under the probability map, U-Net from
    its masks, InstanSeg from its masks."""
    panels = (("model_soft_volume_um3", "stack_soft_volume_um3", S, C_SINGLE,
               "U-Net, одна модель:\nсумма вероятностей (без порога)"),
              ("model_volume_um3", "stack_volume_um3", S, C_SINGLE, "U-Net, одна модель:\nпо маскам зон"),
              ("model_volume_um3", "stack_volume_um3", B, C_BASE, "InstanSeg (базовая линия):\nпо маскам зон"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    lo, hi = 2, 500
    for ax, (col, key, d, c, title) in zip(axs, panels):
        st = d["stacks"]
        x, y = st.gt_volume_um3.to_numpy() / 1e3, st[col].to_numpy() / 1e3
        zero = y < lo
        ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color=GRID, alpha=0.7, lw=0,
                        label="расхождение не больше 2 раз")
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, ls="--")
        ax.plot(x[~zero], y[~zero], "o", ms=8, color=c, mec="white", mew=1.5)
        if zero.any():
            ax.plot(x[zero], np.full(zero.sum(), lo * 1.12), "o", ms=8, mfc="white", mec=c, mew=1.5,
                    label=f"модель не нашла зон ({zero.sum()} стек)")
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=8)
        a = d["m"][key]
        ax.set_title(title, fontsize=10)
        ax.text(0.03, 0.97, f"Пирсон r = {a['pearson_r']:.2f}, Спирмен ρ = {a['spearman_rho']:.2f}\n"
                            f"сумма по 20 стекам: {a['ratio_total']:.2f} от разметки\n"
                            f"медианная отн. ошибка: {a['median_abs_rel_error'] * 100:.0f}%\n"
                            f"стеков в пределах 2 раз: {a['within_2x'] * 20:.0f} из 20",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="Объём по разметке, 10³ мкм³")
    axs[0].set_ylabel("Объём по модели, 10³ мкм³")
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Объём некротических зон в каждом из 20 стеков (Кавальери: шаг по z × сумма площадей)", x=0.06,
                 ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig2_volume_per_stack.png")
    plt.close(fig)


def fig_size(S, E, B, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    bins = S["bins"]
    lab = [f"{b}\n(n = {n})" for b, n in zip(bins.size_bin.str.replace(">=", "≥ "), bins.zones)]
    x = np.arange(len(bins))
    w = 0.26
    for ax, col, title in ((axs[0], "found_iou01", "Зона найдена (перекрытие IoU ≥ 0.1)"),
                           (axs[1], "recall_iou05", "Контур совпал (IoU ≥ 0.5, метрика команды)")):
        for i, (key, d, c) in enumerate((("single", S, C_SINGLE), ("ens", E, C_ENS), ("base", B, C_BASE))):
            ax.bar(x + (i - 1) * w, d["bins"][col], w - 0.03, color=c, label=NAMES[key])
        ax.set_xticks(x, lab, fontsize=8.5)
        ax.set_title(title)
        ax.set_xlabel("Площадь размеченной зоны, мкм²")
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Доля размеченных зон")
    axs[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_recall_by_zone_size.png")
    plt.close(fig)


def fig_boundary(sens, out):
    keys = [("iou_dilate1", "контур шире на 1 px"), ("iou_shift1", "сдвиг на 1 px"), ("iou_erode1", "контур уже на 1 px"),
            ("iou_shift2", "сдвиг на 2 px"), ("iou_dilate2", "контур шире на 2 px"), ("iou_erode2", "контур уже на 2 px")]
    v = [sens[k]["share_below_0_5"] for k, _ in keys]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(keys))[::-1]
    ax.barh(y, v, 0.6, color=C_SINGLE)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.01, yi, f"{vi * 100:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [t for _, t in keys])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Доля размеченных зон, у которых IoU с собственной копией < 0.5")
    ax.grid(axis="y", visible=False)
    ax.set_title("Чувствительность критерия IoU ≥ 0.5 к контуру: зона против самой себя")
    fig.savefig(out / "fig4_boundary_sensitivity.png")
    plt.close(fig)


def outline(mask):
    m = mask.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    return (cv2.dilate(m, k) - cv2.erode(m, k)) > 0


def fig_examples(data, S, labels, out):
    """Four whole slices: GT contour yellow, model contour magenta. Picked by rule, not by hand: the slice with zones
    at the 90th, 50th and 10th percentile of per-slice zone Dice (among slices with >= 2 zones), and the empty slice
    with the largest false area."""
    sl = S["slices"].copy()
    dice = []
    for s in sl.slice:
        g, p = data.labels[s] > 0, labels[s] > 0
        dice.append(2 * (g & p).sum() / max(1, g.sum() + p.sum()))
    sl["dice"] = dice
    pos = sl[(sl.gt_zones >= 2)].sort_values("dice").reset_index(drop=True)
    pick = [(pos.iloc[int(q * (len(pos) - 1))].slice, t) for q, t in ((0.9, "хороший случай (90-й перцентиль)"),
                                                                       (0.5, "типичный случай (медиана)"),
                                                                       (0.1, "плохой случай (10-й перцентиль)"))]
    neg = sl[(sl.gt_zones == 0) & (sl.model_area_um2 > 0)].sort_values("model_area_um2")
    if len(neg):
        pick.append((neg.iloc[-1].slice, "пустой срез с ложной зоной (худший)"))
    fig, axs = plt.subplots(1, len(pick), figsize=(4 * len(pick), 4.5))
    for ax, (s, t) in zip(np.atleast_1d(axs), pick):
        img = np.array(data.composite(s), np.uint8, copy=True)
        img[outline(data.labels[s] > 0)] = (255, 230, 0)
        img[outline(labels[s] > 0)] = (255, 0, 255)
        ax.imshow(img)
        ax.set_title(f"{t}\n{s}", fontsize=9, fontweight="normal")
        ax.axis("off")
    fig.text(0.01, -0.02, "Жёлтый контур: разметка аннотатора. Пурпурный: предсказание модели (кросс-валидация: "
                          "модель не видела этот стек при обучении).", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "fig5_examples.png")
    plt.close(fig)
    return pick


def instance_per_stack(data, labels, tag, out, n_boot=2000, seed=0):
    """Team's instance metric (IoU >= 0.5) per stack and per annotator from the scored labels, plus a 95% bootstrap
    interval over stacks for the pooled F1 and for the slice-classification accuracy."""
    rows = []
    for st in sorted({s[:7] for s in labels}):
        ss = [s for s in data.stack_stems(st) if s in labels]
        r = DE.instance_table([DE.scoring_pair(data.labels[s], labels[s]) for s in ss], thresholds=[0.5]).iloc[0]
        pos = [data.labels[s].max() > 0 for s in ss]
        hit = [labels[s].max() > 0 for s in ss]
        rows.append(dict(stack=st, annotator=data.annotator[st], slices=len(ss), gt_zones=int(r.TP + r.FN),
                         model_zones=int(r.TP + r.FP), TP=int(r.TP), FP=int(r.FP), FN=int(r.FN),
                         slices_correct=int(sum(a == b for a, b in zip(pos, hit)))))
    st = pd.DataFrame(rows)
    st["F1"] = 2 * st.TP / (2 * st.TP + st.FP + st.FN)
    ann = st.groupby("annotator")[["slices", "gt_zones", "model_zones", "TP", "FP", "FN", "slices_correct"]].sum()
    ann["Precision"], ann["Recall"] = ann.TP / (ann.TP + ann.FP), ann.TP / (ann.TP + ann.FN)
    ann["F1"] = 2 * ann.TP / (2 * ann.TP + ann.FP + ann.FN)
    ann["slice_accuracy"] = ann.slices_correct / ann.slices
    rng = np.random.default_rng(seed)
    f1s, accs = [], []
    for _ in range(n_boot):
        b = st.iloc[rng.integers(0, len(st), len(st))]
        f1s.append(2 * b.TP.sum() / (2 * b.TP.sum() + b.FP.sum() + b.FN.sum()))
        accs.append(b.slices_correct.sum() / b.slices.sum())
    ci = dict(F1=float(2 * st.TP.sum() / (2 * st.TP.sum() + st.FP.sum() + st.FN.sum())),
              F1_ci95=[float(v) for v in np.percentile(f1s, [2.5, 97.5])],
              slice_accuracy=float(st.slices_correct.sum() / st.slices.sum()),
              slice_accuracy_ci95=[float(v) for v in np.percentile(accs, [2.5, 97.5])])
    st.to_csv(out / f"{tag}_instance_per_stack.csv", index=False)
    ann.reset_index().to_csv(out / f"{tag}_instance_per_annotator.csv", index=False)
    (out / f"{tag}_bootstrap.json").write_text(json.dumps(ci, indent=1), encoding="utf-8")
    return st, ann, ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", default="unet_single_s7")
    ap.add_argument("--ens", default="unet_ens16")
    ap.add_argument("--base", default="baseline_instanseg")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    S, E, B = load(src, a.single), load(src, a.ens), load(src, a.base)
    sens = json.loads((src / "boundary_sensitivity.json").read_text(encoding="utf-8"))
    fig_roc(S, E, B, out / "fig")
    fig_volume(S, B, out / "fig")
    fig_size(S, E, B, out / "fig")
    fig_boundary(sens, out / "fig")
    data = EV.load_data([Path(a.data)])
    labels = dict(np.load(src / f"{a.single}_labels.npz"))
    print("examples:", fig_examples(data, S, labels, out / "fig"))
    for tag in (a.single, a.ens, a.base):
        _, ann, ci = instance_per_stack(data, dict(np.load(src / f"{tag}_labels.npz")), tag, out / "tables")
        print(tag, json.dumps(ci))
        print(ann.round(3).to_string())
    for f in [f"{t}_{k}" for t in (a.single, a.ens, a.base) for k in ("metrics.json", "per_stack.csv", "size_bins.csv")] + \
             ["annotation_per_annotator.csv", "boundary_sensitivity.json", "bench_gpu_total.csv", "bench_cpu_total.csv"]:
        if (src / f).exists():
            shutil.copy(src / f, out / "tables" / f)


if __name__ == "__main__":
    main()

"""Figures and tables for section 5 of the team's explanatory note (Ukrainian): one U-Net against one InstanSeg model.

Same data as tools/report_figures.py (outputs of tools/task_metrics.py and tools/annotation_stats.py in one folder
--src), but Ukrainian labels, decimal commas, panel letters instead of titles (the captions are in the note), and no
ensemble. The InstanSeg system is one model per fold: run v8 + post-processing
(task_metrics.py --baseline --baseline-runs v8 --name baseline_instanseg_v8).

    python tools/note_figures.py --src <folder> --data <kdata> --out report/note_uk
                                 [--single unet_single_s7] [--base baseline_instanseg_v8]

Writes <out>/fig/fig5_*.png and <out>/tables/*.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

import report_figures as RF  # noqa: E402  (palette, rcParams, loaders, helpers)
from dzseg import evaluate as EV  # noqa: E402

C_UNET, C_BASE = RF.C_SINGLE, RF.C_BASE
INK, INK2, GRID, AXIS = RF.INK, RF.INK2, RF.GRID, RF.AXIS
NAME = {"unet": "U-Net", "base": "InstanSeg"}
LETTERS = "абвгде"
plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 11})


def num(v, d=2):
    """Decimal comma, as in the note."""
    return f"{v:.{d}f}".replace(".", ",")


COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def fig_examples(data, S, labels, out):
    """Four whole slices picked by rule (as report_figures.fig_examples): slices with >= 2 zones at the 90th, 50th and
    10th percentile of per-slice Dice, and the empty slice with the largest false area. Yellow: annotation; magenta:
    U-Net (cross-validation)."""
    sl = S["slices"].copy()
    sl["dice"] = [2 * ((data.labels[s] > 0) & (labels[s] > 0)).sum() /
                  max(1, (data.labels[s] > 0).sum() + (labels[s] > 0).sum()) for s in sl.slice]
    pos = sl[sl.gt_zones >= 2].sort_values("dice").reset_index(drop=True)
    pick = [pos.iloc[int(q * (len(pos) - 1))].slice for q in (0.9, 0.5, 0.1)]
    neg = sl[(sl.gt_zones == 0) & (sl.model_area_um2 > 0)].sort_values("model_area_um2")
    if len(neg):
        pick.append(neg.iloc[-1].slice)
    fig, axs = plt.subplots(1, len(pick), figsize=(4 * len(pick), 4.4))
    for ax, s, letter in zip(np.atleast_1d(axs), pick, LETTERS):
        img = np.array(data.composite(s), np.uint8, copy=True)
        img[RF.outline(data.labels[s] > 0)] = (255, 230, 0)
        img[RF.outline(labels[s] > 0)] = (255, 0, 255)
        ax.imshow(img)
        ax.axis("off")
        ax.text(0.5, -0.04, letter, transform=ax.transAxes, ha="center", va="top", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig5_2_examples.png", dpi=200)
    plt.close(fig)
    rows = []
    for s in pick:
        r = sl[sl.slice == s].iloc[0]
        rows.append(dict(slice=s, gt_zones=int(r.gt_zones), dice=round(float(r.dice), 3),
                         model_area_um2=round(float(r.model_area_um2), 1)))
    return rows


def fig_roc(U, B, out):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    y = U["slices"].gt_zones > 0
    fpr, tpr, _ = roc_curve(y, U["slices"].score)
    auc = U["m"]["slice_classification"]["roc_auc"]
    ax.plot(fpr, tpr, color=C_UNET, lw=2, label=f"U-Net, ROC-крива (AUC = {num(auc)})")
    for key, d, c, mk in (("unet", U, C_UNET, "o"), ("base", B, C_BASE, "D")):
        sc = d["m"]["slice_classification"]
        ax.plot(1 - sc["specificity"], sc["sensitivity"], mk, ms=9, color=c, mec="white", mew=2,
                label=f"{NAME[key]}, робоча точка (Accuracy {num(sc['accuracy'])})")
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01),
           xlabel="Частка зрізів без зон, хибно позначених (1 − Specificity)",
           ylabel="Частка зрізів із зонами, знайдених (Sensitivity)")
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(out / "fig5_3_slice_roc.png", dpi=200)
    plt.close(fig)


def fig_volume(U, B, out):
    panels = (("model_soft_volume_um3", "stack_soft_volume_um3", U, C_UNET),
              ("model_volume_um3", "stack_volume_um3", U, C_UNET),
              ("model_volume_um3", "stack_volume_um3", B, C_BASE))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    lo, hi = 2, 500
    ticks = [2, 5, 10, 20, 50, 100, 200, 500]
    for ax, (col, key, d, c), letter in zip(axs, panels, LETTERS):
        st = d["stacks"]
        x, yv = st.gt_volume_um3.to_numpy() / 1e3, st[col].to_numpy() / 1e3
        zero = yv < lo
        ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color=GRID, alpha=0.7, lw=0,
                        label="розбіжність не більше ніж у 2 рази")
        ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, ls="--", label="збіг із розміткою")
        ax.plot(x[~zero], yv[~zero], "o", ms=8, color=c, mec="white", mew=1.5)
        if zero.any():
            ax.plot(x[zero], np.full(zero.sum(), lo * 1.12), "o", ms=8, mfc="white", mec=c, mew=1.5,
                    label="об’єм менший за 2·10³ мкм³ (на нижній межі)")
            ax.legend(loc="lower right", fontsize=8)
        a = d["m"][key]
        ax.text(0.03, 0.97, f"r = {num(a['pearson_r'])},  ρ = {num(a['spearman_rho'])}\n"
                            f"сума по 20 стеках: {num(a['ratio_total'])} від розмітки\n"
                            f"стеків у межах 2 разів: {a['within_2x'] * 20:.0f} із 20",
                transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="Об’єм за розміткою, 10³ мкм³")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(COMMA)
        ax.text(0.5, -0.2, letter, transform=ax.transAxes, ha="center", va="top", fontsize=12, color=INK)
    axs[0].set_ylabel("Об’єм за моделлю, 10³ мкм³")
    axs[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig5_4_volume_per_stack.png", dpi=200)
    plt.close(fig)


def fig_size(U, B, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    bins = U["bins"]
    lab = [f"{b}\n(n = {n})" for b, n in zip(bins.size_bin.str.replace(">=", "≥ ").str.replace("-", "–"), bins.zones)]
    x = np.arange(len(bins))
    w = 0.38
    for ax, col, letter in ((axs[0], "found_iou01", "а"), (axs[1], "recall_iou05", "б")):
        for i, (key, d, c) in enumerate((("unet", U, C_UNET), ("base", B, C_BASE))):
            ax.bar(x + (i - 0.5) * w, d["bins"][col], w - 0.04, color=c, label=NAME[key])
        ax.set_xticks(x, lab, fontsize=8.5)
        ax.set_xlabel("Площа зони за розміткою, мкм²")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(COMMA)
        ax.grid(axis="x", visible=False)
        ax.text(0.5, -0.3, letter, transform=ax.transAxes, ha="center", va="top", fontsize=12, color=INK)
    axs[0].set_ylabel("Частка зон розмітки")
    axs[0].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "fig5_6_recall_by_zone_size.png", dpi=200)
    plt.close(fig)


def fig_boundary(sens, out):
    keys = [("iou_dilate1", "контур ширший на 1 піксель"), ("iou_shift1", "зсув на 1 піксель"),
            ("iou_erode1", "контур вужчий на 1 піксель"), ("iou_shift2", "зсув на 2 пікселі"),
            ("iou_dilate2", "контур ширший на 2 пікселі"), ("iou_erode2", "контур вужчий на 2 пікселі")]
    v = [sens[k]["share_below_0_5"] for k, _ in keys]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(keys))[::-1]
    ax.barh(y, v, 0.6, color=C_UNET)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.01, yi, f"{vi * 100:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [t for _, t in keys])
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Частка зон розмітки, для яких IoU зі зміненою копією < 0,5")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig5_5_boundary_sensitivity.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", default="unet_single_s7")
    ap.add_argument("--base", default="baseline_instanseg_v8")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    U, B = RF.load(src, a.single), RF.load(src, a.base)
    fig_roc(U, B, out / "fig")
    fig_volume(U, B, out / "fig")
    fig_size(U, B, out / "fig")
    fig_boundary(json.loads((src / "boundary_sensitivity.json").read_text(encoding="utf-8")), out / "fig")
    data = EV.load_data([Path(a.data)])
    picks = fig_examples(data, U, dict(np.load(src / f"{a.single}_labels.npz")), out / "fig")
    (out / "tables" / "fig5_2_examples.json").write_text(json.dumps(picks, indent=1), encoding="utf-8")
    print("examples:", picks)
    for tag in (a.single, a.base):
        _, ann, ci = RF.instance_per_stack(data, dict(np.load(src / f"{tag}_labels.npz")), tag, out / "tables")
        print(tag, json.dumps(ci))
        print(ann.round(3).to_string())
        for k in ("metrics.json", "per_stack.csv", "size_bins.csv"):
            shutil.copy(src / f"{tag}_{k}", out / "tables" / f"{tag}_{k}")
    for f in ("annotation_per_annotator.csv", "boundary_sensitivity.json", "bench_gpu_total.csv", "bench_cpu_total.csv"):
        if (src / f).exists():
            shutil.copy(src / f, out / "tables" / f)


if __name__ == "__main__":
    main()

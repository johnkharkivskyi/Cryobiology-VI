"""Diagnostic statistics for an existing cell-profile areas CSV.

Segmentation and CSV creation belong to get_cell_size.py. This module only
analyzes an existing CSV, so running it cannot accidentally segment a stack
for a second time.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def profile_stats(areas: np.ndarray) -> tuple[float, float, float]:
    """Return descriptive mean, median, and CV for observed 2D profiles."""
    diameters = 2 * np.sqrt(np.asarray(areas, dtype=float) / np.pi)
    return (
        float(diameters.mean()),
        float(np.median(diameters)),
        float(diameters.std(ddof=1) / diameters.mean()),
    )


def kde_window(x, k=1.5):
    from scipy import stats
    if len(x) < 2 or np.ptp(x) == 0:
        return x
    g = np.linspace(np.percentile(x, 0.5), np.percentile(x, 99.5), 1000)
    try:
        mode = g[np.argmax(stats.gaussian_kde(x)(g))]
    except (ValueError, np.linalg.LinAlgError):
        return x
    sig = 1.4826 * np.median(np.abs(x - mode))
    if sig == 0:
        return x
    return x[(x >= mode - k * sig) & (x <= mode + k * sig)]


def report(df, n_boot=1000, seed=0):
    x = df["area_um2"].to_numpy()
    if len(x) < 2:
        raise ValueError("Для статистичного оцінювання потрібно щонайменше два виявлені об'єкти.")
    sets = {
        "all profiles": x,
        "5-95% trimmed": x[
            (x >= np.percentile(x, 5)) & (x <= np.percentile(x, 95))
        ],
        "mode window +/-1.5 MAD": kde_window(x, 1.5),
        "mode window +/-2.5 MAD": kde_window(x, 2.5),
    }
    rng = np.random.default_rng(seed)
    print(
        f"{'profile subset':28s}{'n':>7s}{'mean D2D':>12s}"
        f"{'median D2D':>12s}{'CV D2D':>10s}   95% CI mean D2D"
    )
    for name, a in sets.items():
        if len(a) < 2:
            continue
        mean_d, median_d, cvd = profile_stats(a)
        b = [
            profile_stats(rng.choice(a, len(a), replace=True))[0]
            for _ in range(n_boot)
        ]
        lo, hi = np.percentile(b, [2.5, 97.5])
        print(
            f"{name:28s}{len(a):7d}{mean_d:12.2f}{median_d:12.2f}"
            f"{cvd:10.3f}   [{lo:.2f}; {hi:.2f}]"
        )
    print(
        "\nThese are descriptive statistics of 2D profiles only. "
        "They are not estimates of 3D cell-size CV or cell-count uncertainty."
    )


def report_csv(csv_path: Path) -> None:
    """Load an existing areas CSV and print diagnostic distribution statistics."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Areas CSV not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    if "area_um2" not in frame.columns:
        raise ValueError(f"{csv_path} must contain an 'area_um2' column.")
    areas = pd.to_numeric(frame["area_um2"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(areas).all() or np.any(areas <= 0):
        raise ValueError(f"{csv_path} contains invalid profile areas.")
    report(pd.DataFrame({"area_um2": areas}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from-csv",
        type=Path,
        required=True,
        help="Existing cell_areas_zst_<id>.csv created by get_cell_size.py.",
    )
    a = ap.parse_args(argv)
    report_csv(a.from_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Inference speed of one model vs an ensemble: seconds per slice for each pixel size of the data (the model input is
the slice resampled to the model pixel, so coarse stacks are upsampled and cost more), and the time for all 402 slices.

    python tools/bench_infer.py --data <kdata> --models <dir or .pt> [...] --single <one .pt> [--device cuda]
                                [--tta 1 8] [--ens-tta 4] [--per-dx 3] [--out bench.csv]

Times are measured after a warm-up, with torch.cuda.synchronize on GPU. The ensemble time on CPU is not measured
(it would take long): it is estimated as n_models x the single-model time at the same TTA.
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import data as D  # noqa: E402
from dzseg import infer as I  # noqa: E402


def timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--single", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tta", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--ens-tta", type=int, default=4)
    ap.add_argument("--per-dx", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = a.device
    data = D.Data(D.find_root([a.data], "images/zst_001_001.tif"))
    per_dx = Counter(round(data.dx(s), 3) for s in data.stems)
    single = I.load_model(a.single, dev)
    paths = sorted(p for m in a.models for p in (Path(m).rglob("*.pt") if Path(m).is_dir() else [Path(m)]))
    ens = [I.load_model(p, dev) for p in paths] if (paths and dev == "cuda") else []
    name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    rows = []
    with torch.no_grad():
        for dx in sorted(per_dx):
            sample = [s for s in data.stems if round(data.dx(s), 3) == dx][:: max(1, per_dx[dx] // a.per_dx)][: a.per_dx]
            net, cfg = single
            I.predict_prob(net, data.input(sample[0], cfg["inputs"]), dx, cfg, 1, dev)  # warm-up
            for tta in a.tta:
                t = [timed(lambda s=s: I.predict_prob(net, data.input(s, cfg["inputs"]), dx, cfg, tta, dev), dev)
                     for s in sample]
                rows.append(dict(device=name, setup=f"1 model, TTA {tta}", dx_um=dx, slices_in_data=per_dx[dx],
                                 s_per_slice=sum(t) / len(t)))
            if ens:
                def run_ens(s):
                    for n, c in ens:
                        I.predict_prob(n, data.input(s, c["inputs"]), dx, c, a.ens_tta, dev)
                t = [timed(lambda s=s: run_ens(s), dev) for s in sample]
                rows.append(dict(device=name, setup=f"{len(ens)} models, TTA {a.ens_tta}", dx_um=dx,
                                 slices_in_data=per_dx[dx], s_per_slice=sum(t) / len(t)))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    if dev == "cpu" and paths:
        est = df[df.setup == f"1 model, TTA {a.ens_tta}"].copy() if f"1 model, TTA {a.ens_tta}" in set(df.setup) else \
            df[df.setup == f"1 model, TTA {a.tta[0]}"].assign(s_per_slice=lambda d: d.s_per_slice * a.ens_tta / a.tta[0])
        est = est.assign(setup=f"{len(paths)} models, TTA {a.ens_tta} (estimate)", s_per_slice=est.s_per_slice * len(paths))
        df = pd.concat([df, est], ignore_index=True)
    df["s_all_slices_of_this_dx"] = df.s_per_slice * df.slices_in_data
    total = df.groupby(["device", "setup"]).s_all_slices_of_this_dx.sum().rename("minutes_for_402_slices") / 60
    print(df.round(3).to_string(index=False))
    print(total.round(1).to_string())
    if a.out:
        df.to_csv(a.out, index=False)
        total.reset_index().to_csv(Path(a.out).with_name(Path(a.out).stem + "_total.csv"), index=False)


if __name__ == "__main__":
    main()

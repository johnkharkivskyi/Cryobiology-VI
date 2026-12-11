"""Re-predict the cross-validation test slices of trained jobs with another inference setting (e.g. without TTA), to
see how much quality a cheaper inference costs. Each job's model.pt predicts the test stacks of its own fold, so the
result stays cross-validated; it is saved next to the job's other maps as probs_<set>.npz and can be scored with
tools/eval_run.py --which <set>.

    python tools/predict_cv.py --data <kdata> --runs <run> --systems sysA[,sysB] --tta 1 --set test_tta1 [--device cuda]
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import data as D  # noqa: E402
from dzseg import evaluate as EV  # noqa: E402
from dzseg import infer as I  # noqa: E402
from dzseg import report as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--set", required=True, help="name of the new prediction set, e.g. test_tta1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    systems = a.systems.split(",")
    data = D.Data(D.find_root([a.data], "images/zst_001_001.tif"), D.find_root([a.data], "slices_v2.csv"))
    dirs = [d for r in a.runs for d in EV.job_dirs(r) if R.system_of(d) in systems or d.name.split("__")[0] in systems]
    assert dirs, "no jobs"
    for d in dirs:
        net, cfg = I.load_model(d / "model.pt", a.device)
        stems = [s for st in D.splits(cfg["fold"], False, False, data)["test"] for s in data.by_stack[st]]
        t0 = time.time()
        with torch.no_grad():
            probs = I.predict_stems(net, data, stems, cfg, tta=a.tta, device=a.device)
        I.save_probs(d / f"probs_{a.set}.npz", probs)
        print(f"{d.name}: {len(stems)} slices, TTA {a.tta}, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()

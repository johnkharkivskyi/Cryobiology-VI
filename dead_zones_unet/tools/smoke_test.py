"""Local smoke test (the only kind of training allowed locally): tiny jobs end-to-end through the same code path as
on Kaggle (run_all -> python -m dzseg.train -> validation -> probability maps -> files), then the evaluation code on
the produced maps. Takes ~1-2 min on a laptop GPU (or CPU).

    python tools/smoke_test.py --data <folder with cryo6_dead_zones and labels v2> --work <scratch folder>
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dzseg import data as D  # noqa: E402
from dzseg import infer as I  # noqa: E402
from dzseg.run import run_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that contains the two Kaggle datasets (any depth)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--inputs", default="composite", help="comma-separated input tokens, e.g. green,grey,green@-1")
    ap.add_argument("--px", type=float, default=1.0)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--loss", default="bce_dice")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON",
                    help="any other job key, value parsed as JSON (plain string if not JSON), e.g. inst_w=0.5")
    a = ap.parse_args()
    data_dir = D.find_root([a.data], "images/zst_001_001.tif")
    labels_dir = D.find_root([a.data], "slices_v2.csv")
    work = Path(a.work)
    out = work / "out"
    base = dict(data_dir=str(data_dir), labels_dir=str(labels_dir), out_dir=str(out), encoder=a.encoder,
                inputs=a.inputs.split(","), px=a.px, loss=a.loss, epochs=2, steps=3, batch=2, crop=256,
                max_slices=6, min_epochs=1, predict={"test": 2, "low_dye": 1}, save_ckpt=True, smoke=True)
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            base[k] = json.loads(v)
        except json.JSONDecodeError:
            base[k] = v
    jobs =[dict(base, name="smoke_f1", fold="f1"), dict(base, name="smoke_final", fold="all", use_val=False,
                                                         predict={"all": 1})]
    status = run_all(jobs, ROOT, work, jobs_per_gpu=1, poll=5)
    bad = {k: v for k, v in status.items() if not v.get("ok")}
    assert not bad, f"failed jobs: {json.dumps(bad, indent=2)}"
    probs = I.load_probs(out / "smoke_f1" / "probs_test.npz")
    assert probs and all(p.shape == (512, 512) and p.dtype.name == "uint8" for p in probs.values())
    net, cfg = I.load_model(out / "smoke_f1" / "model.pt")
    print("smoke test OK:", {k: (v.get("epochs"), v.get("predictions")) for k, v in status.items()},
          "| reloaded model inputs:", cfg["inputs"])


if __name__ == "__main__":
    main()

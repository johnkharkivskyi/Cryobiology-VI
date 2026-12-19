"""All repository checks in one command; CI runs the same script.

    python scripts/check.py                 # lint, hygiene, tests
    python scripts/check.py lint hygiene    # only some of them

Steps:
  lint     ruff with ruff.toml (syntax errors and undefined names); needs `pip install -r requirements-dev.txt`
  hygiene  files in the git index: nothing over 10 MB except the two pipeline models, no microscopy data,
           no credential files
  tests    the unit tests of Spheroids_processing (under a minute, no data, no GPU); needs its requirements.txt
"""
import argparse
import fnmatch
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_CI = os.environ.get("GITHUB_ACTIONS") == "true"

MAX_MB = 10
ALLOWED_LARGE = {
    "Spheroids_processing/models/dead_zones_unet.pt",
    "Spheroids_processing/models/dead_zones_instanseg.pth",
}
FORBIDDEN = ["*.lsm", "*.czi", "Spheroids.zip", "kaggle.json", "access_token*", ".env", "*-sa.json"]


def annotate(title, text, lines=40):
    """In GitHub Actions: an error annotation with the last `lines` lines of `text`. The public API shows
    annotations to anyone, while the job log needs admin rights on the repository."""
    if not IN_CI:
        return
    tail = "\n".join(text.rstrip().splitlines()[-lines:])
    msg = tail.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::error title={title}::{msg}", flush=True)


def run(cmd, title, cwd=ROOT):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    if not IN_CI:
        return subprocess.run(cmd, cwd=cwd).returncode == 0
    res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    print(res.stdout, end="", flush=True)
    if res.returncode != 0:
        annotate(title, res.stdout)
    return res.returncode == 0


def lint():
    if importlib.util.find_spec("ruff") is None:
        print("ruff is not installed: python -m pip install -r requirements-dev.txt")
        return False
    return run([sys.executable, "-m", "ruff", "check", "."], "check.py lint")


def hygiene():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        print("not a git checkout (or git is missing): hygiene skipped")
        return True
    problems = []
    for rel in filter(None, out.decode("utf-8").split("\0")):
        path = ROOT / rel
        name = path.name
        if any(fnmatch.fnmatch(name, pat) for pat in FORBIDDEN):
            problems.append(f"{rel}: data or credentials must not be committed")
        elif path.is_file() and rel not in ALLOWED_LARGE and path.stat().st_size > MAX_MB * 2**20:
            problems.append(f"{rel}: {path.stat().st_size / 2**20:.1f} MB > {MAX_MB} MB (keep large files on Kaggle)")
    for p in problems:
        print("  " + p)
    print(f"{len(problems)} problem(s) in the git index")
    if problems:
        annotate("check.py hygiene", "\n".join(problems))
    return not problems


def tests():
    return run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], "check.py tests",
               cwd=ROOT / "Spheroids_processing")


STEPS = {"lint": lint, "hygiene": hygiene, "tests": tests}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", metavar="step", help=f"any of {', '.join(STEPS)} (default: all)")
    steps = ap.parse_args().steps or list(STEPS)
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        ap.error(f"unknown step(s) {', '.join(unknown)}; choose from {', '.join(STEPS)}")
    results = {}
    for name in steps:
        print(f"\n=== {name}", flush=True)
        t = time.time()
        results[name] = (STEPS[name](), time.time() - t)
    print("\n=== summary")
    for name, (ok, sec) in results.items():
        print(f"  {name:8s} {'OK' if ok else 'FAILED'}  ({sec:.0f} s)")
    sys.exit(0 if all(ok for ok, _ in results.values()) else 1)


if __name__ == "__main__":
    main()

"""Run a list of training jobs in parallel: `jobs_per_gpu` processes per GPU (one process per job, its own log).

Used by the Kaggle notebooks (2 x T4 -> 4 lanes) and by the local smoke test. Every job is `python -m dzseg.train`.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _last_line(path):
    try:
        lines = [l for l in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if "] ep " in l]
        return lines[-1].strip() if lines else "(starting)"
    except FileNotFoundError:
        return "(no log yet)"


def run_all(jobs, code_dir, work_dir, jobs_per_gpu=2, poll=60, threads=None, hard_cap_min=None):
    """jobs: list of job dicts (see train.DEFAULTS); code_dir: folder that holds the dzseg package; work_dir: job
    specs and logs go to <work_dir>/jobs. Returns {name: status}."""
    import torch
    work = Path(code_dir)
    jdir = Path(work_dir) / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    lanes = [d for d in range(n_gpu) for _ in range(jobs_per_gpu)][:max(1, len(jobs))] or [None]
    threads = threads or max(1, (os.cpu_count() or 2) // len(lanes))
    print(f"{len(jobs)} jobs on {len(lanes)} lanes ({n_gpu} GPU) | {threads} CPU threads per job", flush=True)
    queue, running, t0 = list(jobs), {}, time.time()
    while queue or running:
        for li, dev in enumerate(lanes):
            if li not in running and queue:
                job = queue.pop(0)
                spec = jdir / f"{job['name']}.json"
                spec.write_text(json.dumps(job, indent=2), encoding="utf-8")
                env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                           PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="" if dev is None else str(dev))
                logf = open(jdir / f"{job['name']}.log", "w", encoding="utf-8")
                proc = subprocess.Popen([sys.executable, "-m", "dzseg.train", str(spec)], cwd=work, env=env,
                                        stdout=logf, stderr=subprocess.STDOUT)
                running[li] = (job, proc, logf, time.time())
                print(f"[{time.time() - t0:6.0f}s] start {job['name']} on {'cpu' if dev is None else f'GPU{dev}'}",
                      flush=True)
        time.sleep(poll)
        for li in list(running):
            job, proc, logf, ts = running[li]
            st = Path(job["out_dir"]) / job["name"] / "status.json"
            if proc.poll() is None and st.exists() and time.time() - st.stat().st_mtime > 120:
                proc.kill()  # finished but hanging on exit
            if proc.poll() is None and hard_cap_min and time.time() - ts > hard_cap_min * 60:
                proc.kill()
                print(f"!!! {job['name']} killed after {hard_cap_min} min", flush=True)
            if proc.poll() is not None:
                proc.wait()
                logf.close()
                del running[li]
                s = json.loads(st.read_text()) if st.exists() else {"ok": False, "error": f"exit {proc.returncode}"}
                print(f"[{time.time() - t0:6.0f}s] done  {job['name']}: {json.dumps(s)}", flush=True)
                if not s.get("ok"):
                    print("".join((jdir / f"{job['name']}.log").read_text(encoding="utf-8", errors="replace")
                                  .splitlines(True)[-40:]), flush=True)
        if running:
            print(f"[{time.time() - t0:6.0f}s] " + " || ".join(_last_line(jdir / f"{j['name']}.log")
                                                               for j, *_ in running.values()), flush=True)
    status = {}
    for job in jobs:
        st = Path(job["out_dir"]) / job["name"] / "status.json"
        status[job["name"]] = json.loads(st.read_text()) if st.exists() else {"ok": False}
        log = jdir / f"{job['name']}.log"
        if log.exists() and (Path(job["out_dir"]) / job["name"]).exists():
            shutil.copy(log, Path(job["out_dir"]) / job["name"] / "train.log")
    print(f"all jobs finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return status

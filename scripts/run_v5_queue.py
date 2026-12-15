"""Single-GPU v5 dispatcher. Wait for v4's separate completion watcher and data."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path("checkpoints/v5")
CACHE = Path("data/v5")


def log(*args):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *args, flush=True)


def status(**fields):
    p = ROOT / "status.json"
    temp = p.with_suffix(".new")
    temp.write_text(json.dumps(dict(updated=time.time(), **fields), indent=2))
    temp.replace(p)


def active(pid, ticks):
    if not pid:
        return False
    try:
        info = Path(f"/proc/{pid}/stat").read_text().split()
        return info[21] == ticks and info[2] != "Z"
    except FileNotFoundError:
        return False


def free_gpu():
    command = ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(command, text=True).strip())


def prepare(args):
    pending = {
        "mozaic": CACHE / "mozaic/train/complete.json",
        "pairs": CACHE / "paired/pairs.json",
    }
    restarted = {k: 0 for k in pending}
    running = {}
    previous = None
    checked = False
    while True:
        wait = []
        for name, marker in pending.items():
            if marker.exists():
                continue
            wait.append(name)
            # The staging jobs are already running independently in tmux.
            if name in running and running[name].poll() is None:
                continue
            if subprocess.run(["tmux", "-L", "host-v5", "has-session", "-t", "=" + name],
                              capture_output=True).returncode == 0:
                continue
            if restarted[name] >= 3:
                raise RuntimeError(f"staging failed repeatedly, inspect data/v5/{name}.log")
            restarted[name] += 1
            log("Restarting incomplete staging", name)
            with (CACHE / f"{name}.log").open("a") as stream:
                running[name] = subprocess.Popen([sys.executable, "-u", f"scripts/stage_v5_{name}.py"],
                                                 stdout=stream, stderr=subprocess.STDOUT)
        if not wait and not checked:
            from host_forensics.data.v5 import manifests
            sets = manifests("/tmp/lavdf_xl_raw", args.lav_meta)
            counts = {}
            for part, methods in sets.items():
                counts[part] = {m: len(gs) for m, gs in methods.items()}
                for gs in methods.values():
                    for g in gs:
                        for v in g.views:
                            if not Path(v.file).is_file():
                                raise FileNotFoundError(v.file)
            (ROOT / "available.json").write_text(json.dumps(counts, indent=2))
            checked = True
            log("Manifest validated", counts)
        if active(args.wait_pid, args.start_ticks):
            wait.append("v4_av")
        elif free_gpu() < 24576:
            wait.append("gpu_memory")
        if not wait:
            return
        if wait != previous:
            log("Waiting for", wait)
            previous = wait
        status(state="waiting", prerequisites=wait)
        time.sleep(30)


def run():
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--start-ticks")
    parser.add_argument("--lav-meta", default=str(next(
        Path.home().glob(".cache/huggingface/hub/datasets--HasiniSachintha--lav-df-ds/snapshots/*/metadata.min.json"),
        "")))
    args = parser.parse_args()
    if args.wait_pid and not args.start_ticks:
        parser.error("--wait-pid requires --start-ticks")
    if not Path(args.lav_meta).is_file():
        raise FileNotFoundError("Provide --lav-meta for the LAV-DF source metadata")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      OPENCV_LOG_LEVEL="ERROR", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
    cfg = json.loads(Path("configs/v5_queue.json").read_text())
    jobs = cfg.pop("jobs")
    common = [t for k, v in cfg.items() for t in ("--" + k.replace("_", "-"), str(v))]
    if hashlib.sha256((CACHE / "yunet.onnx").read_bytes()).hexdigest() != (
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"):
        raise ValueError("Unexpected face detector weights")
    log("Queue armed", [j["name"] for j in jobs])
    prepare(args)
    for i, job in enumerate(jobs):
        run_dir = ROOT / job["name"]
        run_dir.mkdir(exist_ok=True)
        if (run_dir / "complete.json").exists():
            continue
        if (ROOT / "pause").exists():
            status(state="paused", next=job["name"])
            return
        if shutil.disk_usage(ROOT).free < 6 * (1 << 30):
            raise OSError("Insufficient free space for a new full training run")
        cmd = [sys.executable, "-u", "scripts/train_v5.py", "--out", str(run_dir),
               "--lav-meta", args.lav_meta, *common, *job["args"]]
        log("Starting", job["name"])
        with (run_dir / "training.log").open("a") as logs:
            proc = subprocess.Popen(cmd, stdout=logs, stderr=subprocess.STDOUT)
            status(state="training", job=job["name"], pid=proc.pid, remaining=len(jobs)-i-1)
            if proc.wait() or not (run_dir / "complete.json").is_file():
                raise RuntimeError(f"{job['name']} failed, see {run_dir}/training.log")
        log("Finished", job["name"])
    status(state="complete", runs=len(jobs))
    log("All v5 jobs complete")


if __name__ == "__main__":
    try:
        run()
    except BlockingIOError:
        raise
    except Exception as e:
        status(state="failed", reason=str(e))
        raise

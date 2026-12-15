"""Run the frozen historical suite after the flagship trainer publishes its final selection."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback

import torch

from host_forensics.benchmark.history import build_report, render
from host_forensics.benchmark.runner import run_group, source_hash, validate_export
from host_forensics.benchmark.suite import check, read, sha

ROOT = Path("eval_results/global_v1/history")
TRAIN = Path("checkpoints/v5_2/flagship")
EXPORTS = ROOT / "exports"
CONFIG = Path(__file__).resolve().parents[1] / "configs"


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(obj if isinstance(obj, str) else json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def checkpoint(path):
    p = Path("checkpoints", path)
    return p if p.suffix == ".pt" else p / "host_moe_calibrated.pt"


def exposure(path):
    if path.startswith("v5"):
        train = "Paired sources including MOZAIC, InSwapper, TalkLip, FreeVC, LivePortrait and LAV-DF"
    elif path.startswith("ffpp"):
        train = "FF++ project split"
    elif path.startswith("lavdf"):
        train = "LAV-DF"
    else:
        train = "Project visual training including FF++ or AV training including LAV-DF"
    return f"{path} — {train}. Historical panel exposure possible. See overlap audit."


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def alias_export(result, name, base, alternate):
    a, b = load(base), load(alternate)
    if (sha(base) != result["checkpoint"] or a["config"] != b["config"] or a["step"] != b["step"]
            or a["model"].keys() != b["model"].keys()
            or not all(torch.equal(t, b["model"][k]) for k, t in a["model"].items())):
        raise ValueError("Cannot reuse predictions for different weights or inputs")
    return dict(result, name=name, checkpoint=sha(alternate), native=b["calibration"],
                exposure=exposure(str(alternate).removeprefix("checkpoints/")),
                shared_predictions=result["name"], reused=len(result["predictions"]), elapsed_sec=0.)


def verify_finished(folder):
    config, complete = [read(folder / n) for n in ("config.json", "complete.json")]
    selected = load(folder / "calibrated.pt")
    if (config["version"] != "5.2" or complete["steps"] != config["paired_steps"] + config["local_steps"]
            or complete["selected"] != selected["step"] or selected["config"] != config
            or selected["calibration"] != complete["calibration"]):
        raise ValueError("v5.2 completion and checkpoint disagree")


def ready():
    if not all((TRAIN / n).is_file() for n in ("complete.json", "calibrated.pt")):
        return False
    verify_finished(TRAIN)
    return True


def gpu_memory():
    """Get free MiB and allocations by worker PID on the evaluation GPU."""
    args = ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits"]
    free = subprocess.check_output([*args, "--query-gpu=memory.free"], text=True)
    used = subprocess.check_output([*args, "--query-compute-apps=pid,used_memory"], text=True)
    allocations = {}
    for line in used.splitlines():
        pid, memory = line.split(",", 1)
        if memory.strip().isdigit():
            allocations[int(pid)] = int(memory)
    return int(free.strip()), allocations


def reserve_mib(group, registry):
    # V5 files contain only trainable tensors. Their resident encoders are larger.
    if group[0].startswith("v5"):
        return 6144
    # Legacy checkpoints include frozen weights. Leave room for temporary activations.
    weights = sum(registry[name].stat().st_size for name in group) / 1024**2
    return 2048 + int(1.25 * weights)


def worker(names, lock, cfg, plan):
    jobs = [(checkpoint(plan["models"][n]), n, exposure(plan["models"][n])) for n in names]
    results = run_group(lock, cfg, jobs, "cuda", ROOT / "cache")
    for export in results:
        atomic(EXPORTS / (export["name"] + ".json"), export)


def supervise(lock, cfg, plan, parallel):
    registry = {n: checkpoint(p) for n, p in plan["models"].items()}
    groups = plan["groups"]
    names = [n for g in groups for n in g] + list(plan["aliases"])
    if set(names) != registry.keys() or len(names) != len(registry):
        raise ValueError("Every checkpoint must occur exactly once")
    if any(n not in registry for pair in plan["comparisons"] for n in pair):
        raise ValueError("Unknown comparison")
    overlap = read(ROOT / "overlap.json")
    if overlap["suite"] != lock["digest"]:
        raise ValueError("Wrong overlap cohort")
    exports = {}
    code = source_hash()
    state = dict(jobs={n: "queued" for n in registry}, pid=os.getpid(), code=code,
                 suite=lock["digest"], checkpoints={n: str(p) for n, p in registry.items()},
                 max_workers=parallel, workers={})
    report = None

    def publish(message, refresh=False):
        nonlocal report
        if refresh or report is None:
            report = build_report(lock, exports, plan)
            atomic(ROOT / "report.json", report)
        state.update(state=message, updated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
        atomic(ROOT / "status.json", state)
        atomic(ROOT / "leaderboard.md", render(report, plan, state, overlap["counts"]))
        print(state["updated"], message, flush=True)

    def collect(name):
        path = EXPORTS / (name + ".json")
        data = read(path)
        if (data["name"] != name or data["checkpoint"] != sha(registry[name])
                or data["code"] != code or data["environment"]["device"] != "cuda"):
            raise ValueError(f"Stale export {path}")
        validate_export(lock, data)
        exports[name] = data
        state["jobs"][name] = "scored"
        for alias, base in plan["aliases"].items():
            if base == name:
                alt = alias_export(data, alias, registry[base], registry[alias])
                atomic(EXPORTS / (alias + ".json"), alt)
                exports[alias] = alt
                state["jobs"][alias] = "scored"

    def score_groups():
        queued = [([n for n in group if n not in exports], False) for group in groups]
        queued = [(group, retry) for group, retry in queued if group]
        active = {}
        last_message = None
        try:
            while queued or active:
                finished = []
                for proc, (group, retry, _) in list(active.items()):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    del active[proc]
                    finished.extend(group)
                    for name in group:
                        if (EXPORTS / (name + ".json")).is_file():
                            collect(name)
                        elif retry:
                            state["jobs"][name] = f"worker failed ({rc})"
                        else:
                            state["jobs"][name] = f"queued for individual retry ({rc})"
                            queued.append(([name], True))

                if queued and len(active) < parallel and shutil.disk_usage(ROOT).free >= 2 * 1024**3:
                    free, allocated = gpu_memory()
                    # Account for memory that workers may still allocate after loading.
                    outstanding = sum(max(0, cap - allocated.get(proc.pid, 0))
                                      for proc, (_, _, cap) in active.items())
                    for index, (group, retry) in enumerate(queued):
                        # Give an individual retry the entire GPU.
                        if retry and active:
                            continue
                        if any(is_retry for _, is_retry, _ in active.values()):
                            break
                        cap = reserve_mib(group, registry)
                        if free - outstanding < cap + 3072:
                            continue
                        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", *group]
                        proc = subprocess.Popen(cmd, start_new_session=True)
                        active[proc] = group, retry, cap
                        queued.pop(index)
                        for name in group:
                            state["jobs"][name] = "running"
                        break

                state["workers"] = {str(proc.pid): group for proc, (group, _, _) in active.items()}
                running = [name for group in state["workers"].values() for name in group]
                message = "Scoring " + ", ".join(running) if running else "Waiting for GPU or free disk space"
                if not running and not queued:
                    message = "All workers finished"
                if finished:
                    print("Checked " + ", ".join(finished), flush=True)
                if finished or message != last_message:
                    publish(message, refresh=bool(finished))
                    last_message = message
                if queued or active:
                    time.sleep(5 if queued and len(active) < parallel else 10)
        finally:
            for proc in active:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for proc in active:
                proc.wait()

    try:
        for n in names:
            if n not in plan["aliases"] and (EXPORTS / (n + ".json")).is_file():
                collect(n)
        publish("Checking full lock")
        check(lock, cfg)
        while not ready():
            lines = (TRAIN / "training.log").read_text(errors="replace")
            steps = re.findall(r"^step (\d+/\d+)", lines, re.M)
            progress = steps[-1] if steps else "starting"
            state["jobs"]["v5.2"] = "training " + progress
            publish("Waiting for calibrated v5.2 · " + progress)
            time.sleep(60)
        state["jobs"]["v5.2"] = "scored" if "v5.2" in exports else "queued"
        score_groups()
        publish("Complete" if len(exports) == len(registry) else "Incomplete · inspect failed jobs")
        return int(len(exports) != len(registry))
    except Exception as exc:
        traceback.print_exc()
        state.update(state="Stopped", error=str(exc))
        atomic(ROOT / "status.json", state)
        if report is not None:
            atomic(ROOT / "leaderboard.md", render(report, plan, state, overlap["counts"]))
        raise


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", nargs="+")
    p.add_argument("--parallel", type=int, choices=range(1, 5), default=3,
                   help="Maximum concurrent GPU worker groups")
    args = p.parse_args()
    lock = read(ROOT.parent / "full.json")
    cfg = read(CONFIG / "benchmark_v1.json")
    plan = read(CONFIG / "benchmark_history.json")
    if lock["profile"] != "full" or lock["digest"] != cfg["digests"]["full"]:
        raise ValueError("Require the pinned full release")
    EXPORTS.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args.worker, lock, cfg, plan)
        return 0
    with (ROOT / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def terminate(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        return supervise(lock, cfg, plan, args.parallel)


if __name__ == "__main__":
    sys.exit(main())

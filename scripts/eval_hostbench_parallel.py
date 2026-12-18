#!/usr/bin/env python3
"""Parallel multi-worker HoSTBench visual-only evaluator (100% runner/validate_export compliant).

Splits the locked unique visual recordings across ``--workers`` independent CUDA worker processes
on the same GPU (or optional multi-node shards via ``--shard-index`` / ``--num-shards``), writing
atomic per-recording cache files and assembling a validated HoSTBench export JSON.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.multiprocessing as mp

from host_forensics.benchmark.adapters import load_model
from host_forensics.benchmark.runner import PROTOCOL, requests, source_hash, validate_export
from host_forensics.benchmark.suite import check, digest, media, read, roots, save, sha


def _worker_main(worker_id, num_workers, tasks, checkpoint, device, cache_dir, return_dict):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    model = load_model(checkpoint, device)
    cache_path = Path(cache_dir) if cache_dir else None
    mine = [tasks[i] for i in range(worker_id, len(tasks), num_workers)]

    preds = {}
    reused = 0
    scored = 0
    t0 = time.monotonic()
    for key, path, dur, mode in mine:
        cached = (cache_path / (digest(key) + ".json")) if cache_path else None
        if cached and cached.is_file():
            preds[key] = json.loads(cached.read_text())
            reused += 1
            continue
        res = model.score(path, dur, mode)
        preds[key] = res
        scored += 1
        if cached:
            with tempfile.NamedTemporaryFile(mode="w", dir=cache_path, delete=False) as stream:
                json.dump(res, stream, allow_nan=False)
            Path(stream.name).replace(cached)
        if scored % 50 == 0 or (scored + reused) == len(mine):
            dt = max(1e-3, time.monotonic() - t0)
            rate = scored / dt
            print(
                f"[worker {worker_id}/{num_workers}] done={scored + reused}/{len(mine)} "
                f"(new={scored}, cached={reused}, {rate:.2f} vid/s)",
                flush=True,
            )

    # Write worker shard result to a temp JSON file (avoids large mp.Manager IPC)
    shard_file = Path(return_dict["tmp_dir"]) / f"worker_{worker_id}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=shard_file.parent, delete=False) as stream:
        json.dump(dict(preds=preds, reused=reused, scored=scored), stream, allow_nan=False)
    Path(stream.name).replace(shard_file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--lock", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--exposure", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", help="Directory for resumable per-recording JSON cache")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip-verify", action="store_true", help="Skip full media SHA-256 verification if already verified")
    args = p.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Choose a fresh output path: {out_path}")

    cfg = read(args.config)
    lock = read(args.lock)
    check(lock, cfg, verify_media=not args.skip_verify)
    locations = roots(cfg)

    code = source_hash()
    fingerprint = sha(args.checkpoint)
    environment = dict(
        torch=str(torch.__version__),
        device=str(args.device),
        packages={pkg: version(pkg) for pkg in ("av", "numpy", "transformers")},
    )
    if torch.device(args.device).type == "cuda":
        environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(args.device))

    # Load metadata (adapter class & native policy) without keeping a model on GPU in parent process
    meta_model = load_model(args.checkpoint, "cpu")
    adapter_name = type(meta_model).__name__
    native_policy = meta_model.policy
    del meta_model

    cache_folder = None
    if args.cache:
        cache_folder = Path(args.cache) / digest([PROTOCOL, lock["digest"], fingerprint, code, environment])
        cache_folder.mkdir(parents=True, exist_ok=True)

    seen = set()
    tasks = []
    for row, mode in requests(lock, audio=False):
        key = mode + "/" + row["sha256"]
        if key in seen:
            continue
        seen.add(key)
        tasks.append((key, str(media(row, locations)), float(row["duration"]), mode))

    print(
        f"Parallel HoSTBench eval: name={args.name} adapter={adapter_name} "
        f"tasks={len(tasks)} workers={args.workers} device={args.device}",
        flush=True,
    )
    t_start = time.monotonic()

    tmp_dir = tempfile.mkdtemp(prefix="hostbench_shards_")
    ctx = mp.get_context("spawn")
    n_workers = max(1, min(int(args.workers), len(tasks)))
    procs = []
    for wid in range(n_workers):
        proc = ctx.Process(
            target=_worker_main,
            args=(wid, n_workers, tasks, args.checkpoint, args.device, str(cache_folder) if cache_folder else None, {"tmp_dir": tmp_dir}),
        )
        proc.start()
        procs.append(proc)

    failed = []
    for wid, proc in enumerate(procs):
        proc.join()
        if proc.exitcode != 0:
            failed.append((wid, proc.exitcode))
    if failed:
        raise RuntimeError(f"Worker(s) failed: {failed}")

    predictions = {}
    reused_total = 0
    for wid in range(n_workers):
        shard_file = Path(tmp_dir) / f"worker_{wid}.json"
        payload = json.loads(shard_file.read_text())
        predictions.update(payload["preds"])
        reused_total += int(payload["reused"])
        shard_file.unlink(missing_ok=True)
    Path(tmp_dir).rmdir()

    elapsed = round(time.monotonic() - t_start, 2)
    result = dict(
        name=args.name,
        protocol=PROTOCOL,
        digest=lock["digest"],
        checkpoint=fingerprint,
        adapter=adapter_name,
        audio=False,
        temporal=True,
        native=native_policy,
        environment=environment,
        reused=reused_total,
        code=code,
        exposure=args.exposure,
        predictions=predictions,
        elapsed_sec=elapsed,
        group_size=1,
    )
    validate_export(lock, result)
    save(out_path, result)
    print(
        f"Saved {len(predictions)} validated recording predictions to {out_path} "
        f"in {elapsed:.1f}s ({len(predictions) / max(1e-3, elapsed):.2f} vid/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()

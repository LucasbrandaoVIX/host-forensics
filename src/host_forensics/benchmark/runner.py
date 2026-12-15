"""Score one frozen lock. The export is also the interface for other model families."""
import math
import json
import tempfile
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
import time

import torch

from .adapters import Legacy, load_model, starts
from .suite import check, media, roots, sha, digest

PROTOCOL = "host-video-v1"


def requests(lock, audio):
    # All architectures see exactly these muted RR/FR or unlabeled-audio visual files.
    # Joint/audio edits enter the additional AV panel only.
    for r in lock["rows"]:
        if r["audio"] != 1:
            yield r, "visual"
        if audio and r["audio"] is not None:
            yield r, "av"


def validate_export(lock, result):
    if result["protocol"] != PROTOCOL or result["digest"] != lock["digest"]:
        raise ValueError("Protocol or suite mismatch")
    if (not isinstance(result["audio"], bool) or not isinstance(result["temporal"], bool)
            or not result["name"] or not result["checkpoint"] or not result.get("exposure")):
        raise ValueError("Missing model metadata")
    expected = set()
    for r, mode in requests(lock, result["audio"]):
        key = mode + "/" + r["sha256"]
        if key in expected:
            continue
        expected.add(key)
        raw = result["predictions"].get(key)
        if raw is None or raw["windows"] != len(starts(r["duration"])):
            raise ValueError(f"Missing result or incorrect window count for {key}")
        v, a = raw["scores"]
        if not math.isfinite(v) or (mode == "av") != (a is not None) or (a is not None and not math.isfinite(a)):
            raise ValueError(f"Invalid track scores for {key}")
        if result["temporal"]:
            if len(raw["proposals"]) != 2:
                raise ValueError("Expected two proposal lists")
            for i, proposals in enumerate(raw["proposals"]):
                if len(proposals) > 5 or (mode == "visual" and i and proposals):
                    raise ValueError("Invalid proposal count")
                for p in proposals:
                    if not (0 <= p["start"] < p["end"] <= r["duration"] + .001 and math.isfinite(p["event_logit"])):
                        raise ValueError("Invalid event bounds or score")
    if expected != result["predictions"].keys():
        raise ValueError("Unexpected or incomplete prediction set")


def source_hash():
    source = Path(__file__).resolve().parents[1]
    return digest({str(p.relative_to(source)): sha(p) for p in source.rglob("*.py")})


def run(lock, cfg, checkpoint, name, device, exposure, cache=None, visual_only=False):
    return run_group(lock, cfg, [(checkpoint, name, exposure)], device, cache, visual_only=visual_only)[0]


def run_group(lock, cfg, jobs, device, cache=None, visual_only=False):
    """Score in lockstep. Share only identical, read-only FFmpeg inputs across legacy models."""
    check(lock, cfg)
    locations = roots(cfg)
    code = source_hash()
    environment = dict(torch=str(torch.__version__), device=str(device),
                       packages={p: version(p) for p in ("av", "numpy", "transformers")})
    if torch.device(device).type == "cuda":
        environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))

    active = []
    decoder = None
    for checkpoint, name, exposure in jobs:
        fingerprint = sha(checkpoint)
        folder = None
        if cache:
            folder = Path(cache) / digest([PROTOCOL, lock["digest"], fingerprint, code, environment])
            folder.mkdir(parents=True, exist_ok=True)
        model = load_model(checkpoint, device)
        if len(jobs) > 1:
            if not isinstance(model, Legacy):
                raise ValueError("Only legacy jobs can share decoded inputs")
            if decoder is None:
                decoder = lru_cache(maxsize=32)(model.decode)
            model.decode = decoder
        use_audio = (not visual_only) and bool(model.audio)
        result = dict(name=name, protocol=PROTOCOL, digest=lock["digest"], checkpoint=fingerprint,
                      adapter=type(model).__name__, audio=use_audio, temporal=True, native=model.policy,
                      environment=environment, reused=0, code=code, exposure=exposure, predictions={})
        active.append((model, folder, result))

    start = time.monotonic()
    for row, mode in requests(lock, any(res["audio"] for _, _, res in active)):
        key = mode + "/" + row["sha256"]
        for model, folder, result in active:
            predictions = result["predictions"]
            if key in predictions or (mode == "av" and not result["audio"]):
                continue
            if len(predictions) % 100 == 0:
                print(f"{result['name']} scored {len(predictions)} recordings", flush=True)
            cached = folder / (digest(key) + ".json") if folder else None
            if cached and cached.is_file():
                predictions[key] = json.loads(cached.read_text())
                result["reused"] += 1
                continue
            path = media(row, locations)
            predictions[key] = model.score(path, row["duration"], mode)
            if cached:
                with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as stream:
                    json.dump(predictions[key], stream, allow_nan=False)
                Path(stream.name).replace(cached)
    for _, _, result in active:
        result["elapsed_sec"] = round(time.monotonic() - start, 2)
        result["group_size"] = len(active)
        validate_export(lock, result)
    return [result for _, _, result in active]

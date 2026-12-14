"""Run a calibrated HoST v5.1 checkpoint on one recording, with evidence times."""
import argparse
import json

import numpy as np
import torch

from host_forensics.data.v5 import View, duration, sample, windows
from host_forensics.models.v5 import HoSTV5


def summarize(proposals, limit=5):
    """Suppress repeated event proposals from overlapping windows."""
    selected = []
    for logit, a, b, peak in sorted(proposals, reverse=True):
        if any(max(0.0, min(b, x["end"]) - max(a, x["start"])) >
               0.5 * (max(b, x["end"]) - min(a, x["start"])) for x in selected):
            continue
        selected.append(dict(start=round(a, 3), end=round(b, 3), peak=round(peak, 3),
                             event_logit=round(logit, 4)))
        if len(selected) == limit:
            break
    return selected


@torch.inference_mode()
def infer(checkpoint, video, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, cal = saved["config"], saved["calibration"]
    model = HoSTV5(cfg["width"], cfg["mode"], not cfg["no_mouth"])
    missing, extra = model.load_state_dict(saved["model"], strict=False)
    if extra or any(not k.startswith("frozen.") for k in missing):
        raise ValueError("Checkpoint structure mismatch")
    model.to(device).eval()
    torch.backends.mha.set_fastpath_enabled(False)
    view = View(video, -1, -1)
    scores = np.full(2, -np.inf)
    has_track = np.zeros(2, dtype=bool)
    evidence = [[], []]
    covered = valid = 0
    length = duration(video)
    for start in windows(view):
        item = sample(view, start)
        covered += int(item["visible"].sum())
        valid += int(item["valid"].sum())
        batch = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in item.items()}
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            out = model(batch)
        for k in range(2):
            if not bool(out["has_valid"][0, k].item()):
                continue
            has_track[k] = True
            mask = out["valid"][0, k].cpu().numpy()
            score = out["score"][0, k].item()
            scores[k] = max(scores[k], score)
            logits = out["logits"][0, k].cpu().numpy()
            offsets = out["bounds"][0, k].cpu().numpy()
            for i in np.argsort(-logits)[:12]:
                t = start + (int(i) + 0.5) / 20.0
                if not mask[i] or t >= length:
                    continue
                lo, hi = offsets[i].tolist()
                a = max(start, t - lo)
                b = min(start + 4.0, length, t + hi)
                if b > a:
                    evidence[k].append((float(logits[i]), a, b, t))
    if not has_track[0]:
        raise ValueError("No valid video frames")
    z = (scores - np.asarray(cal["center"])) / np.asarray(cal["spread"])
    threshold = cal["av" if has_track[1] else "visual"]
    tracks = {}
    for k, name in enumerate(("visual", "audio")):
        if not has_track[k]:
            tracks[name] = None
            continue
        flag = bool(z[k] > threshold)
        tracks[name] = dict(flagged=flag, standardized_score=float(z[k]),
                            evidence_seconds=summarize(evidence[k]) if flag else [])
    active_z = z[has_track]
    return dict(duration_seconds=length, flagged=bool(active_z.max() > threshold), threshold=threshold,
                tracks=tracks, mouth_tracking_coverage=covered / max(1, valid),
                checkpoint_step=saved["step"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(json.dumps(infer(args.checkpoint, args.video, torch.device(args.device)), indent=2))

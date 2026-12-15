"""Run a calibrated HoST v5.1 / v5.2 checkpoint on one recording using the unified decision rule."""
import argparse
import json

import numpy as np
import torch

from host_forensics.data.v5 import View, duration, sample, windows
from host_forensics.models.v5 import HoSTV5, decide_tracks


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
    model = HoSTV5(
        width=cfg["width"],
        mode=cfg["mode"],
        fast=not cfg["no_mouth"],
        lora_rank=cfg.get("lora_rank", 0),
        dual_host=cfg.get("dual_host", False),
    )
    model.load_trainable_state_dict(saved["model"])
    model.to(device).eval()
    torch.backends.mha.set_fastpath_enabled(False)
    view = View(video, -1, -1)
    scores = np.full(2, -1e4, dtype=np.float64)
    has_track = np.zeros(2, dtype=bool)
    evidence = [[], []]
    covered = valid = 0
    length = duration(video)
    for start in windows(view):
        item = sample(view, start)
        covered += int(item["visible"].sum())
        valid += int(item["valid"].sum())
        batch = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in item.items()}
        # FP32 inference matches deterministic FP32 calibration exactly.
        out = model(batch)
        for k in range(2):
            if not bool(out["has_valid"][0, k].item()):
                continue
            score = out["score"][0, k].float().item()
            if not has_track[k]:
                scores[k] = score
                has_track[k] = True
            else:
                scores[k] = max(scores[k], score)
            mask = out["valid"][0, k].cpu().numpy()
            logits = out["logits"][0, k].float().cpu().numpy()
            offsets = out["bounds"][0, k].float().cpu().numpy()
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

    dec = decide_tracks(scores, has_track, cal)
    tracks = {}
    for k, name in enumerate(("visual", "audio")):
        if not has_track[k]:
            tracks[name] = None
            continue
        flag = bool(dec["visual_flag"] if k == 0 else dec["audio_flag"])
        tracks[name] = dict(
            flagged=flag,
            standardized_score=float(dec["z"][k]),
            margin=float(dec["margin"][k]),
            evidence_seconds=summarize(evidence[k]) if flag else [],
        )
    return dict(
        duration_seconds=length,
        flagged=bool(dec["overall_flag"]),
        joint_margin=float(dec["joint_margin"]),
        margin_threshold=float(dec["threshold"]),
        tracks=tracks,
        mouth_tracking_coverage=covered / max(1, valid),
        checkpoint_step=saved["step"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(json.dumps(infer(args.checkpoint, args.video, torch.device(args.device)), indent=2))

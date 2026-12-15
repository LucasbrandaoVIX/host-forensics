"""One recording-level decision for benchmark and inference. All scores increase with evidence."""
import math

import numpy as np


def cutoff(values):
    values = sorted(values)
    rank = math.ceil((len(values) + 1) * .95)
    if rank > len(values) or not np.isfinite(values).all():
        raise ValueError("Need at least 19 finite independent genuine scores")
    return float(values[rank - 1])


def fit(controls, av):
    """Fit normalization and the final order statistic on distinct genuine sources."""
    parts = {"norm": [], "cal": []}
    seen = set()
    for r, scores in controls:
        if (r["visual"], r["audio"]) != (0, 0) or r["source"] in seen:
            raise ValueError("Unknown, manipulated or repeated control")
        seen.add(r["source"])
        if (scores[1] is not None) != av:
            raise ValueError("Missing or unexpected calibration track")
        parts[r["split"]].append(scores[:2 if av else 1])
    if len(parts["norm"]) < 2 or not np.isfinite(parts["norm"]).all():
        raise ValueError("Insufficient normalization data")
    center = np.mean(parts["norm"], axis=0)
    spread = np.std(parts["norm"], axis=0)
    if (spread <= 0).any():
        raise ValueError("Constant calibration channel")
    z = (np.asarray(parts["cal"]) - center) / spread
    mode = "av" if av else "visual"
    return {"center": center.tolist(), "spread": spread.tolist(), mode: cutoff(z.max(axis=1))}


def decide(scores, policy):
    """Apply the saved v5 margins or the common threshold to every present track."""
    av = scores[1] is not None
    if "audio" in policy:
        # Use the same saved-policy implementation as scripts/predict_v5.py.
        from host_forensics.models.v5 import decide_tracks
        if not np.isfinite(policy["spread"]).all() or min(policy["spread"]) <= 0:
            raise ValueError("Invalid calibration scale")
        d = decide_tracks([scores[0], scores[1] if av else 0.], [True, av], policy)
        margin = d["joint_margin"] - d["threshold"]
        if not math.isfinite(margin) or not np.isfinite(d["z"]).all():
            raise ValueError("Invalid native decision")
        return dict(z=[float(d["z"][0]), float(d["z"][1]) if av else None],
                    flags=[d["visual_flag"], d["audio_flag"]], flagged=d["overall_flag"],
                    threshold=d["threshold"], margin=margin, joint=d["joint_margin"],
                    track_margins=d["margin"].tolist())
    key = "av" if av else "visual"
    threshold = float(policy[key])
    z = []
    for i, value in enumerate(scores):
        if value is None and i == 1:
            z.append(None)
            continue
        scale = policy["spread"][i]
        if value is None or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid score or calibration")
        s = (float(value) - policy["center"][i]) / scale
        if not math.isfinite(s) or not math.isfinite(threshold):
            raise ValueError("Nonfinite score or cutoff")
        z.append(s)
    flags = [s is not None and s > threshold for s in z]
    joint = max(s for s in z if s is not None)
    return dict(z=z, flags=flags, flagged=any(flags), threshold=threshold,
                margin=joint - threshold, joint=joint, track_margins=z)

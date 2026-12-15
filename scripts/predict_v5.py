"""Run a calibrated HoST v5.1 / v5.2 checkpoint on one recording using the unified decision rule."""
import argparse
import json

import torch

from host_forensics.benchmark.adapters import load_model, suppress as summarize


def infer(checkpoint, video, device):
    return load_model(checkpoint, device).predict(video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("video")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(json.dumps(infer(args.checkpoint, args.video, torch.device(args.device)), indent=2))

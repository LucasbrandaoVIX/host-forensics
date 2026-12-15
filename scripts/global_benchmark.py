"""Freeze, evaluate, compare or predict with the global raw-video benchmark."""
import argparse
import json
from pathlib import Path

import torch

from host_forensics.benchmark.adapters import load_model
from host_forensics.benchmark.report import compare
from host_forensics.benchmark.runner import PROTOCOL, requests, run
from host_forensics.benchmark.suite import build, check, inventory, read, save, sha


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", default="configs/benchmark_v1.json")
    commands = cli.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Select and hash media once, without loading a model")
    freeze.add_argument("--profile", choices=["full", "smoke"], default="full")
    verify = commands.add_parser("verify", help="Check lock and all media hashes")
    jobs = commands.add_parser("jobs", help="Export label-free requests for a different model implementation")
    jobs.add_argument("--visual-only", action="store_true")
    evaluate = commands.add_parser("run", help="Score a calibrated checkpoint, saving raw scores for comparison")
    evaluate.add_argument("--name", required=True)
    evaluate.add_argument("--cache", help="Optional directory for resumable per-recording scores")
    evaluate.add_argument("--exposure", required=True, help="Training datasets, generators and prior test exposure")
    evaluate.add_argument("--visual-only", action="store_true",
                          help="Score muted visual requests only, skipping archived AV evaluations")
    report = commands.add_parser("compare", help="Compare complete exports against the same locked suite")
    report.add_argument("--scope", choices=["core", "all"], default="core",
                        help="Evaluate in-scope edited real videos ('core', default) or all locked panels ('all')")
    report.add_argument("exports", nargs="+")
    predict = commands.add_parser("predict", help="Predict with native settings or a saved common policy")
    predict.add_argument("video")
    predict.add_argument("--mode", choices=["visual", "auto", "av"], default="visual",
                         help="Input mode (default 'visual' matching active visual-only scope)")
    predict.add_argument("--report", help="Reuse the common policy for this checkpoint from a full report")
    for cmd in [evaluate, predict]:
        cmd.add_argument("--checkpoint", required=True)
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for cmd in [verify, evaluate, report, jobs]:
        cmd.add_argument("--lock", required=True)
    for cmd in [freeze, evaluate, report, jobs]:
        cmd.add_argument("--out", required=True)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = read(args.config)
    if hasattr(args, "out") and Path(args.out).exists():
        raise FileExistsError(f"Choose a fresh output path: {args.out}")
    if args.command == "freeze":
        lock = build(cfg, args.profile)
        save(args.out, lock)
        print(json.dumps(inventory(lock), indent=2))
        return
    if args.command == "predict":
        policies = None
        if args.report:
            report = read(args.report)
            if report["suite"] != cfg["digests"]["full"]:
                raise ValueError("Common policy requires the full release")
            fingerprint = sha(args.checkpoint)
            matches = [m for m in report["models"].values() if m["checkpoint"] == fingerprint]
            if len(matches) != 1 or matches[0]["protocol"] != PROTOCOL:
                raise ValueError("Expected exactly one matching checkpoint in this report")
            policies = matches[0]["policies"]["common"]
        model = load_model(args.checkpoint, args.device)
        print(json.dumps(model.predict(args.video, args.mode, policies), indent=2))
        return

    lock = read(args.lock)
    if args.command == "run":
        export = run(lock, cfg, args.checkpoint, args.name, args.device, args.exposure, args.cache,
                     visual_only=args.visual_only)
        save(args.out, export)
        print(f"Saved {len(export['predictions'])} recording predictions to {args.out}")
        return

    check(lock, cfg, verify_media=args.command != "compare")
    if args.command == "verify":
        print(json.dumps(inventory(lock), indent=2))
    elif args.command == "jobs":
        tasks = {mode + "/" + r["sha256"]: dict(root=r["root"], file=r["file"],
                                                mode=mode, duration=r["duration"])
                 for r, mode in requests(lock, not args.visual_only)}
        save(args.out, dict(protocol=PROTOCOL, digest=lock["digest"], jobs=tasks))
    else:
        summary = compare(lock, [read(path) for path in args.exports], scope=args.scope)
        save(args.out, summary)
        if lock["profile"] == "smoke":
            print("Smoke test only. Do not rank models.")
        else:
            print(f"Scope: {args.scope}")
            print("model / policy / mode     grade     macro AUROC    macro recall    visual tAP(50/75/95)")
            for name, record in summary["models"].items():
                for policy, modes in record["results"].items():
                    for mode, metrics in modes.items():
                        if args.scope == "core" and mode == "av":
                            continue
                        g = metrics.get("grade")
                        gstr = f"{g['letter']} ({g['score']:.0f})" if g else "—"
                        tvis = (metrics.get("temporal_visual") or {}).get("mean_map_50_75_95")
                        tstr = f"{tvis:.2%}" if tvis is not None else "—"
                        print(f"{name} / {policy} / {mode}   {gstr:7s}   {metrics['macro_auroc']:.2%}   "
                              f"{metrics['macro_recall']:.2%}   {tstr}")
        print(f"Saved {len(summary['models'])} model reports to {args.out}")


if __name__ == "__main__":
    main()

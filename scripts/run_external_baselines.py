"""Run external SOTA visual-only baselines on the frozen HoSTBench lock."""
import argparse
import json
from pathlib import Path

import torch

from host_forensics.benchmark.external import (
    DEFAULT_REPOS_ROOT,
    DEFAULT_WEIGHTS_ROOT,
    EXTERNAL_REGISTRY,
    run_external_group,
)
from host_forensics.benchmark.report import compare
from host_forensics.benchmark.suite import read, save


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", default="configs/benchmark_v1.json")
    cli.add_argument("--lock", required=True, help="Frozen lock JSON (smoke.json or full.json)")
    cli.add_argument("--models", nargs="+", required=True, choices=sorted(EXTERNAL_REGISTRY),
                     help="One or more registered external baseline names to evaluate in lockstep")
    cli.add_argument("--out-dir", required=True, help="Directory where per-model export JSONs are written")
    cli.add_argument("--cache", help="Optional directory for resumable per-recording scores")
    cli.add_argument("--weights-root", default=str(DEFAULT_WEIGHTS_ROOT))
    cli.add_argument("--repos-root", default=str(DEFAULT_REPOS_ROOT))
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--overwrite", action="store_true", help="Overwrite existing export JSONs in --out-dir")
    cli.add_argument("--reuse-exports", action="store_true",
                     help="Seed already-scored predictions from existing export JSONs in --out-dir")
    cli.add_argument("--compare-out", help="Optional path to write a compare(--scope core) summary JSON")
    cli.add_argument("--reference-exports", nargs="*", default=[],
                     help="Optional existing exports (e.g. v6.5.json) to include in --compare-out")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = read(args.config)
    lock = read(args.lock)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = {}
    for name in args.models:
        out_path = out_dir / f"{name}.json"
        if out_path.exists():
            if args.reuse_exports:
                existing[name] = read(out_path)
            elif not args.overwrite:
                raise FileExistsError(f"Export already exists (use --overwrite or --reuse-exports): {out_path}")

    exports = run_external_group(
        lock=lock,
        cfg=cfg,
        model_names=args.models,
        device=args.device,
        cache=args.cache,
        weights_root=Path(args.weights_root),
        repos_root=Path(args.repos_root),
        existing_exports=existing,
    )

    out_paths = []
    for exp in exports:
        out_path = out_dir / f"{exp['name']}.json"
        save(out_path, exp)
        out_paths.append(out_path)
        print(f"Saved {exp['name']} ({len(exp['predictions'])} predictions, {exp['elapsed_sec']}s) -> {out_path}",
              flush=True)

    if args.compare_out:
        all_exports = [read(p) for p in args.reference_exports] + exports
        summary = compare(lock, all_exports, scope="core")
        save(args.compare_out, summary)
        print("\n=== Core Visual Summary ===", flush=True)
        print(f"{'model':20s} {'policy':8s} {'grade':8s} {'AUROC':>8s} {'Recall':>8s} {'EER':>8s} {'MeanFAR':>8s}")
        for mname, rec in summary["models"].items():
            for pol, modes in rec["results"].items():
                v = modes.get("visual")
                if not v:
                    continue
                g = v.get("grade")
                gstr = f"{g['letter']} ({g['score']:.0f})" if g else "—"
                auroc = f"{v['macro_auroc']:.2%}" if v.get("macro_auroc") is not None else "—"
                recall = f"{v['macro_recall']:.2%}" if v.get("macro_recall") is not None else "—"
                eer = f"{v['macro_eer']:.2%}" if v.get("macro_eer") is not None else "—"
                mfar = f"{v['mean_far']:.2%}" if v.get("mean_far") is not None else "—"
                print(f"{mname:20s} {pol:8s} {gstr:8s} {auroc:>8s} {recall:>8s} {eer:>8s} {mfar:>8s}")


if __name__ == "__main__":
    main()

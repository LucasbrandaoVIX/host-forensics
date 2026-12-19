"""Publish completed external Block A exports onto the HoSTBench leaderboard and web site."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
import shutil

from host_forensics.benchmark.external import EXTERNAL_REGISTRY
from host_forensics.benchmark.history import build_report, render
from host_forensics.benchmark.runner import validate_export
from host_forensics.benchmark.suite import read

ROOT = Path("eval_results/global_v1/history")
EXPORTS = ROOT / "exports"
CONFIG = Path("configs")


def atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(obj if isinstance(obj, str) else json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def write_snapshot_html(template_path: Path, out_path: Path, data_json: str) -> None:
    html = template_path.read_text()
    pattern = r'(<script id="snapshot" type="application/json">).*?(</script>)'
    if not re.search(pattern, html, flags=re.DOTALL):
        raise ValueError(f"Could not find snapshot script tag in {template_path}")
    updated = re.sub(pattern, lambda m: m.group(1) + data_json + m.group(2), html, count=1, flags=re.DOTALL)
    atomic(out_path, updated)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--external-dir", default="eval_results/global_v1/external/full")
    ap.add_argument("--models", nargs="*", help="Optional subset of external model names to publish (default: all valid in --external-dir)")
    args = ap.parse_args(argv)

    lock = read(ROOT.parent / "full.json")
    plan_path = CONFIG / "benchmark_history.json"
    plan = read(plan_path)
    overlap = read(ROOT / "overlap.json")
    ext_dir = Path(args.external_dir)

    # Ensure external training profiles exist.
    profiles = plan.setdefault("training_profiles", {})
    profiles.setdefault("commfor_aigi", {
        "label": "Community Forensics (~4,803 AIGI generators, zero facial-video deepfake training)",
        "panels": [],
        "generators": [],
    })
    profiles.setdefault("ffpp_real_sbi", {
        "label": "FaceForensics++ real faces only (self-blended synthesis; zero fake generators)",
        "panels": [],
        "generators": [],
    })

    published = []
    candidates = sorted(ext_dir.glob("*.json"))
    if args.models:
        wanted = set(args.models)
        candidates = [p for p in candidates if p.stem in wanted]

    for src in candidates:
        exp = read(src)
        name = exp.get("name")
        if name not in EXTERNAL_REGISTRY:
            continue
        validate_export(lock, exp)
        spec = EXTERNAL_REGISTRY[name]
        dst = EXPORTS / f"{name}.json"
        shutil.copy2(src, dst)
        plan["models"][name] = f"external/{spec.checkpoint_relpath}"
        plan.setdefault("model_training", {})[name] = spec.training_profile
        for ref_model in ("v6.6", "v6.5"):
            if ref_model in plan["models"] and [name, ref_model] not in plan["comparisons"]:
                plan["comparisons"].append([name, ref_model])
        published.append(name)

    if not published:
        raise SystemExit(f"No valid external exports found in {ext_dir}")

    atomic(plan_path, plan)
    print(f"Published {len(published)} external exports to history: {published}", flush=True)

    # Reload all exports in plan and rebuild report.json, status.json, leaderboard.md, hostbench.html
    exports = {}
    for name in plan["models"]:
        p = EXPORTS / f"{name}.json"
        if not p.is_file():
            continue
        d = read(p)
        validate_export(lock, d)
        exports[name] = d

    report = build_report(
        lock, exports, plan, scope="core",
        allow_mixed_code=True, allow_mixed_env=True,
    )
    atomic(ROOT / "report.json", report)

    all_complete = len(exports) == len(plan["models"])
    state_msg = (
        "Complete"
        if all_complete
        else f"{len(exports)}/{len(plan['models'])} checkpoint policies complete"
    )
    status = {
        "state": state_msg,
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "suite": lock["digest"],
        "jobs": {n: ("scored" if n in exports else "pending") for n in plan["models"]},
    }
    atomic(ROOT / "status.json", status)
    atomic(ROOT / "leaderboard.md", render(report, plan, status, overlap["counts"]))

    # Rebuild offline HTML snapshots cleanly even if index.html already embeds a prior snapshot.
    hb_path = Path("scripts/hostbench.py")
    spec = importlib.util.spec_from_file_location("hostbench_gen", hb_path)
    hb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hb)
    data_str = hb.json_text(hb.get_data())
    write_snapshot_html(Path("demo/hostbench/index.html"), ROOT / "hostbench.html", data_str)
    shutil.copy2(ROOT / "hostbench.html", Path("demo/hostbench/index.html"))
    print(f"Updated HoSTBench site ({state_msg}) -> report.json, leaderboard.md, hostbench.html, demo/hostbench/index.html",
          flush=True)


if __name__ == "__main__":
    main()

"""Generate a structured HoSTBench core comparison report for external SOTA baselines."""
import argparse
import json
from pathlib import Path

import numpy as np

from host_forensics.benchmark.external import EXTERNAL_REGISTRY
from host_forensics.benchmark.history import audit_pair
from host_forensics.benchmark.report import summarize
from host_forensics.benchmark.scope import CORE_SCOPE, load_catalog
from host_forensics.benchmark.suite import read


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", default="eval_results/global_v1/full.json")
    p.add_argument("--exports-dir", default="eval_results/global_v1/external/full")
    p.add_argument("--references", nargs="*",
                   default=["eval_results/global_v1/history/exports/v6.6.json",
                            "eval_results/global_v1/history/exports/v6.5.json",
                            "eval_results/global_v1/history/exports/v6.json"])
    p.add_argument("--out-json", default="eval_results/global_v1/external/block_a_report.json")
    p.add_argument("--out-md", default="eval_results/global_v1/external/block_a_leaderboard.md")
    args = p.parse_args(argv)

    lock = read(args.lock)
    cat = load_catalog()
    exports = {}
    for ref in args.references:
        rp = Path(ref)
        if rp.is_file():
            exp = read(rp)
            exports[exp["name"]] = exp
    for jp in sorted(Path(args.exports_dir).glob("*.json")):
        exp = read(jp)
        if "predictions" in exp and "name" in exp:
            exports[exp["name"]] = exp

    models = {
        name: summarize(lock, exp, scope=CORE_SCOPE, catalog=cat)
        for name, exp in exports.items()
    }

    target = "v6.6" if "v6.6" in exports else ("v6.5" if "v6.5" in exports else None)
    pairs = []
    if target:
        for name in sorted(exports):
            if name in EXTERNAL_REGISTRY:
                pairs.append(audit_pair(lock, exports[name], exports[target], models, scope=CORE_SCOPE, catalog=cat))

    report = dict(suite=lock["digest"], profile=lock["profile"], scope=CORE_SCOPE,
                  models=models, comparisons=pairs)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".json.writing")
    tmp_json.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    tmp_json.replace(out_json)

    def row_key(name):
        v = models[name]["results"]["common"]["visual"]
        return (-v["macro_auroc"], -v["macro_recall"], name)

    lines = [
        "# HoSTBench Block A — External SOTA Baselines vs. HoST (Core Visual Scope)",
        "",
        f"Lock `{lock['digest']}` · `14` core panels · `26` generators · Common 5% FAR calibration (`150` genuine controls).",
        "",
        "## Headline Leaderboard (Common 5% FAR Policy)",
        "",
        "| Rank | Model | Type | Venue | Core AUROC | Core Recall | EER | Mean FAR (Max) | Grade | Native Recall |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for rank, name in enumerate(sorted(models, key=row_key), 1):
        v = models[name]["results"]["common"]["visual"]
        nat = models[name]["results"]["native"]["visual"]
        spec = EXTERNAL_REGISTRY.get(name)
        mtype = spec.family if spec else "HoST (Internal)"
        venue = spec.venue if spec else "This work"
        g = v.get("grade")
        gstr = f"{g['letter']} ({g['score']:.0f})" if g else "—"
        mfar = v.get("mean_far", float(np.mean([x["far"] for x in v["panels"].values()])))
        wfar = v.get("worst_far", float(max(x["far"] for x in v["panels"].values())))
        lines.append(
            f"| {rank} | `{name}` | {mtype} | {venue} | {v['macro_auroc']:.2%} | {v['macro_recall']:.2%} | "
            f"{v['macro_eer']:.2%} | {mfar:.2%} ({wfar:.1%}) | {gstr} | {nat['macro_recall']:.2%} |"
        )

    if pairs:
        lines += [
            "",
            f"## Paired Bootstrap Comparison (`baseline → {target}`, 2,000 source-group draws)",
            "",
            f"| Baseline → `{target}` | Δ AUROC (pts) | 95% CI | Δ Recall (pts) | 95% CI (recal) | Assessment |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for pair in sorted(pairs, key=lambda x: x["auroc_delta"]):
            aci = f"[{pair['auroc_ci95'][0]*100:+.2f}, {pair['auroc_ci95'][1]*100:+.2f}]"
            rci = f"[{pair['calibration_ci95'][0]*100:+.2f}, {pair['calibration_ci95'][1]*100:+.2f}]"
            lines.append(
                f"| `{pair['baseline']}` → `{target}` | {pair['auroc_delta']*100:+.2f} | {aci} | "
                f"{pair['delta']*100:+.2f} | {rci} | {pair['verdict']} |"
            )

    # Per-panel AUROC matrix
    panel_names = sorted(next(iter(models.values()))["results"]["common"]["visual"]["panels"].keys())
    core_panels = []
    sample_v = next(iter(models.values()))["results"]["common"]["visual"]
    core_map = (sample_v.get("scope_summaries", {}).get(CORE_SCOPE, {}) or {}).get("panels", {})
    core_panels = sorted(core_map.keys()) if core_map else panel_names

    lines += [
        "",
        "## Per-Panel Core AUROC Matrix (%)",
        "",
        "| Model | " + " | ".join(core_panels) + " |",
        "|---|" + "|".join("---:" for _ in core_panels) + "|",
    ]
    for name in sorted(models, key=row_key):
        v = models[name]["results"]["common"]["visual"]
        cmap = (v.get("scope_summaries", {}).get(CORE_SCOPE, {}) or {}).get("panels", v["panels"])
        vals = [f"{cmap[pn]['macro_auroc']*100:.1f}" if pn in cmap else "—" for pn in core_panels]
        lines.append(f"| `{name}` | " + " | ".join(vals) + " |")

    md = "\n".join(lines) + "\n"
    Path(args.out_md).write_text(md)
    print(md)


if __name__ == "__main__":
    main()

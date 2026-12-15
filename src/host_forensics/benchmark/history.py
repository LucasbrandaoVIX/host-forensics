"""Build a live, full-suite-only leaderboard from verified raw exports."""
from collections import defaultdict
import math

import numpy as np

from .report import paired_recall, summarize


def resampled_recall(lock, baseline, challenger, draws=2000):
    """Paired visual recall delta with control and positive source uncertainty.

    A single-track z transform is monotone. The cutoff in raw units is the
    same order statistic, so the normalization sample cancels in this test.
    """
    rng = np.random.default_rng(52)
    cal = []
    panels = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in lock["rows"]:
        if r["split"] == "norm" or r["audio"] == 1:
            continue
        pair = [x["predictions"]["visual/" + r["sha256"]]["scores"][0]
                for x in (baseline, challenger)]
        if r["split"] == "cal":
            cal.append(pair)
        elif r["visual"]:
            panels[r["panel"]][r["generator"]][r["source"]].append(pair)
    k = math.ceil(.95 * (len(cal) + 1)) - 1
    idx = rng.integers(len(cal), size=(draws, len(cal)))
    cutoff = np.partition(np.asarray(cal)[idx], k, axis=1)[:, k, :]
    delta = np.zeros(draws)
    for generators in panels.values():
        for sources in generators.values():
            counts = np.array(list(map(len, sources.values())))
            values = np.array([pair for group in sources.values() for pair in group])
            hits = (values[None, :, :] > cutoff[:, None, :]).astype(np.int8)
            sums = np.add.reduceat(hits[:, :, 1] - hits[:, :, 0], np.cumsum(counts) - counts, axis=1)
            idx = rng.integers(len(counts), size=(draws, len(counts)))
            sample = np.take_along_axis(sums, idx, axis=1).sum(1) / counts[idx].sum(1)
            delta += sample / len(generators) / len(panels)
    return np.percentile(delta, [2.5, 97.5]).tolist()


def audit_pair(lock, before, after, models):
    old, new = before["name"], after["name"]
    a, b = [models[n]["results"]["common"]["visual"] for n in (old, new)]
    fixed = paired_recall(lock, *[(x, models[x["name"]]["policies"]["common"]["visual"])
                                 for x in (before, after)])
    varied = resampled_recall(lock, before, after)
    if min(fixed[0], varied[0]) > 0:
        evidence = "Higher recall"
    elif max(fixed[1], varied[1]) < 0:
        evidence = "Lower recall"
    else:
        evidence = "Inconclusive"
    if b["over_budget"]:
        verdict = evidence + ", candidate exceeds FAR budget"
    elif a["over_budget"]:
        verdict = evidence + ", only candidate meets budget"
    elif evidence == "Higher recall":
        verdict = "Gain supported on this suite"
    else:
        verdict = evidence + ", both meet budget"
    return dict(baseline=old, candidate=new, delta=b["macro_recall"] - a["macro_recall"],
                auroc_delta=b["macro_auroc"] - a["macro_auroc"],
                conditional_ci95=fixed, calibration_ci95=varied, verdict=verdict,
                panels={p: {k: b["panels"][p][k] - a["panels"][p][k]
                            for k in ("macro_recall", "macro_auroc", "far")}
                        for p in a["panels"]})


def build_report(lock, exports, plan):
    if lock["profile"] != "full":
        raise ValueError("Historical comparisons require the full lock")
    models = {}
    for name, result in exports.items():
        if name != result["name"] or name not in plan["models"]:
            raise ValueError("Export/model mismatch")
        if models:
            first = next(iter(models.values()))
            if any(first[key] != result[key] for key in ("code", "environment")):
                raise ValueError("Mixed scoring code or environment")
        models[name] = summarize(lock, result)
    pairs = [audit_pair(lock, exports[a], exports[b], models) for a, b in plan["comparisons"]
             if a in exports and b in exports]
    return dict(suite=lock["digest"], profile="full", units="fractions", models=models,
                comparisons=pairs)


def render(report, plan, status, overlap):
    models = report["models"]
    primary = [name for name in plan["models"] if name not in plan["aliases"]]
    done = [name for name in primary if name in models]

    def track(name, mode="visual", policy="common"):
        return models[name]["results"][policy][mode]

    def order(name):
        s = track(name)
        return bool(s["over_budget"]), -s["macro_recall"], -s["macro_auroc"], name

    lines = ["# HoST global benchmark history", "",
             f"**{status['state']}** · {len(done)}/{len(primary)} weight sets · "
             f"{len(models)}/{len(plan['models'])} checkpoint policies · {status['updated']}", "",
             f"Full lock `{report['suite']}`", "",
             "2,670 test entries from 2,430 files. Only complete exports enter the tables. "
             "The 5% FAR target is fitted on common controls. Rates below are percentages.", "",
             "## Visual leaderboard", "",
             "First come models meeting the observed FAR budget on all nine panels. "
             "Within each group, rank by generator and panel balanced recall, then AUROC. "
             "The last column uses each checkpoint’s own operating point.", "",
             "| Rank | Model | Recall | AUROC | Worst FAR | Panels above 5% FAR | Native recall |",
             "|---:|---|---:|---:|---:|---|---:|"]
    for i, n in enumerate(sorted(done, key=order), 1):
        v = track(n)
        lines.append(f"| {i} | {n} | {v['macro_recall']:.2%} | {v['macro_auroc']:.2%} | "
                     f"{v['worst_far']:.2%} | {', '.join(v['over_budget']) or 'none'} | "
                     f"{track(n, policy='native')['macro_recall']:.2%} |")
    if not done:
        lines += ["", "No full runs have finished."]
    elif all(track(n)["over_budget"] for n in done):
        lines += ["", "**No completed model meets the visual FAR budget on every panel.**"]

    lines += ["", "## Paired improvement audit", "",
              "The main comparison is v5.2 against the selected v5.1. Deltas and 95% intervals "
              "are in percentage points. Positive values favor the candidate. Both intervals "
              "must exclude zero in the same direction to call a change. A fixed-budget gain "
              "also requires both models to meet every visual panel budget.", "",
              "| Baseline → candidate | Δ recall | Fixed cutoff | Resampled cutoff | Δ AUROC | Assessment |",
              "|---|---:|---:|---:|---:|---|"]

    def interval(values):
        return f"[{values[0]*100:+.2f}, {values[1]*100:+.2f}]"

    for p in report["comparisons"]:
        lines.append(f"| {p['baseline']} → {p['candidate']} | {100*p['delta']:+.2f} | "
                     f"{interval(p['conditional_ci95'])} | {interval(p['calibration_ci95'])} | "
                     f"{100*p['auroc_delta']:+.2f} | {p['verdict']} |")
        if p["baseline"] == "v5.1" and p["candidate"] == "v5.2":
            lines[3:3] = [f"**v5.2 against v5.1** — {p['verdict']}. "
                          f"Recall changed by {100*p['delta']:+.2f} points "
                          f"(95% interval with recalibration {interval(p['calibration_ci95'])}).", ""]
    if not report["comparisons"]:
        lines += ["", "Waiting for both members of a planned comparison."]
    lines += ["", "Each interval uses 2,000 paired draws of positive source groups within generator. "
              "The second also resamples the 100 cutoff controls in matched pairs. "
              "Shared sources across cells, training variance and multiple comparisons remain limitations. "
              "Secondary comparisons are exploratory.", "",
              ]
    if {"v5.1", "v5.2"} <= models.keys():
        lines += ["## Flagship operating points", "",
                  "Changes from selected v5.1 to v5.2 in percentage points. Compare common "
                  "and native policies to see whether a change survives recalibration. "
                  "Lower FAR and bleed are better. AV differences are descriptive.", "",
                  "| Policy | Panel | Δ FAR | Δ exact | Δ visual hit FR | Δ audio bleed FR | "
                  "Δ audio hit RF | Δ visual bleed RF | Δ both hit FF | Δ AV mAP |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        notes = []
        for policy in ("common", "native"):
            left, right = [track(n, "av", policy)["panels"] for n in ("v5.1", "v5.2")]
            for panel, a in left.items():
                b = right[panel]
                metrics = ("far", "attribution_accuracy", "visual_hit_FR", "audio_bleed_FR",
                           "audio_hit_RF", "visual_bleed_RF", "both_hit_FF", "av_map_30_70")
                changes = ["—" if a.get(k) is None else f"{100*(b[k]-a[k]):+.2f}" for k in metrics]
                lines.append(f"| {policy} | {panel} | " + " | ".join(changes) + " |")
            av = track("v5.2", "av", policy)
            notes.append(f"v5.2 {policy} AV exceeds 5% FAR on " +
                         (", ".join(av["over_budget"]) if av["over_budget"] else "neither panel") + ".")
        lines += ["", " ".join(notes), ""]
    lines += [
              "## Visual results by panel", "",
              "| Model | Panel | Balanced recall | Balanced AUROC | False alarms | FAR |",
              "|---|---|---:|---:|---:|---:|"]
    for n in sorted(done, key=order):
        for panel, x in track(n)["panels"].items():
            lines.append(f"| {n} | {panel} | {x['macro_recall']:.2%} | {x['macro_auroc']:.2%} | "
                         f"{x['false_alarms']}/{x['negative']} | {x['far']:.2%} |")
    lines += ["", "## Audiovisual attribution and localization", "",
              "FR has only edited video, RF only edited audio and FF both. Bleed means a false flag "
              "on the untouched track. Exact requires both track labels to match. mAP covers temporal "
              "IoU 0.30–0.70. Dashes mark unavailable conditions.", "",
              "| Model | Panel | Policy | FAR | Exact | Visual hit FR | Audio bleed FR | Audio hit RF | "
              "Visual bleed RF | Both hit FF | AV mAP |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in plan["models"]:
        if n not in models or not models[n]["audio"]:
            continue
        for policy in (["native"] if n in plan["aliases"] else ["common", "native"]):
            for panel, x in track(n, "av", policy)["panels"].items():
                values = [x.get(k) for k in ("far", "attribution_accuracy", "visual_hit_FR", "audio_bleed_FR",
                                              "audio_hit_RF", "visual_bleed_RF", "both_hit_FF", "av_map_30_70")]
                lines.append(f"| {n} | {panel} | {policy} | " +
                             " | ".join("—" if v is None else f"{v:.2%}" for v in values) + " |")
    lines += ["", "## Coverage and exposure", "",
              "Stage-one snapshots with identical detector tensors and unfinished training runs are excluded. "
              "Alternate calibrations share a rank with their verified identical weights. "
              "The stand-in is a diagnostic. Historical training data, crops and compute differ. "
              "These previously inspected panels measure pipeline performance and cannot isolate an architectural effect.", "",
              "| Checkpoint | Status | Native visual recall | Native worst FAR |",
              "|---|---|---:|---:|"]
    for n in plan["models"]:
        state = status["jobs"][n]
        if n in plan["aliases"]:
            state += " · same weights as " + plan["aliases"][n]
        native = track(n, policy="native") if n in models else None
        rate = f"{native['macro_recall']:.2%} | {native['worst_far']:.2%}" if native else "— | —"
        lines.append(f"| {n} | {state} | {rate} |")
    lines += ["", "Byte matches against available v5 manifests are counted by distinct locked file. "
              "A zero cannot rule out recompression, related identities or shared source footage. "
              "Earlier training tensors do not support this raw file check.", "",
              "| Manifest | Test matches in train / dev / cal | Controls in cal | Missing files |",
              "|---|---:|---:|---:|"]
    for n, x in overlap.items():
        counts = " / ".join(str(x[k]["test"]) for k in ("train", "dev", "cal"))
        missing = sum(x[k]["missing"] for k in ("train", "dev", "cal"))
        lines.append(f"| {n} | {counts} | {x['cal']['controls']} | {missing} |")
    lines += ["", "See [full metrics and policies](report.json), [queue status](status.json), "
              "[worker log](queue.log) and [protocol](../../../docs/global_benchmark.md).", ""]
    return "\n".join(lines)

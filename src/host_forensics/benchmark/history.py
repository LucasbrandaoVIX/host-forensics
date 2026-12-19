"""Build a live, scope-aware full-suite leaderboard from verified raw exports."""
from collections import defaultdict
import math

import numpy as np

from .report import paired_auroc, paired_recall, summarize
from .scope import CORE_SCOPE, detection_grade, load_catalog, row_in_scope


def resampled_recall(lock, baseline, challenger, draws=2000, scope=CORE_SCOPE, catalog=None):
    """Paired visual recall delta with control and positive source uncertainty.

    A single-track z transform is monotone. The cutoff in raw units is the
    same order statistic, so the normalization sample cancels in this test.
    """
    cat = load_catalog(catalog)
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
        elif r["visual"] and row_in_scope(r, scope=scope, catalog=cat):
            panels[r["panel"]][r["generator"]][r["source"]].append(pair)
    if not panels:
        raise ValueError(f"No positive visual panels found for scope={scope!r}")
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


def audit_pair(lock, before, after, models, scope=CORE_SCOPE, catalog=None):
    cat = load_catalog(catalog)
    old, new = before["name"], after["name"]
    a, b = [models[n]["results"]["common"]["visual"] for n in (old, new)]
    fixed = paired_recall(lock, *[(x, models[x["name"]]["policies"]["common"]["visual"])
                                  for x in (before, after)], scope=scope, catalog=cat)
    varied = resampled_recall(lock, before, after, scope=scope, catalog=cat)
    auroc_ci = paired_auroc(lock, before, after, scope=scope, catalog=cat)

    if auroc_ci[0] > 0:
        auc_msg = "Higher AUROC"
    elif auroc_ci[1] < 0:
        auc_msg = "Lower AUROC"
    else:
        auc_msg = "AUROC inconclusive"

    if min(fixed[0], varied[0]) > 0:
        rec_msg = "higher recall"
    elif max(fixed[1], varied[1]) < 0:
        rec_msg = "lower recall"
    else:
        rec_msg = "recall inconclusive"

    above = b.get("above_5pct_far", b.get("over_budget", []))
    n_panels = len((b.get("scope_summaries", {}).get(scope, {}) or {}).get("panels") or b["panels"])
    if above:
        far_note = f"FAR > 5% on {len(above)}/{n_panels} panels (max {b['worst_far']:.1%})"
    else:
        far_note = f"all {n_panels} panels <= 5% FAR"

    verdict = f"{auc_msg}, {rec_msg} ({far_note})"
    a_panels = (a.get("scope_summaries", {}).get(scope, {}) or {}).get("panels") or a["panels"]
    b_panels = (b.get("scope_summaries", {}).get(scope, {}) or {}).get("panels") or b["panels"]
    return dict(
        baseline=old,
        candidate=new,
        scope=scope,
        delta=b["macro_recall"] - a["macro_recall"],
        auroc_delta=b["macro_auroc"] - a["macro_auroc"],
        auroc_ci95=auroc_ci,
        conditional_ci95=fixed,
        calibration_ci95=varied,
        verdict=verdict,
        panels={p: {k: b_panels[p][k] - a_panels[p][k]
                    for k in ("macro_recall", "macro_auroc", "far")}
                for p in a_panels if p in b_panels},
    )


def build_report(lock, exports, plan, scope=CORE_SCOPE, catalog=None, allow_mixed_code=False,
                 allow_mixed_env=False):
    if lock["profile"] != "full":
        raise ValueError("Historical comparisons require the full lock")
    cat = load_catalog(catalog)
    models = {}
    if allow_mixed_env:
        keys_to_check = () if allow_mixed_code else ("code",)
    else:
        keys_to_check = ("environment",) if allow_mixed_code else ("code", "environment")
    for name, result in exports.items():
        if name != result["name"] or name not in plan["models"]:
            raise ValueError("Export/model mismatch")
        if models:
            first = next(iter(models.values()))
            if any(first[key] != result[key] for key in keys_to_check):
                raise ValueError("Mixed scoring code or environment")
        models[name] = summarize(lock, result, scope=scope, catalog=cat)
    pairs = [audit_pair(lock, exports[a], exports[b], models, scope=scope, catalog=cat)
             for a, b in plan["comparisons"] if a in exports and b in exports]
    return dict(suite=lock["digest"], profile="full", scope=scope, units="fractions",
                models=models, comparisons=pairs)


def render(report, plan, status, overlap):
    models = report["models"]
    scope = report.get("scope", CORE_SCOPE)
    primary = [name for name in plan["models"] if name not in plan["aliases"]]
    done = [name for name in primary if name in models]

    def track(name, mode="visual", policy="common"):
        return models[name]["results"][policy][mode]

    def order(name):
        s = track(name)
        return -s["macro_auroc"], -s["macro_recall"], name

    def fmt_opt(val):
        return "—" if val is None else f"{val:.2%}"

    def fmt_grade(summary):
        g = summary.get("grade")
        if g is None:
            mean_far = summary.get("mean_far")
            if mean_far is None and summary.get("panels"):
                mean_far = float(np.mean([p["far"] for p in summary["panels"].values()]))
            g = detection_grade(summary.get("macro_auroc"), summary.get("macro_recall"), mean_far)
        return "—" if g is None else f"{g['letter']} ({g['score']:.0f})"

    core_panels_n, core_gens_n = 0, 0
    if done:
        sample_core = (track(done[0]).get("scope_summaries", {}).get(CORE_SCOPE, {}) or {})
        core_panels_n = sample_core.get("panel_count") or len(sample_core.get("panels") or {})
        core_gens_n = sample_core.get("generator_count") or 0
    scope_desc = (f"in-scope edited real human videos (`core`: {core_panels_n} panels, {core_gens_n} generators; "
                  "excluding `thb_6` and 6 `df40_14` I2V/avatar generators)"
                  if scope == CORE_SCOPE else "all visual panels")

    lines = ["# HoST global benchmark history", "",
             f"**{status['state']}** · {len(done)}/{len(primary)} weight sets · "
             f"{len(models)}/{len(plan['models'])} checkpoint policies · {status['updated']}", "",
             f"Full lock `{report['suite']}` · Active scope: **{scope}**", "",
             f"Headline rankings evaluate {scope_desc}. "
             "Models are ranked by balanced visual **AUROC** (primary ranking metric), then fixed-cutoff recall. "
             "**Grade** (`A–F`, `0–100`) combines AUROC and balanced accuracy (`0.5 × Recall + 0.5 × (1 − Mean FAR)`) "
             "so false alarms are reflected smoothly without one outlier domain dominating. "
             "Rates below are percentages.", "",
             "## Visual leaderboard (in-scope edited real video)", "",
             "| Rank | Model | Grade | AUROC | Recall | EER | Visual tAP (50/75/95) | Native recall |",
             "|---:|---|---|---:|---:|---:|---:|---:|"]
    for i, n in enumerate(sorted(done, key=order), 1):
        v = track(n)
        tvis = (v.get("temporal_visual") or {}).get("mean_map_50_75_95")
        nat = track(n, policy="native")
        lines.append(
            f"| {i} | {n} | {fmt_grade(v)} | {v['macro_auroc']:.2%} | {v['macro_recall']:.2%} | "
            f"{fmt_opt(v.get('macro_eer'))} | "
            f"{fmt_opt(tvis)} | {nat['macro_recall']:.2%} |"
        )
    if not done:
        lines += ["", "No full runs have finished."]

    lines += ["", "## Paired improvement audit (in-scope visual)", "",
              "Deltas and 95% intervals are in percentage points on the active scope (`core` edited real videos). "
              "Positive values favor the candidate. Both AUROC and recall intervals resample source groups; "
              "the recall interval also resamples the 100 calibration controls.", "",
              "| Baseline → candidate | Δ AUROC | AUROC 95% CI | Δ Recall | Recall 95% CI (recal) | Assessment |",
              "|---|---:|---:|---:|---:|---|"]

    def interval(values):
        return f"[{values[0]*100:+.2f}, {values[1]*100:+.2f}]"

    for p in report["comparisons"]:
        auc_ci = interval(p["auroc_ci95"]) if "auroc_ci95" in p else "—"
        lines.append(f"| {p['baseline']} → {p['candidate']} | {100*p['auroc_delta']:+.2f} | "
                     f"{auc_ci} | {100*p['delta']:+.2f} | "
                     f"{interval(p['calibration_ci95'])} | {p['verdict']} |")
        if p["baseline"] == "v5.1" and p["candidate"] == "v5.2":
            lines[3:3] = [
                f"**v5.2 against v5.1 ({scope})** — {p['verdict']}. "
                f"AUROC changed by {100*p['auroc_delta']:+.2f} pts ({auc_ci}); "
                f"recall changed by {100*p['delta']:+.2f} pts ({interval(p['calibration_ci95'])}).", ""
            ]
    if not report["comparisons"]:
        lines += ["", "Waiting for both members of a planned comparison."]

    lines += ["", "## Visual results by panel", "",
              "For mixed panels (`df40_14`), `Core` reports the 8 real-video face-swap generators; "
              "`thb_6` and 6 `df40_14` I2V/avatar generators are tagged out-of-scope synthesis.", "",
              "| Model | Panel | Scope | Balanced AUROC | Balanced recall | False alarms | FAR |",
              "|---|---|---|---:|---:|---:|---:|"]
    for n in sorted(done, key=order):
        v = track(n)
        core_panels = (v.get("scope_summaries", {}).get(CORE_SCOPE, {}) or {}).get("panels", {})
        for panel_name, x in v["panels"].items():
            pscope = x.get("panel_scope", CORE_SCOPE)
            if panel_name in core_panels and core_panels[panel_name]["total_generators"] > len(core_panels[panel_name]["generators"]):
                cp = core_panels[panel_name]
                lines.append(
                    f"| {n} | {panel_name} (core {len(cp['generators'])}/{cp['total_generators']}) | "
                    f"core | {cp['macro_auroc']:.2%} | {cp['macro_recall']:.2%} | "
                    f"{x['false_alarms']}/{x['negative']} | {x['far']:.2%} |"
                )
            lines.append(
                f"| {n} | {panel_name} | {pscope} | {x['macro_auroc']:.2%} | "
                f"{x['macro_recall']:.2%} | {x['false_alarms']}/{x['negative']} | {x['far']:.2%} |"
            )

    # Secondary task: Visual temporal localization
    timed_rows = []
    for n in sorted(done, key=order):
        tpanels = (track(n).get("temporal_visual") or {}).get("panels", {})
        for panel_name, t in sorted(tpanels.items()):
            timed_rows.append(
                f"| {n} | {panel_name} | {t['events']} | {fmt_opt(t['map_50_75_95'])} | "
                f"{fmt_opt(t['ap_50'])} | {fmt_opt(t['ap_75'])} | {fmt_opt(t['ap_95'])} | "
                f"{fmt_opt(t['map_30_70'])} |"
            )
    if timed_rows:
        lines += ["", "## Visual temporal localization (secondary task)", "",
                  "Visual-only temporal average precision on datasets with verified edit intervals "
                  "(IoU 0.50 / 0.75 / 0.95 standard mean and legacy 0.30–0.70 mean).", "",
                  "| Model | Panel | Events | tAP (50/75/95) | AP@0.50 | AP@0.75 | AP@0.95 | mAP (30–70) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|",
                  *timed_rows]

    # Archived audiovisual reference (only rendered when AV-capable exports exist)
    av_rows = []
    for n in plan["models"]:
        if n not in models or not models[n]["audio"]:
            continue
        for policy in (["native"] if n in plan["aliases"] else ["common", "native"]):
            if "av" not in models[n]["results"].get(policy, {}):
                continue
            for panel_name, x in track(n, "av", policy)["panels"].items():
                values = [x.get(k) for k in ("far", "attribution_accuracy", "visual_hit_FR", "audio_bleed_FR",
                                             "audio_hit_RF", "visual_bleed_RF", "both_hit_FF", "av_map_30_70")]
                av_rows.append(f"| {n} | {panel_name} | {policy} | " +
                               " | ".join("—" if v is None else f"{v:.2%}" for v in values) + " |")
    if av_rows:
        lines += ["", "## Archived audiovisual reference (out of active scope)", "",
                  "Retained for historical comparison of earlier AV checkpoints. Audio is outside the active visual-only scope.", "",
                  "| Model | Panel | Policy | FAR | Exact | Visual hit FR | Audio bleed FR | Audio hit RF | "
                  "Visual bleed RF | Both hit FF | AV mAP |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                  *av_rows]

    lines += ["", "## Coverage and exposure", "",
              "Stage-one snapshots with identical detector tensors and unfinished training runs are excluded. "
              "Alternate calibrations share a rank with their verified identical weights. "
              "Historical training data, crops and compute differ across versions.", "",
              "| Checkpoint | Status | Native grade | Native in-scope AUROC | Native in-scope recall |",
              "|---|---|---|---:|---:|"]
    for n in plan["models"]:
        state = status["jobs"][n]
        if n in plan["aliases"]:
            state += " · same weights as " + plan["aliases"][n]
        native = track(n, policy="native") if n in models else None
        rate = (f"{fmt_grade(native)} | {native['macro_auroc']:.2%} | {native['macro_recall']:.2%}"
                if native else "— | — | —")
        lines.append(f"| {n} | {state} | {rate} |")
    lines += ["", "Byte matches against available v5 manifests are counted by distinct locked file. "
              "A zero cannot rule out recompression, related identities or shared source footage.", "",
              "| Manifest | Test matches in train / dev / cal | Controls in cal | Missing files |",
              "|---|---:|---:|---:|"]
    for n, x in overlap.items():
        counts = " / ".join(str(x[k]["test"]) for k in ("train", "dev", "cal"))
        missing = sum(x[k]["missing"] for k in ("train", "dev", "cal"))
        lines.append(f"| {n} | {counts} | {x['cal']['controls']} | {missing} |")
    lines += ["", "See [full metrics and policies](report.json), [queue status](status.json), "
              "[worker log](queue.log), [research scope](../../../docs/research_scope.md) and "
              "[protocol](../../../docs/global_benchmark.md).", ""]
    return "\n".join(lines)

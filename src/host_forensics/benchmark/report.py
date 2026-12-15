"""Metrics computed only after verifying a complete, matching prediction export."""
from collections import defaultdict

import numpy as np

from host_forensics.metrics.evaluation import compute_auroc, _single_track_ap

from .policy import decide, fit
from .runner import validate_export


def binary(y, scores, flags):
    """Evaluate ties as a single operating point, interpolate the EER crossing."""
    y = np.asarray(y, bool)
    f = np.asarray(flags, bool)
    s = np.asarray(scores, float)
    n, p = int((~y).sum()), int(y.sum())
    if not n or not p:
        raise ValueError("Missing class in binary panel")
    order = np.argsort(-s)
    ends = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])
    tp = np.cumsum(y[order])[ends]
    recall = np.r_[0., tp / p]
    fpr = np.r_[0., (ends + 1 - tp) / n]
    eer = np.interp(0., fpr + recall - 1., fpr)
    return dict(positive=p, negative=n, hits=int(f[y].sum()), false_alarms=int(f[~y].sum()),
                auroc=compute_auroc(y, s), eer=float(eer),
                average_precision=float(np.sum(np.diff(recall) * tp / (ends + 1))),
                recall=float(f[y].mean()), far=float(f[~y].mean()))


def temporal(items, track):
    if not all(r["intervals"] is not None for r, _, _ in items):
        return None
    label = ("visual", "audio")[track]
    gts = [r["intervals"] if r[label] else [] for r, _, _ in items]
    if not any(gts):
        return None
    preds = [[(p["start"], p["end"], p["event_logit"]) for p in raw["proposals"][track]]
             for _, raw, _ in items]
    aps = {f"{q/100:.2f}": _single_track_ap(preds, gts, q/100)
           for q in [*range(30, 71, 5), 75, 95]}
    return dict(events=sum(map(len, gts)), ap=aps,
                map_30_70=float(np.mean([v for k, v in aps.items() if float(k) <= .70])))


def panel(items, mode, has_temporal):
    y = np.array([[bool(r["visual"]), bool(r["audio"])] for r, _, _ in items])
    flags = np.array([decision["flags"] for _, _, decision in items])
    scores = np.array([decision["margin"] for _, _, decision in items])
    positive = y.any(1)
    summary = binary(positive, scores, flags.any(1))
    summary["sources"] = len({r["source"] for r, _, _ in items})
    summary["by_generator"] = {}
    names = np.array([r["generator"] for r, _, _ in items])
    for gen in sorted(set(names[positive].tolist())):
        m = (~positive) | (names == gen)
        summary["by_generator"][gen] = binary(positive[m], scores[m], flags[m].any(1))
    for metric in ("auroc", "recall"):
        summary["macro_" + metric] = float(np.mean([x[metric] for x in summary["by_generator"].values()]))
    if mode == "av":
        classes = ("RR", "RF", "FR", "FF")
        actual = y[:, 0]*2 + y[:, 1]
        predicted = flags[:, 0]*2 + flags[:, 1]
        summary["attribution_accuracy"] = float(np.mean(actual == predicted))
        summary["confusion"] = {}
        for i, name in enumerate(classes):
            selected = predicted[actual == i]
            if selected.size:
                summary["confusion"][name] = dict(zip(classes, np.bincount(selected, minlength=4).tolist()))
        for key, i, k in [("visual_hit_FR", 2, 0), ("audio_bleed_FR", 2, 1),
                          ("audio_hit_RF", 1, 1), ("visual_bleed_RF", 1, 0)]:
            summary[key] = float(flags[actual == i, k].mean()) if (actual == i).any() else None
        summary["both_hit_FF"] = float((predicted[actual == 3] == 3).mean()) if (actual == 3).any() else None
        for i, label in enumerate(("visual", "audio")):
            summary[label] = binary(y[:, i], [d["z"][i] for _, _, d in items], flags[:, i])
    if has_temporal:
        summary["temporal"] = {name: temporal(items, i) for i, name in enumerate(("visual", "audio"))
                               if i == 0 or mode == "av"}
        if mode == "av" and all(summary["temporal"].values()):
            summary["av_map_30_70"] = float(np.mean([t["map_30_70"] for t in summary["temporal"].values()]))
    return summary


def policies(lock, result):
    policies = {}
    for mode in (["visual", "av"] if result["audio"] else ["visual"]):
        if result.get("native"):
            policies.setdefault("native", {})[mode] = result["native"]
        if lock["profile"] == "full":
            controls = [(r, result["predictions"][mode + "/" + r["sha256"]]["scores"])
                        for r in lock["rows"] if r["split"] != "test"]
            policies.setdefault("common", {})[mode] = fit(controls, mode == "av")
    if not policies:
        raise ValueError("Smoke exports require a native policy")
    return policies


def summarize(lock, result):
    validate_export(lock, result)
    record = {k: v for k, v in result.items() if k not in ("predictions", "native")}
    record["policies"] = policies(lock, result)
    record["results"] = {}
    for policy_name, modes in record["policies"].items():
        record["results"][policy_name] = {}
        for mode, policy in modes.items():
            grouped = defaultdict(list)
            for r in lock["rows"]:
                if r["split"] != "test":
                    continue
                raw = result["predictions"].get(mode + "/" + r["sha256"])
                if raw is not None:
                    grouped[r["panel"]].append((r, raw, decide(raw["scores"], policy)))
            panels = {name: panel(items, mode, result["temporal"]) for name, items in grouped.items()}
            summary = dict(panels=panels, over_budget=[k for k, p in panels.items() if p["far"] > .05])
            if lock["profile"] == "full":
                for metric in ("macro_auroc", "macro_recall"):
                    summary[metric] = float(np.mean([p[metric] for p in panels.values()]))
                summary["worst_far"] = max(p["far"] for p in panels.values())
            record["results"][policy_name][mode] = summary
    return record


def paired_recall(lock, baseline, challenger):
    """Paired percentile interval, resampling positive source groups within generator cells."""
    rng = np.random.default_rng(17)
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in lock["rows"]:
        if r["split"] != "test" or not r["visual"] or r["audio"] == 1:
            continue
        hits = [int(decide(res["predictions"]["visual/" + r["sha256"]]["scores"], policy)["flagged"])
                for res, policy in (baseline, challenger)]
        cells[r["panel"]][r["generator"]][r["source"]].append(hits[1] - hits[0])
    intervals = []
    for generators in cells.values():
        draws = []
        for groups in generators.values():
            counts = np.array([len(xs) for xs in groups.values()])
            sums = np.array([sum(xs) for xs in groups.values()])
            idx = rng.integers(len(groups), size=(2000, len(groups)))
            draws.append(sums[idx].sum(1) / counts[idx].sum(1))
        intervals.append(np.mean(draws, axis=0))
    return np.percentile(np.mean(intervals, axis=0), [2.5, 97.5]).tolist()


def compare(lock, exports):
    models, deltas = {}, {}
    for result in exports:
        name = result["name"]
        if name in models:
            raise ValueError(f"Duplicate model name {name}")
        models[name] = summarize(lock, result)
    if lock["profile"] == "full" and len(exports) > 1:
        def reference(res):
            return res, models[res["name"]]["policies"]["common"]["visual"]

        base = exports[0]
        for res in exports[1:]:
            a, b = [models[x["name"]]["results"]["common"]["visual"] for x in (base, res)]
            deltas[res["name"]] = dict(baseline=base["name"], delta=b["macro_recall"]-a["macro_recall"],
                                       conditional_ci95=paired_recall(lock, reference(base), reference(res)))
    return dict(suite=lock["digest"], profile=lock["profile"], units="fractions", models=models,
                paired_common_visual_recall=deltas)

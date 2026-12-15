"""Metrics computed only after verifying a complete, matching prediction export."""
from collections import defaultdict

import numpy as np

from host_forensics.metrics.evaluation import compute_auroc, _single_track_ap

from .policy import decide, fit
from .runner import validate_export
from .scope import CORE_SCOPE, cell_scope, detection_grade, filter_visual_summary, load_catalog, panel_scope_status, row_in_scope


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
                map_50_75_95=float(np.mean([aps["0.50"], aps["0.75"], aps["0.95"]])),
                map_30_70=float(np.mean([v for k, v in aps.items() if float(k) <= .70])))


def panel(items, mode, has_temporal, catalog=None):
    panel_name = items[0][0]["panel"]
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
        g = binary(positive[m], scores[m], flags[m].any(1))
        g["scope"] = cell_scope(panel_name, gen, catalog)
        summary["by_generator"][gen] = g
    gen_scopes = {g["scope"] for g in summary["by_generator"].values()}
    if gen_scopes == {CORE_SCOPE}:
        summary["panel_scope"] = CORE_SCOPE
    elif CORE_SCOPE in gen_scopes:
        summary["panel_scope"] = "mixed"
    elif gen_scopes:
        summary["panel_scope"] = sorted(gen_scopes)[0]
    else:
        summary["panel_scope"] = panel_scope_status(panel_name, catalog)
    for metric in ("auroc", "recall", "eer"):
        summary["macro_" + metric] = float(np.mean([x[metric] for x in summary["by_generator"].values()]))
    core_gens = [x for x in summary["by_generator"].values() if x["scope"] == CORE_SCOPE]
    if core_gens:
        for metric in ("auroc", "recall", "eer"):
            summary["core_macro_" + metric] = float(np.mean([x[metric] for x in core_gens]))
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


def summarize(lock, result, scope=CORE_SCOPE, catalog=None):
    validate_export(lock, result)
    cat = load_catalog(catalog)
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
            panels = {name: panel(items, mode, result["temporal"], cat) for name, items in grouped.items()}
            summary = dict(panels=panels, over_budget=[k for k, p in panels.items() if p["far"] > .05])
            if lock["profile"] == "full":
                if mode == "visual":
                    all_agg = filter_visual_summary(summary, scope="all", catalog=cat)
                    active_agg = filter_visual_summary(summary, scope=scope, catalog=cat)
                    summary["scope"] = active_agg["scope"]
                    summary["macro_auroc"] = active_agg["macro_auroc"]
                    summary["macro_recall"] = active_agg["macro_recall"]
                    summary["macro_eer"] = active_agg["macro_eer"]
                    summary["mean_far"] = active_agg["mean_far"]
                    summary["worst_far"] = active_agg["worst_far"]
                    summary["grade"] = active_agg["grade"]
                    summary["above_5pct_far"] = active_agg["above_5pct_far"]
                    summary["over_budget"] = active_agg["above_5pct_far"]
                    summary["temporal_visual"] = active_agg["temporal_visual"]
                    summary["scope_summaries"] = {"core": filter_visual_summary(summary, CORE_SCOPE, cat), "all": all_agg}
                else:
                    for metric in ("macro_auroc", "macro_recall", "macro_eer"):
                        summary[metric] = float(np.mean([p[metric] for p in panels.values()]))
                    summary["mean_far"] = float(np.mean([p["far"] for p in panels.values()]))
                    summary["worst_far"] = max(p["far"] for p in panels.values())
                    summary["grade"] = detection_grade(summary["macro_auroc"], summary["macro_recall"], summary["mean_far"])
                    summary["above_5pct_far"] = list(summary["over_budget"])
            record["results"][policy_name][mode] = summary
    return record


def paired_recall(lock, baseline, challenger, scope=CORE_SCOPE, catalog=None):
    """Paired percentile interval, resampling positive source groups within in-scope generator cells."""
    cat = load_catalog(catalog)
    rng = np.random.default_rng(17)
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in lock["rows"]:
        if r["split"] != "test" or not r["visual"] or r["audio"] == 1:
            continue
        if not row_in_scope(r, scope=scope, catalog=cat):
            continue
        hits = [int(decide(res["predictions"]["visual/" + r["sha256"]]["scores"], policy)["flagged"])
                for res, policy in (baseline, challenger)]
        cells[r["panel"]][r["generator"]][r["source"]].append(hits[1] - hits[0])
    if not cells:
        raise ValueError(f"No positive visual cells found for scope={scope!r}")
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


def paired_auroc(lock, baseline, challenger, scope=CORE_SCOPE, catalog=None, draws=2000):
    """Paired percentile interval for visual AUROC delta across in-scope source groups."""
    cat = load_catalog(catalog)
    rng = np.random.default_rng(31)
    pos_cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    neg_panels = defaultdict(lambda: defaultdict(list))
    for r in lock["rows"]:
        if r["split"] != "test" or r["audio"] == 1:
            continue
        if not row_in_scope(r, scope=scope, catalog=cat):
            continue
        pair = [float(res["predictions"]["visual/" + r["sha256"]]["scores"][0])
                for res in (baseline, challenger)]
        if r["visual"]:
            pos_cells[r["panel"]][r["generator"]][r["source"]].append(pair)
        else:
            neg_panels[r["panel"]][r["source"]].append(pair)
    if not pos_cells:
        raise ValueError(f"No positive visual cells found for scope={scope!r}")

    def _cell_auroc_pair(pos_groups, neg_groups):
        # Flatten pairs per group; fast vectorized U-statistic per draw over source groups.
        p_counts = np.array([len(g) for g in pos_groups])
        n_counts = np.array([len(g) for g in neg_groups])
        p_vals = np.array([x for g in pos_groups for x in g], dtype=np.float64)
        n_vals = np.array([x for g in neg_groups for x in g], dtype=np.float64)
        # Precompute pairwise indicator matrix M[ip, in] in {0, 0.5, 1} for each model,
        # reduced to source-group sums: S_k[gp, gn] = sum_{i in gp, j in gn} I(p_i > n_j) + 0.5 I(p_i == n_j).
        p_starts = np.cumsum(p_counts) - p_counts
        n_starts = np.cumsum(n_counts) - n_counts
        diff_mat = []
        for k in (0, 1):
            cmp = (p_vals[:, k:k + 1] > n_vals[None, :, k]).astype(np.float64)
            cmp += 0.5 * (p_vals[:, k:k + 1] == n_vals[None, :, k])
            by_p = np.add.reduceat(cmp, p_starts, axis=0)
            by_pn = np.add.reduceat(by_p, n_starts, axis=1)
            diff_mat.append(by_pn)
        delta_mat = diff_mat[1] - diff_mat[0]  # (G_p, G_n)
        gp, gn = delta_mat.shape
        p_idx = rng.integers(gp, size=(draws, gp))
        n_idx = rng.integers(gn, size=(draws, gn))
        # Resample group counts per draw: sum_{a,b} w_p[a] * delta_mat[a, b] * w_n[b] / (N_p * N_n)
        wp = np.zeros((draws, gp), dtype=np.float64)
        wn = np.zeros((draws, gn), dtype=np.float64)
        rows_d = np.arange(draws)[:, None]
        np.add.at(wp, (rows_d, p_idx), 1.0)
        np.add.at(wn, (rows_d, n_idx), 1.0)
        num = np.einsum("dp,pn,dn->d", wp, delta_mat, wn)
        den = (wp @ p_counts) * (wn @ n_counts)
        return num / np.maximum(den, 1.0)

    panel_deltas = []
    for p_name, generators in pos_cells.items():
        neg_groups = list(neg_panels[p_name].values())
        gen_deltas = [_cell_auroc_pair(list(groups.values()), neg_groups) for groups in generators.values()]
        panel_deltas.append(np.mean(gen_deltas, axis=0))
    return np.percentile(np.mean(panel_deltas, axis=0), [2.5, 97.5]).tolist()


def compare(lock, exports, scope=CORE_SCOPE, catalog=None):
    cat = load_catalog(catalog)
    models, recall_deltas, auroc_deltas = {}, {}, {}
    for result in exports:
        name = result["name"]
        if name in models:
            raise ValueError(f"Duplicate model name {name}")
        models[name] = summarize(lock, result, scope=scope, catalog=cat)
    if lock["profile"] == "full" and len(exports) > 1:
        def reference(res):
            return res, models[res["name"]]["policies"]["common"]["visual"]

        base = exports[0]
        for res in exports[1:]:
            a, b = [models[x["name"]]["results"]["common"]["visual"] for x in (base, res)]
            recall_deltas[res["name"]] = dict(
                baseline=base["name"], scope=a.get("scope", scope),
                delta=b["macro_recall"] - a["macro_recall"],
                conditional_ci95=paired_recall(lock, reference(base), reference(res), scope=scope, catalog=cat),
            )
            auroc_deltas[res["name"]] = dict(
                baseline=base["name"], scope=a.get("scope", scope),
                delta=b["macro_auroc"] - a["macro_auroc"],
                ci95=paired_auroc(lock, base, res, scope=scope, catalog=cat),
            )
    return dict(suite=lock["digest"], profile=lock["profile"], scope=scope, units="fractions",
                models=models,
                paired_common_visual_auroc=auroc_deltas,
                paired_common_visual_recall=recall_deltas)

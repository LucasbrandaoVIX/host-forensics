"""Scope classification for HoSTBench panels and generators.

Separates in-scope AI manipulations of recorded real human videos (`core`) from
out-of-scope image-to-video / avatar synthesis (`out_of_scope_synthesis`) and
parked audio / audiovisual conditions (`out_of_scope_audio`), without mutating
the frozen v1 lock digest.
"""
from functools import lru_cache
import json
from pathlib import Path

CORE_SCOPE = "core"
DEFAULT_CATALOG = Path(__file__).resolve().parents[3] / "configs" / "hostbench.json"


@lru_cache(maxsize=4)
def _load_cached(path_str):
    p = Path(path_str)
    if not p.is_file():
        return {"scopes": {}, "panels": {}}
    return json.loads(p.read_text())


def load_catalog(catalog=None):
    if isinstance(catalog, dict):
        return catalog
    path = Path(catalog) if catalog is not None else DEFAULT_CATALOG
    return _load_cached(str(path.resolve()))


def cell_scope(panel, generator, catalog=None):
    """Return the scope tag for (panel, generator); unknown synthetic panels default to core."""
    cat = load_catalog(catalog)
    panel_spec = cat.get("panels", {}).get(panel)
    if not panel_spec:
        return CORE_SCOPE
    gen_spec = panel_spec.get("generators", {}).get(generator)
    if not gen_spec:
        return CORE_SCOPE
    return gen_spec.get("scope", CORE_SCOPE)


def panel_has_scope(panel, scope, catalog=None):
    """Return True if at least one generator in `panel` belongs to `scope`."""
    if not scope or scope == "all":
        return True
    cat = load_catalog(catalog)
    panel_spec = cat.get("panels", {}).get(panel)
    if not panel_spec:
        return scope == CORE_SCOPE
    return any(spec.get("scope", CORE_SCOPE) == scope
               for spec in panel_spec.get("generators", {}).values())


def panel_scope_status(panel, catalog=None):
    """Classify a panel as 'core', 'mixed', or its out-of-scope category."""
    cat = load_catalog(catalog)
    panel_spec = cat.get("panels", {}).get(panel)
    if not panel_spec:
        return CORE_SCOPE
    scopes = {spec.get("scope", CORE_SCOPE) for spec in panel_spec.get("generators", {}).values()}
    if scopes == {CORE_SCOPE}:
        return CORE_SCOPE
    if CORE_SCOPE in scopes:
        return "mixed"
    return sorted(scopes)[0]


def row_in_scope(row, scope=CORE_SCOPE, catalog=None):
    """Check whether a locked test row belongs to `scope` in visual evaluation."""
    if not scope or scope == "all":
        return True
    if row["visual"] == 0 and row.get("audio") != 1:
        return panel_has_scope(row["panel"], scope, catalog)
    return cell_scope(row["panel"], row["generator"], catalog) == scope


def detection_grade(auroc, recall, mean_far):
    """Return an intuitive A-F grade and 0-100 score combining AUROC and balanced accuracy."""
    if auroc is None or recall is None or mean_far is None:
        return None
    bal_acc = 0.5 * (float(recall) + (1.0 - float(mean_far)))
    score = 100.0 * (0.5 * float(auroc) + 0.5 * bal_acc)
    letter = (
        "A" if score >= 90.0 else
        "B" if score >= 80.0 else
        "C" if score >= 70.0 else
        "D" if score >= 60.0 else
        "F"
    )
    return dict(
        letter=letter,
        score=round(score, 1),
        balanced_accuracy=bal_acc,
        mean_far=float(mean_far),
    )


def filter_visual_summary(visual_summary, scope=CORE_SCOPE, catalog=None):
    """Recompute macro AUROC, recall, EER, FAR, and temporal summaries on `scope` cells."""
    cat = load_catalog(catalog)
    panels_out = {}
    aucs, recs, eers, fars, above_5pct = [], [], [], [], []
    temporal_panels = {}

    for panel_name, pdata in sorted(visual_summary.get("panels", {}).items()):
        selected = {}
        for gen_name, gdata in pdata.get("by_generator", {}).items():
            if cat and panel_name in cat.get("panels", {}):
                gscope = cell_scope(panel_name, gen_name, cat)
            else:
                gscope = gdata.get("scope") or cell_scope(panel_name, gen_name, cat)
            if (not scope or scope == "all") or gscope == scope:
                selected[gen_name] = gdata
        if not selected:
            continue
        p_auc = float(sum(x["auroc"] for x in selected.values()) / len(selected))
        p_rec = float(sum(x["recall"] for x in selected.values()) / len(selected))
        p_eer = float(sum(x["eer"] for x in selected.values()) / len(selected))
        p_far = float(pdata["far"])
        aucs.append(p_auc)
        recs.append(p_rec)
        eers.append(p_eer)
        fars.append(p_far)
        if p_far > 0.05:
            above_5pct.append(panel_name)
        entry = dict(
            macro_auroc=p_auc,
            macro_recall=p_rec,
            macro_eer=p_eer,
            far=p_far,
            false_alarms=pdata["false_alarms"],
            negative=pdata["negative"],
            generators=sorted(selected),
            total_generators=len(pdata.get("by_generator", {})),
            panel_scope=panel_scope_status(panel_name, cat),
        )
        tvis = (pdata.get("temporal") or {}).get("visual")
        if tvis and tvis.get("ap"):
            ap = tvis["ap"]
            map_50_75_95 = tvis.get("map_50_75_95")
            if map_50_75_95 is None and all(k in ap for k in ("0.50", "0.75", "0.95")):
                map_50_75_95 = float((ap["0.50"] + ap["0.75"] + ap["0.95"]) / 3.0)
            t_entry = dict(
                events=tvis["events"],
                map_50_75_95=map_50_75_95,
                map_30_70=tvis.get("map_30_70"),
                ap_50=ap.get("0.50"),
                ap_75=ap.get("0.75"),
                ap_95=ap.get("0.95"),
            )
            entry["temporal"] = t_entry
            temporal_panels[panel_name] = t_entry
        panels_out[panel_name] = entry

    temporal_summary = None
    if temporal_panels:
        vals_50 = [x["map_50_75_95"] for x in temporal_panels.values() if x["map_50_75_95"] is not None]
        vals_30 = [x["map_30_70"] for x in temporal_panels.values() if x["map_30_70"] is not None]
        temporal_summary = dict(
            panels=temporal_panels,
            mean_map_50_75_95=float(sum(vals_50) / len(vals_50)) if vals_50 else None,
            mean_map_30_70=float(sum(vals_30) / len(vals_30)) if vals_30 else None,
        )

    macro_auroc = float(sum(aucs) / len(aucs)) if aucs else None
    macro_recall = float(sum(recs) / len(recs)) if recs else None
    macro_eer = float(sum(eers) / len(eers)) if eers else None
    mean_far = float(sum(fars) / len(fars)) if fars else None
    grade = detection_grade(macro_auroc, macro_recall, mean_far)

    return dict(
        scope=scope or "all",
        panel_count=len(panels_out),
        generator_count=sum(len(p["generators"]) for p in panels_out.values()),
        macro_auroc=macro_auroc,
        macro_recall=macro_recall,
        macro_eer=macro_eer,
        mean_far=mean_far,
        worst_far=max(fars) if fars else None,
        grade=grade,
        above_5pct_far=above_5pct,
        over_budget=above_5pct,
        temporal_visual=temporal_summary,
        panels=panels_out,
    )

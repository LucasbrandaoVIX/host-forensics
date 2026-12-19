#!/usr/bin/env python3
"""Build or serve HoSTBench from the frozen lock and the history queue's reports."""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import statistics
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def _load_scope():
    # Load scope.py directly (stdlib-only) so system python3 works without a virtualenv.
    spec = importlib.util.spec_from_file_location(
        "hostbench_scope", ROOT / "src/host_forensics/benchmark/scope.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_scope = _load_scope()
CORE_SCOPE = _scope.CORE_SCOPE
filter_visual_summary = _scope.filter_visual_summary


HISTORY = ROOT / "eval_results/global_v1/history"
PAGE = ROOT / "demo/hostbench/index.html"


def read(path):
    return json.loads(path.read_text())


def inventory(lock, catalog):
    cells = []
    for mode in ("visual", "av"):
        positives, negatives = Counter(), Counter()
        for row in lock["rows"]:
            if row["split"] != "test":
                continue
            audio = row["audio"]
            if (mode == "visual" and audio == 1) or (mode == "av" and audio is None):
                continue
            if row["visual"] or audio == 1:
                positives[row["panel"], row["generator"], row["visual"], audio] += 1
            else:
                negatives[row["panel"]] += 1
        seen = set()
        for (panel, generator, visual, audio), count in sorted(positives.items()):
            if (panel, generator) in seen:
                raise ValueError(f"Multiple manipulation types in {panel}/{generator}")
            seen.add((panel, generator))
            spec = catalog["panels"][panel]["generators"][generator]
            track = ("FF" if audio else "FR") if visual else "RF"
            cells.append(dict(id=f"{panel}/{generator}", mode=mode, panel=panel, generator=generator,
                              track=track, positive=count, negative=negatives[panel], **spec))
    return cells


def _scoped_comparisons(report, roster, catalog):
    """Return in-scope (`core`) paired comparisons even when reading legacy 9-panel reports."""
    if report.get("scope") == CORE_SCOPE:
        return report.get("comparisons", [])
    models = report["models"]
    scoped = {}
    for name, m in models.items():
        vis = (m.get("results", {}).get("common", {}) or {}).get("visual")
        if vis:
            scoped[name] = filter_visual_summary(vis, CORE_SCOPE, catalog)
    out = []
    for base, cand in roster.get("comparisons", []):
        if base not in scoped or cand not in scoped:
            continue
        a, b = scoped[base], scoped[cand]
        auc_d = b["macro_auroc"] - a["macro_auroc"]
        rec_d = b["macro_recall"] - a["macro_recall"]
        above = b["above_5pct_far"]
        far_note = (f"FAR > 5% on {len(above)}/{b['panel_count']} panels (max {b['worst_far']:.1%})"
                    if above else f"all {b['panel_count']} panels <= 5% FAR")
        out.append(dict(
            baseline=base,
            candidate=cand,
            scope=CORE_SCOPE,
            auroc_delta=auc_d,
            auroc_ci95=None,
            delta=rec_d,
            calibration_ci95=None,
            verdict=f"In-scope delta ({far_note}); rerun compare/history for core 95% CIs",
        ))
    return out


def _enrich_temporal(results, catalog):
    """Ensure every visual result includes standard AP@50/75/95 temporal summaries."""
    enriched = {}
    for policy_name, modes in results.items():
        enriched[policy_name] = {}
        for mode, summary in modes.items():
            if mode == "visual" and "temporal_visual" not in summary:
                core_agg = filter_visual_summary(summary, CORE_SCOPE, catalog)
                summary = dict(summary, temporal_visual=core_agg["temporal_visual"])
            enriched[policy_name][mode] = summary
    return enriched


def payload(lock, catalog, roster, report, status):
    if report.get("suite") != lock["digest"] or status.get("suite") != lock["digest"]:
        raise ValueError("Report and queue must match the frozen suite")
    if report.get("profile") != "full":
        raise ValueError("A full benchmark report is required")
    models = report["models"]
    cells = inventory(lock, catalog)
    for row in cells:
        refs = catalog["references"][row["mode"]]
        difficulty = []
        for name in refs:
            cell = (models.get(name, {}).get("results", {}).get("common", {}).get(row["mode"], {})
                    .get("panels", {}).get(row["panel"], {}).get("by_generator", {}).get(row["generator"]))
            if cell is not None:
                difficulty.append(cell["auroc"])
        median = statistics.median(difficulty) if len(difficulty) == len(refs) else None
        row["referenceAuc"] = median
        row["difficulty"] = ("unrated" if median is None else "hard" if median < .75 else
                             "medium" if median < .9 else "easy")
    test = [r for r in lock["rows"] if r["split"] == "test"]
    core_cells = [c for c in cells if c["mode"] == "visual" and c.get("scope") == CORE_SCOPE]
    profiles = roster.get("training_profiles", {})
    model_training = roster.get("model_training", {})
    training = {}
    for name in roster["models"]:
        prof_key = model_training.get(name)
        prof = profiles.get(prof_key, {}) if prof_key else {}
        training[name] = {
            "profile": prof_key,
            "label": prof.get("label", ""),
            "panels": prof.get("panels", []),
            "generators": prof.get("generators", []),
        }
    external = sorted(
        name for name, src in roster["models"].items()
        if isinstance(src, str) and src.startswith("external/")
    )
    return dict(cells=cells, scopes=catalog.get("scopes", {}), suites=catalog["suites"],
                panels=catalog["panels"], references=catalog["references"], release=lock["version"],
                digest=lock["digest"], entries=len(test), unique=len({r["sha256"] for r in test}),
                core_panels=len({c["panel"] for c in core_cells}),
                core_generators=len(core_cells),
                core_edits=sum(c["positive"] for c in core_cells),
                roster=list(roster["models"]), aliases=roster["aliases"], external=external,
                training=training,
                models={name: {"results": _enrich_temporal(m["results"], catalog),
                               "audio": m["audio"], "step": m.get("step")}
                        for name, m in models.items()},
                comparisons=_scoped_comparisons(report, roster, catalog),
                status=status["state"], updated=status["updated"], jobs=status["jobs"])


def get_data():
    return payload(read(HISTORY.parent / "full.json"), read(ROOT / "configs/hostbench.json"),
                   read(ROOT / "configs/benchmark_history.json"), read(HISTORY / "report.json"),
                   read(HISTORY / "status.json"))


def json_text(data):
    # Prevent JSON strings from closing the script element in an offline snapshot.
    return json.dumps(data, allow_nan=False).replace("<", "\\u003c")


def write_page(path):
    page = PAGE.read_text().replace('id="snapshot" type="application/json">{}</script>',
                                    'id="snapshot" type="application/json">' + json_text(get_data()) + "</script>")
    pending = path.with_suffix(".writing")
    pending.write_text(page)
    pending.replace(path)


class Handler(BaseHTTPRequestHandler):
    def respond(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlsplit(self.path).path
        if route in ("/", "/index.html"):
            self.respond(PAGE.read_bytes(), "text/html")
        elif route == "/data":
            try:
                data = json_text(get_data()).encode()
            except (OSError, ValueError, KeyError) as error:
                self.respond(json_text({"error": str(error)}).encode(), "application/json", 503)
                return
            self.respond(data, "application/json")
        else:
            self.send_error(404)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--serve", action="store_true", help="Serve live results over HTTP")
    cli.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN access)")
    cli.add_argument("--port", type=int, default=8766)
    cli.add_argument("--out", type=Path, default=HISTORY / "hostbench.html")
    args = cli.parse_args()
    if args.serve:
        with ThreadingHTTPServer((args.host, args.port), Handler) as server:
            print(f"HoSTBench at http://{args.host}:{args.port}/", flush=True)
            server.serve_forever()
    else:
        write_page(args.out)
        print(args.out)

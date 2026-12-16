"""Small deterministic fixtures exercise the same reports as real runs, without media or a GPU."""
from copy import deepcopy

import pytest

from host_forensics.benchmark.adapters import Detector, starts
from host_forensics.benchmark.policy import cutoff, decide, fit
from host_forensics.benchmark.report import binary, compare
from host_forensics.benchmark.runner import PROTOCOL, requests, validate_export
from host_forensics.benchmark.suite import check, identity, sha, validate


def fixture():
    rows = []

    def add(split, v, a, gen):
        name = str(len(rows))
        rows.append(dict(id=name, root="sample", file=name, panel="sample", split=split,
                         source=name, sha256=name, duration=4., visual=v, audio=a,
                         generator=gen, intervals=[[1., 2.]] if v or a else []))

    for role, n in (("norm", 3), ("cal", 20)):
        for _ in range(n):
            add(role, 0, 0, "real")
    for v, a, gen in [(0, 0, "real"), (1, 0, "A"), (1, 0, "B"), (1, 0, "B"),
                      (0, 1, "speech"), (1, 1, "joint")]:
        add("test", v, a, gen)
    lock = dict(rows=rows, version="example", profile="full")
    lock["digest"] = identity(lock)
    export = dict(protocol=PROTOCOL, digest=lock["digest"], name="baseline", audio=True, temporal=True,
                  checkpoint="test", exposure="synthetic", predictions={})
    for r, mode in requests(lock, True):
        y = [r["visual"], r["audio"] if mode == "av" else 0]
        scores = [float(r["id"]) if r["split"] != "test" else 100.*i for i in y]
        if mode == "visual":
            scores[1] = None
        key = mode + "/" + r["sha256"]
        event = dict(start=1., end=2., event_logit=1.)
        export["predictions"][key] = dict(scores=scores, windows=1, proposals=[[event] if i else [] for i in y])
    return lock, export


def test_calibration_isolated_and_generator_weighting():
    lock, base = fixture()
    alt = deepcopy(base)
    alt["name"] = "challenger"
    alt["predictions"]["visual/24"]["scores"][0] = -10.
    report = compare(lock, [base, alt])
    first, second = report["models"].values()
    assert first["policies"] == second["policies"]
    assert second["results"]["common"]["visual"]["macro_recall"] == .5
    assert second["results"]["common"]["visual"]["panels"]["sample"]["recall"] == pytest.approx(2/3)
    sample = first["results"]["common"]["av"]["panels"]["sample"]
    assert sample["confusion"]["RF"]["RF"] == 1
    assert sample["both_hit_FF"] == 1
    assert sample["visual_bleed_RF"] == 0
    assert sample["temporal"]["audio"]["map_30_70"] == 1
    assert report["paired_common_visual_recall"]["challenger"]["conditional_ci95"] == [-.5, -.5]


def test_upon_missing_track_entire_av_comparison_is_ineligible():
    lock, result = fixture()
    result["audio"] = False
    result["predictions"] = {k: v for k, v in result["predictions"].items() if k.startswith("visual/")}
    summary = compare(lock, [result])
    assert set(summary["models"]["baseline"]["results"]["common"]) == {"visual"}


@pytest.mark.parametrize("error", ["missing", "extra", "identity", "window", "nan", "track"])
def test_incomplete_or_mismatched_exports_are_rejected(error):
    lock, result = fixture()
    scores = result["predictions"]
    if error == "missing":
        scores.pop("av/23")
    elif error == "extra":
        scores["x"] = {}
    elif error == "identity":
        result["digest"] = "different"
    elif error == "window":
        scores["av/23"]["windows"] = 2
    elif error == "nan":
        scores["av/23"]["scores"][0] = float("nan")
    elif error == "track":
        scores["av/23"]["scores"][1] = None
    with pytest.raises(ValueError):
        validate_export(lock, result)


def test_media_changes_split_leakage_and_unknowns(tmp_path):
    lock, _ = fixture()
    cfg = dict(version="example", roots={"sample": str(tmp_path)})
    for r in lock["rows"]:
        path = tmp_path / r["file"]
        path.write_text(r["id"])
        r["sha256"] = sha(path)
    lock["digest"] = identity(lock)
    check(lock, cfg)
    path.write_text("changed")
    with pytest.raises(ValueError, match="Changed input"):
        check(lock, cfg)
    for k in ["sha256", "source"]:
        rows = deepcopy(lock["rows"])
        rows[0][k] = rows[-1][k]
        with pytest.raises(ValueError):
            validate(rows)
    lock["rows"][3]["audio"] = None
    with pytest.raises(ValueError):
        fit([(lock["rows"][3], [1., 1.])], True)


def test_ties_silent_modes_and_joint_cutoff():
    assert cutoff(range(100)) == 95
    with pytest.raises(ValueError):
        cutoff(range(18))
    policy = dict(center=[0, 0], spread=[1, 1], av=4., visual=1.)
    assert decide([3., None], policy)["flags"] == [True, False]
    assert decide([3., 4.], policy)["flagged"] is False
    assert decide([3., 5.], policy)["flags"] == [False, True]
    for labels in ([0, 0, 1], [1, 0, 0]):
        summary = binary(labels, [1, 1, 1], [False]*3)
        assert summary["auroc"] == summary["eer"] == .5
        assert summary["average_precision"] == pytest.approx(1/3)


def test_v5_native_decisions_match_predictor():
    from host_forensics.models.v5 import decide_tracks
    policy = dict(center=[0, 0], spread=[1, 1], visual=1., audio=2., delta_av=.5)
    for scores in [[1.5, None], [1.5, 2.5], [2., 2.6], [0., 4.]]:
        d = decide(scores, policy)
        ref = decide_tracks([scores[0], scores[1] or 0.], [True, scores[1] is not None], policy)
        assert d["flags"] == [ref["visual_flag"], ref["audio_flag"]]
        assert d["flagged"] == ref["overall_flag"]
        assert d["margin"] == ref["joint_margin"] - ref["threshold"]


def test_all_windows_keep_middle_event_and_missing_audio():
    class Stub(Detector):
        def window(self, path, start, length, mode):
            return [float(start == 4.), None], [[], []], (1, 2)

    assert starts(11.) == [0., 2., 4., 6., 7.]
    assert starts(.2) == starts(4.) == [0.]
    out = Stub().score("x", 11., "visual")
    assert out["scores"] == [1., None] and out["windows"] == 5
    with pytest.raises(ValueError):
        Stub().score("x", 11., "av")


def test_resume_scoped_to_model_and_lock(tmp_path, monkeypatch):
    from host_forensics.benchmark import runner

    lock, _ = fixture()
    cfg = dict(version="example", roots={"sample": str(tmp_path)})
    for row in lock["rows"]:
        path = tmp_path / row["file"]
        path.write_text(row["id"])
        row["sha256"] = sha(path)
    lock["digest"] = identity(lock)
    checkpoint = tmp_path / "model"
    checkpoint.write_text("a")

    class Stub(Detector):
        policy = dict(center=[0., 0.], spread=[1., 1.], visual=1., av=1.)
        audio = True

        def window(self, path, start, length, mode):
            value = float(path.split("/")[-1])
            return [value, value if mode == "av" else None], [[], []], None

    monkeypatch.setattr(runner, "load_model", lambda *args: Stub())
    args = (lock, cfg, checkpoint, "name", "cpu", "synthetic", tmp_path / "cache")
    first = runner.run(*args)
    second = runner.run(*args)
    assert first["predictions"] == second["predictions"]
    assert first["reused"] == 0 and second["reused"] == len(first["predictions"])
    checkpoint.write_text("b")
    assert runner.run(*args)["reused"] == 0


def test_predict_uses_the_recording_policy_and_evidence(monkeypatch):
    from host_forensics.data import v5

    class Stub(Detector):
        step = 7000
        policy = dict(center=[0, 0], spread=[1, 1], visual=1., audio=2., delta_av=.5)

        def window(self, path, start, length, mode):
            event = (2., 4.1, 4.7, 4.4)
            return [float(start == 4.)*2, 2.25], [[event], []], (1, 2)

    monkeypatch.setattr(v5, "duration", lambda _: 11.)
    model = Stub()
    result = model.predict("recording")
    assert result["flagged"] and result["tracks"]["visual"]["flagged"]
    assert not result["tracks"]["audio"]["flagged"]
    assert result["joint_margin"] == 1. and result["margin_threshold"] == .5
    assert len(result["tracks"]["visual"]["evidence_seconds"]) == 1
    assert result["mouth_tracking_coverage"] == .5
    common = {"av": {"center": [0., 0.], "spread": [1., 1.], "av": 3.}}
    assert not model.predict("recording", policies=common)["flagged"]


def test_leaderboard_ranks_by_auroc_reports_far_softly_and_separates_calibration():
    from host_forensics.benchmark.history import build_report, render
    lock, old = fixture()
    old.update(code="frozen", environment={"device": "cuda"}, name="v5.1",
               native=dict(center=[0., 0.], spread=[1., 1.], visual=22., av=22.))
    new = deepcopy(old)
    new["name"] = "v5.2"
    old["predictions"]["visual/24"]["scores"][0] = -1.
    new["predictions"]["visual/23"]["scores"][0] = 100.
    exports = {"v5.1": old, "v5.2": new}
    plan = dict(models=list(exports), aliases={}, comparisons=[list(exports)])
    report = build_report(lock, exports, plan)
    p = report["comparisons"][0]
    assert p["calibration_ci95"] == [.5, .5]
    assert "auroc_ci95" in p
    assert "FAR > 5%" in p["verdict"]
    assert "exceeds FAR budget" not in p["verdict"]
    status = dict(state="finished", updated="now", jobs=dict.fromkeys(exports, "scored"))
    md = render(report, plan, status, {})
    assert "## Visual leaderboard (in-scope edited real video)" in md
    assert "| Rank | Model | Grade | AUROC | Recall |" in md
    assert "Worst FAR" not in md
    assert "## Visual temporal localization (secondary task)" in md
    assert "## Archived audiovisual reference (out of active scope)" in md
    assert "Visual tAP (50/75/95)" in md
    new["code"] = "changed"
    with pytest.raises(ValueError, match="Mixed"):
        build_report(lock, exports, plan)
    lock["profile"] = "smoke"
    with pytest.raises(ValueError, match="full"):
        build_report(lock, {}, plan)


def test_scope_filtering_excludes_out_of_scope_panels_and_mixed_generators():
    from host_forensics.benchmark.history import build_report, render

    rows = []

    def add(panel, split, v, a, gen, intervals=None):
        name = str(len(rows))
        rows.append(dict(id=name, root="sample", file=name, panel=panel, split=split,
                         source=f"{panel}_{name}", sha256=name, duration=4., visual=v, audio=a,
                         generator=gen, intervals=intervals))

    for role, n in (("norm", 3), ("cal", 20)):
        for _ in range(n):
            add("controls", role, 0, 0, "real")
    # In-scope core panel: ffpp_c23 (Deepfakes)
    add("ffpp_c23", "test", 0, None, "real")
    add("ffpp_c23", "test", 1, None, "Deepfakes")
    # Mixed panel: df40_14 (InSwapper = core, SadTalker = out_of_scope_synthesis)
    add("df40_14", "test", 0, None, "real")
    add("df40_14", "test", 1, None, "InSwapper")
    add("df40_14", "test", 1, None, "SadTalker")
    # Fully out-of-scope panel: thb_6 (Hallo = out_of_scope_synthesis)
    add("thb_6", "test", 0, None, "real")
    add("thb_6", "test", 1, None, "Hallo")
    # Timed in-scope panel: lavdf (visual)
    add("lavdf", "test", 0, 0, "real", intervals=[])
    add("lavdf", "test", 1, 0, "visual", intervals=[[1.0, 2.0]])

    lock = dict(rows=rows, version="example", profile="full")
    lock["digest"] = identity(lock)

    def make_export(name, oos_score):
        exp = dict(protocol=PROTOCOL, digest=lock["digest"], name=name, audio=False, temporal=True,
                   checkpoint=name, exposure="synthetic", code="frozen", environment={"device": "cpu"},
                   native=dict(center=[0., 0.], spread=[1., 1.], visual=19., av=19.), predictions={})
        for r, mode in requests(lock, False):
            if r["split"] != "test":
                s = float(r["id"])
            elif r["visual"] == 0:
                s = 0.0
            elif r["generator"] in ("SadTalker", "Hallo"):
                s = oos_score
            else:
                s = 100.0
            ev = [dict(start=1.0, end=2.0, event_logit=2.0)] if (r["visual"] and r["intervals"]) else []
            exp["predictions"][mode + "/" + r["sha256"]] = dict(scores=[s, None], windows=1, proposals=[ev, []])
        return exp

    # Both models are PERFECT on all core edited real videos, but differ drastically on out-of-scope I2V.
    e1 = make_export("m1", oos_score=-50.0)
    e2 = make_export("m2", oos_score=+100.0)
    comp = compare(lock, [e1, e2], scope="core")
    m1_vis = comp["models"]["m1"]["results"]["common"]["visual"]
    m2_vis = comp["models"]["m2"]["results"]["common"]["visual"]
    # Core macro AUROC & recall MUST ignore thb_6 and df40_14/SadTalker -> 100% for BOTH models.
    assert m1_vis["macro_auroc"] == pytest.approx(1.0)
    assert m1_vis["macro_recall"] == pytest.approx(1.0)
    assert m2_vis["macro_auroc"] == pytest.approx(1.0)
    assert m1_vis["scope_summaries"]["all"]["macro_auroc"] < 0.75
    assert m1_vis["temporal_visual"]["mean_map_50_75_95"] == pytest.approx(1.0)
    assert comp["paired_common_visual_auroc"]["m2"]["delta"] == pytest.approx(0.0)
    assert comp["paired_common_visual_auroc"]["m2"]["ci95"] == [0.0, 0.0]

    # Verify history build_report & render keep core scope cleanly and omit AV section for visual-only models.
    plan = dict(models={"m1": "a", "m2": "b"}, aliases={}, comparisons=[["m1", "m2"]])
    rep = build_report(lock, {"m1": e1, "m2": e2}, plan, scope="core")
    assert rep["comparisons"][0]["auroc_delta"] == pytest.approx(0.0)
    assert rep["comparisons"][0]["delta"] == pytest.approx(0.0)
    md = render(rep, plan, dict(state="done", updated="now", jobs={"m1": "scored", "m2": "scored"}), {})
    assert "Archived audiovisual reference" not in md
    assert "df40_14 (core 1/2)" in md


def test_runner_visual_only_flag_skips_av_jobs_on_av_model(tmp_path, monkeypatch):
    from host_forensics.benchmark import runner

    lock, _ = fixture()
    cfg = dict(version="example", roots={"sample": str(tmp_path)})
    for row in lock["rows"]:
        path = tmp_path / row["file"]
        path.write_text(row["id"])
        row["sha256"] = sha(path)
    lock["digest"] = identity(lock)
    checkpoint = tmp_path / "model"
    checkpoint.write_text("a")

    seen_modes = set()

    class StubAV(Detector):
        policy = dict(center=[0., 0.], spread=[1., 1.], visual=1., av=1.)
        audio = True

        def window(self, path, start, length, mode):
            seen_modes.add(mode)
            return [1.0, 1.0 if mode == "av" else None], [[], []], None

    monkeypatch.setattr(runner, "load_model", lambda *args: StubAV())
    export = runner.run(lock, cfg, checkpoint, "av-as-visual", "cpu", "synthetic", visual_only=True)
    assert export["audio"] is False
    assert seen_modes == {"visual"}
    assert all(k.startswith("visual/") for k in export["predictions"])
    validate_export(lock, export)


def test_history_queue_uses_only_completed_selected_weights(tmp_path):
    import importlib.util
    import json
    from pathlib import Path
    import torch

    script = Path(__file__).resolve().parents[1] / "scripts/run_global_history.py"
    spec = importlib.util.spec_from_file_location("history_queue", script)
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    cfg = {"version": "5.2", "paired_steps": 5, "local_steps": 5}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "complete.json").write_text(json.dumps(dict(steps=10, selected=5, calibration={"av": 0})))
    p = tmp_path / "calibrated.pt"
    data = dict(config=cfg, model={"a": torch.tensor([1.])}, calibration={"av": 0}, step=4)
    torch.save(data, p)
    with pytest.raises(ValueError, match="disagree"):
        queue.verify_finished(tmp_path)
    data["step"] = 5
    torch.save(data, p)
    queue.verify_finished(tmp_path)
    other = tmp_path / "other.pt"
    torch.save(dict(data, calibration={"av": 1}), other)
    base = dict(checkpoint=sha(p), predictions={}, name="base")
    assert queue.alias_export(base, "alt", p, other)["native"]["av"] == 1
    torch.save(dict(data, model={"a": torch.tensor([2.])}), other)
    with pytest.raises(ValueError, match="reuse"):
        queue.alias_export(base, "alt", p, other)


def test_group_shares_only_matching_decodes_and_resumes(tmp_path, monkeypatch):
    from host_forensics.benchmark import runner
    lock, _ = fixture()
    cfg = dict(version="example", roots={"sample": str(tmp_path)})
    for r in lock["rows"]:
        path = tmp_path / r["file"]
        path.write_text(r["id"])
        r["sha256"] = sha(path)
    lock["digest"] = identity(lock)
    decoded = []

    class Fake(runner.Legacy):
        def __init__(self, path, device):
            self.audio = path.name == "1"
            self.policy = {}
            self.decode = lambda path: decoded.append(path)

        def window(self, path, start, length, mode):
            self.decode(path)
            return [float(self.audio), 3. if mode == "av" else None], [[], []], None

    monkeypatch.setattr(runner, "load_model", Fake)
    jobs = [(tmp_path / n, n, "fixture") for n in ("0", "1")]
    a, b = runner.run_group(lock, cfg, jobs, "cpu", tmp_path / "cache")
    assert len(decoded) == len(lock["rows"])
    assert len(a["predictions"]) < len(b["predictions"])
    c = runner.run(lock, cfg, jobs[1][0], "1", "cpu", "fixture", tmp_path / "cache")
    assert c["predictions"] == b["predictions"] and c["reused"] == len(c["predictions"])


def test_incremental_export_reuses_old_predictions_and_scores_only_new_rows(tmp_path, monkeypatch):
    from host_forensics.benchmark import runner

    lock, _ = fixture()
    cfg = dict(version="example", roots={"sample": str(tmp_path)})
    for r in lock["rows"]:
        path = tmp_path / r["file"]
        path.write_text(r["id"])
        r["sha256"] = sha(path)
    lock["digest"] = identity(lock)
    ckpt = tmp_path / "model.pt"
    ckpt.write_text("weights-v1")

    scored_paths = []

    class Stub(Detector):
        policy = dict(center=[0., 0.], spread=[1., 1.], visual=1., av=1.)
        audio = True

        def window(self, path, start, length, mode):
            scored_paths.append((path, mode))
            return [1.5, 2.5 if mode == "av" else None], [[], []], None

    monkeypatch.setattr(runner, "load_model", lambda *args: Stub())
    first = runner.run_group(lock, cfg, [(ckpt, "m1", "exp")], "cpu")[0]
    first_count = len(scored_paths)
    assert first_count == len(first["predictions"])

    # Extend the lock with 2 new visual-only rows (audio=None)
    new_rows = deepcopy(lock["rows"])
    for idx, (vis, gen) in enumerate([(0, "real"), (1, "Diff2Lip")], start=100):
        f = tmp_path / f"new_{idx}"
        f.write_text(f"new-media-{idx}")
        new_rows.append(dict(
            id=f"av1mpp_diff2lip/{idx}", root="sample", file=f.name, panel="av1mpp_diff2lip",
            split="test", source=f"eng_{idx}", sha256=sha(f), duration=4.,
            visual=vis, audio=None, generator=gen, intervals=[[1., 2.]] if vis else [],
        ))
    new_lock = dict(rows=new_rows, version="example", profile="full")
    new_lock["digest"] = identity(new_lock)

    scored_paths.clear()
    updated = runner.run_group(
        new_lock, cfg, [(ckpt, "m1", "exp")], "cpu", visual_only=True, existing_exports={"m1": first}
    )[0]
    # Only the 2 new rows should have been scored; all prior visual + AV predictions carried over!
    assert len(scored_paths) == 2
    assert updated["audio"] is True
    assert updated["reused"] == len(first["predictions"])
    assert len(updated["predictions"]) == len(first["predictions"]) + 2
    validate_export(new_lock, updated)

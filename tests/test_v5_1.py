"""Verification tests for HoST v5.1 data, anti-shortcut, model, and calibration fixes."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from host_forensics.data import v5 as data
from host_forensics.models.v5 import HoSTV5, Timeline, objective


def _load_pairs():
    p = Path("data/v5/paired/pairs.json")
    if not p.exists():
        pytest.skip("Staged v5 paired media not present")
    return json.loads(p.read_text())


def test_hd_aspect_preservation_and_native_mouth_crop():
    pairs = _load_pairs()
    ins = next(r for r in pairs if r["method"] == "inswapper")
    frames, valid, audio, amask = data.decode_window(ins["files"][0], 0.0)
    assert frames.shape[0] == 80
    # 1920x1080 must preserve 16:9 aspect ratio (e.g., 288x512), never squashed to 256x256
    h, w = frames.shape[1:3]
    assert w > h and abs((w / h) - (16.0 / 9.0)) < 0.05
    item = data.sample(data.View(ins["files"][0], 0, 0), 0.0)
    assert item["context"].shape == (16, 256, 256, 3)
    assert item["mouth"].shape == (80, 112, 112, 3)
    # Non-LAV-DF genuine view must NOT emit dense negative event targets
    assert (item["event"] == -1).all()


def test_talklip_24fps_vs_25fps_has_zero_duplicate_frames():
    pairs = _load_pairs()
    tl = next(r for r in pairs if r["method"] == "talklip")
    for path in tl["files"]:
        frames, valid, _, _ = data.decode_window(path, 0.0)
        valid_idx = np.flatnonzero(valid)
        assert len(valid_idx) >= 40
        f = frames[valid_idx]
        # Every consecutive valid step at 20 Hz must advance (zero exact duplicate frames)
        exact_dups = int(np.sum(np.all(f[1:] == f[:-1], axis=(1, 2, 3))))
        assert exact_dups == 0, f"Found {exact_dups} duplicate frames in {path}"


def test_lavdf_balanced_event_targets():
    pairs = _load_pairs()
    sample_file = pairs[0]["files"][0]
    real_v = data.View(sample_file, 0, 0, periods=())
    fake_v = data.View(sample_file, 1, 1, periods=((0.5, 1.5),))
    xr = data.sample(real_v, 0.0)
    xf = data.sample(fake_v, 0.0)
    assert (xr["event"][0] == 0).all()
    assert xf["event"][0].sum() == 20  # 1.0 s at 20 Hz = 20 bins
    assert xf["labels"][0] == 1.0


def test_silent_timeline_explicit_has_valid():
    head = Timeline(128, 64)
    x = torch.randn(2, 128, 80)
    valid = torch.zeros(2, 80, dtype=torch.bool)
    valid[0, :40] = True  # sample 0 valid, sample 1 completely silent
    score, logits, bounds, has_valid = head(x, valid)
    assert bool(has_valid[0].item()) is True
    assert bool(has_valid[1].item()) is False
    assert float(score[1].item()) == -1e4


def test_strict_modality_independence_and_finite_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for full backbone smoke test")
    torch.backends.mha.set_fastpath_enabled(False)
    model = HoSTV5(width=256, mode="paired", fast=True, vision_chunk=64).cuda().eval()
    pairs = _load_pairs()
    tl = next(r for r in pairs if r["method"] == "talklip")
    v0 = data.View(tl["files"][0], 0, 0)
    v1 = data.View(tl["files"][1], 1, 1)
    x0, x1 = data.sample(v0, 0.0), data.sample(v1, 0.0)
    batch = {k: torch.from_numpy(np.stack([x0[k], x1[k]])).cuda() for k in x0}

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_a = model(batch)
        # Corrupt audio completely -> visual score/logits must be bit-identical
        batch_mod_aud = dict(batch)
        batch_mod_aud["audio"] = torch.randn_like(batch["audio"])
        out_b = model(batch_mod_aud)
        assert torch.equal(out_a["score"][:, 0], out_b["score"][:, 0])
        assert torch.equal(out_a["logits"][:, 0], out_b["logits"][:, 0])

        # Corrupt video completely -> audio score/logits must be bit-identical
        batch_mod_vid = dict(batch)
        batch_mod_vid["context"] = torch.randint_like(batch["context"], 0, 255)
        batch_mod_vid["mouth"] = torch.randint_like(batch["mouth"], 0, 255)
        out_c = model(batch_mod_vid)
        assert torch.equal(out_a["score"][:, 1], out_c["score"][:, 1])
        assert torch.equal(out_a["logits"][:, 1], out_c["logits"][:, 1])

    # Backward finiteness check
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_t = model(batch)
        loss, parts = objective(out_t, batch, model.ref, 0.25, 0.15)
    loss.backward()
    assert torch.isfinite(loss).item()
    assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)


def test_verified_calibration_excludes_unverified_audio_and_is_symmetric():
    from host_forensics.models.v5 import decide_tracks, fit_calibration
    rng = np.random.default_rng(17)
    n_verified = 150
    n_unverified = 35
    vis_scores = rng.normal(-2.0, 1.0, size=n_verified + n_unverified)
    aud_scores = np.concatenate([
        rng.normal(-5.0, 0.5, size=n_verified),
        rng.normal(+15.0, 2.0, size=n_unverified),  # huge unverified TalkLip-like audio outliers
    ])
    scores = np.stack([vis_scores, aud_scores], axis=1)
    has_valid = np.ones((n_verified + n_unverified, 2), dtype=bool)
    vis_labels = np.zeros(n_verified + n_unverified, dtype=int)
    aud_labels = np.array([0] * n_verified + [-1] * n_unverified, dtype=int)

    cal = fit_calibration(scores, has_valid, vis_labels, aud_labels, target_far=0.05)
    assert cal["n_visual"] == n_verified + n_unverified
    assert cal["n_audio"] == n_verified
    assert cal["n_av"] == n_verified
    # Unverified audio outliers must NOT blow up audio cutoff or suppress visual detection
    assert cal["audio"] < 3.0
    assert cal["delta_av"] < 1.5

    # A clear visual-only edit (+3.0 raw visual, clean -5.0 audio) MUST flag visual and NOT audio!
    dec = decide_tracks(np.array([3.0, -5.0]), np.array([True, True]), cal)
    assert dec["visual_flag"] is True
    assert dec["audio_flag"] is False
    assert dec["overall_flag"] is True

    # Silent clip must still trigger visual cleanly
    dec_silent = decide_tracks(np.array([3.0, -1e4]), np.array([True, False]), cal)
    assert dec_silent["visual_flag"] is True
    assert dec_silent["audio_flag"] is False
    assert dec_silent["overall_flag"] is True


def test_v5_2_lora_dual_host_and_gpu_sbv_backward():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for v5.2 LoRA + GPU SBV test")
    from host_forensics.models.sbv_v5 import OnTheFlySBV
    torch.backends.mha.set_fastpath_enabled(False)
    model = HoSTV5(width=256, mode="paired", fast=True, vision_chunk=32,
                   lora_rank=8, dual_host=True).cuda().train()
    sbv = OnTheFlySBV(device="cuda", sbv_prob=1.0, launder_prob=1.0)
    pairs = _load_pairs()
    ins = next(r for r in pairs if r["method"] == "inswapper")
    v0 = data.View(ins["files"][0], 0, 0)
    v1 = data.View(ins["files"][1], 1, 0)
    x0, x1 = data.sample(v0, 0.0), data.sample(v1, 0.0)
    batch = {k: torch.from_numpy(np.stack([x0[k], x1[k]])).cuda() for k in x0}
    batch = sbv.apply_batch(batch, step_seed=17)
    # SBV should synthesize positive localized event labels on at least one track
    assert (batch["event"][1] == 1).any().item()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch)
        loss, parts = objective(out, batch, model.ref, 0.25, 0.35)
    loss.backward()
    assert torch.isfinite(loss).item()
    lora_grads = [p.grad for n, p in model.named_parameters() if ".lora_" in n and p.grad is not None]
    assert len(lora_grads) > 0
    assert all(torch.isfinite(g).all().item() for g in lora_grads)
    # Trainable checkpoint must save LoRA weights without saving frozen backbone
    sd = model.trainable_state_dict()
    assert any(".lora_" in k for k in sd)
    assert not any(k.startswith("frozen.") and ".lora_" not in k for k in sd)


def test_visual_only_calibration_and_policy_parity():
    from host_forensics.benchmark.policy import decide
    from host_forensics.models.v5 import decide_tracks, fit_calibration

    rng = np.random.default_rng(17)
    n = 40
    scores = np.stack([rng.normal(-1.5, 0.8, size=n), np.full(n, -1e4)], axis=1)
    has_valid = np.stack([np.ones(n, dtype=bool), np.zeros(n, dtype=bool)], axis=1)
    vis_labels = np.zeros(n, dtype=int)

    cal = fit_calibration(scores, has_valid, vis_labels, target_far=0.05, visual_only=True)
    assert cal["visual_only"] is True
    assert cal["n_visual"] == n and cal["n_audio"] == 0 and cal["n_av"] == 0

    for vis_val in (-2.0, 0.0, 3.5):
        ref = decide_tracks([vis_val, -1e4], [True, False], cal)
        pol = decide([vis_val, None], cal)
        assert pol["flags"] == [ref["visual_flag"], False]
        assert pol["flagged"] == ref["overall_flag"]
        assert pol["z"][1] is None


def test_visual_only_data_sampling_skips_audio():
    pairs = _load_pairs()
    ins = next(r for r in pairs if r["method"] == "inswapper")
    frames, valid, audio, amask = data.decode_window(ins["files"][0], 0.0, visual_only=True)
    assert frames.shape[0] == 80
    assert valid.any()
    assert not amask.any()
    assert np.all(audio == 0.0)

    item = data.sample(data.View(ins["files"][0], 0, 0), 0.0, visual_only=True)
    assert item["labels"][1] == -1.0
    assert (item["event"][1] == -1.0).all()

    # MOZAIC visual-only pairing must strictly pair RR (v[0]) with FR (v[1]).
    views = [data.View(f"v{i}", i % 2, int(i >= 4)) for i in range(6)]
    moz_group = data.Group("mozaic", "src0", views)
    rng = __import__("random").Random(17)
    for _ in range(20):
        a, b = data.pair(moz_group, rng, visual_only=True)
        assert (a.file, b.file) == ("v0", "v1")

    # Visual-only draw must never sample audio-only freevc.
    dummy_sets = {
        m: [[data.Group(m, f"s_{m}", [data.View(m, 0, 0), data.View(m, 1, 0)])]]
        for m in ("talklip", "liveportrait", "mozaic", "inswapper", "freevc", "lavdf")
    }
    drawn = {data.draw(dummy_sets, rng, local=l, visual_only=True).method for l in (False, True) for _ in range(50)}
    assert "freevc" not in drawn


def test_visual_only_model_skips_speech_encoder_and_runs_backward(monkeypatch):
    from types import SimpleNamespace
    from host_forensics.models import v5 as v5_mod

    loaded = []

    class _StubVision(torch.nn.Module):
        def forward(self, x, output_hidden_states=True):
            n = x.shape[0]
            h = torch.randn(n, 261, 1024, device=x.device, dtype=x.dtype) * 0.1
            return SimpleNamespace(last_hidden_state=h, hidden_states=[h] * 25)

    def _fake_encoder(name):
        loaded.append(name)
        return _StubVision().eval()

    monkeypatch.setattr(v5_mod, "encoder", _fake_encoder)
    model = HoSTV5(width=128, mode="paired", fast=True, vision_chunk=16, lora_rank=0,
                   dual_host=True, visual_only=True).train()
    assert loaded == [v5_mod.VISION_ENCODER]
    assert model.frozen.speech is None
    assert model.audio is None
    assert model.speech_depth is None

    b = 2
    batch = dict(
        context=torch.randint(0, 255, (b, 16, 256, 256, 3), dtype=torch.uint8),
        track=torch.tensor([[[128., 128., 64., 64., 128., 144.]] * 16] * b),
        mouth=torch.randint(0, 255, (b, 80, 112, 112, 3), dtype=torch.uint8),
        visible=torch.ones((b, 80), dtype=torch.bool),
        valid=torch.ones((b, 80), dtype=torch.bool),
        labels=torch.tensor([[0.0, -1.0], [1.0, -1.0]]),
        event=torch.tensor([
            [[0.0] * 80, [-1.0] * 80],
            [[0.0] * 20 + [1.0] * 20 + [0.0] * 40, [-1.0] * 80],
        ]),
        bounds=torch.zeros((b, 2, 80, 2)),
    )
    batch["bounds"][1, 0, 20:40, 0] = 0.5
    batch["bounds"][1, 0, 20:40, 1] = 0.5

    out = model(batch)
    assert out["has_valid"][:, 0].all().item() is True
    assert out["has_valid"][:, 1].any().item() is False
    loss, parts = objective(out, batch, model.ref, 0.25, 0.35)
    loss.backward()
    assert torch.isfinite(loss).item()
    assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)


def test_hostbench_catalog_scope_tags():
    catalog = json.loads(Path("configs/hostbench.json").read_text())
    scopes = set(catalog["scopes"])
    assert {"core", "out_of_scope_synthesis", "out_of_scope_audio", "out_of_scope_degraded"} <= scopes
    for panel_id, panel in catalog["panels"].items():
        for gen_id, spec in panel["generators"].items():
            assert spec.get("scope") in scopes, f"Missing/invalid scope on {panel_id}/{gen_id}"
    # TalkingHeadBench must be out_of_scope_synthesis; Perturbed LRS3 must be out_of_scope_degraded
    for spec in catalog["panels"]["thb_6"]["generators"].values():
        assert spec["scope"] == "out_of_scope_synthesis"
    for spec in catalog["panels"]["av1mpp_lrs3_perturbed"]["generators"].values():
        assert spec["scope"] == "out_of_scope_degraded"
    for panel_id in ("ffpp_c23", "faceshifter", "celebdf_v2", "google_dfd", "lipsync_a"):
        for spec in catalog["panels"][panel_id]["generators"].values():
            assert spec["scope"] == "core"


def test_visual_only_selection_without_audio():
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/train_v5.py"
    spec = importlib.util.spec_from_file_location("train_v5_mod", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(17)
    items = []
    scores_list = []
    for i in range(25):
        items.append(("mozaic", "native", data.View(f"r{i}.mp4", 0, -1)))
        scores_list.append([rng.normal(-2.0, 0.5), -1e4])
        items.append(("mozaic", "edit", data.View(f"f{i}.mp4", 1, -1)))
        scores_list.append([rng.normal(+2.0, 0.5), -1e4])
    scores = np.asarray(scores_list, dtype=np.float64)
    has_valid = np.stack([np.ones(len(items), dtype=bool), np.zeros(len(items), dtype=bool)], axis=1)

    report = mod.selection(items, scores, has_valid, visual_only=True)
    assert report["macro_aud"] is None and report["aud_auroc"] is None
    assert report["vis_auroc"] > 0.95
    assert report["macro_vis"] > 0.85
    assert report["dev_calibration"]["visual_only"] is True


def test_training_audit_fixes_border_filter_ffpp_disjointness_and_window_cap(tmp_path):
    # 1. Verify border_mae > 10.0 misaligned pairs are filtered out by default.
    pairs = _load_pairs()
    kept = data.paired_folds()
    assert all(r["border_mae"] <= data.MAX_BORDER_MAE for _, r in kept)
    high_err = sum(1 for r in pairs if r["border_mae"] > data.MAX_BORDER_MAE)
    assert high_err >= 10

    # 2. Verify FF++ strict pair-disjoint loader excludes FaceShifter and any ID >= 860 (target OR donor).
    for sub in ("original", "Deepfakes", "Face2Face", "FaceShifter"):
        (tmp_path / sub).mkdir()
    for vid in ("001", "002", "730", "731", "860", "900"):
        (tmp_path / "original" / f"{vid}.mp4").write_bytes(b"")
    for fname in ("001_002.mp4", "001_730.mp4", "001_860.mp4", "730_731.mp4", "730_900.mp4", "860_900.mp4"):
        (tmp_path / "Deepfakes" / fname).write_bytes(b"")
    (tmp_path / "FaceShifter" / "001_002.mp4").write_bytes(b"")

    ff = data._ffpp_strict_groups(tmp_path)
    train_files = [Path(g.views[1].file).name for g in ff["train"]]
    dev_files = [Path(g.views[1].file).name for g in ff["dev"]]
    assert train_files == ["001_002.mp4"]
    assert dev_files == ["730_731.mp4"]

    # 3. Verify paired duration capping limits long dev windows cleanly.
    ins = next(r for r in pairs if r["method"] == "inswapper")
    full_w = data.windows(data.View(ins["files"][0], 0, 0))
    capped_w = data.windows(data.View(ins["files"][0], 0, 0), max_dur=3.5)
    assert capped_w == [0.0]
    assert len(capped_w) <= len(full_w)




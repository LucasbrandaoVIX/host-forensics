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

"""Unit tests for external visual-only SOTA baseline utilities and contract helpers."""
import numpy as np
import torch

from host_forensics.benchmark.external import (
    EXTERNAL_REGISTRY,
    _SDPAMHA,
    _aggregate_frame_scores_over_windows,
    _mouth_crop_gray,
    _prob_to_logit,
    _square_face_crop,
)


def test_registry_has_block_a_models():
    expected = {
        "gend-dinov3",
        "gend-clip",
        "gend-pe",
        "vlaforge",
        "forensics-adapter",
        "m2f2-det",
        "realforensics",
        "lipforensics",
        "ucf",
        "commfor",
        "fsvfm-vitl",
        "fsfm-vitb",
        "prodet",
        "laa-net",
        "sbi",
        "m2tr",
        "recce",
        "srm",
        "spsl",
        "xception",
        "pwtf-dvd",
    }
    assert expected.issubset(EXTERNAL_REGISTRY.keys())
    for name, spec in EXTERNAL_REGISTRY.items():
        assert spec.name == name
        assert spec.exposure
        assert spec.checkpoint_relpath


def test_window_aggregation_takes_max_over_sliding_windows():
    ts = np.array([0.25, 0.75, 1.25, 2.5, 3.5, 4.5, 5.5])
    scores = np.array([-2.0, -2.0, -2.0, 0.0, 0.0, 4.0, 4.0])
    # Windows [0, 4] -> mean([-2,-2,-2,0,0]) = -1.2; [2, 6] -> mean([0,0,4,4]) = 2.0
    val = _aggregate_frame_scores_over_windows(ts, scores, [0.0, 2.0])
    assert np.isclose(val, 2.0)


def test_window_aggregation_fallback_for_empty_window():
    ts = np.array([0.0])
    scores = np.array([1.25])
    val = _aggregate_frame_scores_over_windows(ts, scores, [0.0, 5.0])
    assert np.isclose(val, 1.25)


def test_square_face_and_mouth_crops_clamp_cleanly():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = _square_face_crop(frame, cx=5.0, cy=5.0, fw=40.0, fh=50.0, scale=1.3)
    assert crop.ndim == 3 and crop.shape[0] == crop.shape[1] and crop.shape[0] <= 100
    mouth = _mouth_crop_gray(frame, mx=115.0, my=95.0, fw=40.0, fh=50.0, out_size=88)
    assert mouth.shape == (88, 88) and mouth.dtype == np.uint8


def test_prob_to_logit_is_finite_and_monotone():
    probs = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])
    logits = _prob_to_logit(probs)
    assert torch.isfinite(logits).all()
    assert abs(float(logits[2])) < 1e-6
    assert (logits[1:] > logits[:-1]).all()


def test_sdpa_mha_shape_and_finiteness():
    mha = _SDPAMHA(embed_dim=64, num_heads=4)
    x = torch.randn(10, 2, 64)
    y = mha(x)
    assert y.shape == x.shape and torch.isfinite(y).all()

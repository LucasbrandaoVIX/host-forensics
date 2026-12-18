"""Unit tests for HoST v7o (OmniHost) architecture, Omni-SBV, data pipeline, and post-processing."""
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from host_forensics.data.v7o import (
    IMG_SIZE,
    PATCH_GRID,
    T_FRAMES,
    compute_motion_native_box,
    harmonize_pair_geometry,
    render_global_view,
    render_native_tile,
)
from host_forensics.models.sbv_v7o import OmniSBV
from host_forensics.models.v7o import (
    OmniHostV7o,
    extract_spatial_regions,
    objective_v7o,
    soft_nms_1d,
)


class _DummyAttn(nn.Module):
    def __init__(self, d=1024):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) * 0.25 + self.k_proj(x) * 0.25 + self.v_proj(x) * 0.5)


class _DummyLayer(nn.Module):
    def __init__(self, d=1024):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attention = _DummyAttn(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm2(x + self.attention(self.norm1(x)))


class _DummyDINOv3(nn.Module):
    """Lightweight 24-layer stub mimicking DINOv3 hidden_states layout on CPU."""

    def __init__(self, d=1024):
        super().__init__()
        self.patch = nn.Conv2d(3, d, kernel_size=16, stride=16)
        self.layer = nn.ModuleList([_DummyLayer(d) for _ in range(24)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x, output_hidden_states=True):
        tok = self.patch(x).flatten(2).transpose(1, 2)  # (N, P, D)
        # Prepend 5 dummy CLS+register tokens like DINOv3
        cls_reg = tok.new_zeros((tok.shape[0], 5, tok.shape[2]))
        h = torch.cat([cls_reg, tok], dim=1)
        states = [h]
        for blk in self.layer:
            h = blk(h)
            states.append(h)
        last = self.norm(h)
        return SimpleNamespace(last_hidden_state=last, hidden_states=states)


def _dummy_batch(b=2, t=8, img_size=64):
    g = img_size // 16
    frames = torch.randint(0, 255, (b, t, img_size, img_size, 3), dtype=torch.uint8)
    valid_t = torch.ones((b, t), dtype=torch.bool)
    valid_sp = torch.ones((b, g, g), dtype=torch.bool)
    label = torch.tensor([0.0, 1.0][:b], dtype=torch.float32)
    event = torch.zeros((b, t), dtype=torch.float32)
    intervals = torch.zeros((b, 8, 2), dtype=torch.float32)
    n_intervals = torch.zeros((b,), dtype=torch.int64)
    has_local = torch.zeros((b,), dtype=torch.float32)
    patch_mask = torch.zeros((b, t, g, g), dtype=torch.float32)
    if b >= 2:
        event[1, 2:5] = 1.0
        intervals[1, 0] = torch.tensor([0.16, 0.42])
        n_intervals[1] = 1
        has_local[1] = 1.0
        patch_mask[1, 2:5, 1:3, 1:3] = 1.0
    return dict(
        frames=frames,
        valid_t=valid_t,
        valid_sp=valid_sp,
        label=label,
        event=event,
        intervals=intervals,
        n_intervals=n_intervals,
        has_local_bounds=has_local,
        patch_mask=patch_mask,
        is_native_crop=torch.zeros((b,), dtype=torch.bool),
        crop_box=torch.tensor([[0.0, 0.0, 1.0, 1.0]] * b, dtype=torch.float32),
        corpus_id=torch.arange(b, dtype=torch.int64),
    )


def test_omnihost_v7o_forward_backward_and_checkpoint_remap():
    torch.manual_seed(0)
    model = OmniHostV7o(
        width=64,
        img_size=64,
        n_frames=8,
        vision_chunk=8,
        lora_rank=4,
        lora_start_block=20,
        principal_rank=32,
        tune_layernorm=True,
        grad_checkpoint=False,
        vision_model=_DummyDINOv3(d=1024),
    ).train()

    batch = _dummy_batch(b=4, t=8, img_size=64)
    batch["label"] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    batch["patch_mask"][3] = -1.0  # test unmasked real-fake MIL branch too
    batch["has_local_bounds"][3] = 0.0

    out = model(batch)
    assert out["score"].shape == (4,)
    assert out["mask_logits"].shape == (4, 8, 4, 4)
    assert out["embedding"].shape == (4, 64)
    # Hyperspherical geometry invariants
    norms = out["embedding"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    assert (out["cos_diff"].abs() <= 2.0 + 1e-4).all()
    # 4-level pyramid for T=8 -> 8 + 4 + 2 + 1 = 15 anchors
    assert out["pyr_logits"].shape == (4, 15)
    assert out["pyr_bounds"].shape == (4, 15, 2)
    assert (out["pyr_bounds"] >= 0).all()

    loss, parts = objective_v7o(out, batch)
    assert torch.isfinite(loss)
    assert parts.shape == (4,) and torch.isfinite(parts).all()
    loss.backward()

    # Check gradients reach BOTH GenD LayerNorms AND Orthogonal SVD-LoRA AND heads
    ln_grads = [p.grad.abs().sum().item() for n, p in model.named_parameters() if "norm" in n and p.requires_grad and p.grad is not None]
    lora_grads = [p.grad.abs().sum().item() for n, p in model.named_parameters() if ".lora_" in n and p.grad is not None]
    assert any(g > 0 for g in ln_grads), "LayerNorm parameters received no gradient"
    assert any(g > 0 for g in lora_grads), "Orthogonal SVD-LoRA parameters received no gradient"

    # Trainable state dict save & cross-version key remap load
    sd = model.trainable_state_dict()
    assert not any(k.endswith(".base.weight") for k in sd)
    remapped_sd = {
        (k.replace("backbone.vision.layer.", "backbone.vision.model.layer.") if k.startswith("backbone.vision.layer.") else k): v
        for k, v in sd.items()
    }
    model.load_trainable_state_dict(remapped_sd)

    # Eval merged LoRA check
    model.eval()
    with torch.no_grad():
        out_eval = model(batch)
    assert torch.isfinite(out_eval["score"]).all()


def test_omni_sbv_universal_masks_and_benign_negatives():
    sbv = OmniSBV(device="cpu", sbv_prob=1.0, real_host_sbv_prob=1.0, perturb_prob=0.5, webcam_prob=0.5, benign_shift_prob=0.5, img_size=IMG_SIZE, load_vaes=False)
    batch = _dummy_batch(b=2, t=T_FRAMES, img_size=IMG_SIZE)
    batch["label"] = torch.tensor([0.0, 0.0])
    batch["frames"][0] = torch.randint(40, 220, (T_FRAMES, IMG_SIZE, IMG_SIZE, 3), dtype=torch.uint8)
    batch["frames"][1] = batch["frames"][0].clone()
    out = sbv.apply_batch(batch, step_seed=123)
    assert out["label"][0].item() == 0.0
    assert out["label"][1].item() == 1.0
    assert (out["patch_mask"][1] > 0.5).any()
    assert (out["event"][1] > 0.5).any()


def test_geometry_harmonization_and_motion_native_crop():
    # 1. Aspect-matched resolution gap (LivePortrait 1080p vs 720p) -> downscale real to 720p
    fa = [np.zeros((1080, 1920, 3), np.uint8)]
    fb = [np.zeros((720, 1280, 3), np.uint8)]
    ha, hb, hw = harmonize_pair_geometry(fa, (1080, 1920), fb, (720, 1280))
    assert hw == (720, 1280) and ha[0].shape[:2] == (720, 1280) and hb[0].shape[:2] == (720, 1280)

    # 2. Width-cropped mismatch (FF++ Face2Face 854x480 vs 832x480) -> center-crop both to 832x480
    fa2 = [np.zeros((480, 854, 3), np.uint8)]
    fb2 = [np.zeros((480, 832, 3), np.uint8)]
    ha2, hb2, hw2 = harmonize_pair_geometry(fa2, (480, 854), fb2, (480, 832))
    assert hw2 == (480, 832) and ha2[0].shape[:2] == (480, 832) and hb2[0].shape[:2] == (480, 832)

    # 3. Motion-guided 1:1 native crop locates moving block in corner of 720p frame without any face detector
    frames = []
    for i in range(16):
        im = np.full((720, 1280, 3), 80, np.uint8)
        # Moving square near (x=950, y=200)
        val = 240 if i % 2 == 0 else 10
        im[160:260, 900:1000] = val
        frames.append(im)
    idx = np.linspace(0, 15, T_FRAMES).round().astype(int)
    vt = np.ones((T_FRAMES,), bool)
    x0, y0, side = compute_motion_native_box(frames, idx, vt, (720, 1280), tile_size=IMG_SIZE)
    assert side == IMG_SIZE
    assert x0 <= 950 <= x0 + side and y0 <= 210 <= y0 + side

    # Global letterbox mask excludes black bars cleanly
    g_fr, g_vsp, g_box, _ = render_global_view(frames, idx, vt, (720, 1280))
    assert g_fr.shape == (T_FRAMES, IMG_SIZE, IMG_SIZE, 3)
    assert g_vsp.shape == (PATCH_GRID, PATCH_GRID)
    assert not g_vsp[0, 0] and g_vsp[PATCH_GRID // 2, PATCH_GRID // 2]

    # Native tile preserves 1:1 pixels
    n_fr, n_vsp, n_box, _ = render_native_tile(frames, idx, vt, (720, 1280), (x0, y0, side))
    assert n_fr.shape == (T_FRAMES, IMG_SIZE, IMG_SIZE, 3) and n_vsp.all()
    assert np.allclose(n_box[2], side / 1280.0)


def test_soft_nms_and_spatial_region_mapping():
    props = [
        (3.0, 1.0, 2.0, 1.5),
        (2.8, 1.05, 1.95, 1.5),  # heavy overlap -> decayed
        (2.0, 3.0, 3.8, 3.4),    # disjoint -> preserved
    ]
    kept = soft_nms_1d(props, sigma=0.5, limit=5)
    assert len(kept) >= 2
    assert kept[0]["start"] == 1.0 and kept[1]["start"] == 3.0

    # Spatial region mapping from a cropped native tile back to full frame coordinates
    ml = np.full((T_FRAMES, PATCH_GRID, PATCH_GRID), -4.0, dtype=np.float32)
    ml[10, 4:8, 10:14] = 4.0
    vt = np.ones((T_FRAMES,), bool)
    vsp = np.ones((PATCH_GRID, PATCH_GRID), bool)
    crop_box = np.array([0.25, 0.25, 0.50, 0.50], dtype=np.float32)
    regs = extract_spatial_regions(ml, vt, vsp, crop_box, window_start=2.0, prob_thresh=0.5)
    assert len(regs) == 1
    x0, y0, x1, y1 = regs[0]["bbox_norm"]
    assert 0.49 <= x0 <= 0.51 and 0.59 <= x1 <= 0.61
    assert 0.34 <= y0 <= 0.36 and 0.44 <= y1 <= 0.46

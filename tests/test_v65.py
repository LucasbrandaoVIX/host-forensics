"""Unit tests for HoST v6.5: native-res ROIs, pixel-scale parity, STHostSHDC, DualRefFastForensics,
Effort Ortho-LoRA (principal_rank=512), Multi-SBV v2, symmetric perturbations, and length-adjusted V65 adapter."""
import math
import types
import numpy as np
import torch
from torch import nn

from host_forensics.data import v65 as data_v65
from host_forensics.models.sbv_v65 import MultiFamilyVisualSBV65, _causal_lag
from host_forensics.models.v6 import OrthogonalSVDLoRA
from host_forensics.models.v65 import (
    ConstrainedBayarConv2d,
    HoSTV65,
    objective_v65,
)


class _DummyAttention(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) * 0.1 + self.v_proj(x) * 0.1)


class _DummyLayer(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.attention = _DummyAttention(dim)

    def forward(self, x):
        return x + 0.05 * self.attention(x)


class _DummyDINOv3(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.layer = nn.ModuleList([_DummyLayer(dim) for _ in range(24)])

    def forward(self, x, output_hidden_states=True):
        h = self.patch(x).flatten(2).transpose(1, 2)
        states = [h]
        for blk in self.layer:
            h = blk(h)
            states.append(h)
        return types.SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states))


def test_native_hd_crops_and_exact_scale_match():
    """Verify native 1080p cropping preserves full pixel density and matches mouth/upper_face/host_ring scale."""
    h, w = 1080, 1920
    # Create a tiny list of 4 unique HD frames mapped across 80 slots (fast RAM-friendly test)
    raw_frames = [np.random.randint(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(4)]
    index = np.arange(80) % 4
    valid = np.ones(80, dtype=bool)

    track = np.zeros((80, 6), dtype=np.float32)
    xs = np.linspace(500.0, 1400.0, 80)
    track[:, 0] = xs
    track[:, 1] = 480.0
    track[:, 2] = 200.0
    track[:, 3] = 220.0
    track[:, 4] = xs
    track[:, 5] = 540.0
    ok = np.ones(80, dtype=bool)

    boxes = data_v65.compute_dynamic_context_boxes(w, h, track, ok, zoom=2.15)
    assert boxes.shape == (16, 4)
    assert boxes[-1, 0] > boxes[0, 0] + 0.35

    ctx, ctx_tr, mouth, upper_face, host_ring = data_v65.crop_native_rois(
        raw_frames, index, valid, (h, w), track, ok, boxes,
    )
    assert ctx.shape == (16, 320, 320, 3)
    assert ctx_tr.shape == (16, 6)
    assert mouth.shape == (80, 112, 112, 3)
    assert upper_face.shape == (80, 64, 64, 3)
    assert host_ring.shape == (80, 64, 64, 3)
    # Track coordinates should be cleanly centered inside 320x320 context
    assert 100.0 <= float(np.median(ctx_tr[:, 0])) <= 220.0
    assert 100.0 <= float(np.median(ctx_tr[:, 1])) <= 220.0

    # Horizontal flip should mirror context track centers accurately
    ctx_f, tr_f, m_f, u_f, h_f = data_v65._apply_roi_aug(
        ctx, ctx_tr, mouth, upper_face, host_ring, valid, ok, (True, 1.0, 0, 1.0),
    )
    assert np.allclose(tr_f[:, 0], 320.0 - ctx_tr[:, 0])
    assert np.allclose(tr_f[:, 4], 320.0 - ctx_tr[:, 4])
    assert np.array_equal(m_f, mouth[:, :, ::-1])


def test_causal_lag_and_bayar_zero_dc():
    # Causal lag must NEVER wrap the last frame into t=0
    x = torch.zeros(5, 3, 8, 8)
    x[-1] = 1.0
    y = _causal_lag(x, alpha_prev=0.2)
    assert y[0].abs().max().item() == 0.0
    assert abs(y[-1].mean().item() - 0.8) < 1e-5

    # Constrained Bayar filter must be strictly zero-DC (constant image -> 0 output)
    bayar = ConstrainedBayarConv2d(out_channels=3)
    const_img = torch.full((2, 1, 16, 16), 0.73)
    out = bayar(const_img)
    assert out[:, :, 2:-2, 2:-2].abs().max().item() < 1e-5


def test_multi_sbv_v2_perturb_and_host_v65_forward_backward():
    torch.manual_seed(7)
    b = 2
    ctx_size = 256  # Fast CPU grid (16x16=256); 320x320 (20x20=400) verified on GPU smoke test
    grid = ctx_size // 16
    batch = dict(
        context=torch.randint(0, 256, (b, 16, ctx_size, ctx_size, 3), dtype=torch.uint8),
        track=torch.tensor([[[128.0, 128.0, 90.0, 100.0, 128.0, 152.0]] * 16] * b),
        mouth=torch.randint(0, 256, (b, 80, 112, 112, 3), dtype=torch.uint8),
        upper_face=torch.randint(0, 256, (b, 80, 64, 64, 3), dtype=torch.uint8),
        host_ring=torch.randint(0, 256, (b, 80, 64, 64, 3), dtype=torch.uint8),
        visible=torch.ones((b, 80), dtype=torch.bool),
        valid=torch.ones((b, 80), dtype=torch.bool),
        labels=torch.tensor([[0.0, -1.0], [1.0, -1.0]]),
        event=torch.cat([torch.zeros(1, 2, 80), torch.full((1, 2, 80), -1.0)], dim=0),
        bounds=torch.zeros((b, 2, 80, 2)),
        has_local_bounds=torch.tensor([0.0, 0.0]),
        patch_mask=torch.cat([torch.zeros(1, 16, grid, grid), torch.full((1, 16, grid, grid), -1.0)], dim=0),
        corpus_id=torch.tensor([0, 5], dtype=torch.long),
    )
    # Test visible=False tail safety (zero NaN gradients!)
    batch["visible"][0, 70:] = False

    sbv = MultiFamilyVisualSBV65(
        device="cpu", sbv_prob=1.0, perturb_prob=1.0, webcam_prob=1.0,
        ctx_size=ctx_size, load_vaes=False,
    )
    batch = sbv.apply_batch(batch, step_seed=101)
    assert batch["labels"][1, 0].item() == 1.0
    assert (batch["event"][1, 0] > 0.5).any()
    assert batch["event"][0, 0].abs().sum().item() == 0.0
    # Host ring must remain identical between paired views even after SBV + symmetric perturbations
    assert torch.equal(batch["host_ring"][0], batch["host_ring"][1])

    dummy_vit = _DummyDINOv3(dim=1024)
    model = HoSTV65(
        width=128, mode="paired", fast=True, ctx_size=ctx_size, vision_chunk=8,
        lora_rank=4, lora_blocks=2, principal_rank=64, vision_model=dummy_vit,
    )
    out = model(batch)
    assert out["score"].shape == (b, 2)
    assert out["logits"].shape == (b, 2, 80)
    assert out["bounds"].shape == (b, 2, 80, 2)
    assert out["mask_logits"].shape == (b, 16, grid, grid)
    assert out["alpha"].shape == (b, 16, grid * grid)
    assert out["fast_score"].shape == (b,)
    assert out["score"][:, 0].abs().max().item() <= 8.0 + 1e-4

    loss, parts = objective_v65(out, batch, model.ref)
    assert torch.isfinite(loss)
    assert torch.isfinite(parts).all()
    loss.backward()

    # Verify BOTH Ortho-LoRA AND 20 Hz DualRefFastForensics AND anchor_gate receive finite non-zero gradients
    has_lora_grad = any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                        for n, p in model.named_parameters() if ".lora_" in n)
    has_mouth_grad = any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                         for n, p in model.named_parameters() if n.startswith("mouth."))
    has_anchor_grad = any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                          for n, p in model.named_parameters() if "anchor_gate" in n)
    assert has_lora_grad
    assert has_mouth_grad
    assert has_anchor_grad

    sd = model.trainable_state_dict()
    model.load_trainable_state_dict(sd)

"""Unit tests for HoST v6 architecture, Orthogonal SVD-LoRA, dynamic tracking, and Multi-SBV."""
import types
import numpy as np
import torch
from torch import nn

from host_forensics.data import v6 as data_v6
from host_forensics.models.sbv_v6 import MultiFamilyVisualSBV
from host_forensics.models.v6 import (
    HoSTV6,
    OrthogonalSVDLoRA,
    objective_v6,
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
        # x: (N, 3, 256, 256) -> (N, 256, 1024)
        h = self.patch(x).flatten(2).transpose(1, 2)
        states = [h]
        for blk in self.layer:
            h = blk(h)
            states.append(h)
        return types.SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states))


def test_orthogonal_svd_lora_orthogonality_and_eval_merge():
    torch.manual_seed(0)
    base = nn.Linear(64, 64)
    lora = OrthogonalSVDLoRA(base, rank=4, principal_rank=16, alpha=8.0)
    with torch.no_grad():
        lora.lora_b.normal_(0, 0.1)
    a_eff, b_eff = lora._ortho_factors()
    delta = b_eff @ a_eff
    assert (lora.u_k.T @ delta).abs().max().item() < 1e-5
    assert (delta @ lora.v_k).abs().max().item() < 1e-5

    x = torch.randn(3, 64)
    lora.train()
    y_train = lora(x)
    lora.eval()
    y_eval = lora(x)
    assert torch.allclose(y_train, y_eval, atol=1e-5)


def test_dynamic_context_boxes_and_host_ring_crops():
    rgb = np.random.randint(0, 256, size=(80, 288, 512, 3), dtype=np.uint8)
    track = np.zeros((80, 6), dtype=np.float32)
    # Simulate an actor walking horizontally across a 16:9 HD frame
    xs = np.linspace(120, 390, 80)
    track[:, 0] = xs
    track[:, 1] = 140.0
    track[:, 2] = 60.0
    track[:, 3] = 75.0
    track[:, 4] = xs
    track[:, 5] = 160.0
    ok = np.ones(80, dtype=bool)

    boxes = data_v6.compute_dynamic_context_boxes(512, 288, track, ok)
    assert boxes.shape == (16, 4)
    # Center should follow the moving actor (first box left of last box)
    assert boxes[-1, 0] > boxes[0, 0] + 0.25

    ctx, ctx_tr, mouth, host_ring = data_v6.crop_context_mouth_and_host(rgb, track, ok, boxes)
    assert ctx.shape == (16, 256, 256, 3)
    assert ctx_tr.shape == (16, 6)
    assert mouth.shape == (80, 112, 112, 3)
    assert host_ring.shape == (80, 64, 64, 3)


def test_multi_sbv_and_host_v6_forward_backward():
    torch.manual_seed(7)
    b = 2
    batch = dict(
        context=torch.randint(0, 256, (b, 16, 256, 256, 3), dtype=torch.uint8),
        track=torch.tensor([[[128.0, 128.0, 90.0, 100.0, 128.0, 152.0]] * 16] * b),
        mouth=torch.randint(0, 256, (b, 80, 112, 112, 3), dtype=torch.uint8),
        host_ring=torch.randint(0, 256, (b, 80, 64, 64, 3), dtype=torch.uint8),
        visible=torch.ones((b, 80), dtype=torch.bool),
        valid=torch.ones((b, 80), dtype=torch.bool),
        labels=torch.tensor([[0.0, -1.0], [1.0, -1.0]]),
        event=torch.full((b, 2, 80), -1.0),
        bounds=torch.zeros((b, 2, 80, 2)),
        patch_mask=torch.cat([torch.zeros(1, 16, 16, 16), torch.full((1, 16, 16, 16), -1.0)], dim=0),
        corpus_id=torch.tensor([0, 5], dtype=torch.long),
    )

    # Test MultiFamilyVisualSBV (warp/kinematic path without requiring GPU VAE weights)
    sbv = MultiFamilyVisualSBV(device="cpu", sbv_prob=1.0, launder_prob=0.5, load_vaes=False)
    orig_host_ring = batch["host_ring"][0].clone()
    batch = sbv.apply_batch(batch, step_seed=42)
    assert batch["labels"][1, 0].item() == 1.0
    assert (batch["event"][1, 0] > 0.5).any()
    assert (batch["patch_mask"][1] > 0.5).any()
    assert batch["patch_mask"][0].sum().item() == 0.0

    # Test HoSTV6 forward, loss, backward, and trainable_state_dict round-trip
    dummy_vit = _DummyDINOv3(dim=1024)
    model = HoSTV6(width=128, mode="paired", fast=True, vision_chunk=8, lora_rank=4, lora_blocks=2,
                   principal_rank=16, vision_model=dummy_vit)
    out = model(batch)
    assert out["score"].shape == (b, 2)
    assert out["logits"].shape == (b, 2, 80)
    assert out["bounds"].shape == (b, 2, 80, 2)
    assert out["mask_logits"].shape == (b, 16, 16, 16)

    loss, parts = objective_v6(out, batch, model.ref)
    assert torch.isfinite(loss)
    assert torch.isfinite(parts).all()
    loss.backward()

    has_lora_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                        for n, p in model.named_parameters() if ".lora_" in n)
    assert has_lora_grad

    sd = model.trainable_state_dict()
    model.load_trainable_state_dict(sd)

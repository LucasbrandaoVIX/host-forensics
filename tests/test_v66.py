"""Unit tests for HoST v6.6:
- Window-locked host_ring side (no left/right teleportation across cx == w/2)
- AdaptedDINOv3V66 all-block LayerNorm-only tuning (zero attention/MLP weight updates)
- HypersphericalGlobalHead norm-boundedness
- CosineSTHostSHDC exact zero-residual preservation & bounded cosine distances
- CosineFastForensics bounded unit-sphere differences (no LayerNorm gradient explosion)
- MultiFamilyVisualSBV66 mouth-centered kinematic warp, synchronized params & segment perturbations
- Unilateral upper-tail anti-FAR loss (zero penalty on confident negatives < -1.0)
- Full HoSTV66 forward/backward, finite well-scaled gradients, and checkpoint key remapping.
"""
import types
import numpy as np
import torch
from torch import nn

from host_forensics.data import v66 as data_v66
from host_forensics.models.sbv_v66 import MultiFamilyVisualSBV66
from host_forensics.models.v66 import (
    CosineSTHostSHDC,
    HoSTV66,
    _unilateral_tail_loss,
    objective_v66,
)


class _DummyBlock(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp_proj = nn.Linear(dim, dim)

    def forward(self, x):
        x = x + 0.05 * self.attn_proj(self.norm1(x))
        x = x + 0.05 * self.mlp_proj(self.norm2(x))
        return x


class _DummyDINOv3(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        # Lightweight 2-block dummy returning 25 hidden states (covers TAP_LAYERS=(6,12,18,24) in <0.1s CPU)
        self.layer = nn.ModuleList([_DummyBlock(dim) for _ in range(2)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, output_hidden_states=True):
        b = x.shape[0]
        p = self.patch(x).flatten(2).transpose(1, 2)
        h = torch.cat([self.cls_token.expand(b, -1, -1), p], dim=1)
        h1 = self.layer[0](h)
        h2 = self.layer[1](h1)
        out = self.norm(h2)
        states = [h] + [h1] * 12 + [h2] * 12
        return types.SimpleNamespace(last_hidden_state=out, hidden_states=tuple(states))


def test_window_locked_host_ring_no_teleportation():
    """Verify host_ring stays consistently on ONE side even when cx crosses w/2 mid-window."""
    h, w = 720, 1280
    # Left half is dark (20), right half is bright (230)
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :w // 2] = 20
    frame[:, w // 2:] = 230
    raw_frames = [frame]
    index = np.zeros(80, dtype=int)
    valid = np.ones(80, dtype=bool)
    ok = np.ones(80, dtype=bool)

    track = np.zeros((80, 6), dtype=np.float32)
    # Face oscillates smoothly across w/2 = 640 (from 600 to 670)
    track[:, 0] = np.linspace(600.0, 670.0, 80)
    track[:, 1] = 360.0
    track[:, 2] = 160.0
    track[:, 3] = 180.0
    track[:, 4] = track[:, 0]
    track[:, 5] = 405.0

    boxes = data_v66.compute_dynamic_context_boxes(w, h, track, ok, zoom=data_v66.EVAL_ZOOM)
    ctx, ctx_tr, mouth, upper_face, host_ring, chosen_side = data_v66.crop_native_rois_v66(
        raw_frames, index, valid, (h, w), track, ok, boxes,
    )
    assert chosen_side in ("R", "L")
    assert ctx.shape == (16, 320, 320, 3)
    assert mouth.shape == (80, 112, 112, 3)
    assert upper_face.shape == (80, 64, 64, 3)
    assert host_ring.shape == (80, 64, 64, 3)
    # No teleportation: temporal diff of host_ring across all 80 frames must be ~0!
    max_jump = np.abs(np.diff(host_ring.astype(np.float32), axis=0)).max()
    assert max_jump < 1.0


def test_unilateral_tail_loss_preserves_confident_negatives():
    scores = torch.tensor([-4.5, -2.5, -1.0, -0.5, 0.5, 2.5], requires_grad=True)
    clean = torch.ones(6, dtype=torch.bool)
    loss = _unilateral_tail_loss(scores, clean, margin=-1.0)
    loss.backward()
    # Confident negatives <= -1.0 must receive ZERO gradient (unlike v6.5 bilateral var_term)
    assert scores.grad[0].item() == 0.0
    assert scores.grad[1].item() == 0.0
    assert scores.grad[2].item() == 0.0
    # Mild drift (-0.5 -> excess 0.5 < beta=1.0) has smaller gradient than larger drift (0.5 -> linear cap)
    assert 0.0 < scores.grad[3].item() < scores.grad[4].item()
    # Large outlier (2.5) stays linearly capped (zero quadratic gradient explosion!)
    assert abs(scores.grad[5].item() - scores.grad[4].item()) < 1e-6


def test_cosine_shdc_exact_zero_residual_on_constant_tokens():
    shdc = CosineSTHostSHDC(width=64, sem_drop_prob=0.0).eval()
    tok = torch.ones((2, 4, 256, 1024))
    ref = torch.ones((2, 4, 256), dtype=torch.bool)
    face = torch.ones((2, 4, 256), dtype=torch.bool)
    cm = torch.ones((2, 4), dtype=torch.bool)
    out = shdc(tok, ref, face, cm)
    # Identical tokens -> zero spatial & temporal cosine residual -> exact zero h_sp_diff & h_tm_diff
    assert out["h_sp_diff"].abs().max().item() < 1e-5
    assert out["h_tm_diff"].abs().max().item() < 1e-5
    assert out["cos_sp"].abs().max().item() < 1e-5
    assert out["cos_tm"].abs().max().item() < 1e-5


def test_v66_ln_only_tuning_sbv_and_forward_backward():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    b = 2
    ctx_size = 128
    grid = ctx_size // 16
    batch = dict(
        context=torch.randint(0, 256, (b, 16, ctx_size, ctx_size, 3), dtype=torch.uint8),
        track=torch.tensor([[[64.0, 64.0, 50.0, 55.0, 64.0, 78.0]] * 16] * b),
        mouth=torch.randint(0, 256, (b, 80, 112, 112, 3), dtype=torch.uint8),
        upper_face=torch.randint(0, 256, (b, 80, 64, 64, 3), dtype=torch.uint8),
        host_ring=torch.randint(0, 256, (b, 80, 64, 64, 3), dtype=torch.uint8),
        visible=torch.ones((b, 80), dtype=torch.bool),
        valid=torch.ones((b, 80), dtype=torch.bool),
        labels=torch.tensor([[0.0, -1.0], [1.0, -1.0]]),
        event=torch.cat([torch.zeros(1, 2, 80), torch.full((1, 2, 80), -1.0)], dim=0),
        bounds=torch.zeros((b, 2, 80, 2)),
        has_local_bounds=torch.tensor([0.0, 0.0]),
        is_full_fake=torch.tensor([0.0, 1.0]),
        patch_mask=torch.cat([torch.zeros(1, 16, grid, grid), torch.full((1, 16, grid, grid), -1.0)], dim=0),
        corpus_id=torch.tensor([0, 2], dtype=torch.long),
    )
    batch["visible"][0, 68:] = False

    sbv = MultiFamilyVisualSBV66(
        device="cpu", sbv_prob=1.0, perturb_prob=1.0, segment_perturb_frac=0.5,
        webcam_prob=1.0, ctx_size=ctx_size, load_vaes=False,
    )
    batch = sbv.apply_batch(batch, step_seed=2026)
    assert batch["labels"][1, 0].item() == 1.0
    assert (batch["event"][1, 0] > 0.5).any()
    assert torch.equal(batch["host_ring"][0], batch["host_ring"][1])

    dummy_vit = _DummyDINOv3(dim=1024)
    model = HoSTV66(
        width=128, fast=True, ctx_size=ctx_size, vision_chunk=8,
        tune_ln=True, grad_checkpointing=False, vision_model=dummy_vit,
    )

    # Verify ONLY LayerNorm parameters inside frozen.vision require grad (zero attn/mlp weights!)
    for name, p in model.frozen.vision.named_parameters():
        is_ln = any(tok in name for tok in (".norm1.", ".norm2.", "norm."))
        assert p.requires_grad == is_ln, f"Unexpected requires_grad={p.requires_grad} for {name}"

    out = model(batch)
    assert out["score"].shape == (b, 2)
    assert out["global_score"].shape == (b,)
    assert out["local_score"].shape == (b,)
    assert out["logits"].shape == (b, 2, 80)
    assert out["bounds"].shape == (b, 2, 80, 2)
    assert out["mask_logits"].shape == (b, 16, grid, grid)
    assert out["score"][:, 0].abs().max().item() <= 8.0 + 1e-4

    loss, parts = objective_v66(out, batch, model)
    assert torch.isfinite(loss)
    assert torch.isfinite(parts).all()
    loss.backward()

    # Check gradients flow cleanly to DINO LayerNorms, GlobalHead, SHDC, and FastForensics
    ln_gn = sum(p.grad.float().norm().item() for n, p in model.named_parameters() if n.startswith("frozen.") and p.grad is not None)
    glob_gn = sum(p.grad.float().norm().item() for n, p in model.named_parameters() if n.startswith("global_head.") and p.grad is not None)
    mouth_gn = sum(p.grad.float().norm().item() for n, p in model.named_parameters() if n.startswith("mouth.") and p.grad is not None)
    assert ln_gn > 0.0
    assert glob_gn > 0.0
    assert mouth_gn > 0.0 and mouth_gn < 50.0  # No LayerNorm gradient explosion!

    # Verify trainable_state_dict save/load AND transformers 4.x <-> 5.x key remapping
    sd = model.trainable_state_dict()
    assert any(k.startswith("frozen.vision.layer.0.norm1.") for k in sd)
    assert not any("attn_proj" in k or "mlp_proj" in k for k in sd)
    remapped_5x = {
        ("frozen.vision.model." + k[len("frozen.vision."):] if k.startswith("frozen.vision.layer.") else k): v
        for k, v in sd.items()
    }
    model.load_trainable_state_dict(remapped_5x)

"""Unit tests for HoST-MoE v4 architecture upgrades (Anti-Bleed KP-Verify, LSE pooling, Kinematic-Diff-SBV, uint8/Dual-Crop)."""

from __future__ import annotations

import json
from pathlib import Path
import torch

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset
from host_forensics.data.transforms import KinematicDiffSBVAug
from host_forensics.losses.forensic_losses import BatchTargets, HeterogeneousForensicLoss
from host_forensics.models.heads import KinematicProsodicVerifier
from host_forensics.models.host_model import HoSTForensicsModel


def test_kp_verify_stop_gradient_blocks_audio_bleed() -> None:
    kp = KinematicProsodicVerifier(
        visual_dim=64, audio_dim=32, out_dim=32, dropout_prob=0.0, detach_audio=True, residual_scale=0.35
    )
    vis = torch.randn(2, 4, 16, 64, requires_grad=True)
    anc = torch.ones(2, 4, 16)
    aud = torch.randn(2, 8, 32, requires_grad=True)
    ha = torch.tensor([True, True])

    out = kp(vis, anc, aud, ha)
    out.sum().backward()

    assert vis.grad is not None and vis.grad.abs().sum().item() > 0.0
    assert aud.grad is None, "Stop-gradient must block visual gradients into audio tokens"
    assert out.abs().max().item() <= 3.0 * 0.35 + 1e-4


def test_v4_anti_bleed_loss_and_lse_peak() -> None:
    cfg = HoSTConfig()
    cfg.backbone.visual_backend = "standin"
    cfg.backbone.img_size = 64
    cfg.backbone.patch_size = 16
    cfg.backbone.visual_embed_dim = 64
    cfg.backbone.visual_num_layers = 4
    cfg.backbone.tap_layers = (2, 4)
    cfg.backbone.adapted_layers = (2, 4)
    cfg.backbone.principal_subspace_rank = 16
    cfg.backbone.lora_rank = 4
    cfg.backbone.audio_embed_dim = 64
    cfg.mn_stem.out_dim = 32
    cfg.moe.bottleneck_dim = 32
    cfg.moe.num_experts_per_pool = 2
    cfg.moe.top_k = 1
    cfg.shdc.anchor_hidden_dim = 32
    cfg.readout.hidden_dim = 64
    cfg.readout.mask_base_channels = 16
    cfg.readout.kp_detach_audio = True
    cfg.readout.kp_residual_scale = 0.35
    cfg.readout.temporal_pool_mode = "lse_peak"
    cfg.loss.lambda_anti_bleed = 1.0

    model = HoSTForensicsModel(cfg)
    criterion = HeterogeneousForensicLoss(cfg.loss, patch_size=16)

    video = torch.randn(4, 4, 3, 64, 64)
    audio = torch.randn(4, 16000)
    ha = torch.tensor([True, True, True, True])
    out = model(video, audio=audio, has_audio=ha, duration_sec=1.0)

    # 4 quadrants: RR, FR, RF, FF
    targets = BatchTargets(
        video_label=torch.tensor([0.0, 1.0, 1.0, 1.0]),
        visual_label=torch.tensor([0.0, 1.0, 0.0, 1.0]),
        audio_label=torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )
    losses = criterion(out, targets)
    assert torch.isfinite(losses["loss_total"])
    assert losses["loss_anti_bleed"].item() > 0.0


def test_kinematic_diff_sbv_and_uint8_dual_crop_dataset(tmp_path: Path) -> None:
    aug = KinematicDiffSBVAug(prob=1.0, imagenet_normalized=True)
    clip = torch.randn(8, 3, 64, 64)
    out_v, mask, ivs, applied = aug(clip, duration_sec=2.0)
    assert applied is True
    assert out_v.shape == (8, 3, 64, 64)
    assert mask.shape == (8, 64, 64)
    assert len(ivs) == 1 and 0.0 <= ivs[0][0] < ivs[0][1] <= 2.0 + 1e-5

    # Save uint8 video & {0,1} binary uint8 mask tensor (must NOT be divided by 255!)
    v_path = tmp_path / "vid_u8.pt"
    m_path = tmp_path / "mask_u8.pt"
    torch.save(torch.randint(0, 256, (8, 3, 64, 64), dtype=torch.uint8), v_path)
    m_bin = torch.zeros((8, 64, 64), dtype=torch.uint8)
    m_bin[:, 16:48, 16:48] = 1
    torch.save(m_bin, m_path)
    man = tmp_path / "man.jsonl"
    man.write_text(
        json.dumps(
            {
                "video_id": "u8_test",
                "domain": "test",
                "video_tensor_pt": str(v_path),
                "mask_tensor_pt": str(m_path),
                "has_audio": False,
                "duration_sec": 2.0,
                "video_label": 1,
                "visual_label": 1,
                "audio_label": 0,
                "visual_intervals": [[0.0, 2.0]],
                "audio_intervals": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = UnifiedForensicManifestDataset(
        man,
        num_frames=8,
        img_size=64,
        clip_duration_sec=2.0,
        sbv_augment=aug,
        random_tight_crop_prob=1.0,
    )
    sample = ds[0]
    assert sample["video"].dtype == torch.float32
    assert sample["video"].shape == (8, 3, 64, 64)
    assert sample["visual_label"] == 1.0
    assert sample["has_mask_gt"] is True
    assert sample["gt_mask"].max().item() == 1.0, "{0,1} uint8 masks must stay at 1.0, not 1/255"

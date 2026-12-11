#!/usr/bin/env python3
"""Train Flagship Full-Budget HoST-MoE-XL Models on RTX 5090 (32 GB BF16).

Two flagship models trained FROM SCRATCH (eliminating warm-start forgetting):
  1. `--mode visual-siglip384`:
       HoST-MoE-XL Visual (`google/siglip-so400m-patch14-384`, 27-layer 1152-dim,
       native 384x384 = 729 tokens/frame, 10 frames, Ortho SVD-LoRA r=32,
       Tri-STMoE expert_hidden=384) trained on 8,000 balanced native 384x384 clips
       (FF++ c23 + LAV-DF YouTube reals + Multi-VAE SD1.5/SDXL Diff-SBV).
  2. `--mode av-clip336`:
       HoST-MoE-XL Track 3 AV (`openai/clip-vit-large-patch14-336` + `microsoft/wavlm-large`
       + `KP-Verify`, native 336x336 = 576 tokens/frame, 16 frames / 4.0s, LoRA r=32)
       trained on 8,000 balanced 4-quadrant clips (6,000 official LAV-DF across 4 train shards
       + 2,000 Multi-VAE Diff-SBV + Prosody-Disrupted Vocos-SBV).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.transforms import AudioDegradation, CompoundDegradationAndLaundering, SelfBlendedVideoAug
from host_forensics.engine.trainer import HoSTTrainer, configure_cuda_hardware_acceleration
from host_forensics.models.host_model import HoSTForensicsModel


def build_siglip384_cfg(epochs: int, lr: float) -> HoSTConfig:
    cfg = HoSTConfig()
    cfg.backbone.visual_backend = "hf"
    cfg.backbone.visual_name = "google/siglip-so400m-patch14-384"
    cfg.backbone.img_size = 384
    cfg.backbone.patch_size = 14
    cfg.backbone.visual_embed_dim = 1152
    cfg.backbone.visual_num_layers = 27
    cfg.backbone.tap_layers = (9, 18, 27)
    cfg.backbone.adapted_layers = (6, 10, 14, 18, 22, 26)
    cfg.backbone.audio_name = ""
    cfg.backbone.enable_audio_cache = False
    cfg.backbone.grad_checkpointing = True
    cfg.backbone.use_ortho_lora = True
    cfg.backbone.lora_rank = 32
    cfg.backbone.principal_subspace_rank = 576
    cfg.moe.expert_hidden_dim = 384

    cfg.shdc.strict_affine_invariance = False
    cfg.shdc.dual_host_norm = True
    cfg.readout.default_far_budget = 0.05

    cfg.loss.lambda_host_align = 0.20
    cfg.loss.lambda_polarization = 0.35
    cfg.loss.lambda_mask_bce = 1.0
    cfg.loss.lambda_mask_dice = 1.0

    cfg.train.enable_audio = False
    cfg.train.num_frames = 10
    cfg.train.clip_duration_sec = 2.0
    cfg.train.batch_size = 2
    cfg.train.eval_batch_size = 4
    cfg.train.grad_accum_steps = 8
    cfg.train.num_workers = 0
    cfg.train.epochs_stage1 = epochs
    cfg.train.epochs_stage2 = 0
    cfg.train.warmup_epochs = 1
    cfg.train.lr = lr
    cfg.train.weight_decay = 1.0e-2
    cfg.train.compound_degradation_prob = 0.50
    cfg.train.symmetric_laundering_prob = 0.35
    return cfg


def build_av_clip336_cfg(epochs: int, lr: float) -> HoSTConfig:
    cfg = HoSTConfig()
    cfg.backbone.visual_backend = "hf"
    cfg.backbone.visual_name = "openai/clip-vit-large-patch14-336"
    cfg.backbone.img_size = 336
    cfg.backbone.patch_size = 14
    cfg.backbone.visual_embed_dim = 1024
    cfg.backbone.visual_num_layers = 24
    cfg.backbone.tap_layers = (8, 16, 24)
    cfg.backbone.adapted_layers = (4, 8, 12, 16, 20, 24)
    cfg.backbone.audio_name = "microsoft/wavlm-large"
    cfg.backbone.audio_embed_dim = 1024
    cfg.backbone.enable_audio_cache = False
    cfg.backbone.grad_checkpointing = True
    cfg.backbone.use_ortho_lora = True
    cfg.backbone.lora_rank = 32
    cfg.backbone.principal_subspace_rank = 512

    cfg.shdc.strict_affine_invariance = False
    cfg.shdc.dual_host_norm = True
    cfg.readout.default_far_budget = 0.05

    cfg.loss.lambda_host_align = 0.20
    cfg.loss.lambda_polarization = 0.35
    cfg.loss.lambda_tfl_focal = 1.5
    cfg.loss.lambda_tfl_diou = 1.5

    cfg.train.enable_audio = True
    cfg.train.num_frames = 16
    cfg.train.clip_duration_sec = 4.0
    cfg.train.batch_size = 2
    cfg.train.eval_batch_size = 2
    cfg.train.grad_accum_steps = 8
    cfg.train.num_workers = 0
    cfg.train.epochs_stage1 = epochs
    cfg.train.epochs_stage2 = 0
    cfg.train.warmup_epochs = 1
    cfg.train.modality_dropout_prob = 0.20
    cfg.train.lr = lr
    cfg.train.weight_decay = 1.0e-2
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Flagship Full-Budget HoST-MoE-XL Models")
    parser.add_argument("--mode", choices=["visual-siglip384", "av-clip336"], required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--out-root", type=str, default="checkpoints/host_xl")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda_hardware_acceleration(device)

    if args.mode == "visual-siglip384":
        slug = "host_xl_siglip384"
        cfg = build_siglip384_cfg(epochs=args.epochs, lr=args.lr)
        man_dir = Path("/tmp/host_xl_384/manifests")
        aug = CompoundDegradationAndLaundering(degradation_prob=0.50, symmetric_laundering_prob=0.35, imagenet_normalized=True)
        sbv = SelfBlendedVideoAug(prob=0.15, imagenet_normalized=True)
        train_ds = UnifiedForensicManifestDataset(
            man_dir / "train_xl_visual_384.jsonl",
            num_frames=cfg.train.num_frames,
            img_size=cfg.backbone.img_size,
            clip_duration_sec=cfg.train.clip_duration_sec,
            augment=aug,
            sbv_augment=sbv,
        )
        val_ds = UnifiedForensicManifestDataset(
            man_dir / "val_xl_visual_384.jsonl",
            num_frames=cfg.train.num_frames,
            img_size=cfg.backbone.img_size,
            clip_duration_sec=cfg.train.clip_duration_sec,
        )
    else:
        slug = "host_xl_av_clip336"
        cfg = build_av_clip336_cfg(epochs=args.epochs, lr=args.lr)
        man_dir = Path("/tmp/host_xl_av_336/manifests")
        v_aug = CompoundDegradationAndLaundering(degradation_prob=0.50, symmetric_laundering_prob=0.30, imagenet_normalized=True)
        a_aug = AudioDegradation(degradation_prob=0.45)
        train_ds = UnifiedForensicManifestDataset(
            man_dir / "train_xl_av_336.jsonl",
            num_frames=cfg.train.num_frames,
            img_size=cfg.backbone.img_size,
            clip_duration_sec=cfg.train.clip_duration_sec,
            augment=v_aug,
            audio_augment=a_aug,
        )
        val_ds = UnifiedForensicManifestDataset(
            man_dir / "val_xl_av_336.jsonl",
            num_frames=cfg.train.num_frames,
            img_size=cfg.backbone.img_size,
            clip_duration_sec=cfg.train.clip_duration_sec,
        )

    model = HoSTForensicsModel(cfg)
    assert model.visual_backbone._hf_model is not None, "Expected real HF visual backbone!"
    if args.mode == "av-clip336":
        assert model.audio_backbone._hf_audio_model is not None, "Expected real HF audio backbone!"
    print(f"[Host-XL] {slug} params: {model.parameter_summary()}", flush=True)

    train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
    val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

    out_dir = Path(args.out_root) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = HoSTTrainer(model=model, cfg=cfg, device=device)
    res = trainer.run_two_stage_curriculum(
        stage1_loader=train_loader,
        val_loader=val_loader,
        stage2_loader=None,
        output_dir=str(out_dir),
    )
    for row in res["history"]:
        print(
            f"  [{slug}] ep={row.get('epoch')} val_auroc={100*row.get('val_auroc',0):.2f}% "
            f"loss={row.get('loss_total',0):.4f} cls={row.get('loss_cls',0):.4f}",
            flush=True,
        )
    meta = {
        "slug": slug,
        "backbone": cfg.backbone.visual_name,
        "img_size": cfg.backbone.img_size,
        "num_frames": cfg.train.num_frames,
        "params": model.parameter_summary(),
        "elapsed_sec": round(time.time() - t0, 1),
        "calibration": {k: round(v, 4) for k, v in res["calibration"].items()},
        "history": res["history"],
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Host-XL] DONE {slug} in {time.time() - t0:.1f}s -> {out_dir / 'host_moe_calibrated.pt'}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train HoST-MoE v3 (Diff-SBV + Vocos-SBV) Visual & Track 3 AV Models on RTX 5090.

Warm-starts from our calibrated v2 checkpoints and trains on the 100% zero-leakage
Diff-SBV (SD-VAE) & Vocos-SBV self-blended corpora (`/tmp/diff_sbv_v3/manifests/`):
  - `--mode visual-clip`: CLIP-ViT-L/14 (4,080 train / 440 multi-camera val)
  - `--mode visual-dinov3`: Meta DINOv3-ViT-L/16 (4,080 train / 440 multi-camera val)
  - `--mode av-v2`: Track 3 AV Full CLIP-L/14 + WavLM-Large + KP-Verify (3,000 train / 500 val)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from host_forensics.config import HoSTConfig
from host_forensics.data.transforms import AudioDegradation, CompoundDegradationAndLaundering, SelfBlendedVideoAug
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.models.host_model import HoSTForensicsModel
from host_forensics.engine.trainer import HoSTTrainer, configure_cuda_hardware_acceleration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_lavdf_av_benchmark import _build_lavdf_cfg


def _load_warm_start(model: HoSTForensicsModel, ckpt_path: Path) -> None:
    if not ckpt_path.exists():
        print(f"[TrainV3] Warm-start checkpoint not found ({ckpt_path}); training from scratch.", flush=True)
        return
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    print(f"[TrainV3] Loaded warm-start weights from {ckpt_path}", flush=True)


def run_visual_v3(
    slug: str,
    cfg_path: Path,
    warm_ckpt: Path,
    out_root: Path,
    epochs: int,
    lr: float,
    device: torch.device,
) -> None:
    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    random.seed(2026)

    cfg = HoSTConfig.from_yaml(cfg_path)
    cfg.shdc.strict_affine_invariance = False
    cfg.shdc.dual_host_norm = True
    cfg.backbone.grad_checkpointing = True
    cfg.train.batch_size = 4
    cfg.train.eval_batch_size = 8
    cfg.train.grad_accum_steps = 4
    cfg.train.num_workers = 0
    cfg.train.epochs_stage1 = epochs
    cfg.train.epochs_stage2 = 0
    cfg.train.warmup_epochs = 1
    cfg.train.lr = lr

    model = HoSTForensicsModel(cfg)
    _load_warm_start(model, warm_ckpt)

    aug = CompoundDegradationAndLaundering(
        degradation_prob=0.50,
        symmetric_laundering_prob=0.35,
        imagenet_normalized=True,
    )
    sbv_aug = SelfBlendedVideoAug(prob=0.15, imagenet_normalized=True)

    man_dir = Path("/tmp/diff_sbv_v3/manifests")
    train_ds = UnifiedForensicManifestDataset(
        man_dir / "train_visual_v3.jsonl",
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
        augment=aug,
        sbv_augment=sbv_aug,
    )
    val_ds = UnifiedForensicManifestDataset(
        man_dir / "val_visual_v3.jsonl",
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
    )
    train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
    val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

    trainer = HoSTTrainer(model=model, cfg=cfg, device=device)
    out_dir = out_root / slug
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
        "elapsed_sec": round(time.time() - t0, 1),
        "calibration": {k: round(v, 4) for k, v in res["calibration"].items()},
        "history": res["history"],
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[TrainV3] DONE {slug} in {time.time() - t0:.1f}s -> {out_dir / 'host_moe_calibrated.pt'}", flush=True)


def run_av_v2(
    slug: str,
    warm_ckpt: Path,
    out_root: Path,
    epochs: int,
    lr: float,
    device: torch.device,
) -> None:
    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    random.seed(2026)

    cfg = _build_lavdf_cfg(epochs=epochs, enable_audio=True)
    cfg.train.lr = lr
    cfg.train.batch_size = 2
    cfg.train.eval_batch_size = 2
    cfg.train.grad_accum_steps = 8
    cfg.train.num_workers = 0

    model = HoSTForensicsModel(cfg)
    assert model.visual_backbone._hf_model is not None, "Expected HF visual backbone!"
    assert model.audio_backbone._hf_audio_model is not None, "Expected HF audio backbone!"
    _load_warm_start(model, warm_ckpt)

    v_aug = CompoundDegradationAndLaundering(
        degradation_prob=0.50,
        symmetric_laundering_prob=0.30,
        imagenet_normalized=True,
    )
    a_aug = AudioDegradation(degradation_prob=0.45)

    man_dir = Path("/tmp/diff_sbv_v3/manifests")
    train_ds = UnifiedForensicManifestDataset(
        man_dir / "train_av_v2.jsonl",
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
        augment=v_aug,
        audio_augment=a_aug,
    )
    val_ds = UnifiedForensicManifestDataset(
        man_dir / "val_av_v2.jsonl",
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
    )
    train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
    val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

    trainer = HoSTTrainer(model=model, cfg=cfg, device=device)
    out_dir = out_root / slug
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
        "elapsed_sec": round(time.time() - t0, 1),
        "calibration": {k: round(v, 4) for k, v in res["calibration"].items()},
        "history": res["history"],
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[TrainV3] DONE {slug} in {time.time() - t0:.1f}s -> {out_dir / 'host_moe_calibrated.pt'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HoST-MoE v3 (Diff-SBV + Vocos-SBV)")
    parser.add_argument("--mode", choices=["visual-clip", "visual-dinov3", "av-v2"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--out-root", type=str, default="checkpoints/diff_sbv_v3")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "visual-clip":
        run_visual_v3(
            slug="host_moe_v3_clip",
            cfg_path=Path("configs/rtx5090_ffpp_sota.yaml"),
            warm_ckpt=Path("checkpoints/ffpp_sota_v2/host_moe_v2_dual_norm/host_moe_calibrated.pt"),
            out_root=out_root,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )
    elif args.mode == "visual-dinov3":
        run_visual_v3(
            slug="host_moe_v3_dinov3",
            cfg_path=Path("configs/rtx5090_ffpp_dinov3.yaml"),
            warm_ckpt=Path("checkpoints/ffpp_dinov3/host_moe_v2_dual_norm/host_moe_calibrated.pt"),
            out_root=out_root,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )
    else:
        run_av_v2(
            slug="host_av_v2_diff_vocos",
            warm_ckpt=Path("checkpoints/lavdf_av_track3_hf/host_av_full/host_moe_calibrated.pt"),
            out_root=out_root,
            epochs=min(args.epochs, 4),
            lr=args.lr,
            device=device,
        )


if __name__ == "__main__":
    main()

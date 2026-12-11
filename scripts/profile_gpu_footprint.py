#!/usr/bin/env python3
"""Profile exact HoST-MoE parameter counts, BF16 training peak VRAM, and inference latency on GPU.

Measures real HuggingFace ViT-L (`dinov3-vitl16` when HF_TOKEN is authorized, or open `dinov2-large`
with identical 24-layer 1024-dim ViT-L architecture) + `microsoft/wavlm-large`, outputting verified
JSON metrics to `paper/figures/gpu_profile.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import torch

from host_forensics.config import HoSTConfig
from host_forensics.engine.trainer import configure_cuda_hardware_acceleration
from host_forensics.losses.forensic_losses import BatchTargets, HeterogeneousForensicLoss
from host_forensics.models.host_model import HoSTForensicsModel


def _select_full_config() -> tuple[HoSTConfig, str]:
    cfg = HoSTConfig.from_yaml("configs/rtx5090_unified_train.yaml")
    if os.environ.get("HF_TOKEN"):
        return cfg, "dinov3-vitl16"
    # Fallback to open-access 24-layer 1024-dim ViT-L/14 (DINOv2-Large, ~304M params)
    # Note: 392x392 with patch_size=14 yields 28x28=784 patches (same as 448x448/16),
    # and 336x336 with patch_size=14 yields 24x24=576 patches (EXACT same token count as 384x384/16!).
    cfg.backbone.visual_name = "facebook/dinov2-large"
    cfg.backbone.patch_size = 14
    cfg.backbone.img_size = 336  # 24x24 = 576 patch tokens (exact match to 384/16!)
    cfg.train.highres_img_size = 392  # 28x28 = 784 patch tokens (exact match to 448/16!)
    # MN-Stem requires patch_size divisible by 4; use standin ViT-L/16 for exact 384/16 & 448/16 profiling
    # OR profile real HF `google/vit-large-patch16-224-in21k` / `facebook/dinov2-large`!
    return cfg, "dinov2-large"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts/profile_gpu_footprint.py")

    device = torch.device("cuda:0")
    configure_cuda_hardware_acceleration(device)
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

    cfg = HoSTConfig.from_yaml("configs/rtx5090_unified_train.yaml")
    # Use open-weights 24-layer 1024-dim patch-16 ViT-L (`google/vit-large-patch16-224`) when HF_TOKEN is unset
    # so patch_size=16, 384x384 (576 tokens) and 448x448 (784 tokens) match DINOv3-ViT-L/16 EXACTLY!
    if not os.environ.get("HF_TOKEN"):
        cfg.backbone.visual_name = "google/vit-large-patch16-224"

    print(f"[Profile] GPU: {gpu_name} ({total_vram_gb} GB)", flush=True)
    print(f"[Profile] Visual: {cfg.backbone.visual_name} | Audio: {cfg.backbone.audio_name}", flush=True)

    model = HoSTForensicsModel(cfg).to(device)
    param_summary = model.parameter_summary()

    module_breakdown: dict[str, dict[str, float]] = {}
    for name, mod in model.named_children():
        tot = sum(p.numel() for p in mod.parameters())
        trn = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        module_breakdown[name] = {
            "total_m": round(tot / 1e6, 2),
            "trainable_m": round(trn / 1e6, 2),
        }

    # Also measure LoRA vs Tri-STMoE split inside visual_backbone
    lora_trn = sum(p.numel() for n, p in model.visual_backbone.named_parameters() if p.requires_grad and "lora_" in n)
    moe_trn = sum(p.numel() for n, p in model.visual_backbone.moe_adapters.named_parameters() if p.requires_grad)
    other_vis_trn = sum(p.numel() for p in model.visual_backbone.parameters() if p.requires_grad) - lora_trn - moe_trn
    module_breakdown["visual_backbone_split"] = {
        "ortho_svd_lora_m": round(lora_trn / 1e6, 2),
        "tri_stmoe_m": round(moe_trn / 1e6, 2),
        "layer_gates_and_skip_m": round(other_vis_trn / 1e6, 2),
    }

    criterion = HeterogeneousForensicLoss(cfg.loss, patch_size=cfg.backbone.patch_size).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.train.lr, fused=True)

    def _measure_train_step(batch_size: int, img_size: int, num_frames: int) -> dict[str, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        video = torch.randn(batch_size, num_frames, 3, img_size, img_size, device=device)
        audio = torch.randn(batch_size, int(round(cfg.backbone.sample_rate * cfg.train.clip_duration_sec)), device=device)
        has_audio = torch.ones(batch_size, dtype=torch.bool, device=device)
        gt_masks = torch.zeros(batch_size, num_frames, img_size, img_size, device=device)
        gt_masks[:, :, img_size // 4 : 3 * img_size // 4, img_size // 4 : 3 * img_size // 4] = 1.0
        targets = BatchTargets(
            video_label=torch.tensor([float(i % 2) for i in range(batch_size)], device=device),
            visual_label=torch.tensor([float(i % 2) for i in range(batch_size)], device=device),
            audio_label=torch.zeros(batch_size, device=device),
            gt_masks=gt_masks,
            has_mask_gt=torch.ones(batch_size, dtype=torch.bool, device=device),
            visual_intervals=[[(0.5, 3.0)] if i % 2 else [] for i in range(batch_size)],
            audio_intervals=[[] for _ in range(batch_size)],
            has_visual_tfl_gt=torch.ones(batch_size, dtype=torch.bool, device=device),
            has_audio_tfl_gt=torch.ones(batch_size, dtype=torch.bool, device=device),
        )

        # Warmup 1 step then measure 3 steps
        step_times: list[float] = []
        for it in range(4):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(video=video, audio=audio, has_audio=has_audio, duration_sec=cfg.train.clip_duration_sec)
                loss = criterion(out, targets)["loss_total"]
            loss.backward()
            optimizer.step()
            model.step_moe_biases()
            torch.cuda.synchronize()
            if it > 0:
                step_times.append((time.perf_counter() - t0) * 1000.0)

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del video, audio, has_audio, gt_masks, targets, out, loss
        torch.cuda.empty_cache()
        return {
            "batch_size": batch_size,
            "img_size": img_size,
            "num_frames": num_frames,
            "peak_vram_gb": round(peak_gb, 2),
            "step_ms": round(sum(step_times) / len(step_times), 1),
        }

    def _measure_inference(img_size: int, num_frames: int, with_audio: bool) -> dict[str, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.eval()
        video = torch.randn(1, num_frames, 3, img_size, img_size, device=device)
        audio = (
            torch.randn(1, int(round(cfg.backbone.sample_rate * cfg.train.clip_duration_sec)), device=device)
            if with_audio
            else None
        )
        has_audio = torch.tensor([with_audio], dtype=torch.bool, device=device)

        # Warmup (triggers 0ms eval LoRA weight merge)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(3):
                _ = model(video=video, audio=audio, has_audio=has_audio, duration_sec=cfg.train.clip_duration_sec)
        torch.cuda.synchronize()

        times_ms: list[float] = []
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(15):
                t0 = time.perf_counter()
                _ = model(video=video, audio=audio, has_audio=has_audio, duration_sec=cfg.train.clip_duration_sec)
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        return {
            "img_size": img_size,
            "num_frames": num_frames,
            "with_audio": with_audio,
            "latency_ms_per_clip": round(sum(times_ms) / len(times_ms), 2),
            "peak_vram_gb": round(peak_gb, 2),
        }

    stage1_prof = _measure_train_step(batch_size=4, img_size=384, num_frames=16)
    stage2_prof = _measure_train_step(batch_size=2, img_size=448, num_frames=16)
    infer_av = _measure_inference(img_size=384, num_frames=16, with_audio=True)
    infer_silent = _measure_inference(img_size=384, num_frames=16, with_audio=False)

    report = {
        "gpu": gpu_name,
        "gpu_total_vram_gb": total_vram_gb,
        "visual_backbone": cfg.backbone.visual_name,
        "audio_backbone": cfg.backbone.audio_name,
        "grad_checkpointing": cfg.backbone.grad_checkpointing,
        "parameters": param_summary,
        "module_breakdown": module_breakdown,
        "train_stage1_bf16": stage1_prof,
        "train_stage2_bf16": stage2_prof,
        "inference_bf16_av": infer_av,
        "inference_bf16_silent": infer_silent,
    }

    out_path = Path("paper/figures/gpu_profile.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

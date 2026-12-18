# External SOTA Visual-Only Baselines (Block A — Off-the-Shelf)

> **Branch:** `exp/external-sota-baselines`  
> **Scope:** Visual-only detection of AI facial manipulations inside real camera-captured videos (`HoSTBench` locked `full.json`, `core` scope: `14` panels, `26` generators, `3,320` visual recordings + `150` genuine controls).

## 1. Block A Model Table (Off-the-Shelf Pretrained Checkpoints)

All Block A baselines are evaluated strictly in muted visual-only mode (`audio = false`, `protocol = "host-video-v1"`) using a unified single-pass native-resolution PyAV decoder and two-pass YuNet face/mouth tracker (`src/host_forensics/benchmark/external.py`). Each model is calibrated identically on the same `150` locked genuine controls (`50` normalization + `100` calibration at ~5% reference FAR) alongside its native `logit = 0` (`P(fake) = 0.5`) threshold.

| # | HoSTBench ID | Model | Venue | Paradigm / Family | Backbone | Granularity | Training Exposure (vs. 14 `core` Panels) | Verified Checkpoint Source |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `gend-dinov3` | **GenD (DINOv3-L)** | WACV 2026 | Foundation PEFT (LN-tuning + hyperspherical metric) | `DINOv3-ViT-L/16` *(same backbone as HoST v6.5)* | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `yermandy/GenD_DINOv3_L` |
| 2 | `gend-clip` | **GenD (CLIP-L/14)** | WACV 2026 | Foundation PEFT (LN-tuning + hyperspherical metric) | `CLIP-ViT-L/14` | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `yermandy/GenD_CLIP_L_14` |
| 3 | `gend-pe` | **GenD (PE-Core-L)** | WACV 2026 | Foundation PEFT (LN-tuning + hyperspherical metric) | `PE-Core-L/14-336` | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `yermandy/GenD_PE_L` |
| 4 | `vlaforge` | **VLAForge** | CVPR 2026 | VLM Semantics (`ForgePerceiver` + ID-aware prompts) | `CLIP-ViT-L/14` | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `ADPer/verity-weights` (`vlaforge/vlaforge.pth`) |
| 5 | `forensics-adapter` | **ForensicsAdapter** | CVPR 2025 | Foundation Adapter (blending-boundary adapter) | `CLIP-ViT-L/14` | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `ADPer/verity-weights` (`forensics_adapter/forensics_adapter.pth`) |
| 6 | `m2f2-det` | **M2F2-Det (Stage 1)** | CVPR 2025 Oral | Dual-Tower VLM Forensic Encoder | `CLIP-ViT-L/14-336` + `EffNet-B4` | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `ADPer/verity-weights` (`m2f2_det/m2f2_det_stage1.pth`) |
| 7 | `realforensics` | **RealForensics** | CVPR 2022 | Self-Supervised Spatio-Temporal Video (visual-only) | `CSN-R101` (3D CNN) | 25-frame clip → 4 s max | `LRW` SSL + `FF++ c23` (`13/14` zero-shot) | HF `ADPer/verity-weights` (`realforensics/realforensics_ff.pth`) |
| 8 | `lipforensics` | **LipForensics** | CVPR 2021 | Visual Lip-Motion Forensics | `ResNet-18 + MS-TCN` | 25-frame mouth clip → 4 s max | `LRW` lipreading + `FF++ c23` (`13/14` zero-shot) | HF `ADPer/verity-weights` (`lipforensics/lipforensics_ff.pth`) |
| 9 | `ucf` | **UCF** | ICCV 2023 | Disentanglement (common vs. specific forgery) | `Xception` | Frame (4 Hz) → 4 s max | `FF++ c23` (`13/14` zero-shot) | HF `ADPer/verity-weights` (`deepfakebench/ucf_best.pth`) |
| 10 | `commfor` | **Community Forensics** | CVPR 2025 | Diagnostic AIGI Scale Control (~4,803 generators) | `ViT-S/16-384` | Frame (4 Hz) → 4 s max | 4,803 AIGI generators (`14/14` zero-shot facial) | HF `OwensLab/commfor-model-384` |

## 2. Evaluation Contract & Aggregation Protocol

- **Face / mouth cropping:** Square face bounding box enlarged by `1.3x` around the tracked face center (matching standard FF++ / DeepfakeBench / GenD / M2F2-Det preprocessing). For `lipforensics`, `88x88` grayscale mouth crops centered on tracked mouth landmarks are used.
- **Temporal aggregation:** Frame-level detectors produce per-frame fake log-odds at `4 Hz` (`mean` within each `4 s` window, `max` across sliding `4 s / 2 s` windows), preventing short `0.4–1.2 s` localized lip-sync edits (`LAV-DF`, `Stress-25`, `AV-Deepfake1M++`) from being unfairly diluted across long clips while matching `host-video-v1`.
- **Reproducible runner:**
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=data/v5/runtime:src \
    .venv/bin/python scripts/run_external_baselines.py \
      --lock eval_results/global_v1/full.json \
      --models gend-dinov3 gend-clip gend-pe commfor ucf \
      --out-dir eval_results/global_v1/external/full \
      --cache eval_results/global_v1/external/cache
  ```

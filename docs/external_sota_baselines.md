# External SOTA Visual-Only Baselines (Block A — Off-the-Shelf)

> **Branch:** `exp/external-sota-baselines`  
> **Scope:** Visual-only detection of AI facial manipulations inside real camera-captured videos (`HoSTBench` locked `full.json`, `core` scope: `13` panels, `3,320` visual recordings + `150` genuine controls).

## 1. Block A Wave 1 Model Table (Off-the-Shelf Pretrained Checkpoints)

All Block A baselines are evaluated strictly in muted visual-only mode (`audio = false`, `protocol = "host-video-v1"`) using a unified single-pass native-resolution PyAV decoder and two-pass YuNet face/mouth tracker (`src/host_forensics/benchmark/external.py`). Each model is calibrated identically on the same `150` locked genuine controls (`50` normalization + `100` calibration at ~5% reference FAR) alongside its native `logit = 0` (`P(fake) = 0.5`) threshold.

| # | HoSTBench ID | Model | Venue | Paradigm / Family | Backbone | Granularity | Training Exposure (vs. 13 `core` Panels) | Verified Checkpoint Source |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `gend-dinov3` | **GenD (DINOv3-L)** | WACV 2026 | Foundation PEFT (LN-tuning + hyperspherical metric) | `DINOv3-ViT-L/16` *(same backbone as HoST v6.5/v6.6)* | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `yermandy/GenD_DINOv3_L` |
| 2 | `gend-clip` | **GenD (CLIP-L/14)** | WACV 2026 | Foundation PEFT (LN-tuning + hyperspherical metric) | `CLIP-ViT-L/14` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `yermandy/GenD_CLIP_L_14` |
| 3 | `gend-pe` | **GenD (PE-Core-L)** | WACV 2026 | Foundation PEFT (LN-tuning + hyperspherical metric) | `PE-Core-L/14-336` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `yermandy/GenD_PE_L` |
| 4 | `vlaforge` | **VLAForge** | CVPR 2026 | VLM Semantics (`ForgePerceiver` + ID-aware prompts) | `CLIP-ViT-L/14` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`vlaforge/vlaforge.pth`) |
| 5 | `forensics-adapter` | **ForensicsAdapter** | CVPR 2025 | Foundation Adapter (blending-boundary adapter) | `CLIP-ViT-L/14` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`forensics_adapter/forensics_adapter.pth`) |
| 6 | `m2f2-det` | **M2F2-Det (Stage 1)** | CVPR 2025 Oral | Dual-Tower VLM Forensic Encoder | `CLIP-ViT-L/14-336` + `EffNet-B4` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`m2f2_det/m2f2_det_stage1.pth`) |
| 7 | `realforensics` | **RealForensics** | CVPR 2022 | Self-Supervised Spatio-Temporal Video (visual-only) | `CSN-R101` (3D CNN) | 25-frame clip → 4 s max | `LRW` SSL + `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`realforensics/realforensics_ff.pth`) |
| 8 | `lipforensics` | **LipForensics** | CVPR 2021 | Visual Lip-Motion Forensics | `ResNet-18 + MS-TCN` | 25-frame mouth clip → 4 s max | `LRW` lipreading + `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`lipforensics/lipforensics_ff.pth`) |
| 9 | `ucf` | **UCF** | ICCV 2023 | Disentanglement (common vs. specific forgery) | `Xception` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`deepfakebench/ucf_best.pth`) |
| 10 | `commfor` | **Community Forensics** | CVPR 2025 | Diagnostic AIGI Scale Control (~4,803 generators) | `ViT-S/16-384` | Frame (4 Hz) → 4 s max | 4,803 AIGI generators (`13/13` zero-shot facial) | HF `OwensLab/commfor-model-384` |

## 2. Block A Wave 2 Model Table (Additional Off-the-Shelf Pretrained Checkpoints)

| # | HoSTBench ID | Model | Venue | Paradigm / Family | Backbone | Granularity | Training Exposure (vs. 13 `core` Panels) | Verified Checkpoint Source |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 11 | `fsvfm-vitl` | **FS-VFM (ViT-L)** | CVPR 2025 | Self-Supervised Face Foundation Model (VF2 600e) | `ViT-L/16` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `Wolowolo/fsfm-3c` (`FS-VFM_extensions/.../ViT-L_VF2_600e`) |
| 12 | `fsfm-vitb` | **FSFM-3C (ViT-B)** | CVPR 2025 | Self-Supervised Face Foundation Model | `ViT-B/16` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `Wolowolo/fsfm-3c` (`FF++_DF_c23_32frames`) |
| 13 | `prodet` | **ProDet** | NeurIPS 2024 | Pseudo-Fake Blending & Feature Drift | `EffNet-B4 + FeatAttn` | Frame (4 Hz) → 4 s max | `FF++ c23` + pseudo-blends (`12/13` zero-shot) | Official `beautyremain/ProDet` (`ProDet_best.pth`) |
| 14 | `laa-net` | **LAA-Net (SBI)** | CVPR 2024 | Localized Artifact Attention + E-FPN | `PoseEffNet-B4 + E-FPN` | Frame (4 Hz) → 4 s max | `FF++` real faces only via SBI (`13/13` zero-shot) | Official `10Ring/LAA-Net` (`8SBI_..._model_best.pth`) |
| 15 | `sbi` | **SBI** | CVPR 2022 | Self-Blended Images (Real-Only Training) | `EffNet-B4` | Frame (4 Hz) → 4 s max | `FF++ c23` real faces only (`13/13` zero-shot) | Official `mapooon/SelfBlendedImages` (`FFc23.tar`) |
| 16 | `m2tr` | **M2TR** | ICMR 2022 | Multi-Modal Multi-Scale Transformer + FreqBlock | `EffNet-B4 + M2TR` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`m2tr/m2tr_ff_c23.pth`) |
| 17 | `recce` | **RECCE** | CVPR 2022 | Reconstruction-Classification Learning | `Xception + Decoder` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`deepfakebench/recce_best.pth`) |
| 18 | `srm` | **SRM** | CVPR 2021 | High-Frequency Noise Residual Dual-Stream | `Dual-Xception + CMA` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`deepfakebench/srm_best.pth`) |
| 19 | `spsl` | **SPSL** | CVPR 2021 | Spatial-Phase Shallow Frequency Learning | `Xception (4ch Phase)` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`deepfakebench/spsl_best.pth`) |
| 20 | `xception` | **Xception** | ICCV 2019 | Canonical CNN Forgery Baseline | `Xception` | Frame (4 Hz) → 4 s max | `FF++ c23` (`12/13` zero-shot) | HF `ADPer/verity-weights` (`deepfakebench/xception_best.pth`) |
| 21 | `pwtf-dvd` | **PwTF-DVD** | ICCV 2025 | Pixel-wise Temporal Frequency 1D-FFT Video | `I3D-R50 + APN-FFT` | 32-frame clip → 4 s max | `FF++ c23` (`12/13` zero-shot) | Official `rama0126/PwTF-DVD` (`pwtf_dvd.pth`) |

## 3. Evaluation Contract & Aggregation Protocol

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

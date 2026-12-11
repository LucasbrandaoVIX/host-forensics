# HoST-MoE: Host-Differential Spatio-Temporal Mixture of Experts for AI-Manipulated Video Forensics

**HoST-MoE** is a unified, parameter-efficient, open-source PyTorch framework for **detecting, attributing, and localizing AI manipulations inside real camera-captured videos**—spanning facial identity swaps, portrait reenactment, lip-sync dubbing, localized diffusion video editing, object removal/inpainting, and sparse audio-visual splices.

Unlike whole-video synthetic T2V detectors, **HoST-MoE** exploits the foundational invariant of *manipulated real video*: **every forged video retains unmanipulated host context** (peripheral background patches, authentic temporal segments, or unmodified audio/kinematics) carrying the true camera ISP noiseprint, codec quantization history, and natural scene dynamics.

---

## Architectural Highlights

1. **Motion-Noise Forensic Residual Stem (`MN-Stem`)**: Combines dynamically constrained zero-DC `5x5` Bayar convolutions, Spatial Rich Model (SRM) high-pass filters, and a fast `1/4`-resolution local correlation cost-volume optical-flow residual (`<2 ms`), directly solving the `0.135 mIoU` Object-Removal blind spot of semantic ViT/MLLM localizers.
2. **Orthogonal SVD-LoRA + Auxiliary-Loss-Free Tri-Pool MoE (`Tri-STMoE`)**: Adapts frozen `DINOv3-ViT-L/16` in the orthogonal complement of its principal singular subspace (`Effort`-style) while routing tokens across **Spatial (`Pool S`)**, **Temporal-RoPE (`Pool T`)**, and **Forensic-Residual (`Pool R`)** experts using DeepSeek-V3 / MoSTE **auxiliary-loss-free bias balancing**.
3. **Self-Referential Host-Prototype Differential Conditioning (`SHDC`)**: Estimates per-clip unmanipulated host feature moments $(\mu_{\text{host}}, \sigma_{\text{host}})$ from soft authenticity anchor tokens, canceling global H.264/H.265 transcoding and neural-restoration shifts to eliminate **cross-domain score polarization** (`Cross-AUC` & `MID-FFD`).
4. **Modality-Decoupled Native Readouts (`MDNR`) & Kinematic-Prosodic Verifier (`KP-Verify`)**: Separates visual (`D_v`) and audio (`D_a`) multi-scale temporal pyramids to prevent cross-track false-alarm bleed (`AV-FABLE`), while gracefully falling back to a learned **Silent-Prior** token on silent benchmarks (`has_audio=False`).
5. **Hardware-Saturated Single- & Multi-GPU Execution**: Batched parallel Tensor-Core MoE pools (`einsum` + grouped FlashAttention-2 SDPA), `32x` lower-FLOP factored SVD-LoRA training with **zero-overhead (`0 ms`) `.eval()` weight merging**, CUDA-accelerated one-time SVD initialization, `BF16` inference autocast (`torch.inference_mode`), activation checkpointing, fused CUDA `AdamW`, `torch.compile`, and native **`torchrun` Multi-GPU `DDP`** (`no_sync()` gradient accumulation + cross-rank router bias synchronization). Measured directly on a single RTX 5090 (`641.1M` total, **`21.3M` [`3.32%`] trainable**, **`18.87 GB`** Stage-1 peak `BF16` VRAM at `384x384`, `T=16`, `B=4`; **`13.84 GB`** Stage-2 at `448x448`, `B=2`; **`240–318 ms/clip`** inference).

---

## Research & Documentation

- **Compiled Camera-Ready Research Manuscript (PDF):** [`paper/main.pdf`](paper/main.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex), BibTeX: [`paper/references.bib`](paper/references.bib))
- **Literature Survey & 8-Family Mitigation Matrix (2018–2026):** [`docs/literature_review_and_mitigation_matrix.md`](docs/literature_review_and_mitigation_matrix.md)
- **Complete Mathematical & Architectural Specification:** [`docs/mathematical_and_architectural_spec.md`](docs/mathematical_and_architectural_spec.md)
- **Full Empirical Verification & RTX 5090 Benchmark Results:** [`docs/empirical_verification_results.md`](docs/empirical_verification_results.md) (raw JSONs: [`paper/figures/ffpp_sota_v2_results.json`](paper/figures/ffpp_sota_v2_results.json), [`paper/figures/lavdf_av_results.json`](paper/figures/lavdf_av_results.json), [`paper/figures/gpu_profile.json`](paper/figures/gpu_profile.json), [`paper/figures/poc_results.json`](paper/figures/poc_results.json))

### Key Verified RTX 5090 Results (`DINOv3-ViT-L/16`, `CLIP-ViT-L/14`, `WavLM-Large` & `Diff-SBV / Vocos-SBV`)
- **Official LAV-DF Paired Audio-Visual Track 3 (`RR/FR/RF/FF`, zero speaker overlap):** **`99.21%` AUROC (`3.00%` EER)**, **`94.62%` 4-way attribution**, **`2.5%` visual cross-track bleed**, **`97.86%` `HQ↔Degraded` Cross-AUC ($W_1 = 0.99\%$)**, and **`88.02%` native `AV-mAP@[0.30:0.70]`** (`+4.12` pts `V-mAP` from `KP-Verify`).
- **Zero-Shot Stress Test on 14 Modern Unseen DF40 Generators (`600` clips) & Full 6-Generator TalkingHeadBench (`720` clips):** **`92.27%` mean 14-gen DF40 AUROC at `2.50%` FAR** (`99.75%` commercial `HeyGen`, `98.19%` `FSGAN`, `97.62%` `InSwapper` fusion at `0.0%` FAR, `96.38%` `BlendFace`, `95.12%` `SadTalker`) and **`81.55%` mean 6-gen TalkingHeadBench AUROC at `3.33%` FAR** (`LivePortrait 82.63%`, `Hallo2 82.08%`, `Hallo 81.95%`).
- **Zero-Shot 2025 Frontier Manipulation Stress Test (`ByteDance/LatentSync-1.6` 512px + `SWivid/F5-TTS` flow-matching, `100` clips):** **`92.48%` Audio-Track AUROC** on unseen 2025 `F5-TTS` (`+6.32` pts from `KP-Verify`, `0.0%` audio bleed), **`90.08%` AUROC** on full-clip 512px `LatentSync-1.6` (`5×` lower YouTube OOD FAR via `Diff-SBV`: `40% → 8%`, `0%` fusion), and **`43.45%` zero-shot 2025 `AV-mAP`** (`3.4×` jump via `Diff-SBV + Vocos-SBV`).
- **Full-Scale FF++ c23 → 5 Zero-Shot Benchmarks (`2,880` train clips, `2.0x` GPU MTCNN framing, single frozen conformal threshold):** **`97.23%` FF++ AUROC / `90.12%` Cross-AUC** on Meta `DINOv3-ViT-L/16` (`48.82–48.99%` manipulated-only mask `mIoU`, `2.02%` pristine FP), **`80.25%` AUROC (`+10.06` pts over Effort-DINOv3) / `40.48%` zero-shot mask `mIoU`** on unseen `FaceShifter`, and **`73.92%` 5-bench pooled MID-Acc** (`#1` overall).
- **Interactive Forensic Web Explorer:** [`demo/server.py`](demo/server.py) + [`demo/build_examples.py`](demo/build_examples.py) (40 Real × Manipulated pairs across 8 benchmarks + live GPU `.mp4` upload inference).

---

## Repository Structure

```text
host-forensics/
├── configs/
│   ├── rtx5090_unified_train.yaml   # Full DINOv3-L + WavLM BF16 config for 1x-8x RTX 5090 / H100
│   ├── hf_real_pilot.yaml           # Open-weights DINO-ViT-S/16 + WavLM-Base+ real-media pilot config
│   └── smoke_cpu_or_ci.yaml         # Compact offline-safe config for instant CI & smoke tests
├── docs/
│   ├── literature_review_and_mitigation_matrix.md  # 2018-2026 survey & 8-family mitigation matrix
│   ├── mathematical_and_architectural_spec.md      # Full equations, Proposition 1 proof & VRAM table
│   └── empirical_verification_results.md           # Executed PoC + real-HF foundation pilot results
├── paper/
│   ├── main.tex                     # Two-column CVPR/NeurIPS research manuscript (TikZ + PGFPlots)
│   ├── references.bib               # Verified 2012-2026 forensic bibliography
│   ├── main.pdf                     # Compiled camera-ready research PDF
│   ├── tables/real_hf_pilot_table.tex              # Auto-generated 5-variant real-media benchmark table
│   └── figures/                     # poc_results.json & real_hf_pilot_results.json
├── scripts/
│   ├── prepare_manifests.py         # Multi-benchmark FFmpeg video/audio/mask -> .pt + .jsonl builder
│   ├── evaluate_benchmarks.py       # Zero-shot Cross-AUC, MID-FFD, AV-mAP, J&F & LaTeX table exporter
│   ├── run_poc_experiments.py       # Reproducible CPU empirical verification of SHDC, MoE & MN-Stem
│   ├── run_real_hf_pilot.py         # End-to-end real HF foundation-backbone pilot & 5-variant ablation
│   ├── run_rtx5090_suite.sh         # Turnkey 1x/Nx-GPU Stage-1/Stage-2 training, eval & ablation runner
│   └── cloud_gpu_bootstrap.sh       # One-command RunPod / Lambda / Vast.ai / bare-metal GPU bootstrapper
├── src/host_forensics/
│   ├── config.py                    # Typed dataclasses & YAML serialization
│   ├── cli.py                       # `host-detect` CLI (info, smoke-train, train, infer, dump-config)
│   ├── models/
│   │   ├── mn_stem.py               # Bayar zero-DC conv, SRM bank, Local Cost-Volume Motion Residual
│   │   ├── backbones.py             # OrthogonalSVDLinear (factored train + 0ms eval merge), DINOv3 & WavLM
│   │   ├── tri_stmoe.py             # Batched Spatial/Temporal-RoPE/Residual expert pools + BiasBalancedTopKRouter
│   │   ├── shdc.py                  # SelfReferentialHostConditioning (median-gated, affine-invariant)
│   │   ├── heads.py                 # KP-Verify (Silent-Prior), Multi-Scale Temporal Pyramid, Tubelet Mask Head
│   │   └── host_model.py            # HoSTForensicsModel & PristineQuantileCalibrator
│   ├── losses/
│   │   └── forensic_losses.py       # Heterogeneous multi-task loss (BCE, Polarization, MIL Anchor, DIoU, Mask)
│   ├── metrics/
│   │   └── evaluation.py            # AUROC, EER, Polarization Cross-AUC, MID-FFD, Native AV-mAP, Spatial J&F
│   ├── data/
│   │   ├── video_io.py              # FFmpeg/FFprobe raw .mp4/.mkv/.webm video, 16kHz audio & mask decoding
│   │   ├── transforms.py            # Compound codec degradation & symmetric VAE/restoration laundering
│   │   └── datasets.py              # Unified JSONL Manifest Dataset & pinned/prefetched/DDP DataLoader builder
│   └── engine/
│       └── trainer.py               # Two-stage BF16 DDP/single-GPU trainer, fused AdamW & pristine calibration
└── tests/
    ├── test_modules_and_shapes.py   # Invariant, gradient, LoRA eval-merge & batched MoE verification tests
    ├── test_losses_and_metrics.py   # Multi-task loss, calibrator, and 2026 forensic metric tests
    └── test_video_io_and_scripts.py # End-to-end FFmpeg .mp4 -> manifest -> 2-stage train -> eval -> LaTeX test
```

---

## Quickstart

### 1. Environment Installation

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
# With HuggingFace Hub access for pretrained foundation backbones & datasets:
uv pip install --python .venv/bin/python -e ".[hub,dev]" huggingface_hub
```

### 2. Run Unit Tests, Mechanism PoC & Real HuggingFace Foundation Pilot

```bash
.venv/bin/pytest -v
.venv/bin/host-detect smoke-train --epochs 2
.venv/bin/python scripts/run_poc_experiments.py

# End-to-end pretrained DINO-ViT-S/16 + WavLM-Base+ pilot & 5-variant ablation on real HF video/audio:
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/run_real_hf_pilot.py
```

### 3. Prepare Raw Video Benchmarks & Run Single- or Multi-GPU Training Suite

```bash
# One-command Cloud GPU (RunPod / Lambda / Vast.ai / bare-metal RTX 5090 & H100) bootstrapper:
HF_TOKEN=hf_xxx DATA_ROOT=/workspace/forensics bash scripts/cloud_gpu_bootstrap.sh

# Or convert a raw benchmark folder manually (generic, df40, manivid, av_deepfake1m, av_fable) into .pt + .jsonl
.venv/bin/python scripts/prepare_manifests.py \
  --dataset-type manivid \
  --input-root /data/forensics/raw/ManiVid-38K \
  --output-manifest /data/forensics/manifests/manivid_train.jsonl \
  --tensor-dir /data/forensics/tensors/manivid \
  --workers 8

# Single RTX 5090 (with optional torch.compile kernel fusion):
DATA_ROOT=/data/forensics USE_COMPILE=1 bash scripts/run_rtx5090_suite.sh

# Multi-GPU (e.g., 4x RTX 5090 / H100 via native torchrun DDP + no_sync grad accumulation):
DATA_ROOT=/data/forensics NPROC_PER_NODE=4 USE_COMPILE=1 bash scripts/run_rtx5090_suite.sh
```

### 4. Structured Zero-Shot Inference (Direct `.mp4` or `.pt`, Audio-Visual or Silent)

```bash
# Direct BF16 inference on any raw .mp4/.mkv/.webm video (0ms merged LoRA + FlashAttention-2)
.venv/bin/host-detect infer \
  --config configs/rtx5090_unified_train.yaml \
  --checkpoint checkpoints/rtx5090_main/host_moe_calibrated.pt \
  --video suspicious_clip.mp4 \
  --compile

# Force visual-only Silent-Prior fallback
.venv/bin/host-detect infer \
  --config configs/rtx5090_unified_train.yaml \
  --checkpoint checkpoints/rtx5090_main/host_moe_calibrated.pt \
  --video silent_clip.mp4 \
  --silent
```

---

## License

Released under the **Apache-2.0 License** for open reproducible research in multimedia forensics.

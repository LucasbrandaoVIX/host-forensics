<div align="center">

# HostForensics

### HoST-MoE: Host-Differential Spatio-Temporal Mixture of Experts for AI-Manipulated Video Forensics

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x_BF16-EE4C2C.svg?logo=pytorch&logoColor=white)](pyproject.toml)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Hardware](https://img.shields.io/badge/Verified-RTX_5090_32GB-76B900.svg?logo=nvidia&logoColor=white)](docs/empirical_verification_results.md)

**One unified open-source model that detects, attributes, and localizes AI manipulations inside real camera-captured videos — in `240–318 ms/clip`.**

[Paper PDF](paper/main.pdf) • [Architecture](#-how-it-works) • [HoST v5.1](#-host-v51) • [Global Benchmark v1](#-global-benchmark-suite-v1-hostbench) • [Results by Difficulty](#-verified-rtx-5090-results) • [Quickstart](#-quickstart)

</div>

---

## 🎯 What Problem Does HoST-MoE Solve?

Modern video deepfakes rarely generate an entire video from scratch — instead, they **surgically edit a real camera-captured video** (swapping a face, re-animating a portrait, dubbing 1 second of lips with latent diffusion, cloning a phrase with flow-matching TTS, or erasing an object).

**HoST-MoE** exploits the defining invariant of manipulated real video:

> **Every manipulated real video preserves untouched *host context*** (authentic background patches, unedited frames, or unmodified audio/head kinematics) carrying the true camera sensor noiseprint and codec history.

Instead of asking *"does this pixel look fake in isolation?"*, HoST-MoE compares every spatio-temporal patch against the video's own **authentic Host Prototype** — returning **four forensic outputs in a single forward pass**:

| Output | What It Gives You |
| :--- | :--- |
| **1. Calibrated Verdict** | Single-threshold probability calibrated for a fixed `≤ 5%` False-Alarm Rate (FAR) |
| **2. 4-Way Attribution** | `clean` · `visual_only` · `audio_only` · `both_track` (zero cross-track bleed) |
| **3. Dense Pixel Mask** | Frame-by-frame spatial heatmap pinpointing the exact manipulated region |
| **4. Exact Timestamps** | Native visual & audio manipulation intervals `[start_sec, end_sec]` |

---

## 🧠 How It Works

```mermaid
flowchart LR
    V["Real + Edited Video<br/>(T × 3 × H × W)"] --> MN["MN-Stem<br/>Zero-DC Bayar + SRM +<br/>1/4-Res Motion Residual"]
    V --> VIT["Frozen Foundation ViT<br/>(CLIP / DINOv3 / SigLIP)<br/>+ Orthogonal SVD-LoRA"]
    MN --> MOE["Tri-STMoE Adapter<br/>Pool S (Spatial)<br/>Pool T (Temporal-RoPE)<br/>Pool R (MN-Residual)"]
    VIT --> MOE
    MOE --> VSHDC["Visual SHDC<br/>Host-Prototype Differential<br/>(Affine Codec-Invariant)"]

    A["Audio 16kHz<br/>(or Silent-Prior)"] --> WAV["Frozen WavLM-Large<br/>Detail + Interface Gate"]
    WAV --> ASHDC["Audio SHDC<br/>Pristine Segment Norm"]

    VSHDC --> KP["KP-Verify<br/>Head Velocity ↔ Prosody"]
    ASHDC --> KP

    VSHDC --> MASK["Tubelet Mask Head<br/>Dense Pixel Masks"]
    VSHDC --> VPYR["Visual Pyramid<br/>Visual Score + [t0, t1]"]
    KP --> VPYR
    ASHDC --> APYR["Audio Pyramid<br/>Audio Score + [t0, t1]"]
    VPYR --> CAL["Conformal Calibrator<br/>5% FAR + 4-Way Attribution"]
    APYR --> CAL
```

### Five Core Building Blocks

| Module | Purpose | Why It Matters |
| :--- | :--- | :--- |
| **`MN-Stem`** | Zero-DC Bayar/SRM noise filters + fast `1/4`-res cost-volume motion residual | Catches invisible sensor-noise drops & object removal where semantic ViTs/MLLMs fail (`100%` patch PoC vs `45.7%` RGB) |
| **`Ortho SVD-LoRA` + `Tri-STMoE`** | Orthogonal subspace adaptation + 3 specialized expert pools (`Spatial`, `Temporal-RoPE`, `Residual`) with **loss-free bias routing** | Eliminates swap-vs-reenactment interference using only **`3.3%` trainable parameters** (`~21M` of `641M`) |
| **`SHDC`** | Estimates each clip's unmanipulated host $(\mu_{\text{host}}, \sigma_{\text{host}})$ and computes relative Z-residuals | Mathematically cancels global codec/restoration shifts — cuts cross-domain polarization $W_1$ below **`1%`** |
| **`MDNR` + `KP-Verify`** | Decoupled visual & audio pyramids + directional head-kinematics vs. voice-prosody verifier (with `Silent-Prior` fallback) | Slashes cross-track bleed to **`2.5–3.5%`** (vs `12–15%` early fusion) and boosts unseen 2025 `F5-TTS` by **`+6.3` pts** |
| **`Diff-SBV` + `Vocos-SBV`** | Self-blended training forgeries via frozen `SD-VAE` (`256/512px`) & `Vocos` mel-vocoder on **real training clips only** | Bridges 2024–2026 diffusion/flow-matching generators **100% zero-shot** (`5×` lower YouTube FAR, `3.4×` higher 2025 `AV-mAP`) |

---

## 📊 Verified RTX 5090 Results

All numbers below were measured directly on a single **NVIDIA RTX 5090 (32 GB, BF16)** under **frozen validation-calibrated thresholds** (zero test-time tuning).

> **Badges:** 🟢 **In-Domain** = trained on that dataset's official train split (tested on disjoint unseen identities/speakers) · 🔵 **Zero-Shot** = generator and/or dataset **never seen during training**.

### Tier 1 — Standard Benchmarks (🟢 In-Domain, Unseen Speakers/Identities)

| Benchmark | HoST-MoE Variant | AUROC ↑ | EER / FAR ↓ | Localization | Baseline / Ablation |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`LAV-DF` Official (HQ)** | Track 3 AV-XL (`CLIP-336`, `8k` clips) | **`99.98%`** | **`0.50%` EER · `3.0%` FAR** | `99.12%` MID-Acc (`FR 99.9% / RF 100% / FF 100%`) | AV `v2`: `99.21%` / **`94.62%` 4-Way Attr** · AV `v1`: **`88.02%` AV-mAP** |
| **`LAV-DF` Degraded + `HQ↔Deg`** | Track 3 AV-XL (`CLIP-336`, `8k` clips) | **`99.66%`** | **`1.08%` EER** (`98.38%` X-AUC) | `97.75%` MID-Acc | AV `v2`: **`0.99%` $W_1$** / `83.8%` AV-mAP |
| **`FF++ c23 Test`** | `DINOv3-L/16` (`Dual-Host-Norm + SBV`) | **`97.23%`** | **`3.33%` FAR** (`92.5%` MID-Acc) | **`48.82%` mIoU** (`2.02%` FP) | `Effort-DINOv3`: `94.46%` AUC (no mask) |
| **`FF++ c23 Test`** | `CLIP-L/14` (`Dual-Host-Norm + SBV`) | **`96.15%`** | **`3.33%` FAR** (`1.95%` Strict FP) | **`48.99%` mIoU** (`32.8%` Strict J&F) | `Effort-CLIP`: `93.52%` AUC (`9.17%` FAR) |

### Tier 2 — Unseen External & 14 Modern `DF40` Generators (🔵 100% Zero-Shot)

| Benchmark / Generator | Best HoST-MoE | AUROC ↑ | Real FAR ↓ | Key Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **`DF40-14` Mean (14 modern unseen generators, 600 clips)** | `CLIP-L/14 v3 (Diff-SBV)` | **`92.27%`** | **`2.50%`** | `v2` was `91.34%` at `5.0%` FAR → **FAR cut in half** |
| ↳ `HeyGen` (Commercial) · `InSwapper` · `UniFace` | `SigLIP-384 XL` / `CLIP v3` | **`100.0%` / `99.88%` / `99.25%`** | `2.5%`–`5.0%` | `CLIP v3`: `HeyGen 99.75%`, `FSGAN 98.19%`, `FaceDancer 97.34%` |
| ↳ `BlendFace` · `SimSwap` · `SadTalker` · `MobileSwap` | `SigLIP-384 XL` / `CLIP v3` | **`98.31%` / `98.31%` / `97.53%` / `97.69%`** | `2.5%`–`5.0%` | `+5.3` to `+11.8` pts jump from `Diff-SBV` + `384px` |
| **`FaceShifter`** (Unseen high-fidelity swap) | `DINOv3-L/16 v2` | **`80.25%`** | `3.33%` | **`+10.06` pts** over `Effort-DINOv3` (`70.19%`); **`40.48%` zero-shot mIoU** |
| **`Celeb-DF-v2`** / **`Google DFD`** | `DINOv3 v2` / `CLIP Strict` | **`82.14%`** / **`77.44%`** | `13.3%` / **`3.33%`** | `#1` 5-bench pooled `MID-Acc` (**`73.92%`**) |

### Tier 3 & Tier 4 — 2024–2026 Diffusion Portraits & 2025 Frontier Stress Test (🔵 100% Zero-Shot)

Tested on all 6 portrait-diffusion families of `TalkingHeadBench` (`720` clips) and our open-source 2025 benchmark combining **`ByteDance/LatentSync-1.6` (512px latent diffusion lip-sync)** + **`SWivid/F5-TTS` (2025 flow-matching voice cloning)** (`100` clips):

| Frontier Benchmark (2024–2025) | Before (`v2` / `AV v1`) | After (`v3 Diff-SBV` / `AV v2`) | Gain |
| :--- | :---: | :---: | :--- |
| **`SWivid/F5-TTS` 2025 (`RF` & Joint `FF` with `LS1.6`)** | `87.12%` / `88.00%` (`AV v1`) | **`98.88%` / `98.88%`** (`AV-XL 336px`) | **`+11.8` / `+10.9` pts** (`A-IoU 77.8%`, `F1 78.7%`, `FAR 8%`) |
| **`ByteDance/LatentSync-1.6` 512px (Full-Clip Visual)** | `85.68%` AUC (`24%` EER) | **`90.08%` AUC (`16%` EER)** | **`+4.40` pts AUROC** |
| ↳ **YouTube Interview OOD Real FAR** | `40.0%` (`CLIP v2`) | **`8.0%`** (`CLIP v3`) / **`0.0%`** (`Fusion`) | **`5×` reduction in OOD false alarms** |
| **`TalkingHeadBench` Full 6-Gen (720 clips)** | `78.99%` (`4.17%` FAR) | **`81.55%` (`3.33%` FAR)** | `LivePortrait 82.6%` · `Hallo2 82.1%` · `Hallo 82.0%` |
| **Tier 4 · `AniPortrait-Audio` / Localized `LS1.6` (~1.1s)** | `64.29%` / `69.12%` | **`69.19%` / `71.44%`** | **`+4.90` pts** / **`+2.32` pts** |
| **Tier 4 · 2025 Temporal Localization (`AV-mAP` ~1.1s)** | `12.80%` (`V: 0.26%` · `A: 25.4%`) | **`43.45%` (`V: 23.7%` · `A: 63.3%`)** | **`3.4×` jump (`+30.65` pts)** via `Diff-SBV + Vocos-SBV` |

<details>
<summary><b>📄 Raw Result JSONs, LaTeX Tables & Hardware Profile</b></summary>

- **Compiled Paper:** [`paper/main.pdf`](paper/main.pdf) · **Source:** [`paper/main.tex`](paper/main.tex)
- **Full Empirical Verification Log:** [`docs/empirical_verification_results.md`](docs/empirical_verification_results.md)
- **Mathematical Spec & Proof of Proposition 1:** [`docs/mathematical_and_architectural_spec.md`](docs/mathematical_and_architectural_spec.md)
- **Raw JSONs:** [`ffpp_sota_v2_results.json`](paper/figures/ffpp_sota_v2_results.json) · [`ffpp_dinov3_results.json`](paper/figures/ffpp_dinov3_results.json) · [`lavdf_av_results.json`](paper/figures/lavdf_av_results.json) · [`df40_zeroshot_results.json`](paper/figures/df40_zeroshot_results.json) · [`thb_full_6gen_results.json`](paper/figures/thb_full_6gen_results.json) · [`stress_2025_results.json`](paper/figures/stress_2025_results.json) · [`v3_diff_sbv_results.json`](paper/figures/v3_diff_sbv_results.json)
- **GPU Footprint (RTX 5090 BF16):** `641.1M` total (`21.3M` [`3.32%`] trainable), `18.87 GB` Stage-1 peak VRAM (`384²`, `T=16`, `B=4`), **`240–318 ms/clip`** inference (`50–67×` faster than 7B MLLM+SAM2 localizers).

</details>

---

## 🖥️ Interactive Forensic Web Demo

Inspect **40 Real × Manipulated pairs (80 clips)** side by side across **8 benchmarks** (including `DF40` commercial avatars, `TalkingHeadBench` diffusion portraits, `LAV-DF`, and **2025 `LatentSync-1.6 + F5-TTS` with real sound**), view frame-by-frame `MN-Stem` / `SHDC` / pixel masks, or upload any `.mp4` for live RTX 5090 inference:

```bash
.venv/bin/python demo/build_examples.py
.venv/bin/python demo/server.py --port 7860
# Open http://localhost:7860
```

---

## 🧪 HoST v5.1

**HoST v5.1** is the v5 audiovisual architecture focused on detecting localized AI manipulations in recorded real footage (face swaps, lip/expression edits, and synthetic or converted speech) while preserving untouched host context.

### What Changed in v5.1

- **Frozen 4-layer foundation encoders:** Extracts multi-layer taps `(6, 12, 18, 24)` from frozen **DINOv3-Large** (visual context) and **WavLM-Large** (speech) with separate visual and audio detection heads and temporal localization outputs.
- **Aspect-preserving HD decoding & 20 Hz SRM mouth branch:** Replaces square `256×256` squashing with aspect-preserving decoding (long side `≤ 512 px`), native-resolution `112×112` mouth crops, 3-kernel zero-DC SRM high-pass filters, and a `20 Hz` mouth timeline to remove the `24 vs 25 fps` TalkLip duplicate-frame shortcut.
- **Anti-shortcut training & balanced temporal supervision:** Adds paired duration-matching, codec/frame-rate jitter, explicit `has_valid` masks for missing audio, and LAV-DF-only dense negative frame targets.
- **Unified verified-only calibration:** Fixes the calibration/inference mismatch identified in the [v5.1 audit](docs/v5_1_results_audit.md) by excluding unverified audio labels (`audio=-1`) from calibration and sharing a single `decide_tracks` decision path across single-video inference (`scripts/predict_v5.py`) and benchmark evaluation (`src/host_forensics/benchmark/policy.py`).

### Verified v5.1 Results & Audit Caveats

Flagship checkpoint: `checkpoints/v5_1/flagship/` (`seed=17`, `10,000` steps × `32` clips/step; `best.pt` selected at step `7,000`).

| Evaluation | Metric | Result | Notes |
| :--- | :--- | :---: | :--- |
| **Development (4 methods shared with v5.0)** | Macro visual recall @ 5% dev FAR | **`90.17%`** | vs `76.45%` in v5.0 `paired_17` (MOZAIC `96.88%`, InSwapper `91.38%`, LivePortrait `72.41%`, TalkLip `100%`; twice the clip views) |
| **Development (all 5 methods)** | Visual recall / Visual AUROC / Audio recall | **`89.28%` / `98.15%` / `100%`** | Includes LAV-DF dev (`85.71%`); cross-track visual bleed `2.27%` |
| **Global Benchmark v1 (9 panels, 2,670 entries)** | Common 5% FAR visual recall / AUROC | **`55.06%` / `73.11%`** | Native visual recall `51.18%`; worst panel FAR `55.00%` (common) / `47.50%` (native) |
| ↳ `LAV-DF` (in-domain test subset) | Visual AUROC / AV-mAP (IoU 0.30–0.70) | **`98.77%` / `89.50%`** | Native exact AV attribution `92.44%` (`92.00%` FR visual hit, `6.67%` FAR) |
| ↳ `DF40-14` / `FaceShifter` / `LipSync-A` | Common visual AUROC | **`87.60%` / `82.61%` / `80.81%`** | LipSync-A LatentSync `0.00%` FAR, `26.67%` recall at common cutoff |
| ↳ `Stress-25` (localized LatentSync + F5-TTS) | Common visual AUROC / AV-mAP | **`52.96%` / `14.91%`** | Localized LatentSync detection remains unresolved |

**Documented limitations ([full audit](docs/v5_1_results_audit.md)):**
- Cross-domain genuine false-alarm rates exceed the 5% target on several external visual panels (`51.25%` Celeb-DF v2, `55.00%` Google DFD, `13.75%` FF++/DF40/FaceShifter/THB under common calibration).
- Localized LatentSync edits (`~1 s` in `stress25`) remain near chance (`52.96%` visual AUROC).
- Matched multi-seed architectural ablations (paired vs. free gate) have not yet been run for v5.1.

### Run v5.1 Single-Video Inference

```bash
PYTHONPATH=data/v5/runtime:src HF_HUB_OFFLINE=1 .venv/bin/python scripts/predict_v5.py \
  --checkpoint checkpoints/v5_1/flagship/calibrated.pt \
  --video suspicious_clip.mp4
```

See the [v5.1 execution record](docs/v5_training.md), [v5.1 audit report](docs/v5_1_results_audit.md), and [v5 research plan](docs/v5_research_plan.md) for full details.

---

## 📏 Global Benchmark Suite v1 (HoSTBench)

Use **[HoSTBench / Global Benchmark Suite v1](docs/global_benchmark.md)** (`configs/benchmark_v1.json`, `scripts/global_benchmark.py`) for reproducible cross-version comparisons across all HoST generations (`v1`–`v5.x`).

- **Locked test inventory:** **2,670 test entries from 2,430 distinct files** across **9 benchmarks** (`ffpp_c23`, `faceshifter`, `celebdf_v2`, `google_dfd`, `df40_14`, `thb_6`, `lipsync_a`, `stress25`, `lavdf`), plus **150 independent genuine controls** (`50` normalization + `100` calibration) with verified SHA-256 file hashes.
- **Two complementary policies:** Reports both **Native** (each checkpoint's own saved calibration and inference rule) and **Common 5% FAR** (fitted identically on the same 150 genuine controls) so detection gains are separated from calibration changes.
- **Shared evaluation & inference decisions:** Single-video prediction and full benchmark scoring share the same window aggregation and decision code (`src/host_forensics/benchmark/policy.py`), with generator- and panel-balanced macro recall, worst-domain FAR tracking, 4-way AV attribution, temporal mAP, and paired bootstrap 95% confidence intervals.

```bash
# Verify a frozen benchmark lock
PYTHONPATH=data/v5/runtime:src HF_HUB_OFFLINE=1 .venv/bin/python scripts/global_benchmark.py \
  verify --lock eval_results/global_v1/full.json

# Score a checkpoint and compare runs
PYTHONPATH=data/v5/runtime:src HF_HUB_OFFLINE=1 .venv/bin/python scripts/global_benchmark.py \
  run --lock eval_results/global_v1/full.json --name v5.1 \
  --checkpoint checkpoints/v5_1/flagship/calibrated.pt \
  --cache eval_results/global_v1/cache --out eval_results/global_v1/v51.full.json

# Open the interactive HoSTBench leaderboard UI (or export a standalone HTML snapshot)
python3 scripts/hostbench.py --serve
python3 scripts/hostbench.py
```

See [docs/global_benchmark.md](docs/global_benchmark.md) for the full runbook and [docs/hostbench_icml_goal.md](docs/hostbench_icml_goal.md) for the target research scorecard. The historical experiment scripts below use earlier dataset-specific protocols and remain available for replication.

## ⚡ Quickstart

### 1. Install
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[hub,dev]" huggingface_hub
```

### 2. Verify Installation (15 Unit Tests + CPU Mechanism PoC)
```bash
.venv/bin/pytest -v
.venv/bin/python scripts/run_poc_experiments.py
```

### 3. Run Inference on Any `.mp4` Video
```bash
# Audio-Visual inference (calibrated verdict + 4-way attribution + mask + intervals)
.venv/bin/host-detect infer \
  --config configs/rtx5090_unified_train.yaml \
  --checkpoint checkpoints/rtx5090_main/host_moe_calibrated.pt \
  --video suspicious_clip.mp4

# Visual-only Silent-Prior fallback
.venv/bin/host-detect infer \
  --config configs/rtx5090_ffpp_sota.yaml \
  --checkpoint checkpoints/ffpp_sota_v2/host_moe_v2_dual_norm/host_moe_calibrated.pt \
  --video silent_clip.mp4 --silent
```

<details>
<summary><b>🔬 Reproduce All Full-Scale RTX 5090 Benchmarks & Diff-SBV / XL Training</b></summary>

```bash
# 1. FF++ c23 -> 5 Zero-Shot Benchmarks (CLIP-L/14 & Meta DINOv3-L/16)
.venv/bin/python scripts/run_ffpp_sota_benchmark.py --config configs/rtx5090_ffpp_sota.yaml
.venv/bin/python scripts/run_ffpp_sota_benchmark.py --config configs/rtx5090_ffpp_dinov3.yaml

# 2. Official LAV-DF Track 3 Audio-Visual (Full + KP-Verify ablations)
.venv/bin/python scripts/run_lavdf_av_benchmark.py

# 3. Zero-Shot DF40-14 (600 clips) & Full 6-Gen TalkingHeadBench (720 clips)
.venv/bin/python scripts/eval_df40_zero_shot.py
.venv/bin/python scripts/eval_talkingheadbench_full.py

# 4. 2025 Frontier Stress-Test (ByteDance/LatentSync-1.6 + SWivid/F5-TTS)
python scripts/generate_2025_stress_benchmark.py --n-speakers 25
.venv/bin/python scripts/eval_2025_stress_benchmark.py

# 5. Diff-SBV (SD-VAE) + Vocos-SBV v3 & Flagship XL (SigLIP-SO400M-384 / AV CLIP-336)
python scripts/prepare_diff_sbv_data.py
.venv/bin/python scripts/train_diff_sbv_v3.py --mode visual-clip
.venv/bin/python scripts/eval_v3_all_tiers.py
```

</details>

<details>
<summary><b>📁 Repository Layout</b></summary>

```text
HostForensics/
├── src/host_forensics/
│   ├── models/        # mn_stem.py · backbones.py · tri_stmoe.py · shdc.py · heads.py · host_model.py · v5.py · sbv_v5.py
│   ├── data/          # video_io.py · transforms.py · datasets.py · v5.py
│   ├── benchmark/     # Global Benchmark Suite v1 (suite.py · runner.py · policy.py · report.py · adapters.py · history.py · v50.py)
│   ├── losses/        # forensic_losses.py (BCE, Polarization, Host-Align, DIoU, Mask)
│   ├── metrics/       # evaluation.py (AUROC, EER, Cross-AUC, MID-FFD, AV-mAP, J&F)
│   └── engine/        # trainer.py (2-stage BF16 single/DDP trainer + conformal calibration)
├── scripts/           # v5 training/inference · global_benchmark.py · hostbench.py · historical FF++/LAV-DF/DF40/THB/Stress scripts
├── demo/              # Forensic Web Explorer (server.py) & HoSTBench dashboard (demo/hostbench/)
├── configs/           # v5.1/v5.2, Global Benchmark v1, HoSTBench, RTX 5090, DINOv3, and CI configs
├── paper/             # main.tex · main.pdf · references.bib · tables/ · figures/
├── docs/              # v5.1 record & audit · Global Benchmark v1 spec · literature matrix · math spec
└── tests/             # Unit, v5.1, and Global Benchmark v1 tests (`pytest`)
```

</details>

---

## 📜 License

Released under the **Apache-2.0** license. See [LICENSE](LICENSE) for details.

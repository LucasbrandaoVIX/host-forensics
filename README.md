<div align="center">

# HostForensics

### HoST-MoE: Host-Differential Spatio-Temporal Mixture of Experts for AI-Manipulated Video Forensics

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x_BF16-EE4C2C.svg?logo=pytorch&logoColor=white)](pyproject.toml)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Hardware](https://img.shields.io/badge/Verified-RTX_5090_32GB-76B900.svg?logo=nvidia&logoColor=white)](docs/empirical_verification_results.md)

**Visual-first detection and spatio-temporal localization of AI facial manipulations inside camera-captured real videos.**

[Research Scope](#1-research-scope) • [Architecture](#2-architecture) • [HoSTBench](#3-hostbench-evaluation-suite) • [Benchmark Results](#4-current-benchmark-results) • [Training Data](#5-training-data--hygiene) • [Quickstart](#6-quickstart) • [Paper PDF](paper/main.pdf)

</div>

---

## 1. Research Scope

Modern video manipulation pipelines increasingly edit localized regions or brief temporal spans inside authentic camera-captured footage rather than synthesizing entire videos from scratch. Unlike fully generated text-to-video (T2V) or image-to-video (I2V) clips, an **AI-manipulated real video** retains untouched **host context**—unedited background regions, peripheral facial/body pixels, and unedited frames carrying the original camera sensor noiseprint and codec history.

**HostForensics** investigates whether comparing candidate facial regions and temporal windows against a clip's own reliable, untouched host context improves both (1) detection of subtle, brief localized edits across unseen generators and (2) operating-point stability across unseen cameras and compression pipelines.

```mermaid
flowchart LR
    IN["Input Video Clip (Frames Only)"] --> DET["Primary Task: Binary Detection (Real vs. AI-Edited)"]
    IN --> TLOC["Secondary Task: Temporal Localization ([start, end])"]
    IN --> SLOC["Secondary Task: Spatial Grounding (Region / Mask)"]

    subgraph ACTIVE["Active Scope (Visual-Only Edited Real Video)"]
        S1["Face Swaps"]
        S2["Expression & Facial Reenactment"]
        S3["Full & Short Localized Lip-Sync"]
    end

    subgraph DEFERRED["Deferred Extensions (Post Visual SOTA)"]
        D1["Audio & Speech Forensics (Paused, Not Abandoned)"]
        D2["General Scene & Object Inpainting"]
    end

    subgraph EXCLUDED["Out of Scope"]
        E1["Text-to-Video (T2V)"]
        E2["Image-to-Video (I2V) & Still Talking Heads"]
        E3["Full-Frame Video Redraws"]
    end

    ACTIVE --> IN
```

### Scope Definition

| Category | Status | Coverage |
| :--- | :--- | :--- |
| **Primary task** | Active | Video-level binary detection (`Real` vs. `AI-manipulated`) on unseen identities, footage, and generator families. |
| **Secondary tasks** | Active (supporting) | Temporal localization (`[start, end]` spans on partial-clip edits) and spatial region/mask grounding where verified pixel masks exist. |
| **In-scope positives** | Active | Real camera-captured human videos modified by AI face swaps, video-to-video facial reenactment/expression edits, and full or partial-clip lip-sync edits. |
| **In-scope negatives** | Active | Genuine camera-captured videos, including benign non-AI transforms (recompression, resizing, frame-rate changes, color/gamma shifts, cropping). |
| **Out of scope** | Excluded | Text-to-video (T2V), image-to-video (I2V), single-image talking heads (`TalkingHeadBench`, still-driven `DF40` generators), commercial studio avatars without verified host footage, and full-frame redraws (`Wan Animate`). |
| **Deferred extensions** | Paused (not abandoned) | **Audio/speech forensics** is intentionally paused while visual-only detection is pushed to state-of-the-art performance, and will be re-integrated once the visual backbone is established. **General scene/object edits** (object removal, inpainting) are similarly reserved for follow-up work. |

Full scope boundaries and ICML evaluation criteria are specified in [docs/research_scope.md](docs/research_scope.md) and [docs/hostbench_icml_goal.md](docs/hostbench_icml_goal.md).

---

## 2. Architecture

> **Active Flagship Architecture — `HoST v6.6` ([docs/v6_6.md](docs/v6_6.md)):** The retained base architecture going forward is **`HoST v6.6`** (`86.63%` Core AUROC, `1.40%` Mean FAR, `5.56%` Max Panel FAR on HoSTBench trained strictly on `FF++ c23`—outperforming all FF++ c23 external baselines and superseding the archived `v7o` redesign). Live leaderboard: [HoSTBench GitHub Pages](https://lucasbrandaovix.github.io/host-forensics/). See [docs/v6_6.md](docs/v6_6.md) for the full `v6.6` specification and [docs/v6_5.md](docs/v6_5.md) for the multi-corpus `v6.5` reference.

The v5.3 foundation pipeline below (`HoST v5.3 --visual-only`) operates exclusively on decoded video frames in 4-second sliding windows (`2 s` stride), decoupling visual forensics from audio models (`WavLM`, `Vocos`) so all capacity, memory, and training updates concentrate on visual artifacts and host-context consistency.

```mermaid
flowchart LR
    V["Raw Video Window (4 s, Aspect-Preserved HD)"] --> TRK["YuNet Face & Mouth Tracker (Shot-Cut Guard)"]
    V --> CTX["4 Hz Context Frames (16 x 256 x 256)"]
    TRK --> CTX
    TRK --> MOUTH["20 Hz Native Mouth Crops (80 x 112 x 112)"]

    CTX --> DINO["Frozen DINOv3-ViT-L/16 (Layers 6, 12, 18, 24 + Top-4 LoRA)"]
    DINO --> REG["Region Pooling (Face, Mouth, Ring, Scene)"]
    CTX --> LL["Local Low-Level Stability Features (Outside-Face Support)"]

    REG --> REF["Dual-Host-Norm & Reliability Gate q (Self-Referential Host Comparison)"]
    LL --> REF

    REF --> ATTN["2-Layer Spatial + 2-Layer Temporal Attention"]
    MOUTH --> SRM["Zero-DC SRM High-Pass + Frame-Delta 20 Hz Mouth CNN"]

    ATTN --> HEAD["Multi-Scale 1-D Temporal Head (LSE Video Score + Event Bounds)"]
    SRM --> HEAD

    HEAD --> OUT1["Primary Output: Calibrated Detection Score & Verdict"]
    HEAD --> OUT2["Secondary Output: Visual Intervals [start, end] & Region Evidence"]

    AUD["Deferred Audio Branch: WavLM-Large + Audio Timeline (Paused)"] -. "Re-enable post visual SOTA" .-> OUT1
```

### Core Components

| Module | Implementation | Forensic Role |
| :--- | :--- | :--- |
| **Aspect-Preserving Decoder & Tracker** | [src/host_forensics/data/v5.py](src/host_forensics/data/v5.py) | Decodes HD footage up to `512 px` long side without aspect squashing, extracts `256×256` host-context crops (`~2.6×` face span), and samples native-resolution `112×112` mouth crops at `20 Hz` (`80` bins) to eliminate `24` vs. `25 fps` duplicate-frame shortcuts. |
| **Multi-Layer Frozen Backbone + Top-4 LoRA** | [src/host_forensics/models/v5.py](src/host_forensics/models/v5.py) | Taps layers `(6, 12, 18, 24)` of frozen `DINOv3-ViT-L/16` with learnable depth fusion and lightweight rank-8 attention LoRA on the top 4 blocks. |
| **20 Hz SRM Mouth Branch** | [src/host_forensics/models/v5.py](src/host_forensics/models/v5.py) | Combines RGB, temporal frame deltas, and 3 fixed zero-DC SRM high-pass filters to capture brief sub-second lip-sync edits missed by `4 Hz` sampling. |
| **Dual-Host-Norm & Reliability Gate** | [src/host_forensics/models/v5.py](src/host_forensics/models/v5.py) | Compares candidate face/mouth tokens against out-of-face host statistics `(mu_host, sigma_host)` modulated by a context-stability reliability gate `q` supervised on aligned pairs. |
| **Visual On-the-Fly Diff-SBV** | [src/host_forensics/models/sbv_v5.py](src/host_forensics/models/sbv_v5.py) | Synthesizes localized `[t0, t1]` latent-diffusion face/mouth blends on genuine training clips in GPU memory via frozen `SDXL-VAE` (strictly zero-shot with respect to all test generators). |
| **Unified Conformal Calibration** | [src/host_forensics/models/v5.py](src/host_forensics/models/v5.py) · [policy.py](src/host_forensics/benchmark/policy.py) | Fits a single visual cutoff on independent verified genuine recordings, shared identically across benchmark evaluation and single-video inference. |

---

## 3. HoSTBench Evaluation Suite

**HoSTBench v1** ([scripts/global_benchmark.py](scripts/global_benchmark.py), [configs/hostbench.json](configs/hostbench.json), [docs/global_benchmark.md](docs/global_benchmark.md)) provides an immutable, SHA-256-verified raw-video evaluation protocol across all model generations.

### Scope Filtering (`core` vs. Out-of-Scope Diagnostics)

Every `(panel, generator)` cell in the locked v1 release is classified by provenance in [src/host_forensics/benchmark/scope.py](src/host_forensics/benchmark/scope.py) without modifying the frozen lock digest:

| Scope Tier | Panels / Generators | Edited Clips | Role |
| :--- | :--- | :---: | :--- |
| **`core` (Active Visual Scope)** | **8 panels, 18 generators:** `FF++ c23` (4 methods), `FaceShifter`, `Celeb-DF v2`, `Google DFD`, `DF40` face swaps (8 methods), `LipSync-A` (`LatentSync`), `LAV-DF` (visual), `Stress-25` (`LatentSync`) | `915` | **Headline metrics, rankings, and paired 95% CIs.** |
| **`out_of_scope_synthesis`** | **12 generators:** `TalkingHeadBench` (`6` portrait-animation models) + `6` still-image/avatar generators in `DF40` (`HeyGen`, `HyperReenact`, `MCNet`, `OneShot`, `SadTalker`, `TPSM`) | `840` | Excluded from `core` metrics; retained strictly for diagnostic inspection. |
| **`out_of_scope_audio`** | `LAV-DF` (`joint`), `Stress-25` (`F5-TTS`, `LatentSync+F5-TTS`) | `200` | Parked for historical audiovisual comparison. |

### Reported Metrics
- **Primary — In-Scope Visual AUROC:** Generator-balanced within each panel, then equally weighted across the 8 `core` panels.
- **Intuitive Grade (`A–F`, `0–100`):** Combines ranking quality and operating-point accuracy via `Score = 100 × (0.5 × AUROC + 0.5 × Balanced Accuracy)`, where `Balanced Accuracy = 0.5 × (Recall + 1 − Mean FAR)` (`A ≥ 90`, `B ≥ 80`, `C ≥ 70`, `D ≥ 60`, `F < 60`). Smoothly reflects false alarms across all panels without letting one outlier domain dominate.
- **Operating-Point Recall & Per-Panel FAR:** Evaluated at one frozen cutoff calibrated on `150` independent genuine controls (`50` normalization + `100` calibration). ~5% FAR is tracked as a reference guideline rather than a rigid pass/fail rejection gate.
- **Secondary — Visual Temporal Localization (`tAP@50/75/95`):** Mean temporal AP across IoU `0.50`, `0.75`, and `0.95` on verified timed panels (`LAV-DF` visual, `Stress-25` `LatentSync`).
- **Paired Uncertainty:** 2,000-draw paired source-group bootstrap 95% confidence intervals for both `Δ AUROC` and `Δ Recall` (with calibration resampling).

---

## 4. Current Benchmark Results

All numbers below are measured on the frozen **HoSTBench v1** lock under **`core` visual scope** (`8` panels, `18` generators, `915` edited real videos) with identical common calibration on `150` genuine controls (source: [eval_results/global_v1/history/leaderboard.md](eval_results/global_v1/history/leaderboard.md)).

### Core Visual Leaderboard (Common Calibration)

| Model | Grade | Core AUROC | Core Recall | Core EER | Visual tAP (50/75/95) | Native Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HoST v5.2`** (AV-trained, muted eval) | **C (73)** | `78.18%` | `55.42%` | `27.76%` | `6.04%` | `48.60%` |
| **`HoST v5.1`** (AV-trained, muted eval) | **C (74)** | `76.95%` | `61.28%` | `27.73%` | `28.65%` | `57.21%` |

- **Paired in-scope comparison (`v5.1 → v5.2`):** `Δ AUROC = +1.23 pts` (`95% CI [-1.37, +3.90]`), `Δ Recall = -5.86 pts` (`95% CI [-14.66, +7.45]`).

### Per-Panel Breakdown (`core` Visual Scope, Common Calibration)

| Panel | Scope | `v5.1` AUROC / Recall / FAR | `v5.2` AUROC / Recall / FAR | Visual `tAP (50/75/95)` (`v5.1` / `v5.2`) |
| :--- | :--- | :---: | :---: | :---: |
| `FF++ c23` (4 methods) | Core | `75.47%` / `46.67%` / `13.75%` | `73.98%` / `52.50%` / `20.00%` | — |
| `FaceShifter` (unseen swap) | Core | `82.61%` / `68.75%` / `13.75%` | `80.34%` / `63.75%` / `20.00%` | — |
| `Celeb-DF v2` | Core | `78.58%` / `93.75%` / `51.25%` | `79.41%` / `83.75%` / `40.00%` | — |
| `Google DFD` | Core | `54.66%` / `60.00%` / `55.00%` | `56.97%` / `50.00%` / `42.50%` | — |
| `DF40` (8 core face swaps) | Core (8/14) | `91.73%` / `88.44%` / `13.75%` | `90.46%` / `84.38%` / `20.00%` | — |
| `LipSync-A` (`LatentSync`) | Core | `80.81%` / `26.67%` / `0.00%` | `91.50%` / `48.33%` / `5.00%` | — |
| `LAV-DF` (visual edits) | Core | `98.77%` / `94.00%` / `5.33%` | `86.19%` / `56.67%` / `5.33%` | `54.86%` / `7.38%` |
| `Stress-25` (~1 s `LatentSync`) | Core | `52.96%` / `12.00%` / `8.00%` | `66.56%` / `4.00%` / `0.00%` | `2.44%` / `4.69%` |

### Documented Open Research Gaps
1. **Audio-polluted training in `v5.1`/`v5.2`:** Both checkpoints above were trained jointly with audio (roughly 21–39% of steps were audio-only edits); the first clean `--visual-only` (`v5.3`) training run and matched multi-seed ablations are the immediate next milestone.
2. **Short localized diffusion lip-sync (`Stress-25`):** ~1 s `LatentSync` edits remain difficult (`66.56%` AUROC, `4.69%` visual `tAP` in `v5.2`).
3. **Cross-domain calibration drift:** Genuine false-alarm rates still vary substantially on unseen footage (`Celeb-DF v2`, `Google DFD`).
4. **Temporal localization regression & spatial supervision:** `v5.2` improved `LipSync-A` (`+10.7` AUROC) and `Stress-25` (`+13.6` AUROC) but regressed sharply on `LAV-DF` visual `tAP` (`54.86% → 7.38%`); spatial pixel-mask grounding also remains to be integrated into the v5 visual pipeline.
5. **External visual baselines:** Direct matched-protocol comparisons against recent visual baselines (e.g., Effort [ICML 2025], GenD [WACV 2026]) are planned on the same locked `core` suite.

<details>
<summary><b>Archived Historical Results (v1–v4 Legacy Protocols & Audiovisual Track)</b></summary>

Earlier dataset-specific visual and audiovisual benchmarks (`HoST-MoE v1`–`v4`, `CLIP-L/14`, `DINOv3-L/16`, `SigLIP-384`, `LAV-DF` Track 3 AV, and `F5-TTS` stress evaluations) are archived in:
- **Manuscript:** [paper/main.pdf](paper/main.pdf) · [paper/main.tex](paper/main.tex)
- **Empirical Verification Log:** [docs/empirical_verification_results.md](docs/empirical_verification_results.md)
- **v5.1 Audit Report:** [docs/v5_1_results_audit.md](docs/v5_1_results_audit.md)
- **Mathematical Specification:** [docs/mathematical_and_architectural_spec.md](docs/mathematical_and_architectural_spec.md)

</details>

---

## 5. Training Data & Hygiene

An empirical audit of all v5 training cohorts ([docs/training_data_audit.md](docs/training_data_audit.md)) verified **zero T2V/I2V contamination** and **zero source/speaker overlap** with HoSTBench v1 test splits, while identifying and resolving audio-only exposure, misaligned pairs, duration imbalance in dev selection, and generator concentration:

| Cohort | Train Groups | Visual Edit Type | Hygiene Controls (`v5.3 --visual-only`) |
| :--- | :---: | :--- | :--- |
| **`FF++ c23`** (`--ffpp-root`) | `1,809` | `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures` | Strictly pair-disjoint (`< 720` target & donor train, `720–859` dev); `FaceShifter` and IDs `860–999` excluded. |
| **`MOZAIC`** (`facefusion`) | `9,735` | `InSwapper-128` swaps on real clips | `Wan S2V` (I2V) & `Wan Animate` excluded; visual-only strictly pairs `RR ↔ FR`. |
| **`MAVOS-DD`** (`inswapper`, `liveportrait`) | `1,084` | HD swaps & video-to-video lip/expression edits | `Memo`/`Sonic`/`EchoMimic` (I2V) & `FreeVC` (audio) excluded; `border_mae > 10` filtered; duration-matched dev eval. |
| **`LipSync-A`** (`talklip`) | `343` | `TalkLip` mouth edits on VFHQ real footage | `OmniSync` excluded; `LatentSync` sealed holdout; `20 Hz` grid removes `24/25 fps` duplicates; `border_mae > 10` filtered. |
| **`LAV-DF`** (`modify_video=True`) | `2,326` | Localized Wav2Lip edits (`0.20–2.74 s`) | Compositional audio-only swaps disabled; zero speaker/source overlap with HoSTBench `lavdf`/`stress25`. |
| **On-the-fly `Diff-SBV`** | Dynamic | Localized GPU `SDXL-VAE` face/mouth blends | Applied to verified genuine training clips only; `Vocos` audio synthesis disabled. |

---

## 6. Quickstart

### Installation & Verification

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[benchmark,hub,dev]"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=data/v5/runtime:src .venv/bin/pytest -v
```

### Visual-Only Training (`v5.3`)

```bash
PYTHONPATH=data/v5/runtime:src HF_HUB_OFFLINE=1 .venv/bin/python scripts/train_v5.py \
  --visual-only \
  --out checkpoints/v5_3/visual_baseline \
  --lav-meta ~/.cache/huggingface/hub/datasets--HasiniSachintha--lav-df-ds/snapshots/c876b4ba1f9254260a350043b8c0524ae8b635608fc3f44a1d0915f5cb56e8d/metadata.min.json \
  --ffpp-root ~/.cache/huggingface/hub/datasets--gonnerthetooner--FaceForensics/snapshots/f2980e9a2f43320503ab2a1ac1b65613621879c5/faceforensics_c23/FaceForensics++_C23 \
  --dual-host --lora-rank 8 --paired-steps 2500 --local-steps 5500 --seed 17
```

### HoSTBench Evaluation, Dashboard & Inference

```bash
# Verify frozen benchmark lock
PYTHONPATH=data/v5/runtime:src .venv/bin/python scripts/global_benchmark.py \
  verify --lock eval_results/global_v1/full.json

# Score a checkpoint strictly in visual-only mode
PYTHONPATH=data/v5/runtime:src HF_HUB_OFFLINE=1 .venv/bin/python scripts/global_benchmark.py \
  run --visual-only --lock eval_results/global_v1/full.json --name v5.3-visual \
  --checkpoint checkpoints/v5_3/visual_baseline/calibrated.pt \
  --exposure "Visual-only paired training (FF++ <720, MOZAIC, MAVOS, TalkLip, LAV-DF)" \
  --cache eval_results/global_v1/cache --out eval_results/global_v1/v53-visual.full.json

# Compare exports on in-scope edited real videos (--scope core)
PYTHONPATH=data/v5/runtime:src .venv/bin/python scripts/global_benchmark.py \
  compare --scope core --lock eval_results/global_v1/full.json \
  --out eval_results/global_v1/comparison.core.json \
  eval_results/global_v1/history/exports/v5.1.json eval_results/global_v1/v53-visual.full.json

# Serve the HoSTBench dashboard (stdlib-only python3) or export an offline HTML snapshot
python3 scripts/hostbench.py --serve
python3 scripts/hostbench.py

# Single-video visual inference
PYTHONPATH=data/v5/runtime:src HF_HUB_OFFLINE=1 .venv/bin/python scripts/global_benchmark.py \
  predict --mode visual --checkpoint checkpoints/v5_3/visual_baseline/calibrated.pt suspicious_clip.mp4
```

<details>
<summary><b>Interactive Forensic Explorer & Repository Layout</b></summary>

```bash
# Side-by-side clip inspector and live upload demo
.venv/bin/python demo/build_examples.py
.venv/bin/python demo/server.py --port 7860
```

```text
HostForensics/
├── src/host_forensics/
│   ├── models/        # v5.py · sbv_v5.py · host_model.py · shdc.py · mn_stem.py · tri_stmoe.py · heads.py
│   ├── data/          # v5.py (aspect-preserving decode, pair filters, FF++ strict loader) · video_io.py · datasets.py
│   ├── benchmark/     # scope.py · suite.py · runner.py · policy.py · report.py · history.py · adapters.py
│   ├── losses/        # forensic_losses.py
│   ├── metrics/       # evaluation.py
│   └── engine/        # trainer.py
├── scripts/           # train_v5.py · predict_v5.py · global_benchmark.py · hostbench.py · staging & historical scripts
├── configs/           # v5_visual_baseline.json · hostbench.json · benchmark_v1.json · benchmark_history.json
├── demo/              # hostbench/ (leaderboard UI) · server.py (interactive clip explorer)
├── docs/              # research_scope.md · hostbench_icml_goal.md · global_benchmark.md · training_data_audit.md
├── paper/             # main.tex · main.pdf · references.bib · tables/ · figures/
└── tests/             # test_global_benchmark.py · test_v5_1.py · test_modules_and_shapes.py · test_losses_and_metrics.py
```

</details>

---

## License

Released under the **Apache-2.0** license. See [LICENSE](LICENSE) for details.

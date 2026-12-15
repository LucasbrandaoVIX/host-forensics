# HostForensics — Research Scope & ICML Alignment Plan

## 1. Core Problem Statement

**Goal:** Given a single visual-only video clip (frames only, no audio), determine whether an AI model manipulated part of a real, camera-captured human video (**primary task**), and identify when and where the edit occurred (**secondary task**).

**Defining invariant:** Unlike fully synthetic text-to-video (T2V) or image-to-video (I2V) generation, an AI manipulation inside an authentic recording preserves untouched **host context**—unedited background regions, peripheral face/body pixels, and/or unedited frames carrying the true camera sensor and compression pipeline.

---

## 2. Objective Scope Boundaries

### In-Scope (Active Phase — ICML Paper)
- **Positive class (AI-manipulated real human videos):** Real camera-captured videos altered by an AI model while retaining authentic host footage:
  - **Face swaps** (full-clip or partial-clip identity replacement).
  - **Expression & facial reenactment** (video-to-video AI edits to expressions or facial movement on recorded footage).
  - **Lip-sync edits** (full-clip or short partial-clip mouth synthesis, e.g., 0.5–2 s spliced inside a real recording).
- **Negative class (Genuine controls):** Authentic camera-captured videos, including **benign non-AI processing** (recompression, resizing, cropping, frame-rate changes, gamma/color shifts, and ordinary cuts with no AI generation).

### Explicitly Out-of-Scope (Active Phase)
- **Audio / speech manipulations (temporarily deferred, not abandoned):** Paused while visual-only detection reaches SOTA (no speech encoder, audio head, or 4-way AV attribution in the active visual pipeline). Clips with untouched video and synthetic audio are *not* visual positives. Audio-visual forensics will be re-integrated once the visual detector is established.
- **Fully synthetic video generation (T2V and I2V):** Text-to-video, image-to-video, single-image talking heads, and commercial digital-twin avatars without verified retained host footage (e.g., `TalkingHeadBench`, `MOZAIC` Wan S2V, `MAVOS-DD` Memo/Sonic/EchoMimic, and still-driven or stock-avatar subsets of `DF40` such as `SadTalker`, `MCNet`, `OneShot`, `TPSM`, `HyperReenact`, and `HeyGen`).
- **Full-frame video redraws:** Video-to-video pipelines that re-synthesize the entire frame (e.g., `Wan Animate`).

### Deferred Extensions (Planned After Visual-Only SOTA)
- **Audio-visual forensics:** Re-introducing speech synthesis/conversion detection and decoupled track attribution on top of a SOTA visual backbone.
- **General scene & object edits:** Object removal, inpainting, and non-face background manipulation (e.g., ProPainter, VideoPainter). Keep the host-context formulation conceptually compatible, but defer datasets, code, and claims until the human-video core is established.

---

## 3. Task Hierarchy

| Priority | Task | Output | Role |
| :--- | :--- | :--- | :--- |
| **Primary** | **Video-level detection** | Video manipulation score + Real/Fake verdict | **Main objective.** All architecture, data, training, and ablation decisions prioritize this first. |
| **Secondary (supporting)** | **Temporal localization ("when")** | Manipulated time intervals `[start, end]` | Useful for short partial-clip edits (e.g., `LAV-DF`, localized `LatentSync`, `AV-Deepfake1M++`). Driven by the same visual evidence—never allowed to degrade detection. |
| **Secondary (supporting)** | **Spatial localization ("where")** | Frame-level manipulation heatmap / mask | Useful for interpretability and verifying the detector relies on edited regions rather than shortcuts. Quantitatively evaluated only where verified ground-truth pixel masks exist (e.g., `FF++`, `FaceShifter`). |

---

## 4. Evaluation Framework (Targets as Guides, Not Hard Pass/Fail Gates)

We evaluate models through a balanced scorecard rather than rigid pass/fail cutoffs that discard promising models for exceeding one threshold on a single domain:

1. **Ranking Quality (Standard Literature Comparison)**
   - Report **Video AUROC**, **Average Precision (AP)**, and **EER** **per benchmark and per manipulation family** (face swaps, reenactment, full-clip lip-sync, short localized lip-sync).
2. **Operating-Point Stability (Deployment Reference)**
   - Track **Recall and realized False-Alarm Rate (FAR)** under a **single frozen threshold** calibrated once on independent genuine videos (keeping ~5% FAR in mind as a practical reference point).
   - Treat elevated FAR on an unseen domain as an important diagnostic signal to report and investigate honestly, not an automatic invalidation of the model.
3. **Secondary Localization Metrics (Where Ground Truth Exists)**
   - **Temporal:** Per-video temporal AP across standard IoU thresholds (e.g., `0.50`, `0.75`, `0.95`) on timed benchmarks.
   - **Spatial:** Pixel `mIoU` / `F1` on mask-annotated sets, plus qualitative region maps on unmasked modern edits.
4. **Scientific Hygiene for ICML**
   - Always separate seen generators from **unseen generator families** and **unseen source videos/identities**.
   - Run matched re-encoding / compression controls so improvements cannot rely on codec or frame-rate shortcuts.
   - Report multi-seed variance (at least 3 matched seeds) for main paper comparisons.

---

## 5. ICML Scientific Positioning

Current benchmark results in [HoSTBench](../configs/hostbench.json) point to two concrete, unsolved failure modes in visual forensics of edited real video:
1. **Brief, subtle local edits get drowned out** (e.g., ~1 s diffusion lip-sync edits where most of the clip is genuine).
2. **Cross-domain score drift breaks fixed thresholds** (strong within-dataset AUROC alongside high false-alarm rates on unseen cameras and codecs).

### Core Research Hypothesis
Comparing candidate facial regions and time windows against a video's own reliable, untouched **host context** should simultaneously expose brief/subtle edits and reduce camera/codec score shift across unseen domains—without requiring audio cues or heavy multi-task decoders.

### What Makes the Submission Rigorous
- **Focused visual-only architecture:** Remove audio encoders (`WavLM`), audio heads, and audio synthesis (`Vocos`) from the active pipeline; verify every remaining visual component through matched ablations.
- **Fair external baselines:** Compare on matched splits against strong modern visual baselines such as **Effort** (ICML 2025) and **GenD** (WACV 2026), plus a standard visual temporal localizer on timed protocols.
- **Clean benchmark separation:** Tag and separate in-scope edited real videos from out-of-scope I2V/avatar and audio-only test cells in [configs/hostbench.json](../configs/hostbench.json) so headline metrics directly answer the stated research question.

---

## 6. Alignment Checklist

1. **Scope & documentation:** Keep this document and [hostbench_icml_goal.md](hostbench_icml_goal.md) as the single source of truth for the active visual-only research direction.
2. **Benchmark filtering:** Separate `core` (edited real human videos) from `out_of_scope_synthesis` (I2V / avatars) and `out_of_scope_audio` (audio-only / AV joint) in [configs/hostbench.json](../configs/hostbench.json) and the HoSTBench dashboard without altering the frozen v1 lock digest.
3. **Visual-only pipeline & data hygiene:** Support clean `--visual-only` training, data loading, misaligned-pair filtering (`border_mae <= 10`), duration-matched dev evaluation, strictly pair-disjoint `FF++ c23` training diversity, GPU visual-only Diff-SBV, calibration, and HoSTBench inference. See [training_data_audit.md](training_data_audit.md).
4. **Controlled ablations & baselines:** Run a clean visual-only baseline, compare against external visual baselines, and ablate host-context conditioning across matched seeds.

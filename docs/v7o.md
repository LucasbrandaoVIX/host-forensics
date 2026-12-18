# HoST v7o (OmniHost) — General-Purpose Single-Backbone Spatio-Temporal Detector & Localizer

> **Status:** **Archived / superseded by [HoST v6.6](v6_6.md).** `v7o` (`exp/v7o-omnihost`, `seed=17`, `6,000` steps, `step 5500` from Slurm Job `1194`) underperformed `HoST v6.6` on HoSTBench (`82.19%` Core AUROC / `7.51%` Mean FAR / `52.50%` Max FAR despite multi-corpus training vs. `v6.6`'s `86.63%` AUROC / `1.40%` Mean FAR / `5.56%` Max FAR trained strictly on FF++ c23). It is retained solely for historical benchmark reproducibility; future development continues on the **`HoST v6.6`** architecture rather than `v7o`.

---

## 1. Design Goal & Architecture Overview

HoST `v7o` (`OmniHostV7o`) was built as a clean, face-detector-free redesign aimed at detecting **arbitrary AI video manipulations** — not just face swaps or lip-syncing — while outputting a calibrated `Real / Manipulated` verdict, temporal intervals (**WHEN**), and dense spatial regions (**WHERE**).

Key components (`8,213,898` trainable parameters: `7,130,506` head + `1,083,392` backbone LayerNorm/Orthogonal SVD-LoRA; `32 MB` checkpoint):

1. **Face-Detector-Free 12 Hz AnyRes Input ([data/v7o.py](../src/host_forensics/data/v7o.py)):**
   - Decodes `4.0 s` clips at `12 Hz` (`48` frames) with zero YuNet/face-crop dependency.
   - Produces an aspect-preserving `320 × 320` Global view (`20 × 20` patches) with an explicit valid-content mask, plus a **1:1 Native Resolution tile** (`320 × 320`) centered on peak temporal motion for HD footage (`max(H, W) > 448`).
   - Harmonizes training pair geometry (resolution & aspect matching) to eliminate metadata shortcuts.
2. **Unified Adapted Backbone ([models/v7o.py](../src/host_forensics/models/v7o.py)):**
   - Single `DINOv3-ViT-L/16` (`facebook/dinov3-vitl16-pretrain-lvd1689m`, multi-layer depth-weighted taps) adapted with **GenD LayerNorm tuning** + **Effort/DINOv3-IML Orthogonal SVD-LoRA** on QKV projections across blocks `4..23`, outputting L2-normalized hyperspherical patch tokens.
3. **Mask-Free Hyperspherical Self-Consistency + Factorized ST-Transformer:**
   - Parameter-free spatial (vs. frame mean), temporal (vs. clip mean), and frame-step (`t - (t-1)`) residuals on the unit hypersphere, followed by a 2-layer factorized spatio-temporal Transformer.
4. **Unified Dual Readout & Clean 4-Loss Objective (`objective_v7o`):**
   - `SpatialMaskDecoder`: shallow 2D conv decoder producing `(T, 20, 20)` spatial manipulation probabilities mapped back to normalized full-frame bounding boxes (`WHERE`).
   - `ActionFormerPyramidHead`: 4-level temporal pyramid (`48, 24, 12, 6` anchors) + GenD cosine prototypes for multi-scale intervals (`WHEN`) and bounded clip scores (`VERDICT`).
   - 4 losses: GenD Hyperspherical (`BCE + Alignment + Uniformity`), Spatial Mask (`BCE + Dice + weak MIL`), ActionFormer Temporal (`Focal + per-clip DIoU`), and Paired Cosine Margin Ranking.
5. **Universal GPU `OmniSBV` ([models/sbv_v7o.py](../src/host_forensics/models/sbv_v7o.py)):**
   - Synthesizes general manipulations across 4 mask geometries (motion region, organic blobs, large foreground patches, full-frame redraws) and 4 families (sharpness-matched SDXL/SD1.5 VAE, raw VAE, kinematic warp, affine/relighting seam) with symmetric real-world degradations and benign exposure/defocus hard negatives.

---

## 2. Training Data & Strict 0-Shot Protocol

Config: [configs/v7o_omnihost.json](../configs/v7o_omnihost.json) · Training script: [scripts/train_v7o.py](../scripts/train_v7o.py) · Slurm recipe: [scripts/slurm_train_v7o.sbatch](../scripts/slurm_train_v7o.sbatch).

- **Manipulated training cohorts (source-disjoint):**
  - `FF++ c23` (`<720`, 4 methods, `1,809` groups)
  - `MAVOS-DD` `InSwapper` (`666` groups) and `LivePortrait` (`402` groups)
  - `LAV-DF` visual (`555` visual-only + `1,771` joint groups)
  - `ANAKIN` general scene/object edits (`inpainting`, `splicing`, `swap` + exact PNG masks; `80%` URL-disjoint train = `527` groups, `10%` dev = `64` groups, `10%` sealed 0-shot holdout = `51` groups; `0` SHA-256 overlap with HoSTBench)
- **Expanded genuine real-video host pool (for `OmniSBV` & calibration):** `ANAKIN` trimmed reals (`249` train / `33` cal), `HDTF` (`62` train / `22` cal), and `VFHQ` genuine reals (`325` train / `46` cal).
- **Explicitly excluded from training:** `TalkLip` fakes (removed due to 24 vs 25 fps sync drift and to keep `av1mpp_lrs3` strictly 0-shot), `MOZAIC` fakes (`224²` redundancy), `FaceShifter`, `FF++ >= 860`, `LAV-DF` test, and all HoSTBench 0-shot panels.
- **Training run (Slurm Job `1194`, RTX 5090, `~20h`, peak `17.17 GiB` VRAM):** `1,500` phase-1 steps + `4,500` phase-2 steps (`seed=17`, `groups=12`, `micro=6`). Best checkpoint selected at `step 5500` (`dev` macro AUROC `94.54%`, `lavdf_vis` AP@50 `86.95%`, ANAKIN dev spatial IoU `29.51%`; FP32 calibration `length_gamma = 0.50` on `249` multi-domain genuine clips).

---

## 3. Evaluation Results

Exports: `checkpoints/v7o/omnihost_v7o_seed17_slurm1194/eval/v7o.json`, `checkpoints/v7o/omnihost_v7o_seed17_slurm1194/eval/anakin_holdout_v7o.json`, and `eval_results/global_v1/v7o_comparison.core.json`.

### 3.1 Headline Comparison (Locked 14-Panel HoSTBench `core`, Visual-Only)

| Model | Common Grade | Core AUROC | Common Recall | EER | Common Mean FAR (Max) | Native Recall / FAR | Visual tAP (50/75/95) | mAP (30–70) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v6.5` (`seed=17`, `10k` steps) | **B (87.3)** | **91.17%** | **77.77%** | **14.39%** | 11.01% (28.75%) | 79.57% / 12.45% | **21.85%** | **42.87%** |
| `v6` (`step 6500`) | B (81.7) | 86.04% | 67.32% | 20.16% | 12.55% (33.75%) | 65.09% / 11.64% | 9.41% | 23.91% |
| **`v7o` (`seed=17`, `step 5500`)** | **C (77.3)** | **82.19%** | **52.66%** | **22.91%** | **7.78% (52.50%)** | **62.24% / 13.07%** | **15.38%** | **28.73%** |
| `gend-dinov3` (external SOTA) | C (76.9) | 81.85% | 49.73% | 22.39% | 5.96% (25.00%) | 67.80% / 16.39% | — | — |

- Under the **common 5% FAR policy**, `v7o` achieves `≤ 5%` FAR on **11 of 14** core panels (`7.78%` mean FAR vs `11.01%` for `v6.5`) and outperforms `gend-dinov3` in core AUROC (`+0.34 pp`), common recall (`+2.93 pp`), grade (`77.3` vs `76.9`), and temporal localization (`15.38%` tAP vs none).

### 3.2 Per-Panel Breakdown (`v7o` vs `v6.5` & `gend-dinov3`)

| Panel | `v7o` Exposure | `v7o` AUROC | `v6.5` AUROC | `Δ (v7o − v6.5)` | `gend-d3` AUROC | `v7o` Common Rec / FAR | `v7o` Native Rec / FAR | `v7o` AP@50 (`tAP`) |
|:---|:---|---:|---:|---:|---:|:---:|:---:|:---:|
| `lipsync_a` (`LatentSync`) | **0-shot** | **100.0%** | 99.8% | **+0.2 pp** | 86.1% | `93.3% / 0.0%` | `98.3% / 0.0%` | — |
| `lavdf` (visual) | Seen family | **99.4%** | 97.2% | **+2.1 pp** | 52.6% | `93.3% / 0.7%` | `97.3% / 0.7%` | `81.94%` (`48.57%`) |
| `deeperforensics_clean` | **0-shot** | 96.4% | 99.8% | -3.5 pp | 99.7% | `76.2% / 3.8%` | `88.8% / 5.0%` | — |
| `df40_14` | 13/14 **0-shot** | **95.7%** | 94.0% | **+1.7 pp** | 98.3% | `71.4% / 3.8%` | `83.0% / 5.0%` | — |
| `ffpp_c23` | Seen (`<720`) | 89.9% | 96.9% | -7.0 pp | 99.9% | `60.8% / 3.8%` | `70.8% / 5.0%` | — |
| `deeperforensics_perturbed` | **0-shot** | 89.1% | 98.2% | -9.1 pp | 92.1% | `55.0% / 5.0%` | `73.8% / 11.2%` | — |
| `celebdf_v2` | **0-shot** | 83.7% | 89.7% | -6.0 pp | 95.9% | `91.2% / 52.5%` | `95.0% / 68.8%` | — |
| `faceshifter` | **0-shot** | 81.3% | 92.9% | -11.6 pp | 95.0% | `25.0% / 3.8%` | `42.5% / 5.0%` | — |
| `google_dfd` | **0-shot** | 78.4% | 93.7% | -15.3 pp | 89.5% | `40.0% / 0.0%` | `52.5% / 3.8%` | — |
| `av1mpp_diff2lip` | **0-shot** | 75.4% | 86.2% | -10.8 pp | 68.0% | `17.5% / 1.2%` | `27.5% / 3.8%` | `11.41%` (`3.94%`) |
| `dfdc` | **0-shot** | 74.9% | 88.3% | -13.3 pp | 87.8% | `21.0% / 1.0%` | `28.0% / 2.0%` | — |
| `av1mpp_lrs3_clean` (`TalkLip`) | **0-shot** | 67.7% | 93.1%* | -25.4 pp | 54.5% | `42.5% / 11.2%` | `51.2% / 23.8%` | `38.82%` (`18.64%`) |
| `stress25` (`LatentSync`) | **0-shot** | 61.4% | 78.6% | -17.1 pp | 65.0% | `4.0% / 0.0%` | `8.0% / 8.0%` | `5.04%` (`2.17%`) |
| `av1mpp_lrs3_perturbed` (`TalkLip`) | **0-shot** | 55.7% | 64.8%* | -9.1 pp | 61.0% | `30.0% / 22.2%` | `46.7% / 41.1%` | `7.22%` (`3.57%`) |
| `thb_6` *(out-of-scope synth)* | 5/6 **0-shot** | **85.2%** | 75.2% | **+10.0 pp** | 84.5% | `50.2% / 3.8%` | `63.7% / 5.0%` | — |

*\*Note: `v6.5` trained on `TalkLip` (`LipSync-A`), whereas `v7o` excluded `TalkLip` fakes so `av1mpp_lrs3_*` is strictly 0-shot for `v7o` (and `gend-dinov3`).*

### 3.3 General Non-Face Manipulation Benchmark (ANAKIN 0-Shot Holdout)

Evaluated via [scripts/eval_anakin_holdout_v7o.py](../scripts/eval_anakin_holdout_v7o.py) on the `51` strictly unseen source URLs (`51` real + `51` edited videos covering object inpainting, splicing, and scene swaps):

| Metric | Value |
|:---|---:|
| Clip-level AUROC | **87.27%** |
| Recall at native cutoff | **66.67%** |
| FAR at native cutoff | **0.00%** |
| Spatial Patch F1 (`28` masked clips) | **46.77%** |
| Spatial Patch IoU (`28` masked clips) | **30.52%** |

---

## 4. Root-Cause Diagnosis & Action Items for `v7.1`

Although `v7o` outperforms `v6.5` on close-up/full-frame talking heads (`lipsync_a`, `lavdf`, `df40_14`, `thb_6`), maintains lower cross-domain FAR (`7.78%` vs `11.01%`), and generalizes to general non-face edits (`87.27%` AUROC / `0%` FAR on ANAKIN), it trails `v6.5` by `-8.98 pp` core AUROC on HoSTBench. The per-panel evidence isolates four concrete issues to resolve in **`v7.1`**:

### Issue 1 — Small-Region / Wide-Shot Resolution Bottleneck (Primary Cause)
- **Evidence:** `lipsync_a` and `stress25` use the **exact same generator (`LatentSync`)**. When the face fills the frame (`lipsync_a`), `v7o` achieves **`100.0%` AUROC / `98.3%` recall / `0%` FAR**. When the same generator modifies only the lips inside a wider/degraded scene (`stress25`), `v7o` drops to **`61.4%` AUROC / `8.0%` recall** (`-17.1 pp` vs `v6.5`). Every other wide-shot or small-face benchmark shows the exact same drop: `google_dfd` (`-15.3 pp`), `dfdc` (`-13.3 pp`), `faceshifter` (`-11.6 pp`), `av1mpp_diff2lip` (`-10.8 pp`), and even seen `ffpp_c23` (`89.9%` plateau from step `3,500` onward vs `96.9%` for `v6.5`).
- **Mechanism:** Downscaling a 1080p/720p scene to `320 × 320` (`20 × 20` patches) leaves a small face covering only `2×2`–`3×3` patches and a mouth under `1` patch. Meanwhile, the single motion-guided 1:1 native tile frequently locks onto gesturing hands, body motion, or camera shake rather than the manipulated region.
- **Target fix for `v7.1`:** Replace single-tile motion cropping with **face-detector-free coarse-to-fine / multi-tile 1:1 inspection**:
  1. Run the `320 × 320` Global pass (or higher-res `448 × 448` / `28 × 28` grid) first, then crop **top-K (`K=2..4`) 1:1 native tiles** guided by the model's own coarse spatial anomaly heatmap + motion/salience peaks (without re-introducing face-detector lock-in).
  2. Aggregate patch-level evidence across the global view and all 1:1 tiles jointly inside the detector/localizer head (rather than independent max-over-2-views).

### Issue 2 — Severe False Alarms & Robustness Drop on Low-Resolution / Recompressed Videos
- **Evidence:** `v7o` has `≤ 5%` common FAR on `11/14` panels, yet suffers `52.5%` common FAR (`68.8%` native) on `celebdf_v2` and `22.2%` common FAR (`41.1%` native) on `av1mpp_lrs3_perturbed`, alongside a `-9.1 pp` AUROC drop on `deeperforensics_perturbed` (`89.1%` vs `98.2%`).
- **Mechanism:** Low-resolution (`224²`–`360p`) YouTube/recompressed genuine clips fall below `NATIVE_TILE_THRESHOLD = 448`, so they are upscaled/letterboxed into the `320 × 320` global view where heavy H.264/quantization artifacts mimic VAE/inpainting textures. Moreover, the `249`-clip calibration pool is dominated by clean HD hosts (`VFHQ`, `HDTF`, `ANAKIN`).
- **Target fix for `v7.1`:**
  1. Add heavy multi-generation codec re-compression (`CRF 32–44`, downscale-upscale `160–240 px -> 320 px`) symmetrically to **genuine hosts and calibration controls** (`cal` should include degraded genuine copies alongside clean controls).
  2. Strengthen perturbation invariance regularization (consistency between clean and heavily degraded genuine views on the hypersphere).

### Issue 3 — TalkLip / Short Localized Lip-Sync 0-Shot Gap
- **Evidence:** `av1mpp_lrs3_clean` dropped `-25.4 pp` vs `v6.5` (`67.7%` vs `93.1%`), partly because `v6.5` trained on `TalkLip` while `v7o` kept it 0-shot (`v7o` still beat 0-shot `gend-dinov3` `54.5%` by `+13.2 pp`). However, `67.7%` AUROC and `3.94%` tAP on `av1mpp_diff2lip` show that short (`0.3–1.2 s`) localized low-res lip edits remain weak.
- **Target fix for `v7.1`:**
  1. Increase the proportion of **small-area (`3–12%` of frame), short-duration (`0.25–1.0 s`) localized `OmniSBV` edits** embedded inside wide/noisy scenes (matching `stress25` and `av1mpp` statistics) without re-introducing `TalkLip` fakes.
  2. Consider higher temporal resolution on zoom tiles (e.g., `16–20 Hz` on the selected top-K 1:1 tiles) to sharpen `tAP` on `<0.5 s` edits while keeping global pass cost low.

### Issue 4 — Multi-Task Training Capacity & Schedule
- **Evidence:** `v7o` trained for `6,000` steps (`groups=12`) splitting batch capacity across both face deepfakes and ANAKIN scene edits plus dense spatial masks and 4-level temporal localization, compared to `10,000` steps for `v6.5`.
- **Target fix for `v7.1`:** Extend Phase 2 to `10,000` steps with balanced sampling between small-region localized edits, full-frame/close-up face manipulations, and general non-face ANAKIN edits, and validate across multiple seeds (`17, 43, 101`).

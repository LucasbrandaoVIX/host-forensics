# Training Data Scope & Hygiene Audit (`v5.x`)

This document records the empirical provenance audit of the v5 training cohorts against the active visual-only research scope in [research_scope.md](research_scope.md), together with the fixes applied for clean visual-only training (`v5.3+`).

---

## 1. Provenance Verification by Cohort

All training manifests (`checkpoints/v5_2/flagship/manifest.json`, `data/v5/paired/pairs.json`, `data/v5/metadata_table.parquet`, and `LAV-DF` metadata) and sampled video streams were inspected directly.

| Cohort | Train groups (sources) | Visual provenance | Scope status (active visual-only) | Audit findings |
| :--- | :---: | :--- | :--- | :--- |
| **`MOZAIC`** (`facefusion`) | `9,735` (`2,702`) | `InSwapper-128` swaps on real `224×224`, `25 fps` recordings | **In-scope** (visual track) | Confirmed **0** `Wan S2V` (I2V) and **0** `Wan Animate` (full redraw) clips. In `v5.0`–`v5.2`, 50% of MOZAIC draws were audio-only swaps (`RR ↔ RF`, `FR ↔ FF`); `--visual-only` pairs strictly `RR ↔ FR`. |
| **`MAVOS-DD` (`inswapper`)** | `668` (`359`) | HD face swaps on real recordings | **In-scope** | Excluded `Memo`, `Sonic`, and `EchoMimic` (I2V). `3` pairs had outer-border MAE `> 10` (`10.3–19.0`) and are now filtered out. |
| **`MAVOS-DD` (`liveportrait`)** | `419` (`112`) | Video-to-video lip/expression edits on real recordings | **In-scope** | Background motion is preserved (border MAE median `1.82/255`, max `7.02/255`; mouth MAE `7.5–12.6`). In 60 sampled pairs, `31/60` downscaled HD fakes (e.g., `1080p → 720p`) and `45/60` had shorter fakes than reals (mean duration gap `62.3 s`). |
| **`LipSync-A` (`talklip`)** | `351` (`351`) | `TalkLip` mouth edits on real VFHQ recordings | **In-scope** | Excluded `OmniSync` (AI sources) and sealed `LatentSync` holdout (`0` overlap). `60/60` sampled pairs are `24 fps` real vs. `25 fps` fake with 2–4× longer reals; `10` pairs had border MAE `10.6–22.2` (including fakes longer than reals) and are now filtered out. |
| **`LAV-DF`** (`modify_video=True`) | `2,326` (`1,950`) | Localized Wav2Lip edits (`0.20–2.74 s`) on VoxCeleb2 | **In-scope** | `0` full-clip redraws; `0` source/speaker overlap with HoSTBench `lavdf` or `stress25` test splits. In `v5.0`–`v5.2`, 33% of joint draws were converted to audio-only swaps; disabled in `--visual-only`. |
| **`FF++ c23` (added for `v5.3`)** | `1,809` (`4` methods) | `Deepfakes` (`450`), `Face2Face` (`452`), `FaceSwap` (`451`), `NeuralTextures` (`456`) | **In-scope** | Strictly pair-disjoint: both target and donor IDs `< 720` for train and `720–859` for dev (`71` pairs). `FaceShifter` and all IDs `860–999` are strictly excluded (`0` test leakage). |
| **`MAVOS-DD` (`freevc`)** | `397` (`213`) | Untouched real video + synthetic voice conversion | **Out-of-scope (deferred audio)** | Present at `7.5%` (Phase 1) and `5.0%` (Phase 2) in `v5.0`–`v5.2`; completely excluded under `--visual-only`. |

### Summary of Out-of-Scope Contamination in Earlier Runs
- **T2V / I2V contamination:** **None** in `v5.0`–`v5.2` (and none in earlier `v1`–`v4` visual models, which trained on `FF++ c23` + self-blended real clips; `TalkingHeadBench` and `DF40` were evaluation-only).
- **Audio-only exposure in `v5.0`–`v5.2`:** Combining `freevc`, MOZAIC audio-only swaps, LAV-DF compositional audio swaps, and `Vocos-SBV`, roughly **39% of Phase 1 pairs and 21% of Phase 2 pairs** changed only the audio track while leaving video pixels untouched. Under `--visual-only`, **100% of training steps modify the visual track**.
- **Train/dev/cal vs. HoSTBench v1 test overlap:** Verified **0** exact source overlaps, **0** LAV-DF source/speaker overlaps, and **0** sealed `LipSync-A` source overlaps across all splits.

---

## 2. Fixes Implemented for Clean Visual-Only Training (`v5.3+`)

1. **Strict audio decoupling (`--visual-only`):** Skips loading `WavLM` and `Vocos`, skips audio demuxing/resampling, drops `freevc`, restricts `MOZAIC` to `RR ↔ FR` visual pairs, disables LAV-DF compositional audio swaps, and calibrates strictly on verified genuine visual tracks ([models/v5.py](../src/host_forensics/models/v5.py), [data/v5.py](../src/host_forensics/data/v5.py), [sbv_v5.py](../src/host_forensics/models/sbv_v5.py), [train_v5.py](../scripts/train_v5.py)).
2. **Misaligned pair removal (`MAX_BORDER_MAE = 10.0`):** Filters out all `13` high-drift pairs (`10` `talklip` [8 train, 1 dev, 1 cal] and `3` `inswapper` [3 train]) in `paired_folds()` ([data/v5.py](../src/host_forensics/data/v5.py)), leaving exact post-filter train group counts of `mozaic: 9,735`, `lavdf: 2,326`, `ffpp: 1,809`, `inswapper: 665`, `liveportrait: 419`, and `talklip: 343`.
3. **Duration-matched development evaluation:** Caps paired `dev` clips to `min(dur_real, dur_fake)` inside `eval_items()` and `predecode_eval()` ([train_v5.py](../scripts/train_v5.py)) so 60 s genuine `LivePortrait` or 16 s genuine `TalkLip` clips are evaluated over the exact same window budget as their shorter edited counterparts during checkpoint selection. Calibration (`cal`) retains native clip durations.
4. **Generator rebalancing & pair-disjoint `FF++ c23` diversity (`--ffpp-root`):** Adds strictly pair-disjoint `FF++ c23` training (`< 720` both target and donor IDs, `1,809` pairs across `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, excluding `FaceShifter`) and rebalances visual-only sampling so `InSwapper` (`MOZAIC` + `MAVOS InSwapper`) drops from `66.5%` to `32.5%` in Phase 1 and from `34%` to `21%` in Phase 2 ([configs/v5_visual_baseline.json](../configs/v5_visual_baseline.json)).

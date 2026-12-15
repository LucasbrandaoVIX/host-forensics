# HoST v5.1 execution record (Flagship Single-Run)

Branched from `main` onto `exp/v5-1` (originally `v5.1`) on 14 December 2026 after auditing v5.0 (`paired_17` and `free_17`) and stopping the 12-run v5.0 ablation queue. Ablations are deferred; v5.1 runs one flagship parallelized training into `checkpoints/v5_1/flagship/` while keeping all v4 and v5.0 artifacts untouched.

## Audit Fixes Applied in v5.1

1. **Aspect-preserving HD decoding & native-resolution mouth crops (`src/host_forensics/data/v5.py`):**
   - Replaced blind `256×256` full-frame squashing with aspect-preserving decoding (max side ≤ `512` px).
   - Runs YuNet at native aspect-preserved `(w, h)` with a shot-cut jump guard.
   - Extracts `112×112` mouth crops directly from native aspect-preserved frames, and builds an adaptive square host-context crop (`~2.6×` face span for wide HD footage; full square for close-ups) shared identically across paired views `(o, e)` in normalized coordinates.
2. **Anti-shortcut temporal & codec normalization (`src/host_forensics/data/v5.py`):**
   - Switched fast mouth timeline to `20 Hz` (80 frames = 1:1 with 50 ms timeline bins), eliminating the 1-in-25 duplicate-frame giveaway between `24 fps` TalkLip reals and `25 fps` TalkLip fakes.
   - Added randomized virtual frame-rate jitter (`14–20 Hz`), independent per-view codec/scale/gamma/audio-bandwidth jitter (40% of pairs), proper RGB↔BGR OpenCV JPEG conversion, and independent video/audio stream termination.
3. **Balanced temporal event loss (`src/host_forensics/data/v5.py`, `src/host_forensics/models/v5.py`):**
   - Dense `event = 0` targets are assigned only on temporally annotated corpora (`LAV-DF`), preventing 85–90% one-sided negative frame pressure; balanced focal weighting (`alpha = 0.75` positive / `0.25` negative).
4. **Silent-video calibration fix & complete dev monitoring (`scripts/train_v5.py`, `scripts/predict_v5.py`):**
   - Replaced broken `score > -9999` filtering with explicit `has_valid` boolean masks.
   - Included TalkLip genuine clips in visual dev FAR, MOZAIC vocoded-RR controls in audio dev FAR, LAV-DF dev split, audio recall, AUROC, and composite selection (`0.75 * macro_vis + 0.25 * macro_aud`).
5. **Architecture & reliability upgrades (`src/host_forensics/models/v5.py`):**
   - 4-layer taps `(6, 12, 18, 24)` on both frozen DINOv3-L/16 and WavLM-Large (zero extra backbone FLOPs).
   - 3-kernel zero-DC SRM high-pass filters + 4-stage CNN in the 20 Hz `Mouth` branch.
   - Bounded `10 * tanh(z / 10)` residual with learnable channel gain in `Reference`, both-view `L_ref` supervision, 2-layer spatial + 2-layer temporal attention, and cross-domain genuine de-polarization (`pol_weight = 0.15`).
6. **Parallelized RTX 5090 single-run training (`scripts/train_v5.py`):**
   - True multi-process `DataLoader` (`16` spawn workers, `prefetch_factor=2`, plain NumPy IPC with main-process GPU transfer to stay within Docker's 64 MB `/dev/shm`), predecoded dev cache, `groups = 16` (`32` clips/step), `vision_chunk = 256`, `10,000` steps (`3,000` paired + `7,000` local = `320,000` clips), `lr = 3e-4` with 5% warmup + cosine decay.

## Measured Results (Flagship Run, `seed=17`)

Training completed `10,000` steps into `checkpoints/v5_1/flagship/`, with `best.pt` selected at step `7,000` (`224,000` clip views) under the composite development metric (`0.75 * macro_vis + 0.25 * macro_aud`).

### Development Split (Step 7,000 `best.pt`)

- **4-method visual recall @ 5% dev FAR (shared with v5.0):** `90.17%` vs `76.45%` in v5.0 `paired_17` (MOZAIC `96.88%`, InSwapper `91.38%`, LivePortrait `72.41%`, TalkLip `100%`; note that v5.1 processed twice as many clip views and changed the clean dev pool and selection criterion).
- **5-method visual recall (adding LAV-DF dev `85.71%`):** `89.28%`, visual AUROC `98.15%`, audio recall `100%`, visual bleed `2.27%`.

### Global Benchmark Suite v1 (`2,670` test entries across `9` panels)

Evaluated via [`scripts/global_benchmark.py`](../scripts/global_benchmark.py) on full lock `06e0a181307b08c492870bd43b8c0524ae8b635608fc3f44a1d0915f5cb56e8d`:

- **Visual macro summary (common 5% FAR controls):** `55.06%` macro recall, `73.11%` macro AUROC, `55.00%` worst-panel FAR (`8/9` panels above 5% FAR). Native operating point: `51.18%` macro recall, `47.50%` worst-panel FAR.
- **Per-panel visual AUROC / recall / FAR (common 5% FAR):**
  - `lavdf`: `98.77%` AUROC · `94.00%` recall · `5.33%` FAR (`8/150`)
  - `df40_14`: `87.60%` AUROC · `78.21%` recall · `13.75%` FAR (`11/80`)
  - `faceshifter`: `82.61%` AUROC · `68.75%` recall · `13.75%` FAR (`11/80`)
  - `lipsync_a`: `80.81%` AUROC · `26.67%` recall · `0.00%` FAR (`0/60`)
  - `celebdf_v2`: `78.58%` AUROC · `93.75%` recall · `51.25%` FAR (`41/80`)
  - `ffpp_c23`: `75.47%` AUROC · `46.67%` recall · `13.75%` FAR (`11/80`)
  - `google_dfd`: `54.66%` AUROC · `60.00%` recall · `55.00%` FAR (`44/80`)
  - `stress25`: `52.96%` AUROC · `12.00%` recall · `8.00%` FAR (`2/25`)
  - `thb_6`: `46.56%` AUROC · `15.50%` recall · `13.75%` FAR (`11/80`)
- **Audiovisual attribution & temporal localization:**
  - `lavdf` (native / common): `92.44%` / `87.56%` exact attribution, `92.00%` / `90.00%` FR visual hit, `6.67%` / `9.33%` FAR, `89.50%` AV-mAP (IoU `0.30–0.70`).
  - `stress25` (native / common): `31.00%` / `31.00%` exact attribution, `4.00%` / `4.00%` FR visual hit, `28.00%` / `32.00%` RF audio hit, `4.00%` visual bleed on RF, `8.00%` / `12.00%` FAR, `14.91%` AV-mAP.

## Post-Run Audit & Calibration Fix

The independent audit ([`docs/v5_1_results_audit.md`](v5_1_results_audit.md)) found that the original v5.1 calibration included 35 TalkLip recordings with unknown audio provenance (`audio=-1`), inflating the shared cutoff to `6.3516` and causing the original `scripts/predict_v5.py` to miss `0/150` visual-only LAV-DF edits when audio was present.

This branch resolves that mismatch by:
1. Requiring verified genuine labels (`audio == 0` / `visual == 0`) inside `fit_calibration` (`src/host_forensics/models/v5.py`).
2. Sharing one deterministic FP32 `decide_tracks` decision rule across `scripts/predict_v5.py`, `scripts/eval_v5.py`, and `src/host_forensics/benchmark/policy.py`.

Open gaps remaining after v5.1: cross-domain genuine FAR exceeds the 5% budget on external visual panels, localized LatentSync edits on `stress25` remain near chance, and matched multi-seed architectural ablations remain to be run. Experimental v5.2 training flags (`lora_rank`, `dual_host`, GPU `Diff-SBV`/`Vocos-SBV` in `src/host_forensics/models/sbv_v5.py`) are also included on this branch for follow-up evaluation under HoSTBench.

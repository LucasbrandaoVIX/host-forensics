# HoST v5.1 execution record (Flagship Single-Run)

Branched from `main` onto `v5.1` on 14 December 2026 after auditing v5.0 (`paired_17` and `free_17`) and stopping the 12-run v5.0 ablation queue. Ablations are deferred; v5.1 runs one flagship parallelized training into `checkpoints/v5_1/flagship/` while keeping all v4 and v5.0 artifacts untouched.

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
   - True multi-process `DataLoader` (`16` spawn workers, `prefetch_factor=4`, `pin_memory=True`), predecoded dev cache, `groups = 16` (`32` clips/step), `vision_chunk = 256`, `10,000` steps (`3,000` paired + `7,000` local = `320,000` clips), `lr = 3e-4` with 5% warmup + cosine decay.

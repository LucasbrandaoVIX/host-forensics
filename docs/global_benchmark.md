# HoSTBench global benchmark

> **Active scope:** Visual-only AI manipulations inside real recorded human videos (face swaps, facial reenactment, and full or localized lip-sync edits). See [research_scope.md](research_scope.md) and [hostbench_icml_goal.md](hostbench_icml_goal.md) for full scope boundaries.

**Decision to make.** Does the candidate separate AI-edited real videos from genuine recordings better than the baseline on the same frozen inputs, and how well does it hold its operating point across unseen domains? Compare every model on muted visual detection (`core` scope). Treat ~5% false-alarm rate (FAR) on common genuine controls as a practical reference guideline rather than a rigid pass/fail gate. Archived audiovisual comparisons remain available for legacy AV checkpoints but sit outside the active scope.

The [entry point](../scripts/global_benchmark.py) implements the [v1 release](../configs/benchmark_v1.json) without altering its frozen file lock. The full lock contains **2,670 test entries from 2,430 distinct files** plus 150 separate controls. Scope filtering in [scope.py](../src/host_forensics/benchmark/scope.py) and [hostbench.json](../configs/hostbench.json) cleanly separates the **18 in-scope visual cases (8 panels, 915 edited entries)** from the **12 out-of-scope synthesis cases (840 I2V/avatar edits)** and parked audio/AV conditions.

## Scope Audit of the Frozen v1 Inventory

Each file in the lock is hashed and immutable. To preserve full reproducibility with existing exports, HoSTBench v1 keeps all locked files intact and classifies every `(panel, generator)` cell by provenance:

| Panel | Scope status | Genuine | In-scope visual edits | Out-of-scope cells in lock | Notes & known v1 caveats |
|---|---|---:|---:|---|---|
| `ffpp_c23` | **Core** | 80 | 120 | — | 30 each: Deepfakes, Face2Face, FaceSwap, NeuralTextures (project split IDs 860–999) |
| `faceshifter` | **Core** | 80 | 80 | — | FaceShifter on FF++ footage; shares 80 genuine clips with `ffpp_c23` / `df40_14` |
| `celebdf_v2` | **Core** | 80 | 80 | — | Celeb-real & YouTube-real vs. Celeb-synthesis; includes 1 single-frame real clip (`id27_0005.mp4`, 0.033 s) |
| `google_dfd` | **Core** | 80 | 80 | — | Genuine vs. manipulated actor sequences |
| `df40_14` | **Mixed (8/14 core)** | 80 | 320 | 240 (`out_of_scope_synthesis`: HeyGen, HyperReenact, MCNet, OneShot, SadTalker, TPSM) | 8 face-swap methods are `core`; 5 single-image talking-head methods and commercial studio avatar (`HeyGen`) are excluded from `core` metrics. Shares 80 FF++ genuine clips |
| `lipsync_a` | **Core** | 60 | 60 | — | LatentSync lip-sync pairs on VFHQ/HDTF real recordings; no edit-interval ground truth |
| `lavdf` | **Core (visual)** | 150 | 150 | 150 (`out_of_scope_audio`: `joint` FF) | Partial-clip visual edits with verified edit intervals (`visual` FR in-scope) |
| `stress25` | **Core (visual)** | 25 | 25 | 50 (`out_of_scope_audio`: `F5-TTS` RF, `LatentSync+F5-TTS` FF) | ~1 s localized LatentSync edits with verified intervals; 16 sources also appear in `lavdf` |
| `thb_6` | **Out-of-scope synthesis** | 80 | 0 | 600 (`out_of_scope_synthesis`: AniPortraitAudio/Video, EmoPortrait, Hallo, Hallo2, LivePortrait) | Single-image portrait animation (I2V); excluded from `core` metrics and kept only as diagnostic |

**Controls & provenance caveats:**
- The 150 common controls (`50` normalization + `100` calibration) come from verified genuine sources (`112` MOZAIC, `19` FreeVC originals, `19` InSwapper originals). They are disjoint from test files by hash, though they overlapped prior v5 calibration.
- `ffpp_c23`, `faceshifter`, and `df40_14` reuse the same 80 FF++ originals (`df40_14` also has a collection shift between DF40 swaps and FF++ originals).
- Ground-truth pixel masks are not bundled in the v1 raw-video lock; spatial localization (`mIoU` / `F1`) is evaluated separately on mask-annotated sets (e.g., FF++ / FaceShifter masks) until a v2 lock adds verified mask paths.

## Objectives & Decision Rules

1. **Primary metric — In-scope visual AUROC (`scope="core"`):** Compute binary AUROC within each in-scope generator cell, average generators equally within each panel, and average equally across all 8 in-scope panels. Always inspect per-panel and per-family numbers (swaps, reenactment, full lip-sync, localized lip-sync) alongside the macro mean.
2. **Operating-point stability (5% FAR reference guideline):** Fit one frozen cutoff on the 150 independent genuine controls (50 norm + 100 cal, rank `ceil((100 + 1) * 0.95)`) and report **in-scope macro recall**, **per-panel FAR**, and **worst FAR**. Treat 5% FAR as a practical reference guideline—flag panels exceeding 5% transparently rather than using them to disqualify models from ranking or comparisons.
3. **Secondary metric — Visual temporal localization (`tAP@50/75/95`):** On panels with verified edit intervals (`lavdf` visual, `stress25` LatentSync), report visual temporal average precision across standard IoU thresholds `0.50`, `0.75`, and `0.95` (plus the legacy `0.30–0.70` mean). Use top 5 proposals per recording after overlap suppression, including genuine negatives.
4. **Paired uncertainty:** Report 95% paired bootstrap confidence intervals (2,000 source-group resamples strictly on `core` cells) for both **Δ AUROC** and **Δ Recall** (with and without resampling the 100 calibration controls).
5. **Archived audiovisual mode:** Legacy AV checkpoints can still be inspected in `av` mode (`RR`, `FR`, `RF`, `FF`, attribution, bleed, `AV-mAP`), kept cleanly separated from the default visual-only evaluation and dashboard view.

### Identical Evaluation Contract

- Decode raw videos in 4-second windows with 2-second stride (appending the last possible start once; scoring short clips once) and take the maximum raw visual score across windows.
- `global_benchmark.py` and single-video inference share the same decision code ([policy.py](../src/host_forensics/benchmark/policy.py)).
- **Common** policy fits normalization and cutoff identically per model on the 150 locked controls; **Native** policy applies each checkpoint's own saved calibration.

## Runbook

Run from the repository root with the local virtual environment:

```bash
export PYTHONPATH=data/v5/runtime:src
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
CLI=scripts/global_benchmark.py
D=eval_results/global_v1

# Verify the frozen v1 lock
$PY "$CLI" verify --lock "$D/full.json"

# Score a checkpoint strictly in visual-only mode (active scope)
$PY "$CLI" run --visual-only --lock "$D/full.json" --name v5.3-visual \
  --checkpoint checkpoints/v5_3/visual_baseline/calibrated.pt \
  --exposure "Visual-only paired training (MOZAIC, MAVOS subset, TalkLip, LAV-DF)" \
  --cache "$D/cache" --out "$D/v53-visual.full.json"

# Compare exports on in-scope edited real videos (default --scope core; use --scope all for unfiltered)
$PY "$CLI" compare --scope core --lock "$D/full.json" --out "$D/comparison.core.json" \
  "$D/v51.full.json" "$D/v53-visual.full.json"

# Single-video visual-only inference (default --mode visual)
$PY "$CLI" predict --checkpoint checkpoints/v5_3/visual_baseline/calibrated.pt \
  --report "$D/comparison.core.json" /path/to/recording.mp4
```

### Explore Results in HoSTBench Dashboard

```bash
python3 scripts/hostbench.py --serve
# Or export a standalone HTML snapshot:
python3 scripts/hostbench.py
```

The dashboard defaults to **Muted video (active scope)** filtered to **In-scope: edited real video** (`8` panels, `18` generators, `915` edited clips), sorted by **AUROC**, with **Grade** (`A–F`, `0–100`, combining AUROC and balanced accuracy), **Recall**, and **Visual tAP (50/75/95)** shown side by side. Per-benchmark false-alarm counts remain accessible by expanding any model row. Out-of-scope synthesis (`thb_6`, 6 `df40_14` generators) and archived audio+video results remain accessible via the `Scope` and `Input` selectors.

## Adding External Visual Baselines & Future v2 Lock

- **External visual baselines (e.g., Effort, GenD):** Export label-free muted jobs via `$PY "$CLI" jobs --visual-only --lock "$D/full.json" --out "$D/jobs.visual.json"`, score raw videos with the exact 4 s / 2 s window aggregation, and pass the resulting JSON to `compare --scope core`.
- **Planned v2 lock upgrades (keep v1 immutable):** Drop single-frame corrupt clips (`< 0.5 s`), remove out-of-scope I2V/avatar generators from the default lock, use official FF++ and Celeb-DF test splits plus source-disjoint external corpora (`RTFS-10K`, visual-only `AV-Deepfake1M++` once approved), eliminate source overlap between `lavdf` and `stress25`, and add verified ground-truth pixel mask paths for spatial localization.

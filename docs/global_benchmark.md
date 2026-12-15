# HoSTBench global benchmark

**Decision to make.** Does the candidate find more edited videos than the incumbent at the same false-alarm budget, on the same inputs? Compare every model on muted visual detection. Compare audiovisual models separately on correct track attribution and localization. Keep the original detector's operating point visible alongside the common calibration.

The [entry point](../scripts/global_benchmark.py) implements the [v1 release](../configs/benchmark_v1.json). It selects no examples during a model run. The full lock contains **2,670 test entries from 2,430 distinct files** plus 150 separate controls. A recording can be a genuine reference for several panels. The smoke lock tests wiring only.

## Literature protocols and the project release

| Benchmark family | Established comparison | What v1 can support locally |
|---|---|---|
| [FaceForensics++](https://arxiv.org/abs/1901.08971) | Use the [published pair splits](https://github.com/ondyari/FaceForensics/tree/master/dataset/splits), report compression level and separate within-set and cross-method performance. | Four c23 methods and a separate FaceShifter panel. The existing experiments used target IDs 860–999. These are **project splits**. Other IDs in a pair may have been seen. |
| [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench), [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics), [DFDC](https://arxiv.org/abs/2006.07397) | A common transfer experiment trains on FF++ c23, then tests on other corpora including Celeb-DF v2, Google DFD, DFDC and DFDC Preview. Separate frame and video AUROC. | Balanced samples of Celeb-DF v2 and Google DFD. Training exposure varies. No official Celeb-DF test-list or DFDC result is claimed. |
| [DF40](https://proceedings.neurips.cc/paper_files/paper/2024/hash/34239f60eca7ce9bee5280aaf81362d8-Abstract-Datasets_and_Benchmarks_Track.html) | Distinguish manipulation methods, source domains and generation types. | Fourteen available generators with a shared FF++ negative set. A diagnostic of transfer with possible dataset cues. The full DF40 protocols require the original splits and negative pools. |
| [LAV-DF](https://github.com/ControlNet/LAV-DF) and [AV-Deepfake1M](https://github.com/ControlNet/AV-Deepfake1M) | Video detection and temporal localization are different tasks. Report [temporal AP at 0.50, 0.75 and 0.95, and average recall at fixed proposal budgets](https://openaccess.thecvf.com/content/CVPR2026/papers/Cao_Structural-Semantic_Perception_for_Diffusion-Guided_Temporal_Forgery_Localization_CVPR_2026_paper.pdf). | LAV-DF test subset with track-specific AP. Official full-test, union-event and AR results require a separate reproduction using the release evaluation code. |
| Project stress panels | Diagnose weak transfer, short edits, wrong-track flags and out-of-scope generation. | LipSync-A sample, localized LatentSync plus F5-TTS and six TalkingHeadBench generators. Repeatedly inspected panels cannot certify blind generalization. |

Use two distinct reporting tracks. **Iteration comparisons** use the fixed v1 videos below with each model's own input requirements. **Literature replications** must also match training data, splits, encoding, crops, frame count, inference budget, aggregation and metric implementation. Never copy an old aggregate into the v1 comparison. No claim of an unseen family follows from evaluating a different dataset.

## Fixed test inventory

Each file is hashed. The lock contains relative paths, labels, source keys, split, generator, intervals in seconds where verified, and video duration. The tracked config pins the two release digests, root mappings, seed 17, snapshot revisions in paths and generator lists. Keep the actual locks and authorized media locally. Moving a root does not affect the digest. A different file at the same path fails verification.

| Panel | Genuine | Edited | Generator cells or conditions |
|---|---:|---:|---|
| ffpp_c23 | 80 | 120 | 30 each from Deepfakes, Face2Face, FaceSwap and NeuralTextures |
| faceshifter | 80 | 80 | FaceShifter |
| celebdf_v2 | 80 | 80 | Celeb-real and YouTube-real against Celeb-synthesis |
| google_dfd | 80 | 80 | Original and manipulated sequences |
| df40_14 | 80 | 560 | 40 each from BlendFace, DeepFaceLab, FSGAN, FaceDancer, HeyGen, HyperReenact, InSwapper, MCNet, MobileSwap, OneShot, SadTalker, SimSwap, TPSM and UniFace |
| thb_6 | 80 | 600 | 100 each from AniPortraitAudio, AniPortraitVideo, EmoPortrait, Hallo, Hallo2 and LivePortrait |
| lipsync_a | 60 | 60 | Staged LatentSync pairs. Interval ground truth unavailable |
| stress25 | 25 | 75 | One original, visual-only LatentSync, audio-only F5-TTS and joint edit per source. Excludes the full-clip variant |
| lavdf | 150 | 300 | 150 each of genuine, visual-only and joint. No audio-only group in this sample |

Four panels reuse the same 80 FF++ originals. Each video is scored once per input mode. Genuine reuse does not create 320 independent observations. The test inventory retains very short clips, including a single-frame Celeb-DF original. Changes to inclusion rules require a new release. The two AV panels share some source footage. When source lineage is unknown the file key is a proxy. Duplicate and group checks cannot prove identity independence. The control pool is restricted to one native recording per known source with both labels genuine in the staged v5 calibration manifest. It excludes unknown TalkLip audio. The 150 controls comprise 112 MOZAIC, 19 FreeVC and 19 InSwapper source originals. They are distinct from the test files but may have contributed to checkpoint calibration before. Verify original training lineage separately.

## Objective and decision rules

1. **Primary cross-version endpoint.** On the full common visual track, calculate recall within each generator using a strict fixed cutoff. Average generators equally within each panel, then panels equally across all nine. The score is a broad diagnostic. Also read the two LatentSync panels separately before claiming better local lip editing detection. Some DF40 and TalkingHeadBench videos fall outside the recorded-host task.
2. **False-alarm constraint.** The target is 5% genuine-video FAR. Report every panel's observed FAR, count, worst FAR and all panels over budget. A higher recall with exceeded budgets fails the fixed-budget claim. With 25 stress sources a single false alarm is four percentage points. Interpret observed rates with their sample sizes. Avoid per-panel refitting.
3. **AV endpoint.** RR, FR, RF, FF encode genuine (R) or edited (F) video first, audio second. Report overall detection, track AUROC, exact attribution, the confusion matrix, correct track recall on FR and RF, wrong-track flags, and both-track recall on FF. Missing conditions are unavailable. AV detection of a joint edit by audio alone is not a visual hit. Visual-only models have no AV score.
4. **Evidence and ranking.** Report video AUROC, average precision, interpolated EER with tied scores grouped, and class counts. For reliable intervals report AP per track at temporal IoU 0.30 through 0.70 in 0.05 steps plus 0.75 and 0.95. The nine-threshold mean and its equal-track AV mean are project metrics. Use the top five proposals per track after overlap suppression. Include pristine negatives and proposals below the decision threshold. Unknown intervals get no temporal metric.
5. **Paired comparison.** The first export is the baseline. Report the difference in primary recall and a 95% percentile interval with 2,000 paired source-group resamples inside each generator cell. This conditions on the fitted thresholds and available source keys. Dependence across cells, calibration uncertainty and training randomness are outside this interval. For a paper claim, repeat with matched training budgets, multiple seeds, better source linkage, a fresh untouched test panel and calibration resampling.

### What is identical across models

- Decode the same raw videos. The visual mode mutes audio and uses all visual-only panels plus RR and FR from the two AV panels. The AV mode retains audio for all labeled AV examples. Only AV-capable models participate in the latter comparison. Muting controls simulates absent audio and does not establish natural silent-video coverage.
- Evaluate four-second windows at two-second strides, append the last possible start once, and score short recordings once. Keep the maximum raw score for each valid track. A complete AV run has 3,080 distinct recording and mode combinations and 17,812 windows. A visual model has 2,380 combinations and 15,584 windows. Reject changes in counts or membership, invalid scores and missing required tracks. No selective dropping.
- Use the same locked source sets and [decision code](../src/host_forensics/benchmark/policy.py) for evaluation and single-video inference. **Common** fits each model separately on identical controls. Estimate per-track mean and population standard deviation from 50 normalization recordings. On the other 100, sort the maximum normalized track score per recording. Use the 96th smallest value, the rank given by `ceil((100 + 1) * 0.95)`. Flag only scores strictly greater than this cutoff. Fit muted and AV modes separately. Reject a constant channel. Test labels never enter this fit.
- **Native** uses the current inference interpretation of each checkpoint. The v5 adapter calls the same `decide_tracks` as [predict_v5.py](../scripts/predict_v5.py), including the joint margin adjustment when available. Under this working tree's v5.2 code, v5.1 marginal thresholds have a zero joint adjustment. This differs from the original v5.1 predictor in the [prior audit](v5_1_results_audit.md). Keep that historic result separate. Legacy HoST-MoE uses the saved visual/audio thresholds and scales. The global predictor uses the same all-window aggregation as the global report.
- V5 uses FP32 and pinned encoders. v5.0 uses the original square 256-pixel decode. v5.1 and v5.2 preserve aspect ratio. Legacy models use the existing CLI's center crop, the checkpoint frame count and resolution, and the model's inference precision. Native preprocessing and compute differ. A raw-video comparison evaluates the pipeline as a whole. It cannot isolate architecture alone.

## Runbook

Run from the repository root. Install the project with `.[benchmark,hub,dev]` in a compatible environment. FFmpeg, FFprobe, the pinned cached encoders, YuNet, media and metadata are required for local inference. This workspace has PyAV and PyArrow staged under `data/v5/runtime`. The commands below use that setup.

```bash
export PYTHONPATH=data/v5/runtime:src
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
CLI=scripts/global_benchmark.py
D=eval_results/global_v1
$PY "$CLI" verify --lock "$D/full.json"
```

On a new checkout build the local locks once with `$PY "$CLI" freeze --profile full --out "$D/full.json"` and the analogous smoke command. Inputs are read from the configured staging areas, including temporary directories. Preserve them on durable authorized storage before cleanup. Rebuilding from a changed cache is rejected when the release digest differs. Pass `--config PATH` before the subcommand to relocate the roots. All writers require fresh output paths.

```bash
$PY "$CLI" run --lock "$D/full.json" --name v4-av \
  --checkpoint checkpoints/v4_sota/v4_av_clip336_stopgrad/host_moe_calibrated.pt \
  --exposure "LAV-DF training, previous stress evaluation" \
  --cache "$D/cache" --out "$D/v4-av.full.json"
$PY "$CLI" run --lock "$D/full.json" --name v5.1 \
  --checkpoint checkpoints/v5_1/flagship/calibrated.pt \
  --exposure "MOZAIC, MAVOS subset, TalkLip, LAV-DF. Prior test exposure." \
  --cache "$D/cache" --out "$D/v51.full.json"
$PY "$CLI" compare --lock "$D/full.json" --out "$D/comparison.full.json" \
  "$D/v4-av.full.json" "$D/v51.full.json"
$PY "$CLI" predict --checkpoint checkpoints/v5_1/flagship/calibrated.pt \
  --report "$D/comparison.full.json" --mode av /path/to/recording.mp4
```

Omit `--report` to use native inference. Use `--mode visual` to reproduce the muted board. Use `--mode auto` for ordinary single-video use. The common-policy report must match the release and checkpoint SHA-256. Resume an interrupted full run with the same cache and output arguments. Cache reuse requires the same protocol, lock, checkpoint, package source digest and recorded environment. Use fresh caches after changing external decoder binaries, detectors or frozen weights. Timings with cache hits are not throughput benchmarks.

For wiring checks, replace the lock with `smoke.json` and choose fresh outputs. The smoke set uses one example per required condition or generator. It lacks calibration sources and has no global ranking. The local two-model smoke comparison exercised 43 distinct scoring requests and 259 windows per model. No accuracy conclusion follows.

## Historical run after v5.2

Run `bash scripts/launch_global_history.sh` from the project root to start or resume this local queue. It requires the staged media, full lock, calibrated files from [the history roster](../configs/benchmark_history.json), v5 manifests, tmux, and the training machine's CUDA environment. The queue runs in the `history` session on tmux socket `host-global-v1`. The machine must stay on, with staged media under `/tmp` intact. The launcher saves a private copy of the scoring code and configs on first use. Restarts use the same copy.

The [supervisor](../scripts/run_global_history.py) waits for both `complete.json` and `calibrated.pt`, then checks the total training steps, selected checkpoint and calibration. Interrupted training leaves the job waiting. The selected v5.1 and v5.2 have priority in the queue. The launcher starts up to three worker groups on the same GPU by default. Set `HOSTBENCH_WORKERS` to a value from 1 to 4 to adjust the limit when starting the queue. Before admitting a worker, the supervisor estimates its memory needs, reserves room for allocations still due from active workers, and leaves 3 GiB of additional headroom.

A worker handles one model or a group of compatible legacy models. Identical FFmpeg windows within a group share a bounded in-memory decode cache. Each detector still sees one window at a time. Failed models retry individually with the GPU to themselves and reuse the completed recordings in their cache. Each model must cover the full applicable lock to enter the ranking.

The local output directory is `eval_results/global_v1/history/`. Review `leaderboard.md` for the current rankings and paired audit, `report.json` for all metrics and deployable policies, `status.json` and `queue.log` for progress, and `exports/` for raw scores. The [overlap check](../scripts/audit_global_overlap.py) compares raw files by size and SHA-256 against the four available v5 manifests. Test files had zero byte matches. All 150 controls reappear in prior calibration. Related source footage, identities and pretrained data remain possible sources of overlap.

**Coverage.** The 25 historical calibrated files and the upcoming v5.2 selection give 26 policies for 24 weight sets. The 19 legacy stage-one files matched every non-calibrator tensor in their calibrated counterparts. Two v5.1 pairs share weights. The worker verifies equality of model configs, selected steps and all tensors before reusing scores for a calibration alternative. Keep those alternatives in the native tables. The primary comparison uses the selected step 7,000 v5.1 checkpoint. The step 10,000 unified v5.1 is a sensitivity comparison. Raw training snapshots, the interrupted v5 paired seed 43 and historical post-hoc score fusions have no separate calibrated model here. The v5.0 trainer, decoder and model from local Git objects `c4f3b99`, `80e5055` and `32b2cf9` reproduce the stored combined SHA-256. The [archived inference code](../src/host_forensics/benchmark/v50.py) preserves the original model and decode path.

**Assessment.** Predeclare the comparisons in the roster before making rankings. Report common visual recall changes with the standard conditional interval and an additional paired 2,000-draw interval that resamples the 100 cutoff recordings with replacement, preserving model pairing. For a single track the positive affine normalization cancels in the ranking. This permits computing the resampled cutoff directly in raw units. Require both intervals to support a positive change and both models to satisfy the observed 5% budget on every visual panel for a supported fixed-budget gain. Changes in AV false alarms, attribution, wrong-track flags, joint hits and temporal mAP are separate descriptive checks. Previously examined panels, training variation and uncorrected secondary comparisons limit generalization claims.

## Explore results in HoSTBench

Run `python3 scripts/hostbench.py --serve` and open the localhost URL it prints. The dashboard refreshes as the historical queue publishes results. Run `python3 scripts/hostbench.py` for a standalone HTML snapshot under `eval_results/global_v1/history/`. Filter by manipulation suite, panel, generator, benchmark year, generator year, and difficulty. Choose which suites appear as columns and expand any model for per-generator results. Explicitly select audio + video for audio-only and joint edits. The model list shows queued checkpoints and alternate calibration policies.

The [catalog](../configs/hostbench.json) describes cases already in the release. The dashboard reuses each benchmark’s locked genuine cohort and the recorded operating point. Filters change the diagnostic view. The official full-lock scores and paired audit still come from the queue. Difficulty uses three fixed reference models per input mode and appears when all three have complete scores. The [research goal](hostbench_icml_goal.md) specifies a future model experiment and separate evidence for publication.

## Add models and datasets

- Use the embedded config adapter for compatible calibrated HoST-MoE checkpoints. The v5 adapter handles the current v5.1 and v5.2 formats with pinned encoders, including trainable LoRA weights. The archived v5.0 adapter checks the trainer, data and model fingerprint recorded in the checkpoint and requires all non-frozen tensors.
- For an external model, run `$PY "$CLI" jobs --lock "$D/full.json" --out "$D/jobs.json"` with `--visual-only` if applicable. The job list omits label fields. File paths can still leak labels, so use only decoded media in a detector. Follow the fixed starts and aggregation above. Return JSON with `protocol` and `digest` from jobs, unique `name`, checkpoint fingerprint `checkpoint`, training/test history `exposure`, booleans `audio` and `temporal`, and `predictions` keyed exactly by the job keys. Each prediction has `scores: [visual, audio]` with larger scores indicating manipulation and null audio for muted jobs, plus the integer `windows` count. Temporal models add `proposals` as two lists of up to five objects with `start`, `end` in seconds and `event_logit` as ranking score. Native policy metadata is optional on full exports. Pass exports together to `compare`. Structural checks cannot verify an external model's actual preprocessing or training exposure.
- For the next release, keep v1 unchanged. Add authoritative split manifests for FF++ c23/c40 and Celeb-DF, full DFD, DFDC and Preview where licensed. Add source-matched DF40 controls, unseen editing families and duration/codec strata. Implement official union-event AP/AR for full LAV-DF and AV-Deepfake1M where available. Add a distinct spatial-mask protocol for eligible models. Publish coverage and exclusions. Freeze before model selection, assign new digests, and rerun all baselines.
- For each new iteration run the smoke suite in development, freeze checkpoint selection before full evaluation, and archive the lock, predictions, calibration and comparison report. Keep any repeatedly inspected full release as a regression suite. Reserve independent data for confirmatory claims.

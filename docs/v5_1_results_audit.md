# HoST v5.1 flagship audit

**Decision — Keep this checkpoint for research. Do not promote it as a reliable detector of localized edits.** The development gains are encouraging, and LAV-DF localization is strong. The shipped prediction rule missed the visual track on every visual-only LAV-DF example in this audit. Visual ranking on localized LatentSync in the stress set remains close to chance even before choosing a threshold.

I replayed all six benchmark sections from `checkpoints/v5_1/flagship/calibrated.pt` at step 7,000. All reported benchmark fields matched `external_eval.json` at the published precision. The [aggregate record](v5_1_results_audit.json) includes file hashes, window counts and confusion matrices. The [research plan](v5_research_plan.md#5-what-would-count-as-success) sets the main goal as recall on held-out local edits at a 5% genuine-video false-alarm rate (FAR).

## 1. The evaluation and prediction rules give different answers

The [external evaluator](../scripts/eval_v5.py#L179) subtracts a separate cutoff from each standardized track score before taking the maximum. Its cutoffs are 1.1935 for vision and 6.3516 for audio. The [predictor](../scripts/predict_v5.py#L69) applies 6.3516 to both tracks when audio is present. It uses 1.1935 only for silent video. These rules change both the flags and the ranking of clips.

| Sample and decision rule | Overall AUROC | Correct track attribution | Visual hits on visual-only edits | Genuine clips flagged |
|---|---:|---:|---:|---:|
| LAV-DF, evaluator, up to 3 windows | 98.06% | 90.67% | 135/150 | 9/150 |
| Same scores, shared cutoff | 97.15% | 32.67% | 0/150 | 3/150 |
| LAV-DF, separate cutoffs, all windows | 98.57% | 92.00% | 139/150 | 10/150 |
| LAV-DF, predictor rule, all windows | 97.49% | 32.67% | 0/150 | 3/150 |
| Stress, evaluator | 58.85% | 31.00% | 1/25 | 2/25 |
| Stress, predictor rule | 70.19% | 31.00% | 0/25 | 1/25 |

I scored the 461 windows omitted on 161 LAV-DF videos and merged the track maxima across all 1,606 windows. This is a batched replay of the predictor's rule. I also ran the single-video predictor directly on the highest-scoring visual-only example from the capped evaluation. It returned clean with visual score 6.0552 and full mouth tracking coverage. Small score differences occur between batch settings.

With all windows and the predictor rule, 143 of the 150 visual-only edits were called clean. The other seven triggered audio alone. All 150 joint edits triggered audio alone. **High AUROC can coexist with unusable visual decisions.** The visual scores rank edits well on LAV-DF, but even the largest observed visual score of 6.07 falls below the shared cutoff.

### Calibration diagnosis

- [Training](../scripts/train_v5.py#L506) checks for a decoded stream when fitting the final cutoffs. It does not also require a known genuine label. All 185 calibration videos had audio, including 35 TalkLip originals marked `audio=-1` by the [data loader](../src/host_forensics/data/v5.py#L148). Stream validity and label certainty answer different questions.
- In all three calibration replays, all ten highest audio scores came from those 35 files. The ninth highest determines the cutoff. These files may be genuine. Their audio provenance needs verification. The audio standard deviation fitted on development data was only 0.1741.
- Using the saved cutoffs on the trainer replay, separate flags triggered on 17/185 calibration clips (9.19%) and the shared rule on 9/185 (4.86%). These are in-sample diagnostics. Combining two marginal 5% tests does not enforce a 5% joint budget. Simply switching the predictor to the evaluator's rule would leave this problem open.
- Refitting on the same 185 recordings did not reproduce the stored cutoffs exactly. The shared cutoff was 6.3764 in a 4-window batch replay, 7.6546 with the trainer's 16-window configuration and 7.1303 with the evaluator's 16-window configuration. The corresponding visual cutoffs were 1.1545, 1.1449 and 1.1451. The cause is unresolved. Restricting the trainer replay to 150 recordings labeled genuine on both tracks moved the shared cutoff to 1.6569. This sensitivity check changes the population and is not a proposed replacement threshold. All benchmark comparisons above use the original saved cutoffs.
- No silent recording contributed to calibration. The visual cutoff was estimated on recordings with sound. No LivePortrait or LAV-DF recording contributed either. The marginal cutoff needs validation on silent and long recordings.

## 2. Which v5.0 problems improved?

The preceding completed v5.0 runs were `paired_17` and `free_17`. Their saved development reports allow a descriptive comparison on the four common visual methods. No matching v5.0 external evaluation was available.

| Development visual recall | v5.0 paired | v5.0 free | v5.1 paired |
|---|---:|---:|---:|
| InSwapper | 53.45% | 48.28% | 91.38% |
| LivePortrait | 58.62% | 58.62% | 72.41% |
| MOZAIC | 93.75% | 89.06% | 96.88% |
| TalkLip | 100% | 100% | 100% |
| Four-method mean | 76.45% | 73.99% | 90.17% |

The apparent paired gain is **13.72 percentage points**. The common development manifests match, but the clean pool, cutoff calculation, selection criterion and compute budget changed. At step 7,000 v5.1 had processed 224,000 clip views versus 112,000 in v5.0 paired. The new five-method mean is 89.28%, including 12/14 visual-only LAV-DF examples. The 91.96% selection score blends visual and audio recall. It is neither accuracy nor a held-out result. The [selection code](../scripts/train_v5.py#L240) uses development cutoffs and a separate shared cutoff for bleed. LivePortrait still had 5/19 genuine false alarms and InSwapper 4/40. Source deduplication across methods makes those denominators smaller than the positive counts.

| Issue in the [execution record](v5_training.md) | Audit finding |
|---|---|
| Distorted HD inputs | Aspect-preserving decode and square context crops are implemented. The HD shape test passed. Mouth crops use frames capped at 512 pixels on the long side. The independent contribution to recall is unknown. |
| TalkLip duplicate frames and shortcuts | Zero consecutive exact duplicates in the first window of all 68 development videos. The original files still separate perfectly by frame rate (24 vs 25) and sample rate (44.1 vs 48 kHz). Only 7/34 edits filled 80 bins versus 30/34 originals. Metadata separation alone does not prove the model uses it. |
| TalkLip sensitivity to duration and compression | In a post hoc check, both members of each pair were truncated to the shorter duration, up to four seconds from the start. With the saved visual cutoff, 34/34 edits and 0/34 originals triggered, both before and after applying JPEG quality 70 to both sides. The shared cutoff detected 28/34 in both conditions. This is useful within-method evidence. It does not establish transfer or rule out other encoding cues. |
| Dense negatives and localization | Unannotated frames now have ignored targets. Focal weights and both-view reference supervision are implemented. The evaluator's three-threshold AV mAP was 82.32% on sampled LAV-DF and 16.61% on stress. Localization remains weak on novel edits. |
| Missing audio and cross-track flags | Explicit validity masks and modality independence passed tests. On stress, changing audio left every paired visual score unchanged. At the separate cutoff, visual flags on audio-only edits fell to 1/25, equal to the genuine count. Low visual sensitivity also limits the meaning of this result. |
| Parallel training and model upgrades | Four encoder taps, high-pass filters, bounded residual, attention layers and genuine-score variance penalty are present. The penalty pools genuine scores within a microbatch without using domain labels. The loader actually uses prefetch 2 and manual pinning, despite the record saying prefetch 4 and loader pinning. No matched v5.1 free-gate or multi-seed result isolates the architecture's effect. |

## 3. External performance and generalization

**Localized LatentSync remains unresolved.** On 25 paired sources the visual AUROC was 53.28% (95% paired-source percentile interval 48.64–59.20%, 10,000 resamples, seed 17). The only source triggering a visual flag under the separate cutoff also triggered on its unedited original. Full-clip LatentSync reached 70.08% AUROC and 3/25 visual hits. F5-TTS audio-only edits reached 85.76% audio AUROC and 7/25 audio hits. The shared rule flagged only 15/75 edited core clips on either track.

**Additional LipSync-A check.** The separately staged LatentSync sample showed better ranking. Visual AUROC was 82.19% and the edited clip scored higher in 53/60 manifest pairs. At the saved visual cutoff, the model detected 11/60 edits (18.33%) and flagged 0/60 originals. All recordings had audio. Applying the shared cutoff to the same visual scores detected just 1/60 edits and flagged 0/60 originals. The two-window cap affected 44/120 clips. This manifest contains paths and variants without original source IDs or edit intervals, so source independence and equivalence to localized stress edits are unverified.

The [v4 AV record](../paper/figures/v4_sota_results.json#L832) used the same 100 source/condition combinations with different preprocessing and fusion. Its stress AUROC was 79.33%, attribution 44%, FAR 16% and visual flags on audio-only edits 64%. The v5.1 evaluator reduces false alarms at the cost of weaker detection. For a closer localization comparison, recomputing v5.1 on the nine IoU thresholds used by v4 yields 15.68% stress AV mAP versus v4's 29.57%. The v5.1 evaluator uses three thresholds despite its comment claiming identical protocol. Proposal generation also differs.

| Visual benchmark | AUROC | Visual recall | Genuine FAR | Videos with skipped windows |
|---|---:|---:|---:|---:|
| DF40, 14-generator mean | 88.20% | 70.89% | 6/80 (7.50%) | 589/640 |
| FaceShifter | 85.42% | 62.50% | 7/80 (8.75%) | 160/160 |
| Celeb-DF v2 | 78.30% | 86.25% | 36/80 (45.00%) | 158/160 |
| Google DFD | 66.64% | 41.25% | 17/80 (21.25%) | 160/160 |

These are visual-only decisions using up to two windows. InSwapper was in training. DF40 pairs its generators with FF++ genuine clips from a different collection and includes several kinds of manipulation. The 14-generator average cannot establish unseen-family local-edit performance. Recall varies from 22.5% on TPSM to 95% on several swaps. Celeb-DF false alarms affected both genuine subsets (27/59 Celeb-real and 9/21 YouTube-real).

LAV-DF was used during training and selection. The test replay contains 450 clips from 417 source paths, sampled from 1,346 locally available test files, with no audio-only edits. Fifteen of the 25 stress source IDs also appear as source recordings in that sample. The stress set was inspected before v5.1. Treat these as related diagnostics. The strong LAV-DF result cannot substitute for an untouched family test.

## 4. Verification and next decisions

- The code and manifest digests match the flagship config. No shared source keys or exact paths were found between train, development and calibration. MOZAIC source and target IDs and video keys were disjoint across those splits. These checks do not establish cross-corpus identity or content independence.
- The training log ends with a worker failure while opening the training script for calibration after step 10,000. The last checkpoint confirms step 10,000. Step 7,000 wins the logged selection rule. Its finite tensors match the calibrated model exactly. The later completion record and external report agree on the saved calibration. Preserve the recovery log and raw calibration scores going forward.
- All 23 tests passed, including five v5.1 tests, using the local virtual environment with `data/v5/runtime:src:scripts` on `PYTHONPATH`. PyAV and PyArrow are staged locally and absent from the project dependency list. The evaluated `scripts/eval_v5.py` and v4 AV results were local workspace changes at audit time. The checkpoint and external report are Git-ignored. The aggregate JSON records the evaluator and checkpoint hashes. The evaluator gained an optional LipSync-A section during the audit. Its original six benchmark sections were replayed before that change.

**Priorities before further training**

1. Verify genuine audio labels. Freeze one decision function for evaluation and prediction, including window aggregation, validity and score normalization. Choose the relative track scaling on development data, then calibrate the maximum once on independent verified genuine recordings. Add parity tests for visual-only edits with sound, missing audio, long clips and joint false alarms.
2. Confirm the same 5% budget on independent genuine clips by domain, audio presence and duration. Report correct-track hits and false alarms together. Keep the existing stress cohort diagnostic and reserve new sources and editing families for confirmation.
3. Run matched v5.1 paired and free-gate comparisons with equal compute, multiple seeds, common encoding controls and source-grouped intervals. Defer claims about the gate or general superiority until those comparisons are available.

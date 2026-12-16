# HoSTBench Research Goal for ICML

> **Active scope:** Visual-only detection (primary) and spatio-temporal localization (secondary) of AI facial manipulations inside real camera-captured videos. See [research_scope.md](research_scope.md) for full scope boundaries and parked future extensions (general scene/object edits and audio-visual forensics).

## Target Model & Core Claim

Build a clean, **visual-only HoST detector** focused on real recorded human videos edited by AI (face swaps, expression/reenactment edits, and full or localized lip-sync edits).

- **Inputs & outputs:** A single silent/visual video stream (no audio encoder or audio track). Primary output is a video-level manipulation score and calibrated verdict; secondary outputs are temporal manipulation intervals (`[start, end]`) and frame-level spatial evidence/masks where applicable.
- **Testable hypothesis:** Comparing candidate facial/mouth regions and short time windows against a video's own reliable, untouched **host context** improves both (1) detection of subtle, brief local edits on unseen generators and (2) score stability across unseen cameras and codecs.
- **Factorial ablation discipline:** Isolate each mechanism with matched clips, visual encoder, update budget, and parameter count across at least three seeds—comparing an absolute-feature visual baseline, fixed/free host-differential conditioning, and reliability-gated host reference. Related visual benchmarks include [Effort (ICML 2025)](https://proceedings.mlr.press/v267/yan25b.html) and [GenD (WACV 2026)](https://openaccess.thecvf.com/content/WACV2026/papers/Yermakov_Deepfake_Detection_that_Generalizes_Across_Benchmarks_WACV_2026_paper.pdf).

## Reference Scorecard (Guidelines, Not Rigid Pass/Fail Gates)

Use these targets as a planning compass and diagnostic lens rather than strict rejection rules. A model that misses one operating target can still yield strong scientific insight when analyzed and reported transparently.

| Dimension | What to measure | Reference guideline |
| :--- | :--- | :--- |
| **Primary — Detection ranking** | Video **AUROC**, **AP**, and **EER** per benchmark and per manipulation family (swaps, reenactment, full lip-sync, short localized lip-sync) | Clear, reproducible gains over matched visual baselines on **unseen generator families** and **unseen source footage**. |
| **Primary — Operating-point stability** | **Recall and realized FAR** at one frozen threshold calibrated once on independent genuine videos | Keep **~5% genuine FAR** in mind as a practical deployment reference; always publish realized FAR counts and domain breakdowns honestly. |
| **Secondary — Temporal localization** | Visual temporal AP (e.g., IoU `0.50`, `0.75`, `0.95`) on datasets with verified edit intervals | Useful supporting accuracy on partial-clip edits without trading away video-level detection. |
| **Secondary — Spatial localization** | Pixel `mIoU` / `F1` where ground-truth masks exist (`FF++`, `FaceShifter`), plus qualitative heatmaps on modern edits | Confirms the detector focuses on edited facial regions rather than background or codec shortcuts. |
| **Reproducibility & controls** | At least **3 matched seeds**, matched re-encoding/compression controls, inference latency, and failure analysis | Report per-seed results, exact split provenance, and both in-scope (`core`) and out-of-scope exclusions. |

## Evidence to Collect

1. **In-scope benchmark separation on HoSTBench v1:** Keep the frozen HoSTBench v1 lock ([global_benchmark.md](global_benchmark.md)) intact for regression comparisons, while filtering [configs/hostbench.json](../configs/hostbench.json) by `scope = "core"` to separate genuine edited-real-video benchmarks (`FF++`, `FaceShifter`, `Celeb-DF v2`, `Google DFD`, `DF40` face swaps, `LipSync-A`, `LAV-DF` visual, `Stress-25` LatentSync) from out-of-scope image-to-video / avatar synthesis (`thb_6`, still-driven `DF40` subsets) and parked audio/AV conditions.
2. **Confirmatory held-out evaluation:** Reserve untouched source groups and held-out modern editing families (e.g., visual-only splits of [AV-Deepfake1M++](https://arxiv.org/abs/2507.20579) once approved, plus `RTFS-10K` and clean source-disjoint external splits) for final blind confirmation.
3. **Matched visual baselines:** Compare the visual-only HoST model against a simple same-encoder visual baseline, **Effort**, **GenD**, and a published visual temporal localizer on the applicable official protocol.
4. **Historical context:** Earlier v5.1/v5.2 audiovisual runs and audits ([v5_1_results_audit.md](v5_1_results_audit.md)) remain archived for reference, but active development prioritizes the clean visual-only pipeline (`--visual-only`).

"""Blind external zero-shot evaluation suite for calibrated HoST v5.1 checkpoints.

Evaluates frozen validation-calibrated checkpoints (zero test-time tuning) across:
  1. 2025 Frontier Stress Test (ByteDance/LatentSync-1.6 + SWivid/F5-TTS, 125 raw MP4s)
  2. Official LAV-DF test split (unseen speakers, raw MP4s + temporal localization mAP)
  3. DF40-14 modern generators vs FF++ test reals (raw MP4s)
  4. Celeb-DF-v2, Google DFD, and FaceShifter (raw MP4s)
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from host_forensics.data import v5 as data
from host_forensics.metrics.evaluation import (
    compute_auroc,
    compute_eer,
    compute_native_track_av_map,
)
from host_forensics.models.v5 import HoSTV5, decide_tracks


def _worker_init(_worker_id):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class WindowDataset(Dataset):
    def __init__(self, todo):
        self.todo = todo

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, idx):
        item_idx, path, start = self.todo[idx]
        view = data.View(str(path), -1, -1)
        return item_idx, start, data.sample(view, start)


def _collate_np(batch):
    idxs = [x[0] for x in batch]
    starts = [x[1] for x in batch]
    views = [x[2] for x in batch]
    stacked = {k: np.stack([r[k] for r in views]) for k in views[0]}
    return idxs, starts, stacked


def _to_gpu(batch_np):
    return {k: torch.from_numpy(v).pin_memory().to("cuda", non_blocking=True)
            for k, v in batch_np.items()}


def _nms_proposals(proposals, iou_thresh=0.5, limit=10):
    selected = []
    for score, a, b in sorted(proposals, key=lambda x: x[0], reverse=True):
        if any(max(0.0, min(b, xb) - max(a, xa)) / max(1e-6, max(b, xb) - min(a, xa)) > iou_thresh
               for _, xa, xb in selected):
            continue
        selected.append((float(score), float(a), float(b)))
        if len(selected) == limit:
            break
    return selected


@torch.inference_mode()
def score_paths(model, paths, workers=16, batch_size=16, max_windows=3, collect_proposals=False):
    """Score a list of video paths in parallel using frozen model weights."""
    todo = []
    durations = []
    for i, p in enumerate(paths):
        dur = data.duration(str(p))
        durations.append(dur)
        wins = data.windows(data.View(str(p), -1, -1))
        if len(wins) > max_windows:
            # Uniformly subsample windows for long clips to stay bounded and deterministic
            sel = np.linspace(0, len(wins) - 1, max_windows).round().astype(int)
            wins = [wins[j] for j in sel]
        for st in wins:
            todo.append((i, str(p), float(st)))

    loader = DataLoader(
        WindowDataset(todo),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=_collate_np,
        pin_memory=False,
        prefetch_factor=2 if workers > 0 else None,
        multiprocessing_context="spawn" if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
    )

    n = len(paths)
    scores = np.full((n, 2), -1e4, dtype=np.float64)
    has_valid = np.zeros((n, 2), dtype=bool)
    proposals = [[[], []] for _ in range(n)]

    for idxs, starts, batch_np in loader:
        x = _to_gpu(batch_np)
        out = model(x)
        sc = out["score"].float().cpu().numpy()
        hv = out["has_valid"].cpu().numpy()
        logits = out["logits"].float().cpu().numpy() if collect_proposals else None
        bounds = out["bounds"].float().cpu().numpy() if collect_proposals else None
        vmask = out["valid"].cpu().numpy() if collect_proposals else None

        for j, (idx_item, st) in enumerate(zip(idxs, starts)):
            dur = durations[idx_item]
            for k in range(2):
                if not hv[j, k]:
                    continue
                if not has_valid[idx_item, k]:
                    scores[idx_item, k] = sc[j, k]
                    has_valid[idx_item, k] = True
                else:
                    scores[idx_item, k] = max(scores[idx_item, k], sc[j, k])
                if collect_proposals:
                    mk = vmask[j, k]
                    lg = logits[j, k]
                    bd = bounds[j, k]
                    for bi in np.argsort(-lg)[:10]:
                        t = st + (int(bi) + 0.5) / 20.0
                        if not mk[bi] or t >= dur:
                            continue
                        lo, hi = float(bd[bi, 0]), float(bd[bi, 1])
                        a = max(st, t - lo)
                        b = min(st + 4.0, dur, t + hi)
                        if b > a:
                            prob = float(1.0 / (1.0 + np.exp(-np.clip(lg[bi], -20, 20))))
                            proposals[idx_item][k].append((prob, a, b))

    if collect_proposals:
        for i in range(n):
            for k in range(2):
                proposals[i][k] = _nms_proposals(proposals[i][k], iou_thresh=0.5, limit=10)
    return scores, has_valid, proposals


def _best_event_iou(preds, gts):
    if not gts:
        return None
    if not preds:
        return 0.0
    # Top-1 proposal IoU against closest GT span
    _, pa, pb = preds[0]
    best = 0.0
    for ga, gb in gts:
        inter = max(0.0, min(pb, gb) - max(pa, ga))
        union = max(1e-6, max(pb, gb) - min(pa, ga))
        best = max(best, inter / union)
    return best


def eval_stress25(model, cal, workers):
    meta = json.loads(Path("/tmp/stress_2025_benchmark/benchmark_2025_meta.json").read_text())
    entries = []
    for sp in meta["speakers"]:
        iv = [tuple(sp["interval"])]
        entries.append(("RR", sp["RR"], 0, 0, [], []))
        entries.append(("RF", sp["RF"], 0, 1, [], iv))
        entries.append(("FR", sp["FR"], 1, 0, iv, []))
        entries.append(("FF", sp["FF"], 1, 1, iv, iv))
        entries.append(("FF_full", sp["FF_full"], 1, 1, [(0.0, 4.0)], iv))

    paths = [e[1] for e in entries]
    scores, hv, props = score_paths(model, paths, workers=workers, max_windows=2, collect_proposals=True)
    dec = decide_tracks(scores, hv, cal)
    z = dec["z"]
    joint_margin = dec["joint_margin"]
    v_flag = dec["visual_flag"]
    a_flag = dec["audio_flag"]
    overall_flag = dec["overall_flag"]
    vis_th = cal["visual"]
    aud_th = cal["audio"]

    tags = np.array([e[0] for e in entries])
    vis_y = np.array([e[2] for e in entries])
    aud_y = np.array([e[3] for e in entries])

    # Core 100-clip AV benchmark (RR, RF, FR, FF)
    core = tags != "FF_full"
    overall_y = ((vis_y == 1) | (aud_y == 1)).astype(float)

    attr_ok = [
        (bool(v_flag[i]) == bool(vis_y[i])) and (bool(a_flag[i]) == bool(aud_y[i]))
        for i in np.flatnonzero(core)
    ]

    def _pair_metrics(pos_tag, score_vec, flag_vec):
        m = (tags == "RR") | (tags == pos_tag)
        y = (tags[m] == pos_tag).astype(float)
        s = score_vec[m]
        return dict(
            auroc=round(100.0 * compute_auroc(y, s), 2),
            eer=round(100.0 * compute_eer(y, s), 2),
            tpr_at_cal=round(100.0 * float(flag_vec[tags == pos_tag].mean()), 2),
        )

    # Temporal localization on core 100 clips (exact 9-threshold AV-FABLE protocol used in v1-v4)
    v_preds = [[(a, b, sc) for sc, a, b in props[i][0]] for i in np.flatnonzero(core)]
    v_gts = [entries[i][4] for i in np.flatnonzero(core)]
    a_preds = [[(a, b, sc) for sc, a, b in props[i][1]] for i in np.flatnonzero(core)]
    a_gts = [entries[i][5] for i in np.flatnonzero(core)]
    tfl = compute_native_track_av_map(v_preds, a_preds, v_gts, a_gts)

    return dict(
        num_core_clips=int(core.sum()),
        overall_auroc=round(100.0 * compute_auroc(overall_y[core], joint_margin[core]), 2),
        overall_eer=round(100.0 * compute_eer(overall_y[core], joint_margin[core]), 2),
        realized_far_vis=round(100.0 * float(v_flag[tags == "RR"].mean()), 2),
        realized_far_aud=round(100.0 * float(a_flag[tags == "RR"].mean()), 2),
        realized_far_joint=round(100.0 * float(overall_flag[tags == "RR"].mean()), 2),
        attribution_acc_4way=round(100.0 * float(np.mean(attr_ok)), 2),
        visual_track_auroc=round(100.0 * compute_auroc(vis_y[core], z[core, 0]), 2),
        audio_track_auroc=round(100.0 * compute_auroc(aud_y[core], z[core, 1]), 2),
        fr_loc_vs_rr_vis=_pair_metrics("FR", z[:, 0], v_flag),
        ff_full_vs_rr_vis=_pair_metrics("FF_full", z[:, 0], v_flag),
        rf_f5tts_vs_rr_aud=_pair_metrics("RF", z[:, 1], a_flag),
        ff_vs_rr_joint=_pair_metrics("FF", joint_margin, overall_flag),
        v_bleed_on_rf=round(100.0 * float(v_flag[tags == "RF"].mean()), 2),
        a_bleed_on_fr=round(100.0 * float(a_flag[tags == "FR"].mean()), 2),
        tfl={k: round(100.0 * v, 2) for k, v in tfl.items()},
    )


def eval_lavdf_test(model, cal, lav_root, lav_meta, workers, per_class=150):
    meta = json.loads(Path(lav_meta).read_text())
    root = Path(lav_root)
    buckets = defaultdict(list)
    for r in meta:
        if r["split"] != "test":
            continue
        p = root / r["file"]
        if not p.is_file():
            continue
        key = (int(r["modify_video"]), int(r["modify_audio"]))
        buckets[key].append((str(p), key[0], key[1], [tuple(x) for x in r["fake_periods"]]))

    rng = random.Random(17)
    entries = []
    for key in sorted(buckets):
        rows = sorted(buckets[key], key=lambda x: x[0])
        rng.shuffle(rows)
        entries.extend(rows[:per_class])

    paths = [e[0] for e in entries]
    scores, hv, props = score_paths(model, paths, workers=workers, max_windows=3, collect_proposals=True)
    dec = decide_tracks(scores, hv, cal)
    z = dec["z"]
    joint_margin = dec["joint_margin"]
    v_flag = dec["visual_flag"]
    a_flag = dec["audio_flag"]
    overall_flag = dec["overall_flag"]

    vis_y = np.array([e[1] for e in entries])
    aud_y = np.array([e[2] for e in entries])
    overall_y = ((vis_y == 1) | (aud_y == 1)).astype(float)

    rr = (vis_y == 0) & (aud_y == 0)
    fr = (vis_y == 1) & (aud_y == 0)
    ff = (vis_y == 1) & (aud_y == 1)

    attr_acc = float(np.mean((v_flag == (vis_y == 1)) & (a_flag == (aud_y == 1))))

    v_preds = [[(a, b, sc) for sc, a, b in props[i][0]] for i in range(len(entries))]
    v_gts = [entries[i][3] if entries[i][1] else [] for i in range(len(entries))]
    a_preds = [[(a, b, sc) for sc, a, b in props[i][1]] for i in range(len(entries))]
    a_gts = [entries[i][3] if entries[i][2] else [] for i in range(len(entries))]
    tfl = compute_native_track_av_map(v_preds, a_preds, v_gts, a_gts)

    return dict(
        counts=dict(RR=int(rr.sum()), FR=int(fr.sum()), FF=int(ff.sum())),
        overall_auroc=round(100.0 * compute_auroc(overall_y, joint_margin), 2),
        overall_eer=round(100.0 * compute_eer(overall_y, joint_margin), 2),
        visual_track_auroc=round(100.0 * compute_auroc(vis_y, z[:, 0]), 2),
        audio_track_auroc=round(100.0 * compute_auroc(aud_y, z[:, 1]), 2),
        realized_far_joint=round(100.0 * float(overall_flag[rr].mean()), 2),
        realized_far_vis=round(100.0 * float(v_flag[rr].mean()), 2),
        fr_tpr_vis=round(100.0 * float(v_flag[fr].mean()), 2),
        ff_tpr_joint=round(100.0 * float(overall_flag[ff].mean()), 2),
        a_bleed_on_fr=round(100.0 * float(a_flag[fr].mean()), 2),
        attribution_acc=round(100.0 * attr_acc, 2),
        tfl={k: round(100.0 * v, 2) for k, v in tfl.items()},
    )


def eval_visual_binary(model, cal, real_paths, fake_paths, workers):
    paths = list(real_paths) + list(fake_paths)
    y = np.array([0] * len(real_paths) + [1] * len(fake_paths), dtype=float)
    scores, hv, _ = score_paths(model, paths, workers=workers, max_windows=2)
    # Visual-only mode uses unified decide_tracks with audio masked out
    vis_only_hv = np.stack([hv[:, 0], np.zeros(len(paths), dtype=bool)], axis=1)
    dec = decide_tracks(scores, vis_only_hv, cal)
    z0 = dec["z"][:, 0]
    v_flag = dec["visual_flag"]
    return dict(
        n_real=len(real_paths),
        n_fake=len(fake_paths),
        auroc=round(100.0 * compute_auroc(y, z0), 2),
        eer=round(100.0 * compute_eer(y, z0), 2),
        tpr_at_cal=round(100.0 * float(v_flag[y == 1].mean()), 2),
        real_far=round(100.0 * float(v_flag[y == 0].mean()), 2),
    )


def eval_df40(model, cal, ffpp_real_dir, df40_raw_dir, workers, n_real=80, per_gen=40):
    rng = random.Random(17)
    all_reals = sorted(Path(ffpp_real_dir).glob("*.mp4"))
    test_reals = [p for p in all_reals if p.stem.isdigit() and int(p.stem) >= 860]
    rng.shuffle(test_reals)
    real_paths = test_reals[:n_real]

    gen_dirs = sorted(p for p in Path(df40_raw_dir).iterdir() if p.is_dir())
    all_paths = list(real_paths)
    slices = {}
    for gdir in gen_dirs:
        vids = sorted(gdir.glob("*.mp4"))
        rng.shuffle(vids)
        chosen = vids[:per_gen]
        start = len(all_paths)
        all_paths.extend(chosen)
        slices[gdir.name] = (start, len(all_paths))

    scores, hv, _ = score_paths(model, all_paths, workers=workers, max_windows=2)
    vis_only_hv = np.stack([hv[:, 0], np.zeros(len(all_paths), dtype=bool)], axis=1)
    dec = decide_tracks(scores, vis_only_hv, cal)
    z0 = dec["z"][:, 0]
    v_flag = dec["visual_flag"]
    r_scores = z0[:len(real_paths)]
    real_far = float(v_flag[:len(real_paths)].mean())

    per_generator = {}
    aucs = []
    for gname, (lo, hi) in slices.items():
        f_scores = z0[lo:hi]
        y = np.concatenate([np.zeros(len(r_scores)), np.ones(len(f_scores))])
        s = np.concatenate([r_scores, f_scores])
        auc = compute_auroc(y, s)
        aucs.append(auc)
        per_generator[gname] = dict(
            n=len(f_scores),
            auroc=round(100.0 * auc, 2),
            tpr_at_cal=round(100.0 * float(v_flag[lo:hi].mean()), 2),
        )
    return dict(
        n_real=len(real_paths),
        mean_14gen_auroc=round(100.0 * float(np.mean(aucs)), 2),
        real_far=round(100.0 * real_far, 2),
        per_generator=per_generator,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lav-root", default="/tmp/lavdf_xl_raw")
    p.add_argument("--lav-meta", default=str(next(
        Path.home().glob(".cache/huggingface/hub/datasets--HasiniSachintha--lav-df-ds/snapshots/*/metadata.min.json"))))
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg, cal = saved["config"], saved["calibration"]
    model = HoSTV5(
        width=cfg["width"],
        mode=cfg["mode"],
        fast=not cfg["no_mouth"],
        vision_chunk=256,
        lora_rank=cfg.get("lora_rank", 0),
        dual_host=cfg.get("dual_host", False),
    ).cuda().eval()
    model.load_trainable_state_dict(saved["model"])

    t0 = time.monotonic()
    results = dict(checkpoint=args.checkpoint, step=saved["step"], calibration=cal, benchmarks={})

    print("[Eval] 1/5: 2025 Frontier Stress Test (LatentSync-1.6 + F5-TTS)...", flush=True)
    results["benchmarks"]["stress25"] = eval_stress25(model, cal, args.workers)
    print("  -> stress25:", json.dumps(results["benchmarks"]["stress25"]), flush=True)

    print("[Eval] 2/5: Official LAV-DF test split...", flush=True)
    results["benchmarks"]["lavdf_test"] = eval_lavdf_test(
        model, cal, args.lav_root, args.lav_meta, args.workers, per_class=150
    )
    print("  -> lavdf_test:", json.dumps(results["benchmarks"]["lavdf_test"]), flush=True)

    ffpp_root = next(Path.home().glob(
        ".cache/huggingface/hub/datasets--gonnerthetooner--FaceForensics/snapshots/*/faceforensics_c23/FaceForensics++_C23"))
    print("[Eval] 3/5: DF40-14 Zero-Shot (14 modern generators)...", flush=True)
    results["benchmarks"]["df40_14"] = eval_df40(
        model, cal, ffpp_root / "original", "/tmp/df40_zeroshot_eval/raw_mp4", args.workers
    )
    print("  -> df40_14: mean_auroc=", results["benchmarks"]["df40_14"]["mean_14gen_auroc"],
          "real_far=", results["benchmarks"]["df40_14"]["real_far"], flush=True)

    rng = random.Random(17)
    deep_root = next(Path.home().glob(
        ".cache/huggingface/hub/datasets--gonnerthetooner--deepfake_video_data/snapshots/*"))

    print("[Eval] 4/5: Celeb-DF-v2 & Google DFD Zero-Shot...", flush=True)
    cdf_reals = sorted((deep_root / "celebdf_v2/Celeb-real").glob("*.mp4")) + sorted(
        (deep_root / "celebdf_v2/YouTube-real").glob("*.mp4"))
    cdf_fakes = sorted((deep_root / "celebdf_v2/Celeb-synthesis").glob("*.mp4"))
    rng.shuffle(cdf_reals); rng.shuffle(cdf_fakes)
    results["benchmarks"]["celebdf_v2"] = eval_visual_binary(
        model, cal, cdf_reals[:80], cdf_fakes[:80], args.workers
    )
    print("  -> celebdf_v2:", json.dumps(results["benchmarks"]["celebdf_v2"]), flush=True)

    dfd_reals = sorted((deep_root / "google_dfd/DFD_original sequences").glob("*.mp4"))
    dfd_fakes = sorted((deep_root / "google_dfd/DFD_manipulated_sequences").rglob("*.mp4"))
    rng.shuffle(dfd_reals); rng.shuffle(dfd_fakes)
    results["benchmarks"]["google_dfd"] = eval_visual_binary(
        model, cal, dfd_reals[:80], dfd_fakes[:80], args.workers
    )
    print("  -> google_dfd:", json.dumps(results["benchmarks"]["google_dfd"]), flush=True)

    print("[Eval] 5/6: FF++ FaceShifter Zero-Shot...", flush=True)
    ff_reals = [p for p in sorted((ffpp_root / "original").glob("*.mp4")) if p.stem.isdigit() and int(p.stem) >= 860]
    fs_fakes = [p for p in sorted((ffpp_root / "FaceShifter").glob("*.mp4")) if p.stem.split("_")[0].isdigit() and int(p.stem.split("_")[0]) >= 860]
    rng.shuffle(ff_reals); rng.shuffle(fs_fakes)
    results["benchmarks"]["faceshifter"] = eval_visual_binary(
        model, cal, ff_reals[:80], fs_fakes[:80], args.workers
    )
    print("  -> faceshifter:", json.dumps(results["benchmarks"]["faceshifter"]), flush=True)

    ls_manifest = Path("/tmp/lipsync_a_latentsync_eval/manifest.json")
    if ls_manifest.is_file():
        print("[Eval] 6/6: LipSync-A LatentSync Holdout (60 real + 60 fake)...", flush=True)
        ls_rows = json.loads(ls_manifest.read_text())
        results["benchmarks"]["lipsync_a_latentsync"] = eval_visual_binary(
            model, cal, [r["real"] for r in ls_rows], [r["fake"] for r in ls_rows], args.workers
        )
        print("  -> lipsync_a_latentsync:", json.dumps(results["benchmarks"]["lipsync_a_latentsync"]), flush=True)

    results["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Eval] Done in {results['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

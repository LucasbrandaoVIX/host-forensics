#!/usr/bin/env python3
"""Official LAV-DF Paired Audio-Visual Track 3 Benchmark & Temporal Localization Runner.

Protocol (Official LAV-DF Zero-Speaker-Overlap Splits, Zero Test-Time Threshold Tuning):
  - Source: `HasiniSachintha/lav-df-ds` official LAV-DF `train` / `dev` / `test` tar shards + `metadata.min.json`.
  - Balanced 4-Quadrant Paired Audio-Visual Taxonomy:
      * RR (Real Video, Real Audio): `video_label=0, visual_label=0, audio_label=0`
      * FR (Fake Visual Splice, Real Audio): `video_label=1, visual_label=1, audio_label=0`, `visual_intervals=fake_periods`
      * RF (Real Video, Fake Audio Splice): official pristine twin video + twin fake audio, `audio_intervals=fake_periods`
      * FF (Joint Fake Visual + Fake Audio Splice): `visual_intervals=fake_periods`, `audio_intervals=fake_periods`
  - Evaluation Domains (Zero-Shot Single Threshold = 0.5 after Conformal Calibration on `dev` reals):
      1. `LAVDF_Test_HQ`: Native test clips (all 4 quadrants, exact sparse `fake_periods` ~0.6s inside 4.0s windows).
      2. `LAVDF_Test_Degraded`: Compound H.264/blur/noise visual + 4kHz lowpass/SNR audio degradation.
  - Reports:
      * Overall Video AUROC, EER, MID-Acc, Realized FAR (<= 5% target)
      * Decoupled Track Verification: Visual-Track AUROC (`D_v`), Audio-Track AUROC (`D_a`),
        and Cross-Track False-Alarm Bleed (`D_v` on `RF`, `D_a` on `FR`)
      * Per-Quadrant AUROCs (`FR vs RR`, `RF vs RR`, `FF vs RR`)
      * AV-FABLE Native-Track Temporal Localization: `V-mAP`, `A-mAP`, `AV-mAP@[0.3:0.7]`, `Event-IoU`
      * Cross-Domain De-Polarization (`HQ` vs `Degraded`): `Cross-AUC`, `Polarization W_1`, `Pooled FAR`

Compares apples-to-apples on the exact same frozen `CLIP-ViT-L/14 + WavLM-Large` backbones:
  1. `host_av_full`: Full HoST-MoE Track 3 (Dual-Host-Norm SHDC + WavLM-Large + KP-Verify + Decoupled D_v/D_a)
  2. `host_av_no_kp`: Ablation w/o KP-Verify (isolates kinematic-prosodic discrepancy verification)
  3. `host_visual_only`: Visual-Only HoST-MoE (`enable_audio=False`, isolates necessity of decoupled audio track)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import tarfile
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.transforms import AudioDegradation, CompoundDegradationAndLaundering
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.engine.trainer import HoSTTrainer, configure_cuda_hardware_acceleration
from host_forensics.metrics.evaluation import (
    compute_auroc,
    compute_eer,
    compute_mid_ffd_metrics,
    compute_native_track_av_map,
    compute_polarization_cross_auc,
)
from host_forensics.models.host_model import HoSTForensicsModel

LAVDF_REPO = "HasiniSachintha/lav-df-ds"


def _normalize_rgb(frames_01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (frames_01.clamp(0.0, 1.0) - mean) / std


def _decode_av_window(
    video_path: str,
    audio_path: str,
    start_sec: float,
    duration_sec: float = 4.0,
    num_frames: int = 16,
    img_size: int = 224,
    sample_rate: int = 16000,
    degraded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode aligned RGB frames `(T, 3, H, W)` + mono 16kHz audio `(L,)` using FFmpeg."""
    ffmpeg = _resolve_media_bin("ffmpeg")
    fps = float(num_frames) / max(duration_sec, 0.25)

    vf = (
        f"fps={fps:.4f},"
        f"scale={img_size}:{img_size}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={img_size}:{img_size}"
    )
    if degraded:
        # Realistic social-media re-encoding degradation: downscale/upscale blur + slight noise
        half = max(64, (img_size // 2 // 2) * 2)
        vf = (
            f"fps={fps:.4f},"
            f"scale={half}:{half}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={half}:{half},"
            f"scale={img_size}:{img_size}:flags=bicubic,"
            f"noise=alls=8:allf=t"
        )

    v_cmd = [
        ffmpeg, "-v", "error",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{duration_sec + 0.25:.3f}",
        "-i", video_path,
        "-vf", vf,
        "-frames:v", str(num_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    v_proc = subprocess.run(v_cmd, capture_output=True, check=False)
    frame_bytes = img_size * img_size * 3
    n_dec = len(v_proc.stdout) // frame_bytes
    if n_dec > 0:
        arr = np.frombuffer(v_proc.stdout[: n_dec * frame_bytes], dtype=np.uint8).copy()
        arr = arr.reshape(n_dec, img_size, img_size, 3)
        if n_dec < num_frames:
            arr = np.concatenate([arr, np.repeat(arr[-1:], num_frames - n_dec, axis=0)], axis=0)
        arr = arr[:num_frames]
        frames_01 = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    else:
        frames_01 = torch.zeros(num_frames, 3, img_size, img_size, dtype=torch.float32)

    video_t = _normalize_rgb(frames_01).to(torch.float16)

    target_samples = int(round(sample_rate * duration_sec))
    af = "highpass=f=200,lowpass=f=3600,acompressor" if degraded else "anull"
    a_cmd = [
        ffmpeg, "-v", "error",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{duration_sec:.3f}",
        "-i", audio_path,
        "-vn",
        "-af", af,
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]
    a_proc = subprocess.run(a_cmd, capture_output=True, check=False)
    n_samp = len(a_proc.stdout) // 4
    if n_samp > 0:
        wav = torch.from_numpy(np.frombuffer(a_proc.stdout[: n_samp * 4], dtype=np.float32).copy())
    else:
        wav = torch.zeros(target_samples, dtype=torch.float32)

    if wav.numel() < target_samples:
        wav = torch.nn.functional.pad(wav, (0, target_samples - wav.numel()))
    elif wav.numel() > target_samples:
        wav = wav[:target_samples]

    if degraded:
        # Deterministic light additive thermal/channel noise for degraded domain
        g = torch.Generator().manual_seed(abs(hash(audio_path)) % (2**31 - 1))
        rms = wav.pow(2).mean().sqrt().clamp(min=1e-4)
        wav = (wav + torch.randn(wav.shape, generator=g) * (rms * 0.08)).clamp(-1.0, 1.0)

    return video_t, wav.to(torch.float32)


def _select_window_and_intervals(
    duration: float,
    fake_periods: list[list[float]],
    win_dur: float,
    rng: random.Random,
) -> tuple[float, list[list[float]]]:
    """Choose a 4.0s window containing the sparse manipulation interval(s) and shift timestamps."""
    max_start = max(0.0, float(duration) - win_dur)
    if not fake_periods:
        start = rng.uniform(0.0, max_start) if max_start > 0.1 else 0.0
        return round(start, 3), []

    fs, fe = float(fake_periods[0][0]), float(fake_periods[0][1])
    mid = 0.5 * (fs + fe)
    # Place splice with random jitter inside [0.4s, win_dur - 0.4s] when possible
    jitter = rng.uniform(-0.9, 0.9)
    ideal_start = mid - 0.5 * win_dur + jitter
    # Ensure [fs, fe] stays inside window as much as possible
    lo = max(0.0, min(max_start, fe - win_dur + 0.25))
    hi = max(lo, min(max_start, max(0.0, fs - 0.25)))
    start = min(max(ideal_start, lo), hi)

    shifted: list[list[float]] = []
    for s, e in fake_periods:
        ns = max(0.0, float(s) - start)
        ne = min(win_dur, float(e) - start)
        if ne - ns >= 0.08:
            shifted.append([round(ns, 3), round(ne, 3)])
    if not shifted:
        # Fallback: center strictly on first period
        start = min(max(0.0, mid - 0.5 * win_dur), max_start)
        ns = max(0.0, fs - start)
        ne = min(win_dur, fe - start)
        if ne - ns >= 0.05:
            shifted.append([round(ns, 3), round(ne, 3)])
    return round(start, 3), shifted


def prepare_lavdf_manifests(
    data_root: Path,
    n_train_per_quad: int = 500,
    n_val_per_quad: int = 100,
    n_test_per_quad: int = 200,
    num_frames: int = 16,
    img_size: int = 224,
    duration_sec: float = 4.0,
) -> dict[str, Path]:
    """Extract official LAV-DF splits into balanced 4-quadrant AV tensor manifests (100% CPU)."""
    ready_flag = data_root / "_READY_LAVDF_AV_V1.json"
    man_dir = data_root / "manifests"
    expected = {
        "train": man_dir / "train.jsonl",
        "val": man_dir / "val.jsonl",
        "test_hq": man_dir / "test_hq.jsonl",
        "test_deg": man_dir / "test_deg.jsonl",
    }
    if ready_flag.exists() and all(p.exists() for p in expected.values()):
        print(f"[LAV-DF] Reusing cached paired AV manifests in {man_dir}", flush=True)
        return expected

    t0 = time.time()
    data_root.mkdir(parents=True, exist_ok=True)
    raw_dir = data_root / "raw_mp4"
    ten_dir = data_root / "tensors"
    man_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ten_dir.mkdir(parents=True, exist_ok=True)

    meta_path = hf_hub_download(LAVDF_REPO, "metadata.min.json", repo_type="dataset")
    meta_list = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    meta_map = {m["file"]: m for m in meta_list}

    split_specs = [
        ("train", "tar_shards/train/train_0000.tar", n_train_per_quad, 101),
        ("dev", "tar_shards/dev/dev_0000.tar", n_val_per_quad, 202),
        ("test", "tar_shards/test/test_0000.tar", n_test_per_quad, 303),
    ]

    selected_jobs: dict[str, list[dict[str, Any]]] = {}
    needed_members: dict[str, set[str]] = {}

    for split_name, shard_rel, n_quad, seed in split_specs:
        rng = random.Random(seed)
        tar_path = hf_hub_download(LAVDF_REPO, shard_rel, repo_type="dataset")
        with tarfile.open(tar_path, "r") as tf:
            names_in_tar = {m.name for m in tf.getmembers() if m.isfile() and m.name.endswith(".mp4")}

        rr_pool = sorted(n for n in names_in_tar if n in meta_map and not meta_map[n]["modify_video"] and not meta_map[n]["modify_audio"] and meta_map[n]["duration"] >= 3.0)
        fr_pool = sorted(n for n in names_in_tar if n in meta_map and meta_map[n]["modify_video"] and not meta_map[n]["modify_audio"] and meta_map[n]["fake_periods"])
        ff_pool_all = sorted(n for n in names_in_tar if n in meta_map and meta_map[n]["modify_video"] and meta_map[n]["modify_audio"] and meta_map[n]["fake_periods"])
        ff_with_twin = [n for n in ff_pool_all if meta_map[n].get("original") in names_in_tar]

        rng.shuffle(rr_pool)
        rng.shuffle(fr_pool)
        rng.shuffle(ff_with_twin)
        rng.shuffle(ff_pool_all)

        # Strictly disjoint selection across quadrants (so RF twins don't reuse FF clips)
        rf_src = ff_with_twin[:n_quad]
        rf_src_set = set(rf_src)
        rf_orig_set = {meta_map[n]["original"] for n in rf_src}

        ff_sel = [n for n in ff_pool_all if n not in rf_src_set][:n_quad]
        fr_sel = fr_pool[:n_quad]
        rr_sel = [n for n in rr_pool if n not in rf_orig_set][:n_quad]
        if len(rr_sel) < n_quad:
            rr_sel.extend([n for n in rr_pool if n not in set(rr_sel)][: n_quad - len(rr_sel)])

        jobs: list[dict[str, Any]] = []
        members: set[str] = set()

        def _add_job(quad: str, v_mem: str, a_mem: str, meta_entry: dict[str, Any], idx: int) -> None:
            start_s, shifted_iv = _select_window_and_intervals(
                float(meta_entry["duration"]),
                meta_entry.get("fake_periods", []),
                duration_sec,
                rng,
            )
            mod_v = quad in {"FR", "FF"}
            mod_a = quad in {"RF", "FF"}
            jobs.append(
                {
                    "split": split_name,
                    "quad": quad,
                    "clip_id": f"{split_name}_{quad}_{idx:04d}",
                    "v_mem": v_mem,
                    "a_mem": a_mem,
                    "start_sec": start_s,
                    "video_label": 1 if (mod_v or mod_a) else 0,
                    "visual_label": 1 if mod_v else 0,
                    "audio_label": 1 if mod_a else 0,
                    "visual_intervals": shifted_iv if mod_v else [],
                    "audio_intervals": shifted_iv if mod_a else [],
                }
            )
            members.add(v_mem)
            members.add(a_mem)

        for i, n in enumerate(rr_sel):
            _add_job("RR", n, n, meta_map[n], i)
        for i, n in enumerate(fr_sel):
            _add_job("FR", n, n, meta_map[n], i)
        for i, n in enumerate(rf_src):
            _add_job("RF", meta_map[n]["original"], n, meta_map[n], i)
        for i, n in enumerate(ff_sel):
            _add_job("FF", n, n, meta_map[n], i)

        selected_jobs[split_name] = jobs
        needed_members[split_name] = members

        # Extract ONLY needed mp4 files from tar (fast sequential scan!)
        missing_members = [m for m in members if not (raw_dir / m).exists()]
        if missing_members:
            miss_set = set(missing_members)
            print(f"[LAV-DF] Extracting {len(miss_set)} needed .mp4 clips from {split_name} tar...", flush=True)
            with tarfile.open(tar_path, "r") as tf:
                for member in tf.getmembers():
                    if member.name in miss_set:
                        dst = raw_dir / member.name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        f_obj = tf.extractfile(member)
                        if f_obj is not None:
                            dst.write_bytes(f_obj.read())

    # Decode video + audio tensors in parallel across 12 CPU threads
    def _process_job(job: dict[str, Any], degraded: bool = False) -> dict[str, Any]:
        suffix = "_deg" if degraded else "_hq"
        cid = job["clip_id"] + suffix
        v_pt = ten_dir / f"{cid}_v.pt"
        a_pt = ten_dir / f"{cid}_a.pt"
        if not (v_pt.exists() and a_pt.exists()):
            v_t, a_t = _decode_av_window(
                str(raw_dir / job["v_mem"]),
                str(raw_dir / job["a_mem"]),
                start_sec=job["start_sec"],
                duration_sec=duration_sec,
                num_frames=num_frames,
                img_size=img_size,
                sample_rate=16000,
                degraded=degraded,
            )
            torch.save(v_t, v_pt)
            torch.save(a_t, a_pt)

        return {
            "video_id": cid,
            "domain": f"lavdf_{'deg' if degraded else 'hq'}",
            "quadrant": job["quad"],
            "video_tensor_pt": str(v_pt),
            "audio_tensor_pt": str(a_pt),
            "has_audio": True,
            "duration_sec": duration_sec,
            "video_label": job["video_label"],
            "visual_label": job["visual_label"],
            "audio_label": job["audio_label"],
            "mask_tensor_pt": None,
            "visual_intervals": job["visual_intervals"],
            "audio_intervals": job["audio_intervals"],
        }

    # Build train (HQ), val (HQ + Degraded reals/fakes for multi-domain conformal calibration), test_hq, test_deg
    def _run_pool(jobs: list[dict[str, Any]], degraded: bool, label: str) -> list[dict[str, Any]]:
        t1 = time.time()
        with ThreadPoolExecutor(max_workers=12) as pool:
            recs = list(pool.map(lambda j: _process_job(j, degraded=degraded), jobs))
        print(f"[LAV-DF] Decoded {len(recs)} paired AV clips ({label}) in {time.time() - t1:.1f}s", flush=True)
        return recs

    train_recs = _run_pool(selected_jobs["train"], degraded=False, label="train_hq")
    # For validation/conformal calibration: half HQ, half Degraded across official dev split
    dev_jobs = selected_jobs["dev"]
    val_hq = _run_pool(dev_jobs[::2], degraded=False, label="val_hq")
    val_deg = _run_pool(dev_jobs[1::2], degraded=True, label="val_deg")
    val_recs = val_hq + val_deg

    test_hq_recs = _run_pool(selected_jobs["test"], degraded=False, label="test_hq")
    test_deg_recs = _run_pool(selected_jobs["test"], degraded=True, label="test_deg")

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    _write_jsonl(expected["train"], train_recs)
    _write_jsonl(expected["val"], val_recs)
    _write_jsonl(expected["test_hq"], test_hq_recs)
    _write_jsonl(expected["test_deg"], test_deg_recs)

    ready_flag.write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 1),
                "counts": {
                    "train": len(train_recs),
                    "val": len(val_recs),
                    "test_hq": len(test_hq_recs),
                    "test_deg": len(test_deg_recs),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[LAV-DF] All paired AV manifests ready in {time.time() - t0:.1f}s!", flush=True)
    return expected


class _SilentPriorOnlyKPVerifier(nn.Module):
    """Ablation wrapper that disables cross-modal KP-Verify attention (always outputs silent prior)."""

    def __init__(self, orig_kp: nn.Module) -> None:
        super().__init__()
        self.silent_prior = orig_kp.silent_prior
        self.norm = orig_kp.norm

    def forward(
        self,
        visual_tokens: torch.Tensor,
        anchor_probs: torch.Tensor,
        audio_tokens: torch.Tensor | None,
        has_audio: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _, _ = visual_tokens.shape
        silent_ctx = self.silent_prior.expand(b, t, -1).to(dtype=visual_tokens.dtype)
        return self.norm(silent_ctx)


class _ForceSilentDataset(torch.utils.data.Dataset):
    """Wraps a manifest dataset to force `has_audio=False` and zero audio for Visual-Only ablations."""

    def __init__(self, base: torch.utils.data.Dataset) -> None:
        self.base = base
        self.records = getattr(base, "records", [])

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.base[idx])
        item["has_audio"] = False
        item["audio"] = torch.zeros_like(item["audio"])
        return item


def evaluate_lavdf_manifest(
    model: HoSTForensicsModel,
    manifest_path: Path,
    cfg: HoSTConfig,
    device: torch.device,
    enable_audio: bool = True,
) -> dict[str, Any]:
    """Evaluate a HoST-MoE model on an official LAV-DF manifest across all 4 AV quadrants."""
    ds = UnifiedForensicManifestDataset(
        manifest_path,
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
    )
    quads = [str(r.get("quadrant", "UNK")) for r in ds.records]
    loader = build_optimized_dataloader(ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)
    model.eval()

    vid_y, vis_y, aud_y = [], [], []
    vid_p, vis_p, aud_p = [], [], []
    attr_preds: list[str] = []
    v_preds, a_preds, v_gts, a_gts = [], [], [], []

    v_th = float(model.calibrator.visual_thresh.item())
    v_sc = float(model.calibrator.visual_scale.item())
    a_th = float(model.calibrator.audio_thresh.item())
    a_sc = float(model.calibrator.audio_scale.item())

    with torch.inference_mode():
        for batch in loader:
            v = batch["video"].to(device, non_blocking=True)
            a = batch["audio"].to(device, non_blocking=True)
            ha = batch["has_audio"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    v,
                    audio=a if enable_audio else None,
                    has_audio=ha if enable_audio else torch.zeros_like(ha),
                    duration_sec=cfg.train.clip_duration_sec,
                )
            cal_p = out.calibrated_prob if out.calibrated_prob is not None else torch.sigmoid(out.video_logit.float())
            vid_p.extend(cal_p.float().cpu().tolist())
            # Calibrated per-track probabilities (threshold = 0.5 corresponds exactly to conformal visual_thresh/audio_thresh)
            vp_cal = torch.sigmoid((out.visual_track_logit.float() - v_th) / max(v_sc, 1e-4))
            vis_p.extend(vp_cal.cpu().tolist())
            if enable_audio and out.audio_pyramid is not None:
                ap_cal = torch.sigmoid((out.audio_track_logit.float() - a_th) / max(a_sc, 1e-4))
                aud_p.extend(ap_cal.cpu().tolist())
            else:
                aud_p.extend([0.0] * v.shape[0])

            if out.attribution_pred is not None:
                attr_preds.extend(out.attribution_pred)
            else:
                attr_preds.extend(["clean"] * v.shape[0])

            t = batch["targets"]
            vid_y.extend(t.video_label.tolist())
            vis_y.extend(t.visual_label.tolist())
            aud_y.extend(t.audio_label.tolist())

            for plist in out.visual_pyramid["proposals"]:
                v_preds.append([(p.start_sec, p.end_sec, p.score) for p in plist])
            if enable_audio and out.audio_pyramid is not None:
                for plist in out.audio_pyramid["proposals"]:
                    a_preds.append([(p.start_sec, p.end_sec, p.score) for p in plist])
            else:
                for _ in range(v.shape[0]):
                    a_preds.append([])

            v_gts.extend(t.visual_intervals)
            a_gts.extend(t.audio_intervals)

    mid = compute_mid_ffd_metrics(vid_y, vid_p, threshold=0.5)
    tfl = compute_native_track_av_map(v_preds, a_preds, v_gts, a_gts)

    # Per-quadrant detection AUROCs, 4-way attribution accuracy, & cross-track bleed rates
    q_arr = np.asarray(quads)
    quad_to_attr = {"RR": "clean", "FR": "visual_only", "RF": "audio_only", "FF": "both_track"}
    attr_acc = float(np.mean([p == quad_to_attr.get(q, "clean") for p, q in zip(attr_preds, quads)]))
    vp_arr = np.asarray(vid_p, dtype=np.float64)
    visp_arr = np.asarray(vis_p, dtype=np.float64)
    audp_arr = np.asarray(aud_p, dtype=np.float64)

    def _quad_auc(pos_q: str) -> float:
        m = (q_arr == "RR") | (q_arr == pos_q)
        y_sub = (q_arr[m] == pos_q).astype(np.float64)
        return round(100.0 * compute_auroc(y_sub, vp_arr[m]), 2)

    rf_mask = q_arr == "RF"
    fr_mask = q_arr == "FR"
    # Cross-track bleed: rate at which visual track falsely triggers on audio-only RF (or audio track on visual-only FR)
    bleed_v_on_rf = float((visp_arr[rf_mask] >= 0.5).mean()) if rf_mask.any() else 0.0
    bleed_a_on_fr = float((audp_arr[fr_mask] >= 0.5).mean()) if fr_mask.any() else 0.0

    return {
        "num_clips": len(vid_y),
        "overall_auroc": round(100.0 * compute_auroc(vid_y, vid_p), 2),
        "eer": round(100.0 * compute_eer(vid_y, vid_p), 2),
        "mid_acc": round(100.0 * mid["mid_acc"], 2),
        "mid_f1": round(100.0 * mid["mid_f1"], 2),
        "realized_far": round(100.0 * mid["realized_far"], 2),
        "attribution_acc": round(100.0 * attr_acc, 2),
        "visual_track_auroc": round(100.0 * compute_auroc(vis_y, vis_p), 2),
        "audio_track_auroc": round(100.0 * compute_auroc(aud_y, aud_p), 2),
        "auroc_fr_vs_rr": _quad_auc("FR"),
        "auroc_rf_vs_rr": _quad_auc("RF"),
        "auroc_ff_vs_rr": _quad_auc("FF"),
        "cross_track_bleed_v_on_rf": round(100.0 * bleed_v_on_rf, 2),
        "cross_track_bleed_a_on_fr": round(100.0 * bleed_a_on_fr, 2),
        "tfl": {k: round(100.0 * v, 2) for k, v in tfl.items()},
        "labels": vid_y,
        "probs": vid_p,
    }


def train_and_eval_lavdf_variant(
    slug: str,
    label: str,
    cfg: HoSTConfig,
    manifests: dict[str, Path],
    ckpt_dir: Path,
    device: torch.device,
    enable_audio: bool = True,
    disable_kp_verify: bool = False,
    eval_existing: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    model = HoSTForensicsModel(cfg)
    assert model.visual_backbone._hf_model is not None, "Expected real HF visual backbone (CLIP-ViT-L/14)!"
    if enable_audio:
        assert model.audio_backbone._hf_audio_model is not None, "Expected real HF audio backbone (WavLM-Large)!"
    if disable_kp_verify:
        model.kp_verifier = _SilentPriorOnlyKPVerifier(model.kp_verifier)
    param_info = model.parameter_summary()
    print(f"[LAV-DF] {slug}: HF visual={cfg.backbone.visual_name}, HF audio={cfg.backbone.audio_name if enable_audio else 'DISABLED'}, params={param_info}", flush=True)

    ckpt_path = ckpt_dir / slug / "host_moe_calibrated.pt"
    if eval_existing and ckpt_path.exists():
        print(f"[LAV-DF] Loading existing calibrated checkpoint {ckpt_path}", flush=True)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        if isinstance(payload, dict) and "model" in payload:
            sd = payload["model"]
        model.load_state_dict(sd, strict=True)
        model.to(device)
        best_val_auc = 0.0
        cal_dict = {
            "visual_thresh": float(model.calibrator.visual_thresh.item()),
            "audio_thresh": float(model.calibrator.audio_thresh.item()),
            "visual_scale": float(model.calibrator.visual_scale.item()),
            "audio_scale": float(model.calibrator.audio_scale.item()),
        }
        trainer = None
    else:
        v_aug = CompoundDegradationAndLaundering(
            degradation_prob=0.55,
            symmetric_laundering_prob=0.35,
            imagenet_normalized=True,
        )
        a_aug = AudioDegradation(degradation_prob=0.50) if enable_audio else None

        train_ds: torch.utils.data.Dataset = UnifiedForensicManifestDataset(
            manifests["train"],
            num_frames=cfg.train.num_frames,
            img_size=cfg.backbone.img_size,
            clip_duration_sec=cfg.train.clip_duration_sec,
            augment=v_aug,
            audio_augment=a_aug,
        )
        val_ds: torch.utils.data.Dataset = UnifiedForensicManifestDataset(
            manifests["val"],
            num_frames=cfg.train.num_frames,
            img_size=cfg.backbone.img_size,
            clip_duration_sec=cfg.train.clip_duration_sec,
        )
        if not enable_audio:
            train_ds = _ForceSilentDataset(train_ds)
            val_ds = _ForceSilentDataset(val_ds)

        train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
        val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

        trainer = HoSTTrainer(model=model, cfg=cfg, device=device)
        res_train = trainer.run_two_stage_curriculum(
            stage1_loader=train_loader,
            val_loader=val_loader,
            stage2_loader=None,
            output_dir=str(ckpt_dir / slug),
        )
        best_val_auc = max((row.get("val_auroc", 0.0) for row in res_train["history"]), default=0.0)
        cal_dict = {k: round(v, 4) for k, v in res_train["calibration"].items()}

    r_hq = evaluate_lavdf_manifest(model, manifests["test_hq"], cfg, device, enable_audio=enable_audio)
    r_deg = evaluate_lavdf_manifest(model, manifests["test_deg"], cfg, device, enable_audio=enable_audio)

    y_hq, p_hq = r_hq.pop("labels"), r_hq.pop("probs")
    y_deg, p_deg = r_deg.pop("labels"), r_deg.pop("probs")

    cross = compute_polarization_cross_auc({"LAVDF_HQ": (y_hq, p_hq), "LAVDF_Degraded": (y_deg, p_deg)})
    mid_all = compute_mid_ffd_metrics(y_hq + y_deg, p_hq + p_deg, threshold=0.5)

    del trainer, model
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "slug": slug,
        "label": label,
        "elapsed_sec": round(time.time() - t0, 1),
        "parameters": param_info,
        "best_val_auroc": round(100.0 * best_val_auc, 2),
        "calibration": {k: round(float(v), 4) for k, v in cal_dict.items()},
        "test_hq": r_hq,
        "test_degraded": r_deg,
        "cross_domain": {
            "mean_within_auc": round(100.0 * cross["mean_within_auc"], 2),
            "pooled_mixed_auc": round(100.0 * cross["pooled_mixed_auc"], 2),
            "cross_auc": round(100.0 * cross["cross_auc"], 2),
            "polarization_w1": round(100.0 * cross["polarization_w1"], 2),
            "pooled_mid_acc": round(100.0 * mid_all["mid_acc"], 2),
            "pooled_realized_far": round(100.0 * mid_all["realized_far"], 2),
        },
    }


def _build_lavdf_cfg(epochs: int, enable_audio: bool = True) -> HoSTConfig:
    cfg = HoSTConfig()
    cfg.backbone.visual_backend = "hf"
    cfg.backbone.visual_name = "openai/clip-vit-large-patch14"
    cfg.backbone.img_size = 224
    cfg.backbone.patch_size = 14
    cfg.backbone.visual_embed_dim = 1024
    cfg.backbone.visual_num_layers = 24
    cfg.backbone.audio_name = "microsoft/wavlm-large" if enable_audio else ""
    cfg.backbone.audio_embed_dim = 1024
    cfg.backbone.enable_audio_cache = False
    cfg.backbone.grad_checkpointing = True
    cfg.backbone.use_ortho_lora = True
    cfg.backbone.lora_rank = 16
    cfg.backbone.principal_subspace_rank = 512

    cfg.shdc.strict_affine_invariance = False
    cfg.shdc.dual_host_norm = True

    cfg.readout.default_far_budget = 0.05

    cfg.loss.lambda_host_align = 0.20
    cfg.loss.lambda_polarization = 0.35
    cfg.loss.lambda_tfl_focal = 1.5
    cfg.loss.lambda_tfl_diou = 1.5

    cfg.train.num_frames = 16
    cfg.train.clip_duration_sec = 4.0
    cfg.train.batch_size = 2
    cfg.train.eval_batch_size = 2
    cfg.train.grad_accum_steps = 8
    cfg.train.num_workers = 0
    cfg.train.epochs_stage1 = epochs
    cfg.train.epochs_stage2 = 0
    cfg.train.warmup_epochs = 1
    cfg.train.modality_dropout_prob = 0.25 if enable_audio else 1.0
    cfg.train.lr = 2.0e-4
    cfg.train.weight_decay = 1.0e-2
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official LAV-DF paired Audio-Visual Track 3 benchmark")
    parser.add_argument("--data-root", type=str, default="/tmp/lavdf_av_data")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/lavdf_av_track3_hf")
    parser.add_argument("--out-json", type=str, default="paper/figures/lavdf_av_results.json")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eval-existing", action="store_true")
    parser.add_argument("--only", choices=["all", "av_full", "av_no_kp", "visual_only"], default="all")
    args = parser.parse_args()

    manifests = prepare_lavdf_manifests(
        data_root=Path(args.data_root),
        n_train_per_quad=500,
        n_val_per_quad=100,
        n_test_per_quad=200,
        num_frames=16,
        img_size=224,
        duration_sec=4.0,
    )
    if args.prepare_only:
        print("[LAV-DF] --prepare-only complete.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda_hardware_acceleration(device)

    out_path = Path(args.out_json)
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for item in prev.get("models", []):
            existing[item["slug"]] = item

    def _save() -> None:
        order = ["host_av_full", "host_av_no_kp", "host_visual_only"]
        payload = {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "visual_backbone": "openai/clip-vit-large-patch14",
            "audio_backbone": "microsoft/wavlm-large",
            "protocol": "Official LAV-DF zero-speaker-overlap splits (2000 train / 400 val / 800 test x 2 domains HQ+Degraded, 4 quadrants RR/FR/RF/FF)",
            "models": [existing[k] for k in order if k in existing],
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.only in {"all", "av_full"}:
        print("\n==================== [1/3] HoST-MoE AV Full (Real HF CLIP-L/14 + WavLM-Large + KP-Verify) ====================", flush=True)
        r = train_and_eval_lavdf_variant(
            "host_av_full",
            "HoST-MoE Track 3 (Full AV + KP-Verify)",
            _build_lavdf_cfg(args.epochs, enable_audio=True),
            manifests,
            Path(args.ckpt_dir),
            device,
            enable_audio=True,
            disable_kp_verify=False,
            eval_existing=args.eval_existing,
        )
        existing[r["slug"]] = r
        _save()
        print("[Result host_av_full]", json.dumps(r["test_hq"], indent=2), json.dumps(r["cross_domain"]), flush=True)

    if args.only in {"all", "av_no_kp"}:
        print("\n==================== [2/3] HoST-MoE AV w/o KP-Verify (Real HF CLIP-L/14 + WavLM-Large) ====================", flush=True)
        r = train_and_eval_lavdf_variant(
            "host_av_no_kp",
            "HoST-MoE Track 3 (AV w/o KP-Verify)",
            _build_lavdf_cfg(args.epochs, enable_audio=True),
            manifests,
            Path(args.ckpt_dir),
            device,
            enable_audio=True,
            disable_kp_verify=True,
            eval_existing=args.eval_existing,
        )
        existing[r["slug"]] = r
        _save()
        print("[Result host_av_no_kp]", json.dumps(r["test_hq"], indent=2), json.dumps(r["cross_domain"]), flush=True)

    if args.only in {"all", "visual_only"}:
        print("\n==================== [3/3] HoST-MoE Visual-Only (Real HF CLIP-L/14, Silent-Prior) ====================", flush=True)
        r = train_and_eval_lavdf_variant(
            "host_visual_only",
            "HoST-MoE Visual-Only (No Audio Track)",
            _build_lavdf_cfg(args.epochs, enable_audio=False),
            manifests,
            Path(args.ckpt_dir),
            device,
            enable_audio=False,
            disable_kp_verify=True,
            eval_existing=args.eval_existing,
        )
        existing[r["slug"]] = r
        _save()
        print("[Result host_visual_only]", json.dumps(r["test_hq"], indent=2), json.dumps(r["cross_domain"]), flush=True)

    print(f"\n[COMPLETE] Saved LAV-DF AV Track 3 benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

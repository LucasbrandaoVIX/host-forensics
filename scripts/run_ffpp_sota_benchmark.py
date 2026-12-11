#!/usr/bin/env python3
"""Full-Scale CVPR/ICML Cross-Dataset & Cross-Manipulation Benchmark Runner on RTX 5090.

Protocol (Zero Identity Overlap, Zero Test-Time Threshold Tuning):
  - Training: FaceForensics++ (c23) IDs 000..719 (Original + Deepfakes, Face2Face, FaceSwap, NeuralTextures)
    with exact pixel-aligned manipulation masks and 2.2x host-context face framing.
  - Validation & Conformal Calibration: FF++ (c23) IDs 720..859 across HQ / H.264 CRF-32 / Laundered domains.
  - Held-Out Zero-Shot Test Suite (5 Real Benchmarks):
      1. FF++_Test (IDs 860..999, 4 seen methods + manipulated-only spatial mIoU & J&F)
      2. FF++_FaceShifter (IDs 860..999, unseen 5th manipulation method)
      3. Celeb-DF-v2 (300 held-out clips across HQ / H.264 CRF-35 / Laundered -> Multi-Domain Cross-AUC)
      4. Google_DFD (300 held-out clips across HQ / H.264 CRF-35 / Laundered -> Multi-Domain Cross-AUC)
      5. TalkingHeadBench (2024-2026 LivePortrait, Hallo, Hallo2, EmoPortrait, AniPortrait vs FF++ reals)

Compares apples-to-apples on the exact same frozen `CLIP-ViT-L/14` backbone & data splits:
  1. HoST-MoE (Full: Ortho SVD-LoRA + Tri-STMoE + MN-Stem + Strict SHDC + Host-Align + Conformal Cal.)
  2. Effort-Style Baseline (Frozen CLIP-ViT-L/14 + Ortho SVD-LoRA + Mean-Pool Classifier, no SHDC/MoE/MN-Stem)
  3. HoST-MoE w/o SHDC & Host-Align (Ablation isolating de-polarization & cross-domain FAR calibration)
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
import re
import subprocess
import tempfile
import threading
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import HfApi, hf_hub_download

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.transforms import CompoundDegradationAndLaundering, SelfBlendedVideoAug
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.engine.trainer import HoSTTrainer, configure_cuda_hardware_acceleration
from host_forensics.metrics.evaluation import (
    compute_auroc,
    compute_eer,
    compute_mid_ffd_metrics,
    compute_polarization_cross_auc,
    compute_spatial_grounding_metrics,
)
from host_forensics.models.backbones import OrthogonalSVDLinear, _discover_hf_encoder_layers
from host_forensics.models.host_model import HoSTForensicsModel, PristineQuantileCalibrator


FFPP_REPO = "gonnerthetooner/FaceForensics"
CELEB_DFD_REPO = "gonnerthetooner/deepfake_video_data"
THB_REPO = "luchaoqi/TalkingHeadBench"
FFPP_PREFIX = "faceforensics_c23/FaceForensics++_C23"

_MTCNN_DETECTOR: Any = None
_MTCNN_LOCK = threading.Lock()


def _get_mtcnn_detector() -> Any:
    global _MTCNN_DETECTOR
    if _MTCNN_DETECTOR is None:
        from facenet_pytorch import MTCNN

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        _MTCNN_DETECTOR = MTCNN(keep_all=True, min_face_size=24, thresholds=[0.55, 0.65, 0.70], device=dev)
    return _MTCNN_DETECTOR


def _normalize_rgb(frames_01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (frames_01.clamp(0.0, 1.0) - mean) / std


def _decode_video_native_u8(
    path: str,
    num_frames: int = 8,
    start_sec: float = 0.0,
    duration_sec: float = 2.0,
    max_short_side: int = 360,
) -> np.ndarray:
    """Decode `num_frames` RGB frames as `(T, H, W, 3)` uint8 preserving native aspect ratio."""
    ffmpeg = _resolve_media_bin("ffmpeg")
    ffprobe = _resolve_media_bin("ffprobe")

    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", path],
        capture_output=True, text=True, check=False,
    )
    w, h, dur = 640, 360, 4.0
    if probe.returncode == 0 and probe.stdout:
        info = json.loads(probe.stdout)
        streams = info.get("streams", [])
        if streams:
            w = int(streams[0].get("width", 640) or 640)
            h = int(streams[0].get("height", 360) or 360)
        raw_dur = info.get("format", {}).get("duration")
        if raw_dur:
            dur = max(0.5, float(raw_dur))

    # Scale preserving aspect ratio so min(H, W) <= max_short_side (even dims for libx264)
    scale = min(1.0, float(max_short_side) / float(max(1, min(h, w))))
    out_w = max(64, (int(round(w * scale)) // 2) * 2)
    out_h = max(64, (int(round(h * scale)) // 2) * 2)

    safe_start = min(start_sec, max(0.0, dur - duration_sec))
    clip_dur = min(duration_sec, max(0.5, dur - safe_start))
    fps = max(1.0, num_frames / clip_dur)

    cmd = [ffmpeg, "-v", "error"]
    if safe_start > 0.0:
        cmd.extend(["-ss", f"{safe_start:.3f}"])
    cmd.extend([
        "-t", f"{clip_dur + 0.3:.3f}",
        "-i", path,
        "-vf", f"fps={fps:.4f},scale={out_w}:{out_h}:flags=bicubic",
        "-frames:v", str(num_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    frame_bytes = out_h * out_w * 3
    n_dec = len(proc.stdout) // frame_bytes
    if n_dec == 0:
        return np.zeros((num_frames, out_h, out_w, 3), dtype=np.uint8)
    arr = np.frombuffer(proc.stdout[: n_dec * frame_bytes], dtype=np.uint8).copy()
    arr = arr.reshape(n_dec, out_h, out_w, 3)
    if n_dec < num_frames:
        pad = np.repeat(arr[-1:], num_frames - n_dec, axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    return arr[:num_frames]


def _decode_single_thumb_rgb(path: str, max_side: int = 256) -> tuple[np.ndarray | None, int, int]:
    """Fast single-frame FFmpeg thumbnail decode for batch GPU MTCNN detection (avoids multi-thread CUDA locks)."""
    ffmpeg = _resolve_media_bin("ffmpeg")
    ffprobe = _resolve_media_bin("ffprobe")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", path],
        capture_output=True, text=True, check=False,
    )
    w, h = 640, 360
    if probe.returncode == 0 and probe.stdout:
        streams = json.loads(probe.stdout).get("streams", [])
        if streams:
            w = int(streams[0].get("width", 640) or 640)
            h = int(streams[0].get("height", 360) or 360)

    # Target native decode dims (matching _decode_video_native_u8 max_short_side=480)
    nat_scale = min(1.0, 480.0 / float(max(1, min(h, w))))
    nat_w = max(64, (int(round(w * nat_scale)) // 2) * 2)
    nat_h = max(64, (int(round(h * nat_scale)) // 2) * 2)

    det_scale = min(1.0, float(max_side) / float(max(nat_h, nat_w)))
    dw = max(64, (int(round(nat_w * det_scale)) // 2) * 2)
    dh = max(64, (int(round(nat_h * det_scale)) // 2) * 2)

    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", "0.5", "-i", path,
         "-vf", f"scale={dw}:{dh}:flags=bilinear", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=False,
    )
    if len(proc.stdout) < dw * dh * 3:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", path,
             "-vf", f"scale={dw}:{dh}:flags=bilinear", "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=False,
        )
    if len(proc.stdout) < dw * dh * 3:
        return None, nat_h, nat_w
    arr = np.frombuffer(proc.stdout[: dw * dh * 3], dtype=np.uint8).copy().reshape(dh, dw, 3)
    return arr, nat_h, nat_w


def _precompute_mtcnn_boxes(
    video_paths: list[str], expand_ratio: float = 2.0
) -> dict[str, tuple[int, int, int]]:
    """Decode thumbnails in parallel CPU threads, then run lock-free main-thread GPU MTCNN."""
    t0 = time.time()
    thumbs: dict[str, tuple[np.ndarray | None, int, int]] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for vp, res in zip(video_paths, pool.map(_decode_single_thumb_rgb, video_paths)):
            thumbs[vp] = res
    print(f"[Data] Decoded {len(video_paths)} thumbnails in {time.time()-t0:.1f}s. Running main-thread GPU MTCNN...", flush=True)

    det = _get_mtcnn_detector()
    boxes_out: dict[str, tuple[int, int, int]] = {}
    hits = 0
    t1 = time.time()
    with torch.inference_mode():
        for vp in video_paths:
            arr, nat_h, nat_w = thumbs[vp]
            if arr is None:
                continue
            dh, dw, _ = arr.shape
            sx = float(nat_w) / float(dw)
            sy = float(nat_h) / float(dh)
            min_dim = min(nat_h, nat_w)
            try:
                b_arr, p_arr = det.detect(Image.fromarray(arr))
            except Exception:
                b_arr, p_arr = None, None
            if b_arr is not None and p_arr is not None and len(b_arr) > 0:
                best_sc, best_box = -1.0, None
                for b_xyxy, pv in zip(b_arr, p_arr):
                    if pv is None or float(pv) < 0.70:
                        continue
                    x1, y1, x2, y2 = float(b_xyxy[0]) * sx, float(b_xyxy[1]) * sy, float(b_xyxy[2]) * sx, float(b_xyxy[3]) * sy
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    sc = float(pv) * (bw * bh) ** 0.5
                    if sc > best_sc:
                        best_sc = sc
                        best_box = (0.5 * (x1 + x2), 0.5 * (y1 + y2), max(bw, bh))
                if best_box is not None:
                    cx, cy, fsize = best_box
                    side = int(round(max(80.0, min(float(min_dim), fsize * expand_ratio))))
                    y0 = int(round(min(max(0.0, cy - 0.5 * side), float(nat_h - side))))
                    x0 = int(round(min(max(0.0, cx - 0.5 * side), float(nat_w - side))))
                    boxes_out[vp] = (y0, x0, side)
                    hits += 1
    print(f"[Data] GPU MTCNN detected faces on {hits}/{len(video_paths)} unique videos in {time.time()-t1:.1f}s.", flush=True)
    return boxes_out


def _detect_host_context_face_box(
    frames_u8: np.ndarray, expand_ratio: float = 2.0, use_mtcnn: bool = True
) -> tuple[int, int, int]:
    """Locate a square `(y0, x0, side)` crop preserving both foreground face (~25%) and host context (~75%).

    Uses GPU MTCNN face detection (2.0x expanded around the detected face so wide-angle shots like
    Google DFD retain crisp facial details while preserving ~75% unmanipulated host context) with
    automatic fallback to YCbCr skin + temporal motion salience if no face is detected.
    """
    t, h, w, _ = frames_u8.shape
    min_dim = min(h, w)
    if min_dim <= 64:
        return 0, 0, min_dim

    if use_mtcnn:
        try:
            det = _get_mtcnn_detector()
            # Downscale 2 representative frames to max_side=256 (~10x fewer pixels for P-Net pyramid -> ~15ms/clip!)
            sample_idx = [t // 3, (2 * t) // 3] if t >= 3 else [0]
            det_scale = min(1.0, 256.0 / float(max(h, w)))
            dw = max(64, int(round(w * det_scale)))
            dh = max(64, int(round(h * det_scale)))
            pil_frames = [
                Image.fromarray(frames_u8[fi]).resize((dw, dh), Image.BILINEAR)
                for fi in sample_idx
            ]
            with _MTCNN_LOCK, torch.inference_mode():
                all_boxes, all_probs = det.detect(pil_frames)
            cands: list[tuple[float, float, float]] = []
            inv_s = 1.0 / det_scale
            if all_boxes is not None and all_probs is not None:
                for boxes_f, probs_f in zip(all_boxes, all_probs):
                    if boxes_f is None or probs_f is None or len(boxes_f) == 0:
                        continue
                    best_score = -1.0
                    best_box = None
                    for b_xyxy, p_val in zip(boxes_f, probs_f):
                        if p_val is None or float(p_val) < 0.70:
                            continue
                        x1, y1, x2, y2 = [float(v) * inv_s for v in b_xyxy]
                        bw = max(1.0, x2 - x1)
                        bh = max(1.0, y2 - y1)
                        score = float(p_val) * (bw * bh) ** 0.5
                        if score > best_score:
                            best_score = score
                            best_box = (0.5 * (x1 + x2), 0.5 * (y1 + y2), max(bw, bh))
                    if best_box is not None:
                        cands.append(best_box)
            if cands:
                cx = float(np.median([c[0] for c in cands]))
                cy = float(np.median([c[1] for c in cands]))
                fsize = float(np.median([c[2] for c in cands]))
                side = int(round(max(80.0, min(float(min_dim), fsize * expand_ratio))))
                y0 = int(round(min(max(0.0, cy - 0.5 * side), float(h - side))))
                x0 = int(round(min(max(0.0, cx - 0.5 * side), float(w - side))))
                return y0, x0, side
        except Exception:
            pass

    f01 = torch.from_numpy(frames_u8.astype(np.float32) / 255.0)  # (T, H, W, 3)
    r, g, b = f01[..., 0], f01[..., 1], f01[..., 2]
    cb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = torch.exp(-(((cb - 0.43) / 0.09) ** 2 + ((cr - 0.58) / 0.09) ** 2)).mean(dim=0)

    if t > 1:
        motion = (f01[1:] - f01[:-1]).abs().mean(dim=(0, 3))
        motion = motion / motion.amax().clamp(min=1e-4)
    else:
        motion = torch.zeros_like(skin)

    yy = torch.linspace(-1.0, 1.0, h).view(h, 1)
    xx = torch.linspace(-1.0, 1.0, w).view(1, w)
    prior = torch.exp(-0.5 * (((yy + 0.12) / 0.65) ** 2 + (xx / 0.70) ** 2))
    salience = (0.60 * skin + 0.40 * motion) * (0.45 + 0.55 * prior)

    # Size crop to ~78% of min_dim (keeps face crisp while preserving ~70-80% host context)
    side = max(64, int(round(min_dim * 0.78)))
    if side >= min_dim:
        side = min_dim
        y0 = max(0, (h - side) // 2)
        x0 = max(0, (w - side) // 2)
        return y0, x0, side

    stride = 4
    win_score = F.avg_pool2d(salience.view(1, 1, h, w), kernel_size=side, stride=stride).squeeze(0).squeeze(0)
    best_flat = int(win_score.argmax().item())
    best_r = best_flat // win_score.shape[1]
    best_c = best_flat % win_score.shape[1]
    y0 = min(max(0, best_r * stride), h - side)
    x0 = min(max(0, best_c * stride), w - side)
    return y0, x0, side


def _crop_and_resize_01(frames_u8: np.ndarray, box: tuple[int, int, int], out_size: int = 224) -> torch.Tensor:
    y0, x0, side = box
    _, h, w, _ = frames_u8.shape
    s = min(side, h, w)
    y0 = min(max(0, y0), h - s)
    x0 = min(max(0, x0), w - s)
    crop = frames_u8[:, y0 : y0 + s, x0 : x0 + s, :]
    t_tensor = torch.from_numpy(crop.copy()).permute(0, 3, 1, 2).float() / 255.0
    if s != out_size:
        t_tensor = F.interpolate(t_tensor, size=(out_size, out_size), mode="bicubic", align_corners=False)
    return t_tensor.clamp(0.0, 1.0)


def _reencode_h264_01(frames_01: torch.Tensor, crf: int = 35) -> torch.Tensor:
    ffmpeg = _resolve_media_bin("ffmpeg")
    t, _, h, w = frames_01.shape
    raw_in = (frames_01.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8).tobytes()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", "8", "-i", "pipe:0",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf),
             "-pix_fmt", "yuv420p", tmp.name],
            input=raw_in, capture_output=True, check=True,
        )
        dec = subprocess.run(
            [ffmpeg, "-v", "error", "-i", tmp.name, "-frames:v", str(t),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=True,
        )
        arr = np.frombuffer(dec.stdout, dtype=np.uint8)
        n_dec = len(arr) // (h * w * 3)
        if n_dec == 0:
            return frames_01
        out = torch.from_numpy(arr[: n_dec * h * w * 3].copy()).view(n_dec, h, w, 3).permute(0, 3, 1, 2).float() / 255.0
        if out.shape[0] < t:
            out = torch.cat([out, out[-1:].repeat(t - out.shape[0], 1, 1, 1)], dim=0)
        return out[:t]


def _apply_domain_shift_01(frames_01: torch.Tensor, domain_kind: str) -> torch.Tensor:
    if domain_kind == "hq":
        return frames_01
    if domain_kind == "h264_crf35":
        return _reencode_h264_01(frames_01, crf=35)
    if domain_kind == "h264_crf32":
        return _reencode_h264_01(frames_01, crf=32)
    if domain_kind == "laundered":
        _, _, h, w = frames_01.shape
        low = F.interpolate(frames_01, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        rec = F.interpolate(low, size=(h, w), mode="bicubic", align_corners=False)
        blur = F.avg_pool2d(rec, kernel_size=3, stride=1, padding=1)
        sharp = (rec + 0.35 * (rec - blur)).clamp(0.0, 1.0)
        gain = torch.tensor([1.05, 0.99, 0.95], dtype=torch.float32).view(1, 3, 1, 1)
        bias = torch.tensor([0.02, 0.0, -0.015], dtype=torch.float32).view(1, 3, 1, 1)
        return (sharp * gain + bias).clamp(0.0, 1.0)
    raise ValueError(f"Unknown domain_kind={domain_kind}")


def _paired_diff_mask(real_01: torch.Tensor, fake_01: torch.Tensor) -> torch.Tensor:
    """Extract clean `(T, H, W)` pixel-aligned manipulation mask from FF++ twin pair."""
    diff = (real_01 - fake_01).abs().mean(dim=1, keepdim=True)  # (T, 1, H, W)
    smooth = F.avg_pool2d(diff, kernel_size=9, stride=1, padding=4)
    peak = smooth.amax(dim=(1, 2, 3), keepdim=True).clamp(min=0.02)
    mask = (smooth > (0.22 * peak)).float()
    mask = F.max_pool2d(mask, kernel_size=7, stride=1, padding=3)
    return mask.squeeze(1)


def _ffpp_target_id(rel_path: str) -> int | None:
    stem = Path(rel_path).stem
    m = re.match(r"^(\d{3})", stem)
    return int(m.group(1)) if m else None


def build_sota_benchmark_manifests(
    data_root: Path,
    num_frames: int = 8,
    img_size: int = 224,
    duration_sec: float = 2.0,
    n_train_reals: int = 720,
    n_train_per_method: int = 360,
    n_val_reals: int = 120,
    n_test_per_bench: int = 120,
    use_mtcnn: bool = True,
    expand_ratio: float = 2.0,
) -> dict[str, Path]:
    """Download & preprocess strict identity-disjoint FF++ c23 train/val/test + 4 zero-shot benchmarks."""
    manifest_dir = data_root / "manifests"
    tensor_dir = data_root / "tensors"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    tensor_dir.mkdir(parents=True, exist_ok=True)

    sentinel = manifest_dir / "_READY_FFPP_SOTA_V2_MTCNN.json"
    paths = {
        "train": manifest_dir / "ffpp_train.jsonl",
        "val": manifest_dir / "ffpp_val_cal.jsonl",
        "test_ffpp": manifest_dir / "test_ffpp.jsonl",
        "test_faceshifter": manifest_dir / "test_ffpp_faceshifter.jsonl",
        "test_celebdf": manifest_dir / "test_celebdf_v2.jsonl",
        "test_dfd": manifest_dir / "test_google_dfd.jsonl",
        "test_thb": manifest_dir / "test_talkingheadbench.jsonl",
    }
    if sentinel.exists() and all(p.exists() for p in paths.values()):
        print(f"[Data] Reusing cached FF++ SOTA manifests in {manifest_dir}", flush=True)
        return paths

    t0 = time.time()
    api = HfApi()
    print("[Data] Listing FaceForensics++ c23, Celeb-DF-v2, Google DFD & TalkingHeadBench on HF Hub...", flush=True)
    ff_files = sorted(api.list_repo_files(FFPP_REPO, repo_type="dataset"))
    cd_files = sorted(api.list_repo_files(CELEB_DFD_REPO, repo_type="dataset"))
    thb_files = sorted(api.list_repo_files(THB_REPO, repo_type="dataset"))

    # Organize FF++ c23 by method and target identity (000..719 train, 720..859 val, 860..999 test)
    methods_seen = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    ff_by_method: dict[str, dict[int, str]] = {m: {} for m in ["original", *methods_seen, "FaceShifter"]}
    for f in ff_files:
        if not f.startswith(f"{FFPP_PREFIX}/") or not f.endswith(".mp4"):
            continue
        parts = f.split("/")
        if len(parts) != 4:
            continue
        method = parts[2]
        if method not in ff_by_method:
            continue
        tid = _ffpp_target_id(f)
        if tid is not None and tid not in ff_by_method[method]:
            ff_by_method[method][tid] = f

    rng = random.Random(2026)

    def _pick_ids(id_min: int, id_max: int, limit: int, method: str = "original") -> list[int]:
        avail = sorted(i for i in ff_by_method[method].keys() if id_min <= i <= id_max)
        rng.shuffle(avail)
        return avail[:limit]

    train_real_ids = _pick_ids(0, 719, n_train_reals, "original")
    val_real_ids = _pick_ids(720, 859, n_val_reals, "original")
    test_real_ids = _pick_ids(860, 999, n_test_per_bench, "original")

    # Select fake IDs per method ensuring strict split isolation (and paired original exists for GT masks!)
    train_fakes: list[tuple[str, int, str, str]] = []
    for m in methods_seen:
        cands = [i for i in range(0, 720) if i in ff_by_method[m] and i in ff_by_method["original"]]
        rng.shuffle(cands)
        for tid in cands[:n_train_per_method]:
            train_fakes.append((m, tid, ff_by_method[m][tid], ff_by_method["original"][tid]))

    val_fakes: list[tuple[str, int, str, str]] = []
    for m in methods_seen:
        cands = [i for i in range(720, 860) if i in ff_by_method[m] and i in ff_by_method["original"]]
        rng.shuffle(cands)
        for tid in cands[: max(1, n_val_reals // 4)]:
            val_fakes.append((m, tid, ff_by_method[m][tid], ff_by_method["original"][tid]))

    test_ff_fakes: list[tuple[str, int, str, str]] = []
    for m in methods_seen:
        cands = [i for i in range(860, 1000) if i in ff_by_method[m] and i in ff_by_method["original"]]
        rng.shuffle(cands)
        for tid in cands[: max(1, n_test_per_bench // 4)]:
            test_ff_fakes.append((m, tid, ff_by_method[m][tid], ff_by_method["original"][tid]))

    fs_cands = [i for i in range(860, 1000) if i in ff_by_method["FaceShifter"] and i in ff_by_method["original"]]
    rng.shuffle(fs_cands)
    test_faceshifter_fakes = [
        ("FaceShifter", tid, ff_by_method["FaceShifter"][tid], ff_by_method["original"][tid])
        for tid in fs_cands[:n_test_per_bench]
    ]

    # Celeb-DF-v2 & Google DFD unseen test sets (150 real + 150 fake each)
    celeb_real = [f for f in cd_files if (f.startswith("celebdf_v2/Celeb-real/") or f.startswith("celebdf_v2/YouTube-real/")) and f.endswith(".mp4")]
    celeb_fake = [f for f in cd_files if f.startswith("celebdf_v2/Celeb-synthesis/") and f.endswith(".mp4")]
    dfd_real = [f for f in cd_files if "DFD_original" in f and f.endswith(".mp4")]
    dfd_fake = [f for f in cd_files if "DFD_manipulated" in f and f.endswith(".mp4")]
    rng.shuffle(celeb_real)
    rng.shuffle(celeb_fake)
    rng.shuffle(dfd_real)
    rng.shuffle(dfd_fake)
    n_cd = n_test_per_bench
    celeb_real_sel, celeb_fake_sel = celeb_real[:n_cd], celeb_fake[:n_cd]
    dfd_real_sel, dfd_fake_sel = dfd_real[:n_cd], dfd_fake[:n_cd]

    # TalkingHeadBench (modern 2024-2026 diffusion/implicit-keypoint portrait reenactment & animation)
    thb_gens = ["LivePortrait", "Hallo", "Hallo2", "EmoPortrait", "AniPortraitVideo"]
    thb_fakes_sel: list[tuple[str, str]] = []
    per_gen = max(1, n_test_per_bench // len(thb_gens))
    for g in thb_gens:
        g_files = [f for f in thb_files if f.startswith(f"fake/{g}/") and f.endswith(".mp4")]
        rng.shuffle(g_files)
        for gf in g_files[:per_gen]:
            thb_fakes_sel.append((g, gf))

    # Collect unique HF downloads across all 3 repos
    ff_needed = sorted(
        set(
            [ff_by_method["original"][i] for i in (train_real_ids + val_real_ids + test_real_ids)]
            + [f for _, _, f, _ in (train_fakes + val_fakes + test_ff_fakes + test_faceshifter_fakes)]
            + [r for _, _, _, r in (train_fakes + val_fakes + test_ff_fakes + test_faceshifter_fakes)]
        )
    )
    cd_needed = sorted(set(celeb_real_sel + celeb_fake_sel + dfd_real_sel + dfd_fake_sel))
    thb_needed = sorted(set(gf for _, gf in thb_fakes_sel))

    print(
        f"[Data] Downloading {len(ff_needed)} FF++ c23 + {len(cd_needed)} Celeb-DF/DFD + {len(thb_needed)} TalkingHeadBench videos...",
        flush=True,
    )
    local_ff: dict[str, str] = {}
    local_cd: dict[str, str] = {}
    local_thb: dict[str, str] = {}

    def _dl(repo: str, rel: str) -> tuple[str, str]:
        return rel, hf_hub_download(repo, rel, repo_type="dataset")

    with ThreadPoolExecutor(max_workers=12) as pool:
        for rel, loc in pool.map(lambda r: _dl(FFPP_REPO, r), ff_needed):
            local_ff[rel] = loc
        for rel, loc in pool.map(lambda r: _dl(CELEB_DFD_REPO, r), cd_needed):
            local_cd[rel] = loc
        for rel, loc in pool.map(lambda r: _dl(THB_REPO, r), thb_needed):
            local_thb[rel] = loc

    print(f"[Data] Downloaded all {len(ff_needed)+len(cd_needed)+len(thb_needed)} videos in {time.time()-t0:.1f}s. Preprocessing face-context tensors...", flush=True)

    # Precompute GPU MTCNN boxes once on main thread (lock-free, ~30s for all 3394 videos!)
    precomputed_boxes: dict[str, tuple[int, int, int]] = {}
    if use_mtcnn:
        box_cache_file = manifest_dir / "_mtcnn_boxes_cache.json"
        if box_cache_file.exists():
            raw_c = json.loads(box_cache_file.read_text(encoding="utf-8"))
            precomputed_boxes = {k: tuple(v) for k, v in raw_c.items()}
            print(f"[Data] Reusing {len(precomputed_boxes)} cached MTCNN face boxes.", flush=True)
        else:
            unique_vids = sorted(set(list(local_ff.values()) + list(local_cd.values()) + list(local_thb.values())))
            precomputed_boxes = _precompute_mtcnn_boxes(unique_vids, expand_ratio=expand_ratio)
            box_cache_file.write_text(json.dumps({k: list(v) for k, v in precomputed_boxes.items()}), encoding="utf-8")
            # Release GPU MTCNN immediately before parallel CPU FFmpeg workers start
            global _MTCNN_DETECTOR
            if _MTCNN_DETECTOR is not None:
                del _MTCNN_DETECTOR
                _MTCNN_DETECTOR = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Worker helper to decode, frame, shift, and write .pt tensor (pure CPU, ZERO CUDA locks!)
    def _process_clip(job: dict[str, Any]) -> dict[str, Any]:
        cid = job["video_id"]
        v_path = job["local_video"]
        r_path = job.get("local_real_twin")
        start_s = float(job.get("start_sec", 0.0))
        dom_kind = job["domain_kind"]

        vp = tensor_dir / f"{cid}_rgb.pt"
        needs_mask = (job["video_label"] == 0 and job.get("save_zero_mask", False)) or (
            job["video_label"] == 1 and r_path is not None
        )
        mp = tensor_dir / f"{cid}_mask.pt"
        if vp.exists() and (not needs_mask or mp.exists()):
            return {
                "video_id": cid,
                "domain": f"{job['domain_prefix']}_{dom_kind}",
                "video_tensor_pt": str(vp),
                "audio_tensor_pt": None,
                "mask_tensor_pt": str(mp) if needs_mask else None,
                "has_audio": False,
                "duration_sec": duration_sec,
                "video_label": int(job["video_label"]),
                "visual_label": int(job["video_label"]),
                "audio_label": 0,
                "visual_intervals": [[0.0, duration_sec]] if job["video_label"] == 1 else [],
                "audio_intervals": [],
            }

        u8 = _decode_video_native_u8(v_path, num_frames=num_frames, start_sec=start_s, duration_sec=duration_sec, max_short_side=480)
        box = precomputed_boxes.get(v_path)
        if box is None:
            box = _detect_host_context_face_box(u8, expand_ratio=expand_ratio, use_mtcnn=False)
        frames_01 = _crop_and_resize_01(u8, box, out_size=img_size)

        mask_pt: str | None = None
        if job["video_label"] == 0 and job.get("save_zero_mask", False):
            m = torch.zeros(num_frames, img_size, img_size, dtype=torch.uint8)
            mp = tensor_dir / f"{cid}_mask.pt"
            torch.save(m, mp)
            mask_pt = str(mp)
        elif job["video_label"] == 1 and r_path is not None:
            r_u8 = _decode_video_native_u8(r_path, num_frames=num_frames, start_sec=start_s, duration_sec=duration_sec, max_short_side=480)
            r_01 = _crop_and_resize_01(r_u8, box, out_size=img_size)
            m = (_paired_diff_mask(r_01, frames_01) > 0.5).to(dtype=torch.uint8)
            mp = tensor_dir / f"{cid}_mask.pt"
            torch.save(m, mp)
            mask_pt = str(mp)

        shifted_01 = _apply_domain_shift_01(frames_01, dom_kind)
        norm_vid = _normalize_rgb(shifted_01).half()
        vp = tensor_dir / f"{cid}_rgb.pt"
        torch.save(norm_vid, vp)

        return {
            "video_id": cid,
            "domain": f"{job['domain_prefix']}_{dom_kind}",
            "video_tensor_pt": str(vp),
            "audio_tensor_pt": None,
            "mask_tensor_pt": mask_pt,
            "has_audio": False,
            "duration_sec": duration_sec,
            "video_label": int(job["video_label"]),
            "visual_label": int(job["video_label"]),
            "audio_label": 0,
            "visual_intervals": [[0.0, duration_sec]] if job["video_label"] == 1 else [],
            "audio_intervals": [],
        }

    # Assemble all preprocessing jobs
    train_jobs: list[dict[str, Any]] = []
    # 2 temporal windows per train original -> 800 real clips matching 800 fake clips (exact 1:1 balance!)
    for idx, tid in enumerate(train_real_ids):
        for w_i, st in enumerate((0.0, 2.0)):
            train_jobs.append({
                "video_id": f"tr_real_{tid:03d}_w{w_i}",
                "local_video": local_ff[ff_by_method["original"][tid]],
                "start_sec": st,
                "video_label": 0,
                "save_zero_mask": True,
                "domain_prefix": "ffpp_train_real",
                "domain_kind": "hq",
            })
    for idx, (m, tid, f_rel, r_rel) in enumerate(train_fakes):
        train_jobs.append({
            "video_id": f"tr_fake_{m}_{tid:03d}",
            "local_video": local_ff[f_rel],
            "local_real_twin": local_ff[r_rel],
            "start_sec": 0.0,
            "video_label": 1,
            "domain_prefix": f"ffpp_train_{m}",
            "domain_kind": "hq",
        })

    # Val & Conformal Calibration jobs across 3 realistic domains (HQ, H.264 CRF-32, Laundered)
    val_doms = ["hq", "h264_crf32", "laundered"]
    val_jobs: list[dict[str, Any]] = []
    for idx, tid in enumerate(val_real_ids):
        val_jobs.append({
            "video_id": f"va_real_{tid:03d}",
            "local_video": local_ff[ff_by_method["original"][tid]],
            "video_label": 0,
            "save_zero_mask": True,
            "domain_prefix": "ffpp_val",
            "domain_kind": val_doms[idx % 3],
        })
    for idx, (m, tid, f_rel, r_rel) in enumerate(val_fakes):
        val_jobs.append({
            "video_id": f"va_fake_{m}_{tid:03d}",
            "local_video": local_ff[f_rel],
            "local_real_twin": local_ff[r_rel],
            "video_label": 1,
            "domain_prefix": "ffpp_val",
            "domain_kind": val_doms[idx % 3],
        })

    # Test Bench 1: FF++_Test (IDs 860..999)
    test_doms = ["hq", "h264_crf35", "laundered"]
    t_ffpp_jobs: list[dict[str, Any]] = []
    for idx, tid in enumerate(test_real_ids):
        t_ffpp_jobs.append({
            "video_id": f"te_ff_real_{tid:03d}",
            "local_video": local_ff[ff_by_method["original"][tid]],
            "video_label": 0,
            "save_zero_mask": True,
            "domain_prefix": "ffpp_test",
            "domain_kind": test_doms[idx % 3],
        })
    for idx, (m, tid, f_rel, r_rel) in enumerate(test_ff_fakes):
        t_ffpp_jobs.append({
            "video_id": f"te_ff_fake_{m}_{tid:03d}",
            "local_video": local_ff[f_rel],
            "local_real_twin": local_ff[r_rel],
            "video_label": 1,
            "domain_prefix": "ffpp_test",
            "domain_kind": test_doms[idx % 3],
        })

    # Test Bench 2: FF++_FaceShifter (unseen 5th manipulation family)
    t_fs_jobs: list[dict[str, Any]] = []
    for idx, tid in enumerate(test_real_ids):
        t_fs_jobs.append({
            "video_id": f"te_fs_real_{tid:03d}",
            "local_video": local_ff[ff_by_method["original"][tid]],
            "video_label": 0,
            "save_zero_mask": True,
            "domain_prefix": "faceshifter",
            "domain_kind": test_doms[idx % 3],
        })
    for idx, (m, tid, f_rel, r_rel) in enumerate(test_faceshifter_fakes):
        t_fs_jobs.append({
            "video_id": f"te_fs_fake_{tid:03d}",
            "local_video": local_ff[f_rel],
            "local_real_twin": local_ff[r_rel],
            "video_label": 1,
            "domain_prefix": "faceshifter",
            "domain_kind": test_doms[idx % 3],
        })

    # Test Bench 3: Celeb-DF-v2 (Zero-Shot Cross-Dataset, 3 domains)
    t_celeb_jobs: list[dict[str, Any]] = []
    for idx, rel in enumerate(celeb_real_sel):
        t_celeb_jobs.append({
            "video_id": f"te_cd_real_{idx:04d}",
            "local_video": local_cd[rel],
            "video_label": 0,
            "domain_prefix": "celebdf",
            "domain_kind": test_doms[idx % 3],
        })
    for idx, rel in enumerate(celeb_fake_sel):
        t_celeb_jobs.append({
            "video_id": f"te_cd_fake_{idx:04d}",
            "local_video": local_cd[rel],
            "video_label": 1,
            "domain_prefix": "celebdf",
            "domain_kind": test_doms[idx % 3],
        })

    # Test Bench 4: Google DFD (Zero-Shot Cross-Dataset, 3 domains)
    t_dfd_jobs: list[dict[str, Any]] = []
    for idx, rel in enumerate(dfd_real_sel):
        t_dfd_jobs.append({
            "video_id": f"te_dfd_real_{idx:04d}",
            "local_video": local_cd[rel],
            "video_label": 0,
            "domain_prefix": "dfd",
            "domain_kind": test_doms[idx % 3],
        })
    for idx, rel in enumerate(dfd_fake_sel):
        t_dfd_jobs.append({
            "video_id": f"te_dfd_fake_{idx:04d}",
            "local_video": local_cd[rel],
            "video_label": 1,
            "domain_prefix": "dfd",
            "domain_kind": test_doms[idx % 3],
        })

    # Test Bench 5: TalkingHeadBench (Zero-Shot 2024-2026 Portrait Animation & Diffusion Reenactment)
    t_thb_jobs: list[dict[str, Any]] = []
    for idx, tid in enumerate(test_real_ids):
        t_thb_jobs.append({
            "video_id": f"te_thb_real_{tid:03d}",
            "local_video": local_ff[ff_by_method["original"][tid]],
            "video_label": 0,
            "domain_prefix": "thb",
            "domain_kind": "hq",
        })
    for idx, (gen_name, rel) in enumerate(thb_fakes_sel):
        t_thb_jobs.append({
            "video_id": f"te_thb_fake_{gen_name}_{idx:04d}",
            "local_video": local_thb[rel],
            "video_label": 1,
            "domain_prefix": f"thb_{gen_name}",
            "domain_kind": "hq",
        })

    job_groups = [
        ("train", train_jobs),
        ("val", val_jobs),
        ("test_ffpp", t_ffpp_jobs),
        ("test_faceshifter", t_fs_jobs),
        ("test_celebdf", t_celeb_jobs),
        ("test_dfd", t_dfd_jobs),
        ("test_thb", t_thb_jobs),
    ]

    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for key, jobs in job_groups:
            rows = list(pool.map(_process_clip, jobs))
            with open(paths[key], "w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            counts[key] = len(rows)
            print(f"[Data] Wrote {key}: {len(rows)} clips -> {paths[key]}", flush=True)

    summary = {"counts": counts, "elapsed_sec": round(time.time() - t0, 1)}
    sentinel.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Data] Benchmark preprocessing complete in {summary['elapsed_sec']}s.", flush=True)
    return paths


class EffortStyleBaseline(nn.Module):
    """Apples-to-apples ICML'25 Effort-style baseline: frozen CLIP-ViT-L/14 + Ortho SVD-LoRA + Mean-Pool Head."""

    def __init__(self, cfg: HoSTConfig) -> None:
        super().__init__()
        from transformers import AutoModel

        self.cfg = cfg
        hf_model = AutoModel.from_pretrained(cfg.backbone.visual_name)
        if hasattr(hf_model, "vision_model") and not hasattr(hf_model, "encoder"):
            hf_model = hf_model.vision_model
        for p in hf_model.parameters():
            p.requires_grad_(False)
        for mod in hf_model.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = 0.0

        layers = _discover_hf_encoder_layers(hf_model, expected_layers=cfg.backbone.visual_num_layers)
        for blk in layers:
            for name, mod in list(blk.named_modules()):
                leaf = name.rsplit(".", 1)[-1] if "." in name else name
                if leaf in {"q_proj", "v_proj", "query", "value"} and isinstance(mod, nn.Linear):
                    parent_path, attr = name.rsplit(".", 1) if "." in name else ("", name)
                    parent = blk.get_submodule(parent_path) if parent_path else blk
                    setattr(
                        parent,
                        attr,
                        OrthogonalSVDLinear(
                            mod,
                            rank=cfg.backbone.lora_rank,
                            principal_rank=cfg.backbone.principal_subspace_rank,
                            orthogonal=True,
                        ),
                    )
        if cfg.backbone.grad_checkpointing and hasattr(hf_model, "activation_checkpointing_enable"):
            try:
                hf_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                hf_model.activation_checkpointing_enable()
        if hasattr(hf_model, "embeddings"):
            hf_model.embeddings.register_forward_hook(
                lambda _m, _i, o: o.requires_grad_(True) if (isinstance(o, torch.Tensor) and not o.requires_grad and torch.is_grad_enabled()) else o
            )
        self.vision = hf_model
        dim = cfg.backbone.visual_embed_dim
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 1))
        self.calibrator = PristineQuantileCalibrator(far_budget=cfg.readout.default_far_budget)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = video.shape
        frames = rearrange(video, "b t c h w -> (b t) c h w")
        out = self.vision(pixel_values=frames)
        cls_tok = out.last_hidden_state[:, 0, :]  # (B*T, D)
        vid_feat = rearrange(cls_tok, "(b t) d -> b t d", b=b, t=t).mean(dim=1)
        return self.head(vid_feat).squeeze(-1)


@torch.inference_mode()
def evaluate_manifest_host(
    model: HoSTForensicsModel, manifest: Path, cfg: HoSTConfig, device: torch.device
) -> dict[str, Any]:
    ds = UnifiedForensicManifestDataset(
        manifest, num_frames=cfg.train.num_frames, img_size=cfg.backbone.img_size, clip_duration_sec=cfg.train.clip_duration_sec
    )
    loader = build_optimized_dataloader(ds, batch_size=cfg.train.eval_batch_size, shuffle=False, device=device, num_workers=cfg.train.num_workers)
    model.eval()

    labels, probs, domains = [], [], []
    pred_masks, gt_masks = [], []
    for batch in loader:
        video = batch["video"].to(device, non_blocking=True)
        has_aud = batch["has_audio"].to(device, non_blocking=True)
        targets = batch["targets"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(video=video, audio=None, has_audio=has_aud, duration_sec=cfg.train.clip_duration_sec)
        p = out.calibrated_prob.detach().float().cpu().tolist()
        labels.extend(targets.video_label.tolist())
        probs.extend(p)
        domains.extend(batch["domains"])
        if targets.has_mask_gt is not None and targets.gt_masks is not None and bool(targets.has_mask_gt.any().item()):
            vm = targets.has_mask_gt.bool()
            pred_masks.append(torch.sigmoid(out.mask_logits[vm].float()).cpu().numpy())
            gt_masks.append(targets.gt_masks[vm].cpu().numpy())

    return _summarize_eval(labels, probs, domains, pred_masks, gt_masks)


@torch.inference_mode()
def evaluate_manifest_effort(
    model: EffortStyleBaseline, manifest: Path, cfg: HoSTConfig, device: torch.device
) -> dict[str, Any]:
    ds = UnifiedForensicManifestDataset(
        manifest, num_frames=cfg.train.num_frames, img_size=cfg.backbone.img_size, clip_duration_sec=cfg.train.clip_duration_sec
    )
    loader = build_optimized_dataloader(ds, batch_size=cfg.train.eval_batch_size, shuffle=False, device=device, num_workers=cfg.train.num_workers)
    model.eval()

    labels, probs, domains = [], [], []
    for batch in loader:
        video = batch["video"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(video)
        p, _ = model.calibrator.calibrate_decisions(
            logits, torch.full_like(logits, -20.0), torch.zeros(video.shape[0], dtype=torch.bool, device=device)
        )
        labels.extend(batch["targets"].video_label.tolist())
        probs.extend(p.detach().float().cpu().tolist())
        domains.extend(batch["domains"])

    return _summarize_eval(labels, probs, domains, [], [])


def _summarize_eval(
    labels: list[float],
    probs: list[float],
    domains: list[str],
    pred_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> dict[str, Any]:
    dom_buckets: dict[str, tuple[list[float], list[float]]] = {}
    for y, p, d in zip(labels, probs, domains):
        dom_buckets.setdefault(d, ([], []))
        dom_buckets[d][0].append(y)
        dom_buckets[d][1].append(p)
    valid_doms = {k: v for k, v in dom_buckets.items() if len(set(v[0])) == 2}
    dom_cross = (
        compute_polarization_cross_auc(valid_doms)
        if len(valid_doms) >= 2
        else {"cross_auc": compute_auroc(labels, probs), "polarization_w1": 0.0}
    )
    mid = compute_mid_ffd_metrics(labels, probs, threshold=0.5)
    out: dict[str, Any] = {
        "num_clips": len(labels),
        "auroc": round(100.0 * compute_auroc(labels, probs), 2),
        "eer": round(100.0 * compute_eer(labels, probs), 2),
        "domain_cross_auc": round(100.0 * dom_cross["cross_auc"], 2),
        "domain_pol_w1": round(100.0 * dom_cross["polarization_w1"], 2),
        "mid_acc": round(100.0 * mid["mid_acc"], 2),
        "mid_f1": round(100.0 * mid["mid_f1"], 2),
        "realized_far": round(100.0 * mid["realized_far"], 2),
        "labels": labels,
        "probs": probs,
    }
    if pred_masks:
        seg = compute_spatial_grounding_metrics(np.concatenate(pred_masks, axis=0), np.concatenate(gt_masks, axis=0))
        out["spatial"] = {k: round(100.0 * v, 2) for k, v in seg.items()}
    return out


def train_and_eval_effort_baseline(
    cfg: HoSTConfig, manifests: dict[str, Path], device: torch.device
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(42)
    model = EffortStyleBaseline(cfg).to(device)
    trn_params = [p for p in model.parameters() if p.requires_grad]
    tot_params = sum(p.numel() for p in model.parameters())
    trn_count = sum(p.numel() for p in trn_params)
    opt = torch.optim.AdamW(trn_params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, fused=True)

    aug = CompoundDegradationAndLaundering(
        degradation_prob=cfg.train.compound_degradation_prob,
        symmetric_laundering_prob=cfg.train.symmetric_laundering_prob,
        imagenet_normalized=True,
    )
    train_ds = UnifiedForensicManifestDataset(manifests["train"], cfg.train.num_frames, cfg.backbone.img_size, clip_duration_sec=cfg.train.clip_duration_sec, augment=aug)
    val_ds = UnifiedForensicManifestDataset(manifests["val"], cfg.train.num_frames, cfg.backbone.img_size, clip_duration_sec=cfg.train.clip_duration_sec)
    train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
    val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

    epochs = cfg.train.epochs_stage1
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg.train.lr * 0.05)
    accum = max(1, cfg.train.grad_accum_steps)
    best_auc, best_state = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader):
            v = batch["video"].to(device, non_blocking=True)
            y = batch["targets"].video_label.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(v)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y.float()) / float(accum)
            loss.backward()
            if ((step_idx + 1) % accum == 0) or ((step_idx + 1) == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(trn_params, cfg.train.grad_clip_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        # Val AUROC
        model.eval()
        vy, vs = [], []
        with torch.inference_mode():
            for batch in val_loader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(batch["video"].to(device, non_blocking=True))
                vy.extend(batch["targets"].video_label.tolist())
                vs.extend(lg.float().cpu().tolist())
        v_auc = compute_auroc(vy, vs)
        print(f"  [Effort-Baseline] Epoch {ep}/{epochs} val_auroc={100*v_auc:.2f}%", flush=True)
        if v_auc >= best_auc:
            best_auc = v_auc
            best_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    # Conformal Pristine Calibration on FF++ val reals (exact same protocol!)
    model.eval()
    pristine_lg = []
    with torch.inference_mode():
        for batch in val_loader:
            rm = batch["targets"].video_label < 0.5
            if bool(rm.any().item()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(batch["video"][rm].to(device, non_blocking=True))
                pristine_lg.append(lg.float().cpu())
    model.calibrator.fit(torch.cat(pristine_lg, dim=0))

    benches = [
        ("FFpp_Test", manifests["test_ffpp"]),
        ("FFpp_FaceShifter", manifests["test_faceshifter"]),
        ("CelebDF_v2", manifests["test_celebdf"]),
        ("Google_DFD", manifests["test_dfd"]),
        ("TalkingHeadBench", manifests["test_thb"]),
    ]
    per_bench, pairs, all_y, all_p = {}, {}, [], []
    for name, path in benches:
        res = evaluate_manifest_effort(model, path, cfg, device)
        y_l, p_l = res.pop("labels"), res.pop("probs")
        pairs[name] = (y_l, p_l)
        all_y.extend(y_l)
        all_p.extend(p_l)
        per_bench[name] = res

    cross = compute_polarization_cross_auc(pairs)
    mid = compute_mid_ffd_metrics(all_y, all_p, threshold=0.5)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "slug": "effort_clip_svd_lora",
        "label": "Effort-Style Baseline (CLIP-L/14 SVD-LoRA)",
        "elapsed_sec": round(time.time() - t0, 1),
        "parameters": {"total_params": tot_params, "trainable_params": trn_count, "trainable_pct": round(100.0 * trn_count / tot_params, 2)},
        "best_val_auroc": round(100.0 * best_auc, 2),
        "benchmarks": per_bench,
        "cross_benchmark": {
            "mean_within_auc": round(100.0 * cross["mean_within_auc"], 2),
            "pooled_mixed_auc": round(100.0 * cross["pooled_mixed_auc"], 2),
            "cross_auc": round(100.0 * cross["cross_auc"], 2),
            "polarization_w1": round(100.0 * cross["polarization_w1"], 2),
            "pooled_mid_acc": round(100.0 * mid["mid_acc"], 2),
            "pooled_realized_far": round(100.0 * mid["realized_far"], 2),
        },
    }


def train_and_eval_host_variant(
    slug: str,
    label: str,
    cfg: HoSTConfig,
    manifests: dict[str, Path],
    ckpt_dir: Path,
    device: torch.device,
    sbv_prob: float = 0.20,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    model = HoSTForensicsModel(cfg)
    param_info = model.parameter_summary()
    aug = CompoundDegradationAndLaundering(
        degradation_prob=cfg.train.compound_degradation_prob,
        symmetric_laundering_prob=cfg.train.symmetric_laundering_prob,
        imagenet_normalized=True,
    )
    sbv_aug = SelfBlendedVideoAug(prob=sbv_prob, imagenet_normalized=True) if sbv_prob > 0.0 else None
    train_ds = UnifiedForensicManifestDataset(
        manifests["train"],
        cfg.train.num_frames,
        cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
        augment=aug,
        sbv_augment=sbv_aug,
    )
    val_ds = UnifiedForensicManifestDataset(manifests["val"], cfg.train.num_frames, cfg.backbone.img_size, clip_duration_sec=cfg.train.clip_duration_sec)
    train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
    val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

    trainer = HoSTTrainer(model=model, cfg=cfg, device=device)
    out_dir = ckpt_dir / slug
    res_train = trainer.run_two_stage_curriculum(
        stage1_loader=train_loader,
        val_loader=val_loader,
        stage2_loader=None,
        output_dir=str(out_dir),
    )
    for row in res_train["history"]:
        print(f"  [{slug}] ep={row.get('epoch')} val_auroc={100*row.get('val_auroc',0):.2f}% loss_tot={row.get('loss_total',0):.4f} cls={row.get('loss_cls',0):.4f} align={row.get('loss_host_align',0):.4f}", flush=True)

    best_val_auc = max((row.get("val_auroc", 0.0) for row in res_train["history"]), default=0.0)
    benches = [
        ("FFpp_Test", manifests["test_ffpp"]),
        ("FFpp_FaceShifter", manifests["test_faceshifter"]),
        ("CelebDF_v2", manifests["test_celebdf"]),
        ("Google_DFD", manifests["test_dfd"]),
        ("TalkingHeadBench", manifests["test_thb"]),
    ]
    per_bench, pairs, all_y, all_p = {}, {}, [], []
    for name, path in benches:
        b_res = evaluate_manifest_host(model, path, cfg, device)
        y_l, p_l = b_res.pop("labels"), b_res.pop("probs")
        pairs[name] = (y_l, p_l)
        all_y.extend(y_l)
        all_p.extend(p_l)
        per_bench[name] = b_res

    cross = compute_polarization_cross_auc(pairs)
    mid = compute_mid_ffd_metrics(all_y, all_p, threshold=0.5)
    del trainer, model
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "slug": slug,
        "label": label,
        "elapsed_sec": round(time.time() - t0, 1),
        "parameters": param_info,
        "best_val_auroc": round(100.0 * best_val_auc, 2),
        "calibration": {k: round(v, 4) for k, v in res_train["calibration"].items()},
        "benchmarks": per_bench,
        "cross_benchmark": {
            "mean_within_auc": round(100.0 * cross["mean_within_auc"], 2),
            "pooled_mixed_auc": round(100.0 * cross["pooled_mixed_auc"], 2),
            "cross_auc": round(100.0 * cross["cross_auc"], 2),
            "polarization_w1": round(100.0 * cross["polarization_w1"], 2),
            "pooled_mid_acc": round(100.0 * mid["mid_acc"], 2),
            "pooled_realized_far": round(100.0 * mid["realized_far"], 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-scale FF++ c23 SOTA cross-dataset benchmark on RTX 5090")
    parser.add_argument("--config", type=str, default="configs/rtx5090_ffpp_sota.yaml")
    parser.add_argument("--data-root", type=str, default="/tmp/ffpp_sota_v2_mtcnn")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/ffpp_sota_v2")
    parser.add_argument("--out-json", type=str, default="paper/figures/ffpp_sota_v2_results.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--sbv-prob", type=float, default=0.20)
    parser.add_argument("--only", choices=["all", "host_full", "host_strict", "effort", "host_no_shdc", "v2_pair"], default="v2_pair")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda_hardware_acceleration(device)
    cfg = HoSTConfig.from_yaml(args.config)
    if args.epochs is not None:
        cfg.train.epochs_stage1 = args.epochs

    manifests = build_sota_benchmark_manifests(
        data_root=Path(args.data_root),
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        duration_sec=cfg.train.clip_duration_sec,
    )

    out_path = Path(args.out_json)
    existing: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for item in prev.get("models", []):
            existing[item["slug"]] = item

    def _save() -> None:
        order = ["host_moe_v2_dual_norm", "host_moe_v2_strict_shdc", "effort_clip_svd_lora", "host_moe_no_shdc"]
        models_ordered = [existing[k] for k in order if k in existing]
        payload = {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "backbone": cfg.backbone.visual_name,
            "train_protocol": "FF++ c23 (ALL 720 train IDs 000..719, 2880 balanced clips, GPU MTCNN 2.0x host-context framing + SBV)",
            "models": models_ordered,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.only in {"all", "v2_pair", "host_full"}:
        print("\n==================== [1/2] HoST-MoE v2 (Dual-Host-Norm + SBV + 2.0x MTCNN) ====================", flush=True)
        r_full = train_and_eval_host_variant(
            "host_moe_v2_dual_norm",
            "HoST-MoE v2 (Dual-Host-Norm + SBV)",
            copy.deepcopy(cfg),
            manifests,
            Path(args.ckpt_dir),
            device,
            sbv_prob=args.sbv_prob,
        )
        existing[r_full["slug"]] = r_full
        _save()
        print("[Result HoST-MoE v2]", json.dumps(r_full["benchmarks"], indent=2), json.dumps(r_full["cross_benchmark"]), flush=True)

    if args.only in {"host_strict"}:
        print("\n==================== [Strict] HoST-MoE v2 (Strict Affine-Inv SHDC + Host-Align + 2.0x MTCNN) ====================", flush=True)
        c_st = copy.deepcopy(cfg)
        c_st.shdc.strict_affine_invariance = True
        c_st.shdc.dual_host_norm = False
        r_st = train_and_eval_host_variant(
            "host_moe_v2_strict_shdc",
            "HoST-MoE v2 (Strict SHDC + Host-Align)",
            c_st,
            manifests,
            Path(args.ckpt_dir),
            device,
            sbv_prob=0.0,
        )
        existing[r_st["slug"]] = r_st
        _save()
        print("[Result HoST-MoE v2 Strict]", json.dumps(r_st["benchmarks"], indent=2), json.dumps(r_st["cross_benchmark"]), flush=True)

    if args.only in {"all", "v2_pair", "effort"}:
        print("\n==================== [2/2] Effort-Style Baseline (CLIP-L/14 SVD-LoRA + 2.0x MTCNN) ====================", flush=True)
        r_eff = train_and_eval_effort_baseline(copy.deepcopy(cfg), manifests, device)
        existing[r_eff["slug"]] = r_eff
        _save()
        print("[Result Effort Baseline v2]", json.dumps(r_eff["benchmarks"], indent=2), json.dumps(r_eff["cross_benchmark"]), flush=True)

    if args.only in {"all", "host_no_shdc"}:
        print("\n==================== [3/3] HoST-MoE w/o Dual-Norm & Host-Align ====================", flush=True)
        c_no = copy.deepcopy(cfg)
        c_no.shdc.strict_affine_invariance = False
        c_no.shdc.dual_host_norm = False
        c_no.loss.lambda_host_align = 0.0
        c_no.loss.lambda_polarization = 0.0
        r_no = train_and_eval_host_variant("host_moe_no_shdc", "HoST-MoE w/o Dual-Norm & Host-Align", c_no, manifests, Path(args.ckpt_dir), device, sbv_prob=0.0)
        existing[r_no["slug"]] = r_no
        _save()
        print("[Result HoST-MoE w/o Dual-Norm]", json.dumps(r_no["benchmarks"], indent=2), json.dumps(r_no["cross_benchmark"]), flush=True)

    print(f"\n[COMPLETE] Saved full FF++ SOTA benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""External SOTA visual-only baseline adapters conforming to the host-video-v1 contract.

Every adapter operates strictly on muted video frames (no audio, no benchmark labels).
Recordings are decoded in a single sequential pass via PyAV with native-resolution
two-pass YuNet tracking so multiple external baselines can score each recording in
lockstep with batched GPU inference and zero duplicate decoding across overlapping 4 s
windows.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib.machinery
import importlib.util
from importlib.metadata import version as pkg_version
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Callable

import av
import cv2
import numpy as np
from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

from host_forensics.data.v65 import (
    MAX_DECODE_SIDE,
    TRACK_PROXY_SIDE,
    _aspect_dims,
    _get_detectors,
)

from .adapters import starts
from .runner import PROTOCOL, requests, source_hash, validate_export
from .suite import check, digest, media, roots, sha


DEFAULT_WEIGHTS_ROOT = Path("checkpoints/external")
DEFAULT_REPOS_ROOT = Path("data/external_repos")
DEFAULT_NATIVE_POLICY = dict(center=[0.0, 0.0], spread=[1.0, 1.0], visual=0.0, av=0.0)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class ExternalSpec:
    name: str
    family: str
    year: int
    venue: str
    backbone: str
    level: str
    exposure: str
    training_profile: str
    checkpoint_relpath: str
    needs: tuple[str, ...] = ("face4hz",)
    temporal: bool = False


EXTERNAL_REGISTRY: dict[str, ExternalSpec] = {
    "gend-dinov3": ExternalSpec(
        name="gend-dinov3",
        family="Foundation PEFT",
        year=2026,
        venue="WACV 2026",
        backbone="DINOv3-ViT-L/16",
        level="frame->4s",
        exposure="Off-the-shelf GenD (DINOv3-L) pretrained on FF++ c23 (yermandy/GenD_DINOv3_L)",
        training_profile="ffpp_visual",
        checkpoint_relpath="gend_dinov3/model.safetensors",
        needs=("face4hz",),
    ),
    "gend-clip": ExternalSpec(
        name="gend-clip",
        family="Foundation PEFT",
        year=2026,
        venue="WACV 2026",
        backbone="CLIP-ViT-L/14",
        level="frame->4s",
        exposure="Off-the-shelf GenD (CLIP-L/14) pretrained on FF++ c23 (yermandy/GenD_CLIP_L_14)",
        training_profile="ffpp_visual",
        checkpoint_relpath="gend_clip/model.safetensors",
        needs=("face4hz",),
    ),
    "gend-pe": ExternalSpec(
        name="gend-pe",
        family="Foundation PEFT",
        year=2026,
        venue="WACV 2026",
        backbone="PE-Core-L/14-336",
        level="frame->4s",
        exposure="Off-the-shelf GenD (PE-Core-L) pretrained on FF++ c23 (yermandy/GenD_PE_L)",
        training_profile="ffpp_visual",
        checkpoint_relpath="gend_pe/model.safetensors",
        needs=("face4hz",),
    ),
    "vlaforge": ExternalSpec(
        name="vlaforge",
        family="VLM Semantics Video",
        year=2026,
        venue="CVPR 2026",
        backbone="CLIP-ViT-L/14",
        level="frame->4s",
        exposure="Off-the-shelf VLAForge pretrained on FF++ c23 (mala-lab/VLAForge)",
        training_profile="ffpp_visual",
        checkpoint_relpath="verity/vlaforge/vlaforge.pth",
        needs=("face4hz",),
    ),
    "forensics-adapter": ExternalSpec(
        name="forensics-adapter",
        family="Foundation Adapter",
        year=2025,
        venue="CVPR 2025",
        backbone="CLIP-ViT-L/14",
        level="frame->4s",
        exposure="Off-the-shelf ForensicsAdapter pretrained on FF++ c23 (OUC-VAS/ForensicsAdapter)",
        training_profile="ffpp_visual",
        checkpoint_relpath="verity/forensics_adapter/forensics_adapter.pth",
        needs=("face4hz",),
    ),
    "m2f2-det": ExternalSpec(
        name="m2f2-det",
        family="Dual-Tower VLM",
        year=2025,
        venue="CVPR 2025 Oral",
        backbone="CLIP-ViT-L/14-336+EffB4",
        level="frame->4s",
        exposure="Off-the-shelf M2F2-Det Stage-1 pretrained on FF++ c23 (CHELSEA234/M2F2_Det)",
        training_profile="ffpp_visual",
        checkpoint_relpath="verity/m2f2_det/m2f2_det_stage1.pth",
        needs=("face4hz",),
    ),
    "realforensics": ExternalSpec(
        name="realforensics",
        family="SSL Video",
        year=2022,
        venue="CVPR 2022",
        backbone="CSN-R101",
        level="video-4s",
        exposure="Off-the-shelf RealForensics Stage-2 (LRW SSL + FF++ c23, visual-only inference)",
        training_profile="ffpp_visual",
        checkpoint_relpath="verity/realforensics/realforensics_ff.pth",
        needs=("video20hz",),
    ),
    "lipforensics": ExternalSpec(
        name="lipforensics",
        family="Visual Lip-Sync",
        year=2021,
        venue="CVPR 2021",
        backbone="ResNet-18+MS-TCN",
        level="video-mouth-4s",
        exposure="Off-the-shelf LipForensics (LRW lipreading + FF++ c23, visual mouth-only)",
        training_profile="ffpp_visual",
        checkpoint_relpath="verity/lipforensics/lipforensics_ff.pth",
        needs=("mouth20hz",),
    ),
    "ucf": ExternalSpec(
        name="ucf",
        family="Disentanglement",
        year=2023,
        venue="ICCV 2023",
        backbone="Xception",
        level="frame->4s",
        exposure="Off-the-shelf UCF (DeepfakeBench) pretrained on FF++ c23",
        training_profile="ffpp_visual",
        checkpoint_relpath="verity/deepfakebench/ucf_best.pth",
        needs=("face4hz",),
    ),
    "commfor": ExternalSpec(
        name="commfor",
        family="AIGI Control",
        year=2025,
        venue="CVPR 2025",
        backbone="ViT-S/16-384",
        level="frame->4s",
        exposure="Off-the-shelf Community Forensics ViT-S/16-384 pretrained on ~4,803 AIGI generators (OwensLab/commfor-model-384)",
        training_profile="commfor_aigi",
        checkpoint_relpath="commfor/model.safetensors",
        needs=("face4hz",),
    ),
}


# ---------------------------------------------------------------------------
# Fast single-pass recording decoder & two-pass YuNet face/mouth cropper
# ---------------------------------------------------------------------------

def _square_face_crop(frame: np.ndarray, cx: float, cy: float, fw: float, fh: float,
                      scale: float = 1.3) -> np.ndarray:
    h, w = frame.shape[:2]
    side = max(16, int(round(max(fw, fh) * scale)))
    side = min(side, h, w)
    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x1 = max(0, min(x1, w - side))
    y1 = max(0, min(y1, h - side))
    return frame[y1:y1 + side, x1:x1 + side]


def _mouth_crop_gray(frame: np.ndarray, mx: float, my: float, fw: float, fh: float,
                     out_size: int = 88) -> np.ndarray:
    h, w = frame.shape[:2]
    fspan = max(fw, fh, 24.0)
    mside = min(min(w, h), max(24, int(round(0.65 * fspan))))
    patch = cv2.getRectSubPix(frame, (mside, mside), (float(mx), float(my)))
    resized = cv2.resize(
        patch, (out_size, out_size),
        interpolation=cv2.INTER_AREA if mside > out_size else cv2.INTER_LINEAR,
    )
    return cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)


def _track_sequence(frames: list[np.ndarray], step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass YuNet tracking over a frame sequence with shot-cut guard."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    pw, ph = _aspect_dims(w, h, max_side=TRACK_PROXY_SIDE)
    sx, sy = float(w) / float(pw), float(h) / float(ph)
    det_hi, det_lo = _get_detectors(pw, ph)

    points, last = [], None
    for i in range(0, n, step):
        frame = frames[i]
        proxy = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA) if (pw != w or ph != h) else frame
        bgr = cv2.cvtColor(proxy, cv2.COLOR_RGB2BGR)
        faces = det_hi.detect(bgr)[1]
        if faces is None:
            faces = det_lo.detect(bgr)[1]
        if faces is None:
            continue
        nat = []
        for f in faces:
            cx = (float(f[0]) + 0.5 * float(f[2])) * sx
            cy = (float(f[1]) + 0.5 * float(f[3])) * sy
            fw = float(f[2]) * sx
            fh = float(f[3]) * sy
            mx = 0.5 * (float(f[10]) + float(f[12])) * sx
            my = 0.5 * (float(f[11]) + float(f[13])) * sy
            nat.append((cx, cy, fw, fh, mx, my, float(f[-1])))
        if last is None:
            chosen = max(nat, key=lambda x: x[2] * x[3] * x[6])
        else:
            chosen = min(nat, key=lambda x: np.hypot(x[0] - last[0], x[1] - last[1]))
            if np.hypot(chosen[0] - last[0], chosen[1] - last[1]) > 0.40 * max(w, h):
                chosen = max(nat, key=lambda x: x[2] * x[3] * x[6])
        last = (chosen[0], chosen[1])
        points.append([i, chosen[0], chosen[1], chosen[2], chosen[3], chosen[4], chosen[5]])

    if not points:
        fb = np.tile(
            np.array([w / 2, h / 2, 0.55 * min(w, h), 0.65 * min(w, h), w / 2, 0.62 * h], np.float32),
            (n, 1),
        )
        return fb, np.zeros(n, dtype=bool)

    p = np.asarray(points, dtype=np.float64)
    grid = np.arange(n, dtype=np.float64)
    track = np.zeros((n, 6), dtype=np.float32)
    dist_t = np.abs(grid[:, None] - p[:, 0])
    nearest_k = dist_t.argmin(axis=1)
    ok = dist_t[np.arange(n), nearest_k] <= step + 1

    jumps = np.zeros(len(p), dtype=bool)
    if len(p) > 1:
        disp = np.linalg.norm(p[1:, 1:3] - p[:-1, 1:3], axis=1)
        jumps[1:] = (disp > 0.35 * max(w, h)) | ((p[1:, 0] - p[:-1, 0]) > 2 * step + 1)
    seg_ids = np.cumsum(jumps)
    for sid in range(int(seg_ids[-1]) + 1):
        seg = p[seg_ids == sid]
        t_lo = int(max(0, seg[0, 0] - step))
        t_hi = int(min(n, seg[-1, 0] + step + 1))
        seg_grid = grid[t_lo:t_hi]
        for c in range(6):
            track[t_lo:t_hi, c] = np.interp(seg_grid, seg[:, 0], seg[:, c + 1])
    unfilled = track[:, 2] <= 0
    if unfilled.any():
        track[unfilled] = p[nearest_k[unfilled], 1:].astype(np.float32)
    return track, ok


def decode_recording_bundle(path: str, duration: float, needs: set[str]) -> dict:
    """Decode an entire recording ONCE and extract all needed crops for lockstep scoring."""
    need_high_hz = bool({"video20hz", "mouth20hz"} & needs)
    min_dt = 0.045 if need_high_hz else 0.235  # ~20 Hz vs ~4 Hz

    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        nw = v.codec_context.width or 256
        nh = v.codec_context.height or 256
        dw, dh = _aspect_dims(nw, nh, max_side=MAX_DECODE_SIDE)
        need_resize = (dw != nw or dh != nh)
        origin = float((v.start_time or 0) * v.time_base)
        for f in c.decode(v):
            t = float(f.time - origin) if f.time is not None else (len(timestamps) * min_dt)
            if timestamps and (t - timestamps[-1]) < min_dt:
                continue
            arr = f.reformat(width=dw, height=dh, format="rgb24").to_ndarray() if need_resize else f.to_ndarray(format="rgb24")
            frames.append(arr)
            timestamps.append(max(0.0, t))
    if not frames:
        raise ValueError(f"No frames decoded from {path}")

    ts = np.asarray(timestamps, dtype=np.float64)
    track, ok = _track_sequence(frames, step=(4 if need_high_hz else 1))
    windows = starts(duration)

    bundle: dict = {
        "windows": windows,
        "coverage": float(ok.mean()) if ok.size else None,
    }

    if "face4hz" in needs:
        if need_high_hz:
            # Subsample ~4 Hz indices from the 20 Hz pass.
            keep = [0]
            for i in range(1, len(ts)):
                if ts[i] - ts[keep[-1]] >= 0.235:
                    keep.append(i)
            ts4 = ts[keep]
            faces4 = [
                _square_face_crop(frames[i], *[float(v) for v in track[i, :4]], scale=1.3)
                for i in keep
            ]
        else:
            ts4 = ts
            faces4 = [
                _square_face_crop(frames[i], *[float(v) for v in track[i, :4]], scale=1.3)
                for i in range(len(frames))
            ]
        bundle["ts4"] = ts4
        bundle["face4hz"] = faces4

    if "video20hz" in needs or "mouth20hz" in needs:
        # Slice 25-frame clips per 4 s window directly from the single decoded sequence.
        v_clips = [] if "video20hz" in needs else None
        m_clips = [] if "mouth20hz" in needs else None
        for wstart in windows:
            in_win = np.flatnonzero((ts >= wstart - 0.08) & (ts <= wstart + 4.08))
            if in_win.size == 0:
                in_win = np.array([int(np.argmin(np.abs(ts - (wstart + 2.0))))], dtype=int)
            pick = in_win[np.round(np.linspace(0, len(in_win) - 1, 25)).astype(int)]
            if v_clips is not None:
                clip = [
                    cv2.resize(
                        _square_face_crop(frames[i], *[float(v) for v in track[i, :4]], scale=1.3),
                        (112, 112), interpolation=cv2.INTER_AREA,
                    )
                    for i in pick
                ]
                v_clips.append(np.stack(clip, axis=0))
            if m_clips is not None:
                clip = [
                    _mouth_crop_gray(frames[i], float(track[i, 4]), float(track[i, 5]),
                                     float(track[i, 2]), float(track[i, 3]), out_size=88)
                    for i in pick
                ]
                m_clips.append(np.stack(clip, axis=0))
        if v_clips is not None:
            bundle["video20hz"] = np.stack(v_clips, axis=0)  # (W, 25, 112, 112, 3)
        if m_clips is not None:
            bundle["mouth20hz"] = np.stack(m_clips, axis=0)  # (W, 25, 88, 88)

    return bundle


def _aggregate_frame_scores_over_windows(ts: np.ndarray, scores: np.ndarray, windows: list[float]) -> float:
    """Apply the host-video-v1 4 s / 2 s sliding-window max over mean-in-window frame logits."""
    best = None
    for wstart in windows:
        mask = (ts >= wstart - 0.08) & (ts <= wstart + 4.08)
        if mask.any():
            val = float(scores[mask].mean())
        else:
            nearest = int(np.argmin(np.abs(ts - (wstart + 2.0))))
            val = float(scores[nearest])
        best = val if best is None else max(best, val)
    return float(best)


def _crops_to_tensor(crops: list[np.ndarray], size: int, mean: tuple[float, ...], std: tuple[float, ...],
                     device: torch.device, interp: str = "bilinear") -> torch.Tensor:
    """Fast vectorized uint8 resize + GPU normalization (avoids slow per-frame PIL loops)."""
    cv_interp = cv2.INTER_CUBIC if interp == "bicubic" else cv2.INTER_LINEAR
    resized = [
        cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA if arr.shape[0] > size else cv_interp)
        for arr in crops
    ]
    x = torch.from_numpy(np.stack(resized, axis=0)).permute(0, 3, 1, 2).to(device, non_blocking=True).float()
    x.div_(255.0)
    m = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - m) / s


def _prob_to_logit(p: torch.Tensor) -> torch.Tensor:
    p = p.float().clamp(1e-6, 1.0 - 1e-6)
    return torch.log(p / (1.0 - p))


class ExternalDetector:
    spec: ExternalSpec

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Sub-batch 1: Hugging Face / timm native baselines (GenD family + CommFor)
# ---------------------------------------------------------------------------

class _LinearProbe(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2, normalize_inputs: bool = True):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.normalize_inputs = normalize_inputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_inputs:
            x = F.normalize(x, p=2, dim=1)
        return self.linear(x)


class GenDAdapter(ExternalDetector):
    """WACV 2026 GenD adapter supporting DINOv3-L, CLIP-L/14, and PE-Core-L checkpoints."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, device: torch.device, batch_size: int = 64):
        self.spec = spec
        self.device = device
        self.device_type = device.type
        self.batch_size = batch_size
        ckpt_dir = (weights_root / spec.checkpoint_relpath).parent
        cfg = json.loads((ckpt_dir / "config.json").read_text())
        backbone_name = cfg["backbone"]
        head_name = cfg.get("head", "LinearNorm")
        state = load_safetensors(str(ckpt_dir / "model.safetensors"), device="cpu")
        self._build_and_load(backbone_name, head_name, state)

    def _build_and_load(self, backbone_name: str, head_name: str, state: dict[str, torch.Tensor]):
        bl = backbone_name.lower()
        if "dino" in bl:
            from transformers import AutoModel

            self._kind = "dino"
            self._size = 224
            self._mean, self._std = IMAGENET_MEAN, IMAGENET_STD
            backbone = AutoModel.from_pretrained(backbone_name)
            feat_dim = backbone.config.hidden_size
            prefix = "feature_extractor.backbone."
            bb_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            self._load_strict_with_remap(backbone, bb_state, "GenD DINO backbone")
            self.backbone = backbone.to(self.device).eval()
        elif "clip" in bl:
            from transformers import CLIPModel

            self._kind = "clip"
            self._size = 224
            self._mean, self._std = CLIP_MEAN, CLIP_STD
            clip_m = CLIPModel.from_pretrained(backbone_name)
            vision = clip_m.vision_model
            feat_dim = vision.config.hidden_size
            prefix = "feature_extractor.vision_model."
            bb_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            self._load_strict_with_remap(vision, bb_state, "GenD CLIP vision_model")
            self.backbone = vision.to(self.device).eval()
        elif "vit_pe" in bl:
            import timm

            self._kind = "pe"
            self._size = 224
            backbone = timm.create_model(backbone_name, pretrained=False, dynamic_img_size=True)
            data_cfg = timm.data.resolve_model_data_config(backbone)
            self._mean = tuple(data_cfg["mean"])
            self._std = tuple(data_cfg["std"])
            backbone.head = nn.Identity()
            feat_dim = backbone.num_features
            prefix = "feature_extractor.backbone."
            bb_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            self._load_strict_with_remap(backbone, bb_state, "GenD PE backbone")
            self.backbone = backbone.to(self.device).eval()
        else:
            raise ValueError(f"Unsupported GenD backbone: {backbone_name}")

        self.head = _LinearProbe(feat_dim, 2, normalize_inputs=(head_name == "LinearNorm"))
        head_state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
        self.head.load_state_dict(head_state, strict=True)
        self.head.to(self.device).eval()

    @staticmethod
    def _load_strict_with_remap(module: nn.Module, state: dict[str, torch.Tensor], label: str):
        expected = set(module.state_dict().keys())
        remapped = {}
        for k, v in state.items():
            if k not in expected:
                if k.startswith("model.") and k[len("model."):] in expected:
                    k = k[len("model."):]
                elif ("model." + k) in expected:
                    k = "model." + k
            remapped[k] = v
        missing, unexpected = module.load_state_dict(remapped, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"{label} weight mismatch: missing={missing[:5]} ({len(missing)}), "
                f"unexpected={unexpected[:5]} ({len(unexpected)})"
            )

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        faces = bundle["face4hz"]
        scores = []
        for i in range(0, len(faces), self.batch_size):
            x = _crops_to_tensor(faces[i:i + self.batch_size], self._size, self._mean, self._std,
                                 self.device, interp="bicubic")
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16,
                                    enabled=(self.device_type == "cuda")):
                if self._kind == "dino":
                    feats = self.backbone(x).last_hidden_state[:, 0]
                elif self._kind == "clip":
                    feats = self.backbone(x).pooler_output
                else:
                    feats = self.backbone(x)
                logits = self.head(feats.float())
            scores.append((logits[:, 1] - logits[:, 0]).float().cpu().numpy())
        return _aggregate_frame_scores_over_windows(bundle["ts4"], np.concatenate(scores), bundle["windows"])


class CommunityForensicsAdapter(ExternalDetector):
    """CVPR 2025 Community Forensics ViT-S/16-384 diagnostic AIGI control."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, device: torch.device, batch_size: int = 64):
        import timm

        self.spec = spec
        self.device = device
        self.device_type = device.type
        self.batch_size = batch_size
        ckpt_path = weights_root / spec.checkpoint_relpath
        model = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False)
        model.head = nn.Linear(384, 1, bias=True)
        state = load_safetensors(str(ckpt_path), device="cpu")
        cleaned = {k[len("vit."):] if k.startswith("vit.") else k: v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"CommFor weight mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        self.model = model.to(device).eval()

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        faces = bundle["face4hz"]
        scores = []
        for i in range(0, len(faces), self.batch_size):
            x = _crops_to_tensor(faces[i:i + self.batch_size], 384, IMAGENET_MEAN, IMAGENET_STD,
                                 self.device, interp="bicubic")
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16,
                                    enabled=(self.device_type == "cuda")):
                logits = self.model(x).squeeze(-1).float()
            scores.append(logits.cpu().numpy())
        return _aggregate_frame_scores_over_windows(bundle["ts4"], np.concatenate(scores), bundle["windows"])


# ---------------------------------------------------------------------------
# Sub-batch 2: Upstream-architecture baselines (ADPer/verity-weights HF mirror)
# ---------------------------------------------------------------------------

def _purge_modules(prefixes: tuple[str, ...]):
    for k in list(sys.modules):
        if k in prefixes or any(k.startswith(p + ".") for p in prefixes):
            del sys.modules[k]


def _ensure_pkg_resources_packaging():
    try:
        import packaging
        import packaging.version
        import pkg_resources

        if not hasattr(pkg_resources, "packaging"):
            pkg_resources.packaging = packaging
    except Exception:
        pass


class ForensicsAdapterBaseline(ExternalDetector):
    """CVPR 2025 ForensicsAdapter (CLIP ViT-L/14 + blending-aware ViT-Tiny adapter)."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, repos_root: Path, device: torch.device,
                 batch_size: int = 32):
        self.spec = spec
        self.device = device
        self.batch_size = batch_size
        _ensure_pkg_resources_packaging()
        fa_root = (repos_root / "ForensicsAdapter").resolve()
        _purge_modules(("model",))
        sys.path.insert(0, str(fa_root))
        try:
            from model.adapters.adapter import Adapter
            from model.attn import RecAttnClip
            from model.clip.model import build_model
            from model.layer import PostClipProcess
        finally:
            sys.path.remove(str(fa_root))

        sd = torch.load(weights_root / spec.checkpoint_relpath, map_location="cpu", weights_only=False)
        self.clip_model = build_model({k[len("clip_model."):]: v for k, v in sd.items() if k.startswith("clip_model.")})
        self.adapter = Adapter(
            vit_name="vit_tiny_patch16_224", num_quires=128, fusion_map={0: 0, 1: 1, 2: 8, 3: 15},
            mlp_dim=256, mlp_out_dim=128, head_num=16, device=device,
        )
        self.rec_attn_clip = RecAttnClip(self.clip_model.visual, 128, device=device)
        self.clip_post = PostClipProcess(num_quires=128, embed_dim=768)

        self.adapter.load_state_dict({k[len("adapter."):]: v for k, v in sd.items() if k.startswith("adapter.")}, strict=True)
        self.rec_attn_clip.load_state_dict({k[len("rec_attn_clip."):]: v for k, v in sd.items() if k.startswith("rec_attn_clip.")}, strict=True)
        self.clip_post.load_state_dict({k[len("clip_post_process."):]: v for k, v in sd.items() if k.startswith("clip_post_process.")}, strict=True)
        for m in (self.clip_model, self.adapter, self.rec_attn_clip, self.clip_post):
            m.to(device).eval()

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        faces = bundle["face4hz"]
        scores = []
        for i in range(0, len(faces), self.batch_size):
            imgs = _crops_to_tensor(faces[i:i + self.batch_size], 256, CLIP_MEAN, CLIP_STD, self.device)
            clip_imgs = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
            dd = {"image": imgs, "label": torch.zeros(imgs.shape[0], dtype=torch.long, device=self.device)}
            cf = self.clip_model.extract_features(clip_imgs, self.adapter.fusion_map.values())
            ab, _, _ = self.adapter(dd, cf, True)
            co, _ = self.rec_attn_clip(dd, cf, ab[-1], True, normalize=True)
            out = self.clip_post(co.float()).squeeze(-1)
            if out.ndim == 1:
                out = out.unsqueeze(0)
            scores.append((out[:, 1] - out[:, 0]).float().cpu().numpy())
        return _aggregate_frame_scores_over_windows(bundle["ts4"], np.concatenate(scores), bundle["windows"])


class VLAForgeBaseline(ExternalDetector):
    """CVPR 2026 VLAForge (CLIP ViT-L/14 + ForgePerceiver + identity-aware text prompts)."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, repos_root: Path, device: torch.device,
                 batch_size: int = 32):
        self.spec = spec
        self.device = device
        self.batch_size = batch_size
        _ensure_pkg_resources_packaging()
        for mod in ("matplotlib", "matplotlib.pyplot"):
            if mod not in sys.modules:
                m = types.ModuleType(mod)
                m.__spec__ = importlib.machinery.ModuleSpec(mod, None)
                sys.modules[mod] = m
        vf_root = (repos_root / "VLAForge").resolve()
        _purge_modules(("model", "open_clip"))
        sys.path.insert(0, str(vf_root))
        try:
            import open_clip
            from model.ForgePerceiver import ForgePerceiver
            from model.attn import RecAttnClip
            from model.clip.model import build_model
            from model.layer import PostClipProcess
        finally:
            sys.path.remove(str(vf_root))

        sd = torch.load(weights_root / spec.checkpoint_relpath, map_location="cpu", weights_only=False)
        self.clip_model = build_model({k[len("clip_model."):]: v for k, v in sd.items() if k.startswith("clip_model.")})
        self.adapter = ForgePerceiver(
            vit_name="vit_tiny_patch16_224", num_quires=128, fusion_map={0: 0, 1: 1, 2: 8, 3: 15},
            mlp_dim=256, mlp_out_dim=128, head_num=16, device=device,
        )
        self.rec_attn_clip = RecAttnClip(self.clip_model.visual, 128, device=device)
        self.clip_post = PostClipProcess(num_quires=128, embed_dim=768)
        self.trainable_layer = nn.Linear(1024, 768)
        self.conv = nn.Conv2d(128, 128, kernel_size=1)
        self.classifier = nn.Linear(128, 2, bias=False)

        self.adapter.load_state_dict({k[len("adapter."):]: v for k, v in sd.items() if k.startswith("adapter.")}, strict=True)
        self.rec_attn_clip.load_state_dict({k[len("rec_attn_clip."):]: v for k, v in sd.items() if k.startswith("rec_attn_clip.")}, strict=True)
        self.clip_post.load_state_dict({k[len("clip_post_process."):]: v for k, v in sd.items() if k.startswith("clip_post_process.")}, strict=True)
        self.trainable_layer.load_state_dict({k[len("trainable_layer."):]: v for k, v in sd.items() if k.startswith("trainable_layer.")}, strict=True)
        self.conv.load_state_dict({k[len("conv."):]: v for k, v in sd.items() if k.startswith("conv.")}, strict=True)
        self.classifier.load_state_dict({k[len("classifier."):]: v for k, v in sd.items() if k.startswith("classifier.")}, strict=True)
        for m in (self.clip_model, self.adapter, self.rec_attn_clip, self.clip_post,
                  self.trainable_layer, self.conv, self.classifier):
            m.to(device).eval()

        tok = open_clip.get_tokenizer("ViT-L-14")
        t_real = tok(["This is a real photo of id person."]).to(device)
        t_fake = tok(["This is a fake photo of id person."]).to(device)
        with torch.inference_mode():
            emb_real = self.clip_model.token_embedding(t_real).type(self.clip_model.dtype)
            emb_fake = self.clip_model.token_embedding(t_fake).type(self.clip_model.dtype)
            self._emb_pair = torch.cat([emb_real, emb_fake], dim=0)  # (2, 77, D)
            self._eot_pair = torch.tensor(
                [int(t_real.argmax(dim=-1).item()), int(t_fake.argmax(dim=-1).item())],
                device=device, dtype=torch.long,
            )

    @torch.inference_mode()
    def _encode_text_batched(self, id_embs: torch.Tensor) -> torch.Tensor:
        """Batched equivalent of per-image encode_text for real/fake prompts (shape [B, 2, D])."""
        cm = self.clip_model
        B = id_embs.shape[0]
        # Expand (2, 77, D) -> (B, 2, 77, D) and insert normalized id_emb at token slot 6.
        x = self._emb_pair.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * 2, 77, -1)
        ids = id_embs.type(cm.dtype).unsqueeze(1).expand(B, 2, -1).reshape(B * 2, 1, -1)
        x = torch.cat([x[:, :6, :], ids, x[:, 7:, :]], dim=1)
        x = x + cm.positional_embedding.type(cm.dtype)
        x = cm.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = cm.ln_final(x).type(cm.dtype)
        eot = self._eot_pair.repeat(B)
        out = x[torch.arange(B * 2, device=x.device), eot] @ cm.text_projection
        out = out.view(B, 2, -1)
        out = F.normalize(out, dim=-1)
        return F.normalize(out, dim=-1)

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        faces = bundle["face4hz"]
        scores = []
        for i in range(0, len(faces), self.batch_size):
            imgs = _crops_to_tensor(faces[i:i + self.batch_size], 256, CLIP_MEAN, CLIP_STD, self.device)
            clip_imgs = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
            dd = {"image": imgs, "label": torch.zeros(imgs.shape[0], dtype=torch.long, device=self.device)}
            cf = self.clip_model.extract_features(clip_imgs, self.adapter.fusion_map.values())
            img_f = self.clip_model.encode_image(clip_imgs)
            ab, xp, _ = self.adapter(dd, cf, True)
            pt, co, _ = self.rec_attn_clip(dd, cf, ab[-1], True, True)
            tf = self._encode_text_batched(F.normalize(img_f, dim=1))
            amap = 100.0 * torch.matmul(self.trainable_layer(pt.float()), tf.float().transpose(1, 2))
            amap = amap[:, :, 1].view(-1, 16, 16).unsqueeze(1)
            att = F.adaptive_avg_pool2d(self.conv(xp[-1] * amap), 1).flatten(1)
            txt_p = torch.softmax(self.classifier(att), dim=1)[:, 1]
            cls_logits = self.clip_post(co.float()).squeeze(-1)
            if cls_logits.ndim == 1:
                cls_logits = cls_logits.unsqueeze(0)
            cls_p = torch.softmax(cls_logits, dim=1)[:, 1]
            prob = 0.5 * cls_p + 0.5 * txt_p
            scores.append(_prob_to_logit(prob).cpu().numpy())
        return _aggregate_frame_scores_over_windows(bundle["ts4"], np.concatenate(scores), bundle["windows"])


class _SDPAMHA(nn.Module):
    """Pure-PyTorch SDPA drop-in replacement for flash_attn.modules.mha.MHA."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, causal: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.Wqkv(x).unflatten(-1, (3, self.num_heads, self.head_dim))
        q, k, v = qkv.unbind(dim=-3)
        q, k, v = [t.transpose(-3, -2) for t in (q, k, v)]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        out = out.transpose(-3, -2).flatten(-2)
        return self.out_proj(out)


class M2F2DetBaseline(ExternalDetector):
    """CVPR 2025 Oral M2F2-Det Stage-1 dual-tower forensic detector (CLIP-L/14-336 + EffNet-B4)."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, repos_root: Path, device: torch.device,
                 batch_size: int = 32):
        # Pre-import transformers symbols before installing the temporary flash_attn shim.
        from transformers import AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPVisionModel  # noqa: F401

        self.spec = spec
        self.device = device
        self.batch_size = batch_size

        fa_pkg = types.ModuleType("flash_attn")
        fa_pkg.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
        fa_mod = types.ModuleType("flash_attn.modules")
        fa_mha = types.ModuleType("flash_attn.modules.mha")
        fa_mha.MHA = _SDPAMHA
        sys.modules["flash_attn"] = fa_pkg
        sys.modules["flash_attn.modules"] = fa_mod
        sys.modules["flash_attn.modules.mha"] = fa_mha

        m2_root = (repos_root / "M2F2_Det").resolve()
        sys.path.insert(0, str(m2_root))
        try:
            from sequence.models.M2F2_Det.models.model import M2F2Det
        finally:
            sys.path.remove(str(m2_root))
            for k in ("flash_attn", "flash_attn.modules", "flash_attn.modules.mha"):
                sys.modules.pop(k, None)

        torch.manual_seed(0)
        clip336_dir = weights_root / "clip_vit_l14_336_safetensors"
        clip336_id = str(clip336_dir) if clip336_dir.is_dir() else "openai/clip-vit-large-patch14-336"
        self.model = M2F2Det(
            clip_text_encoder_name=clip336_id,
            clip_vision_encoder_name=clip336_id,
            deepfake_encoder_name="efficientnet_b4",
            hidden_size=1792,
        )
        sd = torch.load(weights_root / spec.checkpoint_relpath, map_location="cpu", weights_only=False)["model_state_dict"]
        expected = set(self.model.state_dict().keys())
        remapped = {}
        for k, v in sd.items():
            k = k[len("module."):] if k.startswith("module.") else k
            if k not in expected:
                for old, new in ((".model.text_model.", ".model."), (".model.vision_model.", ".model.")):
                    alt = k.replace(old, new)
                    if alt in expected:
                        k = alt
                        break
            remapped[k] = v
        self.model.load_state_dict(remapped, strict=True)
        self.model.to(device).eval()
        for blk in self.model.bridge_adapter:
            blk.to(device).eval()

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        faces = bundle["face4hz"]
        scores = []
        m = self.model
        for i in range(0, len(faces), self.batch_size):
            # Vectorized CLIP 336x336 preprocessing (matches CLIPImageProcessor without PIL overhead).
            x = _crops_to_tensor(faces[i:i + self.batch_size], 336, CLIP_MEAN, CLIP_STD,
                                 self.device, interp="bicubic")
            B = x.shape[0]
            clip_0, clip_1, clip_2, clip_vf = m.clip_vision_encoder(x)
            clip_vf = m.vision_proj(clip_vf.to(m.vision_proj[0].weight.dtype))
            clip_v_cls = m.clip_vision_alpha * clip_vf[:, 0, :].to(m.deepfake_dtype)

            df_feat = m.deepfake_encoder(x.to(dtype=m.deepfake_dtype))
            df_lst = [m.block_outputs["b_1"], m.block_outputs["b_2"], m.block_outputs["b_3"]]
            bridge_out = None
            for idx, (df_f, c_f) in enumerate(zip(df_lst, (clip_0, clip_1, clip_2))):
                c_f = m.clip_reduction(c_f)
                sp = df_f.shape[-2] * df_f.shape[-1]
                df_tok = m.linear_lst[idx](df_f.view(B, df_f.shape[1], sp).permute(0, 2, 1))
                if bridge_out is None:
                    comb = torch.cat((df_tok, c_f), dim=1)
                else:
                    comb = torch.cat((bridge_out.permute(1, 0, 2), df_tok, c_f), dim=1)
                bridge_out = m.bridge_adapter[idx](comb.permute(1, 0, 2))

            clip_adapt = m.clip_text_alpha * m.bridge_adapter_proj(bridge_out, B).view(B, -1)
            df_pool = m.deepfake_proj(m.avgpool2d(df_feat).view(B, -1))
            logits = m.output(torch.cat([clip_v_cls, clip_adapt, df_pool], dim=-1))
            scores.append((logits[:, 1] - logits[:, 0]).float().cpu().numpy())
        return _aggregate_frame_scores_over_windows(bundle["ts4"], np.concatenate(scores), bundle["windows"])


class RealForensicsBaseline(ExternalDetector):
    """CVPR 2022 RealForensics Stage-2 CSN-R101 visual-only video detector."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, repos_root: Path, device: torch.device,
                 batch_size: int = 8):
        self.spec = spec
        self.device = device
        self.device_type = device.type
        self.batch_size = batch_size
        rf_root = (repos_root / "RealForensics").resolve()
        _purge_modules(("stage2",))
        sys.path.insert(0, str(rf_root))
        try:
            from stage2.models.backbones.csn import csn_temporal_no_head
            from stage2.models.linear import MeanLinear
        finally:
            sys.path.remove(str(rf_root))

        self.backbone = csn_temporal_no_head(model_depth=101, input_channel=3)
        self.head = MeanLinear(2048, out_dim=1, norm_linear=True, scale=64)
        sd = torch.load(weights_root / spec.checkpoint_relpath, map_location="cpu", weights_only=False)
        self.backbone.load_state_dict({k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}, strict=True)
        self.head.load_state_dict({k[len("df_head."):]: v for k, v in sd.items() if k.startswith("df_head.")}, strict=True)
        self.backbone.to(device).eval()
        self.head.to(device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1, 1)

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        clips = bundle["video20hz"]  # (W, 25, 112, 112, 3)
        best = None
        for i in range(0, len(clips), self.batch_size):
            x = torch.from_numpy(clips[i:i + self.batch_size]).permute(0, 4, 1, 2, 3).to(self.device).float() / 255.0
            x = (x - self.mean) / self.std
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16,
                                    enabled=(self.device_type == "cuda")):
                logits = self.head(self.backbone(x)).squeeze(-1).float()
            val = float(logits.max().item())
            best = val if best is None else max(best, val)
        return float(best)


class LipForensicsBaseline(ExternalDetector):
    """CVPR 2021 LipForensics ResNet-18 + MS-TCN visual mouth-motion detector."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, repos_root: Path, device: torch.device,
                 batch_size: int = 16):
        self.spec = spec
        self.device = device
        self.batch_size = batch_size
        lf_root = (repos_root / "LipForensics").resolve()
        _purge_modules(("models",))
        sys.path.insert(0, str(lf_root))
        try:
            from models.spatiotemporal_net import Lipreading
        finally:
            sys.path.remove(str(lf_root))

        cfg_lf = json.loads((lf_root / "models/configs/lrw_resnet18_mstcn.json").read_text())
        tcn_opt = {k.replace("tcn_", ""): cfg_lf[k]
                   for k in ("tcn_num_layers", "tcn_kernel_size", "tcn_dropout", "tcn_dwpw", "tcn_width_mult")}
        self.model = Lipreading(num_classes=1, tcn_options=tcn_opt, relu_type=cfg_lf["relu_type"])
        sd = torch.load(weights_root / spec.checkpoint_relpath, map_location="cpu", weights_only=False)["model"]
        self.model.load_state_dict(sd, strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        clips = bundle["mouth20hz"]  # (W, 25, 88, 88) uint8 grayscale
        best = None
        for i in range(0, len(clips), self.batch_size):
            x = torch.from_numpy(clips[i:i + self.batch_size]).unsqueeze(1).to(self.device).float() / 255.0
            x = (x - 0.421) / 0.165
            logits = self.model(x, lengths=[x.shape[2]] * x.shape[0]).squeeze(-1).float()
            val = float(logits.max().item())
            best = val if best is None else max(best, val)
        return float(best)


class _UCFConv2d1x1(nn.Module):
    def __init__(self, in_f: int, hidden_dim: int, out_f: int):
        super().__init__()
        self.conv2d = nn.Sequential(
            nn.Conv2d(in_f, hidden_dim, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_f, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2d(x)


class _UCFHead(nn.Module):
    def __init__(self, in_f: int, hidden_dim: int, out_f: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_f, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, out_f),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class UCFBaseline(ExternalDetector):
    """ICCV 2023 UCF (DeepfakeBench Xception disentanglement) detector."""

    def __init__(self, spec: ExternalSpec, weights_root: Path, repos_root: Path, device: torch.device,
                 batch_size: int = 64):
        self.spec = spec
        self.device = device
        self.device_type = device.type
        self.batch_size = batch_size

        reg = types.ModuleType("metrics.registry")
        reg.BACKBONE = type("_Reg", (), {"register_module": lambda self, *a, **k: (lambda c: c)})()
        sys.modules.setdefault("metrics", types.ModuleType("metrics"))
        sys.modules["metrics.registry"] = reg
        x_path = (repos_root / "DeepfakeBench/training/networks/xception.py").resolve()
        mod_spec = importlib.util.spec_from_file_location("dfb_xception", str(x_path))
        mod_x = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod_x)

        self.encoder_f = mod_x.Xception(dict(mode="adjust_channel", num_classes=2, inc=3, dropout=False))
        self.block_sha = _UCFConv2d1x1(512, 256, 256)
        self.head_sha = _UCFHead(256, 512, 2)
        sd = torch.load(weights_root / spec.checkpoint_relpath, map_location="cpu", weights_only=False)
        self.encoder_f.load_state_dict({k[len("encoder_f."):]: v for k, v in sd.items() if k.startswith("encoder_f.")}, strict=True)
        self.block_sha.load_state_dict({k[len("block_sha."):]: v for k, v in sd.items() if k.startswith("block_sha.")}, strict=True)
        self.head_sha.load_state_dict({k[len("head_sha."):]: v for k, v in sd.items() if k.startswith("head_sha.")}, strict=True)
        for m in (self.encoder_f, self.block_sha, self.head_sha):
            m.to(device).eval()

    @torch.inference_mode()
    def score_recording(self, bundle: dict) -> float:
        faces = bundle["face4hz"]
        scores = []
        for i in range(0, len(faces), self.batch_size):
            x = _crops_to_tensor(faces[i:i + self.batch_size], 256, HALF_MEAN, HALF_STD, self.device)
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16,
                                    enabled=(self.device_type == "cuda")):
                f_f = self.encoder_f.features(x)
                f_sha = F.adaptive_avg_pool2d(self.block_sha(f_f), 1).flatten(1)
                logits = self.head_sha(f_sha).float()
            scores.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        return _aggregate_frame_scores_over_windows(bundle["ts4"], np.concatenate(scores), bundle["windows"])


# ---------------------------------------------------------------------------
# Factory & lockstep runner
# ---------------------------------------------------------------------------

BUILDERS: dict[str, Callable[[ExternalSpec, Path, Path, torch.device], ExternalDetector]] = {
    "gend-dinov3": lambda spec, w, r, d: GenDAdapter(spec, w, d),
    "gend-clip": lambda spec, w, r, d: GenDAdapter(spec, w, d),
    "gend-pe": lambda spec, w, r, d: GenDAdapter(spec, w, d),
    "commfor": lambda spec, w, r, d: CommunityForensicsAdapter(spec, w, d),
    "forensics-adapter": lambda spec, w, r, d: ForensicsAdapterBaseline(spec, w, r, d),
    "vlaforge": lambda spec, w, r, d: VLAForgeBaseline(spec, w, r, d),
    "m2f2-det": lambda spec, w, r, d: M2F2DetBaseline(spec, w, r, d),
    "realforensics": lambda spec, w, r, d: RealForensicsBaseline(spec, w, r, d),
    "lipforensics": lambda spec, w, r, d: LipForensicsBaseline(spec, w, r, d),
    "ucf": lambda spec, w, r, d: UCFBaseline(spec, w, r, d),
}


def load_external(name: str, device: str | torch.device = "cuda",
                  weights_root: Path = DEFAULT_WEIGHTS_ROOT,
                  repos_root: Path = DEFAULT_REPOS_ROOT) -> ExternalDetector:
    if name not in EXTERNAL_REGISTRY:
        raise KeyError(f"Unknown external baseline {name!r}. Known: {sorted(EXTERNAL_REGISTRY)}")
    return BUILDERS[name](EXTERNAL_REGISTRY[name], Path(weights_root), Path(repos_root), torch.device(device))


def run_external_group(
    lock: dict,
    cfg: dict,
    model_names: list[str],
    device: str = "cuda",
    cache: str | Path | None = None,
    weights_root: Path = DEFAULT_WEIGHTS_ROOT,
    repos_root: Path = DEFAULT_REPOS_ROOT,
    existing_exports: dict[str, dict] | None = None,
) -> list[dict]:
    """Score one or more external visual-only baselines in lockstep on a frozen lock."""
    check(lock, cfg, verify_media=False)
    locations = roots(cfg)
    checked_sha: dict[str, str] = {}
    for r, _ in requests(lock, False):
        p = str(media(r, locations))
        if p not in checked_sha:
            checked_sha[p] = sha(p)
        if checked_sha[p] != r["sha256"]:
            raise ValueError(f"Media changed: {r['panel']}/{r['file']}")
    code = source_hash()
    environment = dict(
        torch=str(torch.__version__),
        device=str(device),
        packages={p: pkg_version(p) for p in ("av", "numpy", "transformers")},
    )
    if torch.device(device).type == "cuda":
        environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))

    existing_exports = existing_exports or {}
    active = []
    for name in model_names:
        spec = EXTERNAL_REGISTRY[name]
        ckpt_path = Path(weights_root) / spec.checkpoint_relpath
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {ckpt_path}")
        fingerprint = sha(ckpt_path)
        folder = None
        if cache:
            folder = Path(cache) / digest([PROTOCOL, lock["digest"], name, fingerprint, environment])
            folder.mkdir(parents=True, exist_ok=True)
        detector = load_external(name, device=device, weights_root=weights_root, repos_root=repos_root)

        seed_preds = {}
        prev = existing_exports.get(name)
        if prev and prev.get("protocol") == PROTOCOL and prev.get("checkpoint") == fingerprint:
            prev_preds = prev.get("predictions") or {}
            needed_keys = {f"visual/{r['sha256']}" for r, _ in requests(lock, False)}
            for k in needed_keys:
                if k in prev_preds:
                    seed_preds[k] = prev_preds[k]

        result = dict(
            name=name,
            protocol=PROTOCOL,
            digest=lock["digest"],
            checkpoint=fingerprint,
            adapter=type(detector).__name__,
            audio=False,
            temporal=spec.temporal,
            native=DEFAULT_NATIVE_POLICY,
            environment=environment,
            reused=len(seed_preds),
            code=code,
            exposure=spec.exposure,
            predictions=seed_preds,
        )
        active.append((detector, folder, result))

    t0 = time.monotonic()
    scored_now = {res["name"]: 0 for _, _, res in active}
    unique_rows = []
    seen_keys = set()
    for row, mode in requests(lock, False):
        key = f"{mode}/{row['sha256']}"
        if key not in seen_keys:
            seen_keys.add(key)
            unique_rows.append((row, key))

    todo = []
    for row, key in unique_rows:
        pending = []
        for detector, folder, result in active:
            if key in result["predictions"]:
                continue
            cached = folder / (digest(key) + ".json") if folder else None
            if cached and cached.is_file():
                result["predictions"][key] = json.loads(cached.read_text())
                result["reused"] += 1
                continue
            pending.append((detector, folder, cached, result))
        if pending:
            needed_now: set[str] = set()
            for detector, _, _, _ in pending:
                needed_now.update(detector.spec.needs)
            todo.append((row, key, str(media(row, locations)), needed_now, pending))

    n_todo = len(todo)
    max_workers = min(6, max(1, n_todo))
    prefetch = max_workers * 2

    def _consume(item, bundle):
        row, key, path, _, pending = item
        n_windows = len(bundle["windows"])
        cov_ratio = bundle["coverage"]
        for detector, _, cached, result in pending:
            val = float(detector.score_recording(bundle))
            if not math.isfinite(val):
                raise ValueError(f"Non-finite score from {detector.spec.name} on {path}")
            rec = dict(
                scores=[val, None],
                proposals=[[], []],
                windows=n_windows,
                mouth_tracking_coverage=cov_ratio,
            )
            result["predictions"][key] = rec
            scored_now[result["name"]] += 1
            if cached:
                with tempfile.NamedTemporaryFile(mode="w", dir=cached.parent, delete=False) as stream:
                    json.dump(rec, stream, allow_nan=False)
                Path(stream.name).replace(cached)

    if n_todo > 0:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            queue = deque()
            it = iter(todo)
            for _ in range(min(prefetch, n_todo)):
                item = next(it)
                queue.append((item, pool.submit(decode_recording_bundle, item[2], item[0]["duration"], item[3])))
            done_count = 0
            while queue:
                item, fut = queue.popleft()
                bundle = fut.result()
                try:
                    nxt = next(it)
                    queue.append((nxt, pool.submit(decode_recording_bundle, nxt[2], nxt[0]["duration"], nxt[3])))
                except StopIteration:
                    pass
                _consume(item, bundle)
                done_count += 1
                if done_count % 50 == 0 or done_count == n_todo:
                    elapsed = time.monotonic() - t0
                    rate = done_count / max(elapsed, 1e-6)
                    print(
                        f"[external] {done_count}/{n_todo} ({rate:.2f} vid/s, {elapsed:.1f}s) | scored={scored_now}",
                        flush=True,
                    )

    for _, _, result in active:
        result["elapsed_sec"] = round(time.monotonic() - t0, 2)
        result["group_size"] = len(active)
        validate_export(lock, result)
    return [result for _, _, result in active]

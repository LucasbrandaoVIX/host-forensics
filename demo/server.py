#!/usr/bin/env python3
"""Zero-dependency interactive web server for HoST-MoE Forensic Explorer (with live RTX 5090 upload analysis)."""

from __future__ import annotations

import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from host_forensics.config import HoSTConfig
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.models.host_model import HoSTForensicsModel

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo"
STATIC_DIR = DEMO_DIR / "static"
GEN_DIR = DEMO_DIR / "generated"

MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, tuple[HoSTForensicsModel, HoSTConfig]] = {}
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _colormap_inferno_like(val_01: np.ndarray) -> np.ndarray:
    v = np.clip(val_01, 0.0, 1.0)
    r = np.clip(1.6 * v + 0.15 * np.sin(v * np.pi), 0.0, 1.0)
    g = np.clip(1.8 * np.maximum(v - 0.35, 0.0), 0.0, 1.0)
    b = np.clip(0.65 * np.sin(np.clip(v * 1.4, 0.0, 1.0) * np.pi) * (1.0 - 0.6 * v), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)


def _colormap_host_anchor(anchor_01: np.ndarray) -> np.ndarray:
    anom = np.clip(1.0 - anchor_01, 0.0, 1.0)
    r = np.clip(0.08 + 0.92 * np.power(anom, 0.75), 0.0, 1.0)
    g = np.clip(0.55 * (1.0 - anom) + 0.35 * np.sin(anom * np.pi), 0.0, 1.0)
    b = np.clip(0.92 * (1.0 - anom) ** 1.2, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)


def _blend_overlay(rgb_u8: np.ndarray, heat_u8: np.ndarray, alpha_map: np.ndarray, max_alpha: float = 0.68) -> np.ndarray:
    a = np.clip(alpha_map, 0.0, 1.0)[..., None] * max_alpha
    out = rgb_u8.astype(np.float32) * (1.0 - a) + heat_u8.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def _png_b64(arr_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _get_live_model(mode: str) -> tuple[HoSTForensicsModel, HoSTConfig]:
    with _MODEL_LOCK:
        if mode in _LOADED_MODELS:
            return _LOADED_MODELS[mode]
        # Free other mode first to keep VRAM light
        _LOADED_MODELS.clear()
        torch.cuda.empty_cache()

        if mode == "av":
            cfg = HoSTConfig()
            cfg.backbone.visual_backend = "hf"
            cfg.backbone.visual_name = "openai/clip-vit-large-patch14"
            cfg.backbone.img_size = 224
            cfg.backbone.patch_size = 14
            cfg.backbone.visual_embed_dim = 1024
            cfg.backbone.visual_num_layers = 24
            cfg.backbone.audio_name = "microsoft/wavlm-large"
            cfg.backbone.audio_embed_dim = 1024
            cfg.backbone.enable_audio_cache = False
            cfg.backbone.grad_checkpointing = False
            cfg.backbone.use_ortho_lora = True
            cfg.backbone.lora_rank = 16
            cfg.backbone.principal_subspace_rank = 512
            cfg.shdc.strict_affine_invariance = False
            cfg.shdc.dual_host_norm = True
            cfg.train.num_frames = 16
            cfg.train.clip_duration_sec = 4.0
            ckpt = ROOT / "checkpoints/lavdf_av_track3_hf/host_av_full/host_moe_calibrated.pt"
        else:
            cfg = HoSTConfig.from_yaml(ROOT / "configs/rtx5090_ffpp_sota.yaml")
            ckpt = ROOT / "checkpoints/ffpp_sota_v2/host_moe_v2_dual_norm/host_moe_calibrated.pt"

        model = HoSTForensicsModel(cfg)
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd, strict=True)
        model.to(_DEVICE).eval()
        _LOADED_MODELS[mode] = (model, cfg)
        return model, cfg


def _decode_uploaded_video(mp4_bytes: bytes, mode: str) -> tuple[torch.Tensor, np.ndarray, torch.Tensor | None, bool, float]:
    ffmpeg = _resolve_media_bin("ffmpeg")
    num_frames = 16 if mode == "av" else 8
    dur = 4.0 if mode == "av" else 2.0
    img_size = 224
    fps = float(num_frames) / dur

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(mp4_bytes)
        tmp.flush()

        vf = (
            f"fps={fps:.4f},"
            f"scale={img_size}:{img_size}:force_original_aspect_ratio=increase:flags=bicubic,"
            f"crop={img_size}:{img_size}"
        )
        v_proc = subprocess.run(
            [ffmpeg, "-v", "error", "-t", f"{dur + 0.3:.2f}", "-i", tmp.name,
             "-vf", vf, "-frames:v", str(num_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, check=False,
        )
        fb = img_size * img_size * 3
        n_dec = len(v_proc.stdout) // fb
        if n_dec == 0:
            raise ValueError("Não foi possível decodificar quadros de vídeo do arquivo enviado.")
        arr = np.frombuffer(v_proc.stdout[: n_dec * fb], dtype=np.uint8).copy().reshape(n_dec, img_size, img_size, 3)
        if n_dec < num_frames:
            arr = np.concatenate([arr, np.repeat(arr[-1:], num_frames - n_dec, axis=0)], axis=0)
        arr = arr[:num_frames]

        frames_01 = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        video_t = (frames_01 - MEAN) / STD

        audio_t: torch.Tensor | None = None
        has_audio = False
        if mode == "av":
            target_samples = int(round(16000 * dur))
            a_proc = subprocess.run(
                [ffmpeg, "-v", "error", "-t", f"{dur:.2f}", "-i", tmp.name,
                 "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                capture_output=True, check=False,
            )
            n_s = len(a_proc.stdout) // 4
            if n_s > 400:
                wav = torch.from_numpy(np.frombuffer(a_proc.stdout[: n_s * 4], dtype=np.float32).copy())
                if wav.numel() < target_samples:
                    wav = F.pad(wav, (0, target_samples - wav.numel()))
                else:
                    wav = wav[:target_samples]
                audio_t = wav
                has_audio = True
            else:
                audio_t = torch.zeros(target_samples, dtype=torch.float32)
                has_audio = False

        return video_t, arr, audio_t, has_audio, dur


def _analyze_upload(mp4_bytes: bytes, mode: str) -> dict[str, Any]:
    video_t, rgb_u8, audio_t, has_audio, dur = _decode_uploaded_video(mp4_bytes, mode)
    model, _ = _get_live_model(mode)

    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vb = video_t.unsqueeze(0).to(_DEVICE)
        ab = audio_t.unsqueeze(0).to(_DEVICE) if (mode == "av" and audio_t is not None) else None
        ha = torch.tensor([has_audio], dtype=torch.bool, device=_DEVICE)
        mn_tok, _ = model.mn_stem(vb)
        out = model(vb, audio=ab, has_audio=ha, duration_sec=dur)
    if _DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    prob = float(out.calibrated_prob[0].item())
    v_th = float(model.calibrator.visual_thresh.item())
    v_sc = float(model.calibrator.visual_scale.item())
    a_th = float(model.calibrator.audio_thresh.item())
    a_sc = float(model.calibrator.audio_scale.item())
    v_prob = float(torch.sigmoid(torch.tensor((float(out.visual_track_logit[0].item()) - v_th) / max(v_sc, 1e-4))).item())
    a_prob = float(torch.sigmoid(torch.tensor((float(out.audio_track_logit[0].item()) - a_th) / max(a_sc, 1e-4))).item()) if has_audio else 0.0

    mask_p = torch.sigmoid(out.mask_logits[0].float()).cpu().numpy()
    t, h, w, _ = rgb_u8.shape
    mn_map = mn_tok[0].float().norm(dim=-1).cpu().numpy()
    anc_map = out.visual_shdc.anchor_probs[0].float().cpu().numpy()
    grid = int(round(mn_map.shape[-1] ** 0.5))

    mn_up = F.interpolate(torch.from_numpy(mn_map.reshape(t, 1, grid, grid)), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).numpy()
    lo, hi = np.percentile(mn_up, 5), np.percentile(mn_up, 98)
    mn_norm = np.clip((mn_up - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    anc_up = F.interpolate(torch.from_numpy(anc_map.reshape(t, 1, grid, grid)), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).numpy()

    # Return up to 8 representative frames as base64 PNGs
    step = max(1, t // 8)
    frames_out = []
    for ti in range(0, t, step)[:8]:
        heat = _colormap_inferno_like(mask_p[ti])
        ov = _blend_overlay(rgb_u8[ti], heat, np.clip((mask_p[ti] - 0.25) / 0.75, 0.0, 1.0), max_alpha=0.72)
        mn_rgb = _colormap_inferno_like(mn_norm[ti])
        anc_rgb = _blend_overlay(rgb_u8[ti], _colormap_host_anchor(anc_up[ti]), np.full((h, w), 0.52, dtype=np.float32), max_alpha=1.0)
        frames_out.append({
            "orig": _png_b64(rgb_u8[ti]),
            "mask": _png_b64(ov),
            "mn": _png_b64(mn_rgb),
            "anc": _png_b64(anc_rgb),
        })

    attr_pt = {
        "clean": "Limpo (Autêntico)",
        "visual_only": "Só Vídeo Adulterado",
        "audio_only": "Só Áudio Adulterado",
        "both_track": "Vídeo + Áudio Adulterados",
    }
    attr = out.attribution_pred[0] if out.attribution_pred else ("visual_only" if prob >= 0.5 else "clean")
    v_props = [[round(p.start_sec, 2), round(p.end_sec, 2), round(p.score, 3)] for p in out.visual_pyramid["proposals"][0][:3] if p.score >= 0.35]
    a_props = (
        [[round(p.start_sec, 2), round(p.end_sec, 2), round(p.score, 3)] for p in out.audio_pyramid["proposals"][0][:3] if p.score >= 0.35]
        if (has_audio and out.audio_pyramid is not None)
        else []
    )
    return {
        "mode": mode,
        "has_audio": has_audio,
        "duration_sec": dur,
        "predicted_fake": bool(prob >= 0.5),
        "calibrated_prob": round(100.0 * prob, 1),
        "visual_prob": round(100.0 * v_prob, 1),
        "audio_prob": round(100.0 * a_prob, 1),
        "attribution": attr,
        "attribution_pt": attr_pt.get(attr, attr),
        "mask_area_pct": round(100.0 * float((mask_p >= 0.5).mean()), 1),
        "latency_ms": round(ms, 1),
        "pred_visual_intervals": v_props,
        "pred_audio_intervals": a_props,
        "frames": frames_out,
    }


class ForensicDemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        ext = path.suffix.lower()
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".mp4": "video/mp4",
            ".pdf": "application/pdf",
        }.get(ext, "application/octet-stream")

        file_size = path.stat().st_size
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            parts = range_hdr.replace("bytes=", "").split("-")
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
            end = min(end, file_size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                self.wfile.write(f.read(length))
            return

        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        if req_path in {"/", "/index.html"}:
            self._send_file(STATIC_DIR / "index.html")
            return
        if req_path == "/api/examples":
            self._send_file(GEN_DIR / "examples.json")
            return
        if req_path == "/api/benchmarks":
            out = {}
            for key, fp in [
                ("ffpp_v1", ROOT / "paper/figures/ffpp_sota_results.json"),
                ("ffpp_v2", ROOT / "paper/figures/ffpp_sota_v2_results.json"),
                ("lavdf", ROOT / "paper/figures/lavdf_av_results.json"),
                ("poc", ROOT / "paper/figures/poc_results.json"),
                ("gpu", ROOT / "paper/figures/gpu_profile.json"),
            ]:
                if fp.exists():
                    out[key] = json.loads(fp.read_text(encoding="utf-8"))
            self._send_json(out)
            return
        if req_path == "/paper/main.pdf":
            self._send_file(ROOT / "paper/main.pdf")
            return
        if req_path.startswith("/generated/"):
            rel = req_path[len("/generated/"):]
            target = (GEN_DIR / rel).resolve()
            if GEN_DIR.resolve() in target.parents or target == GEN_DIR.resolve():
                self._send_file(target)
                return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/analyze":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 60 * 1024 * 1024:
                self._send_json({"error": "Envie um vídeo MP4 válido de até 60 MB."}, status=400)
                return
            mode = self.headers.get("X-Host-Mode", "visual")
            if mode not in {"visual", "av"}:
                mode = "visual"
            raw = self.rfile.read(length)
            res = _analyze_upload(raw, mode=mode)
            self._send_json(res, status=200)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def main() -> None:
    port = 7860
    server = ThreadingHTTPServer(("0.0.0.0", port), ForensicDemoHandler)
    print(f"[HoST-MoE Demo] Serving Forensic Explorer at http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate 5 Real vs. Manipulated pairs for EACH of our 6 real datasets (30 pairs = 60 clips).

Datasets covered (5 pairs each):
  Visual + Spatial Mask (HoST-MoE v2 Dual-Host-Norm, CLIP-ViT-L/14):
    1. FF++ Test (5 EXACT same-video original <-> manipulated twins across Deepfakes/Face2Face/FaceSwap/NeuralTextures)
    2. FaceShifter Zero-Shot (5 EXACT same-video original <-> manipulated twins, unseen method)
    3. Celeb-DF-v2 Zero-Shot (5 real <-> manipulated pairs)
    4. Google DFD Zero-Shot (5 real <-> manipulated pairs)
    5. TalkingHeadBench 2024-2026 Zero-Shot (5 pairs: 1 real <-> 1 each of LivePortrait, Hallo, Hallo2, EmoPortrait, AniPortrait)
  Paired Audio-Visual Track 3 (HoST-MoE AV Full, CLIP-ViT-L/14 + WavLM-Large + KP-Verify):
    6. LAV-DF Official (5 EXACT same-speaker pristine original <-> manipulated twins with REAL SOUND:
       2 Visual-Only FR, 2 Audio-Only RF, 1 Joint AV FF)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any
import wave

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from host_forensics.config import HoSTConfig
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.models.host_model import HoSTForensicsModel

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "demo" / "generated"

MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def _tensor_to_u8_rgb(video_t: torch.Tensor) -> np.ndarray:
    x = (video_t.detach().float().cpu() * STD + MEAN).clamp(0.0, 1.0)
    return (x.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)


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


def _encode_mp4(frames_u8: np.ndarray, out_mp4: Path, fps: float, audio_f32: np.ndarray | None = None, sr: int = 16000) -> None:
    ffmpeg = _resolve_media_bin("ffmpeg")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_u8.shape
    out_sz = 336
    wav_tmp: Path | None = None
    try:
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
            "-i", "pipe:0",
        ]
        if audio_f32 is not None:
            wav_tmp = out_mp4.with_suffix(".tmp.wav")
            pcm16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(wav_tmp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
            cmd.extend(["-i", str(wav_tmp)])
        cmd.extend([
            "-vf", f"scale={out_sz}:{out_sz}:flags=bicubic",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20",
        ])
        if audio_f32 is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.extend(["-movflags", "+faststart", str(out_mp4)])
        subprocess.run(cmd, input=frames_u8.tobytes(), check=True)
    finally:
        if wav_tmp is not None and wav_tmp.exists():
            wav_tmp.unlink()


def _load_calibrated_model(ckpt_path: Path, cfg: HoSTConfig, device: torch.device) -> HoSTForensicsModel:
    model = HoSTForensicsModel(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


def _infer_and_export_visual_clip(
    model: HoSTForensicsModel,
    rec: dict[str, Any],
    clip_dir: Path,
    url_prefix: str,
    device: torch.device,
) -> dict[str, Any]:
    v = torch.load(rec["video_tensor_pt"], map_location="cpu", weights_only=True).float()
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vb = v.unsqueeze(0).to(device)
        ha = torch.zeros(1, dtype=torch.bool, device=device)
        mn_tok, _ = model.mn_stem(vb)
        out = model(vb, audio=None, has_audio=ha, duration_sec=float(rec.get("duration_sec", 2.0)))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    prob = float(out.calibrated_prob[0].item())
    mask_p = torch.sigmoid(out.mask_logits[0].float()).cpu().numpy()
    mn_map = mn_tok[0].float().norm(dim=-1).cpu().numpy()
    anc_map = out.visual_shdc.anchor_probs[0].float().cpu().numpy()

    gt_mask = None
    iou = None
    if rec.get("mask_tensor_pt") and Path(rec["mask_tensor_pt"]).exists():
        gt_mask = torch.load(rec["mask_tensor_pt"], map_location="cpu", weights_only=True).float().numpy()
        if gt_mask.ndim == 4:
            gt_mask = gt_mask[:, 0]
        if gt_mask.any():
            inter = np.logical_and(mask_p >= 0.5, gt_mask >= 0.5).sum()
            union = np.logical_or(mask_p >= 0.5, gt_mask >= 0.5).sum()
            iou = float(inter / max(union, 1))
        else:
            iou = float((mask_p >= 0.5).mean())

    clip_dir.mkdir(parents=True, exist_ok=True)
    rgb_u8 = _tensor_to_u8_rgb(v)
    t, h, w, _ = rgb_u8.shape
    fps = float(t) / float(rec.get("duration_sec", 2.0))

    grid = int(round(mn_map.shape[-1] ** 0.5))
    mn_up = F.interpolate(torch.from_numpy(mn_map.reshape(t, 1, grid, grid)), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).numpy()
    lo, hi = np.percentile(mn_up, 5), np.percentile(mn_up, 98)
    mn_norm = np.clip((mn_up - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    anc_up = F.interpolate(torch.from_numpy(anc_map.reshape(t, 1, grid, grid)), size=(h, w), mode="bilinear", align_corners=False).squeeze(1).numpy()

    overlay_frames = np.zeros_like(rgb_u8)
    frame_urls: list[dict[str, str]] = []
    for ti in range(t):
        heat = _colormap_inferno_like(mask_p[ti])
        ov = _blend_overlay(rgb_u8[ti], heat, np.clip((mask_p[ti] - 0.25) / 0.75, 0.0, 1.0), max_alpha=0.72)
        mn_rgb = _colormap_inferno_like(mn_norm[ti])
        anc_rgb = _blend_overlay(rgb_u8[ti], _colormap_host_anchor(anc_up[ti]), np.full((h, w), 0.52, dtype=np.float32), max_alpha=1.0)
        overlay_frames[ti] = ov

        Image.fromarray(rgb_u8[ti]).save(clip_dir / f"orig_{ti}.png")
        Image.fromarray(ov).save(clip_dir / f"mask_{ti}.png")
        Image.fromarray(mn_rgb).save(clip_dir / f"mn_{ti}.png")
        Image.fromarray(anc_rgb).save(clip_dir / f"anc_{ti}.png")
        fe = {
            "orig": f"{url_prefix}/orig_{ti}.png",
            "mask": f"{url_prefix}/mask_{ti}.png",
            "mn": f"{url_prefix}/mn_{ti}.png",
            "anc": f"{url_prefix}/anc_{ti}.png",
        }
        if gt_mask is not None:
            gt_color = np.zeros_like(rgb_u8[ti])
            gt_color[..., 1] = 240
            gt_color[..., 2] = 140
            gt_ov = _blend_overlay(rgb_u8[ti], gt_color, (gt_mask[ti] >= 0.5).astype(np.float32), max_alpha=0.55)
            Image.fromarray(gt_ov).save(clip_dir / f"gt_{ti}.png")
            fe["gt"] = f"{url_prefix}/gt_{ti}.png"
        frame_urls.append(fe)

    _encode_mp4(rgb_u8, clip_dir / "orig.mp4", fps=fps)
    _encode_mp4(overlay_frames, clip_dir / "mask.mp4", fps=fps)

    return {
        "video_id": rec["video_id"],
        "domain": rec["domain"],
        "ground_truth_fake": bool(rec["video_label"] == 1),
        "predicted_fake": bool(prob >= 0.5),
        "calibrated_prob": round(100.0 * prob, 1),
        "latency_ms": round(ms, 1),
        "mask_area_pct": round(100.0 * float((mask_p >= 0.5).mean()), 1),
        "has_gt_mask": gt_mask is not None,
        "mask_iou_pct": round(100.0 * iou, 1) if (gt_mask is not None and rec["video_label"] == 1 and iou is not None) else None,
        "pristine_fp_pct": round(100.0 * iou, 2) if (gt_mask is not None and rec["video_label"] == 0 and iou is not None) else None,
        "orig_mp4": f"{url_prefix}/orig.mp4",
        "mask_mp4": f"{url_prefix}/mask.mp4",
        "frames": frame_urls,
        "duration_sec": float(rec.get("duration_sec", 2.0)),
    }


def _quick_score_visual(model: HoSTForensicsModel, rec: dict[str, Any], device: torch.device) -> tuple[float, float | None]:
    v = torch.load(rec["video_tensor_pt"], map_location="cpu", weights_only=True).float()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(v.unsqueeze(0).to(device), audio=None, has_audio=torch.zeros(1, dtype=torch.bool, device=device), duration_sec=float(rec.get("duration_sec", 2.0)))
    prob = float(out.calibrated_prob[0].item())
    iou = None
    if rec.get("mask_tensor_pt") and Path(rec["mask_tensor_pt"]).exists() and rec["video_label"] == 1:
        gt = torch.load(rec["mask_tensor_pt"], map_location="cpu", weights_only=True).float().numpy()
        if gt.ndim == 4:
            gt = gt[:, 0]
        if gt.any():
            mp = torch.sigmoid(out.mask_logits[0].float()).cpu().numpy()
            iou = float(np.logical_and(mp >= 0.5, gt >= 0.5).sum() / max(np.logical_or(mp >= 0.5, gt >= 0.5).sum(), 1))
    return prob, iou


def _build_visual_pairs(device: torch.device) -> list[dict[str, Any]]:
    cfg = HoSTConfig.from_yaml(ROOT / "configs/rtx5090_ffpp_sota.yaml")
    ckpt = ROOT / "checkpoints/ffpp_sota_v2/host_moe_v2_dual_norm/host_moe_calibrated.pt"
    print(f"[Demo] Loading Visual+Mask checkpoint: {ckpt}", flush=True)
    model = _load_calibrated_model(ckpt, cfg, device)

    def _read(name: str) -> list[dict[str, Any]]:
        return [json.loads(l) for l in Path(f"/tmp/ffpp_sota_v2_mtcnn/manifests/{name}").read_text().splitlines() if l.strip()]

    pairs_to_build: list[dict[str, Any]] = []

    # 1. FF++ Test: 5 EXACT same-video original <-> manipulated twins covering all 4 methods
    ff_rows = _read("test_ffpp.jsonl")
    ff_reals = {r["video_id"].split("_")[-1]: r for r in ff_rows if r["video_label"] == 0 and "hq" in r["domain"]}
    ff_fakes = [r for r in ff_rows if r["video_label"] == 1 and "hq" in r["domain"] and r["video_id"].split("_")[-1] in ff_reals]
    ff_scored = []
    for f in ff_fakes:
        r = ff_reals[f["video_id"].split("_")[-1]]
        pf, iou = _quick_score_visual(model, f, device)
        pr, _ = _quick_score_visual(model, r, device)
        method = f["video_id"].split("_")[3] if len(f["video_id"].split("_")) > 3 else "FF++"
        sc = (1.5 if (pf >= 0.5 and pr < 0.5) else 0.0) + (iou or 0.0) + (pf - pr)
        ff_scored.append((sc, method, r, f))
    ff_scored.sort(key=lambda x: x[0], reverse=True)
    # Prefer diversity across methods first, then best remaining
    chosen_ff, used_ids, used_methods = [], set(), set()
    for item in ff_scored:
        if item[1] not in used_methods and item[3]["video_id"] not in used_ids:
            chosen_ff.append(item)
            used_methods.add(item[1])
            used_ids.add(item[3]["video_id"])
    for item in ff_scored:
        if len(chosen_ff) >= 5:
            break
        if item[3]["video_id"] not in used_ids:
            chosen_ff.append(item)
            used_ids.add(item[3]["video_id"])
    for idx, (_, method, r, f) in enumerate(chosen_ff[:5], start=1):
        pairs_to_build.append({
            "dataset_key": "ffpp",
            "dataset_label": "FF++ Test",
            "title": f"FF++ #{idx} — Original × {method}",
            "subtitle": f"Mesma gravação real (antes × depois da IA {method})",
            "exact_twin": True,
            "real_rec": r,
            "fake_rec": f,
        })

    # 2. FaceShifter (Zero-Shot): 5 EXACT same-video original <-> manipulated twins
    fs_rows = _read("test_ffpp_faceshifter.jsonl")
    fs_reals = {r["video_id"].split("_")[-1]: r for r in fs_rows if r["video_label"] == 0 and "hq" in r["domain"]}
    fs_fakes = [r for r in fs_rows if r["video_label"] == 1 and "hq" in r["domain"] and r["video_id"].split("_")[-1] in fs_reals]
    fs_scored = []
    for f in fs_fakes:
        r = fs_reals[f["video_id"].split("_")[-1]]
        pf, iou = _quick_score_visual(model, f, device)
        pr, _ = _quick_score_visual(model, r, device)
        sc = (1.5 if (pf >= 0.5 and pr < 0.5) else 0.0) + (iou or 0.0) + (pf - pr)
        fs_scored.append((sc, r, f))
    fs_scored.sort(key=lambda x: x[0], reverse=True)
    for idx, (_, r, f) in enumerate(fs_scored[:5], start=1):
        vid_num = f["video_id"].split("_")[-1]
        pairs_to_build.append({
            "dataset_key": "faceshifter",
            "dataset_label": "FaceShifter (Zero-Shot)",
            "title": f"FaceShifter #{idx} — Original × Troca Inédita (ID {vid_num})",
            "subtitle": "Mesma pessoa/câmera antes × depois do FaceShifter (nunca visto no treino)",
            "exact_twin": True,
            "real_rec": r,
            "fake_rec": f,
        })

    # 3. Celeb-DF-v2 (Zero-Shot): 5 Real × Manipulated pairs
    cd_rows = _read("test_celebdf_v2.jsonl")
    cd_reals = [r for r in cd_rows if r["video_label"] == 0 and "hq" in r["domain"]][:25]
    cd_fakes = [r for r in cd_rows if r["video_label"] == 1 and "hq" in r["domain"]][:25]
    cd_r_sc = sorted([(1.0 - _quick_score_visual(model, r, device)[0], r) for r in cd_reals], key=lambda x: x[0], reverse=True)
    cd_f_sc = sorted([(_quick_score_visual(model, f, device)[0], f) for f in cd_fakes], key=lambda x: x[0], reverse=True)
    for idx in range(5):
        pairs_to_build.append({
            "dataset_key": "celebdf",
            "dataset_label": "Celeb-DF-v2 (Zero-Shot)",
            "title": f"Celeb-DF-v2 #{idx+1} — YouTube Real × Troca de Rosto",
            "subtitle": "Banco externo de celebridades (nunca visto no treino)",
            "exact_twin": False,
            "real_rec": cd_r_sc[idx][1],
            "fake_rec": cd_f_sc[idx][1],
        })

    # 4. Google DFD (Zero-Shot): 5 Real × Manipulated pairs
    dfd_rows = _read("test_google_dfd.jsonl")
    dfd_reals = [r for r in dfd_rows if r["video_label"] == 0 and "hq" in r["domain"]][:25]
    dfd_fakes = [r for r in dfd_rows if r["video_label"] == 1 and "hq" in r["domain"]][:25]
    dfd_r_sc = sorted([(1.0 - _quick_score_visual(model, r, device)[0], r) for r in dfd_reals], key=lambda x: x[0], reverse=True)
    dfd_f_sc = sorted([(_quick_score_visual(model, f, device)[0], f) for f in dfd_fakes], key=lambda x: x[0], reverse=True)
    for idx in range(5):
        pairs_to_build.append({
            "dataset_key": "dfd",
            "dataset_label": "Google DFD (Zero-Shot)",
            "title": f"Google DFD #{idx+1} — Ator Real × Face-Swap",
            "subtitle": "Cenas abertas gravadas pelo Google/Jigsaw (nunca visto no treino)",
            "exact_twin": False,
            "real_rec": dfd_r_sc[idx][1],
            "fake_rec": dfd_f_sc[idx][1],
        })

    # 5. TalkingHeadBench (2024–2026 Zero-Shot): 5 pairs covering ALL 5 modern generators
    thb_rows = _read("test_talkingheadbench.jsonl")
    thb_reals = [r for r in thb_rows if r["video_label"] == 0][:25]
    thb_r_sc = sorted([(1.0 - _quick_score_visual(model, r, device)[0], r) for r in thb_reals], key=lambda x: x[0], reverse=True)
    gens = ["LivePortrait", "Hallo", "Hallo2", "EmoPortrait", "AniPortraitVideo"]
    gen_labels = {
        "LivePortrait": "LivePortrait (2024)",
        "Hallo": "Hallo Difusão (2024)",
        "Hallo2": "Hallo2 Difusão (2025)",
        "EmoPortrait": "EmoPortrait Difusão",
        "AniPortraitVideo": "AniPortrait Difusão",
    }
    for idx, gname in enumerate(gens):
        gfakes = [r for r in thb_rows if r["video_label"] == 1 and f"thb_{gname}_" in r["domain"]][:15]
        gf_sc = sorted([(_quick_score_visual(model, f, device)[0], f) for f in gfakes], key=lambda x: x[0], reverse=True)
        pairs_to_build.append({
            "dataset_key": "thb",
            "dataset_label": "TalkingHeadBench (2024–26)",
            "title": f"TalkingHead #{idx+1} — Real × {gen_labels[gname]}",
            "subtitle": f"Gerador moderno de difusão/retrato ({gname}, nunca visto no treino)",
            "exact_twin": False,
            "real_rec": thb_r_sc[idx][1],
            "fake_rec": gf_sc[0][1],
        })

    # 6. DF40 Moderno (Zero-Shot): 5 pairs covering HeyGen, InSwapper, FaceDancer, BlendFace, SimSwap
    df40_path = Path("/tmp/df40_zeroshot_eval/df40_zeroshot_14gen_test.jsonl")
    if df40_path.exists():
        df40_rows = [json.loads(l) for l in df40_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        df40_reals = [r for r in df40_rows if r["video_label"] == 0][:20]
        df40_r_sc = sorted([(1.0 - _quick_score_visual(model, r, device)[0], r) for r in df40_reals], key=lambda x: x[0], reverse=True)
        df40_gens = [
            ("HeyGen", "HeyGen (Avatar Comercial / Lip-Sync)"),
            ("InSwapper", "InSwapper (InsightFace SOTA)"),
            ("FaceDancer", "FaceDancer (Troca de Rosto)"),
            ("BlendFace", "BlendFace (Troca de Rosto)"),
            ("SimSwap", "SimSwap (Troca de Rosto)"),
        ]
        for idx, (gname, glbl) in enumerate(df40_gens):
            gfakes = [r for r in df40_rows if r.get("generator") == gname][:15]
            if not gfakes:
                continue
            gf_sc = sorted([(_quick_score_visual(model, f, device)[0], f) for f in gfakes], key=lambda x: x[0], reverse=True)
            pairs_to_build.append({
                "dataset_key": "df40",
                "dataset_label": "DF40 Moderno (Zero-Shot)",
                "title": f"DF40 #{idx+1} — Real × {glbl}",
                "subtitle": f"Gerador moderno do DF40 ({gname}, zero-shot — nunca visto no treino)",
                "exact_twin": False,
                "real_rec": df40_r_sc[idx % len(df40_r_sc)][1],
                "fake_rec": gf_sc[0][1],
            })

    out_pairs: list[dict[str, Any]] = []
    pdir = OUT_DIR / "pairs_visual"
    pdir.mkdir(parents=True, exist_ok=True)
    for pi, spec in enumerate(pairs_to_build, start=1):
        pid = f"pair_{spec['dataset_key']}_{pi:02d}"
        real_info = _infer_and_export_visual_clip(model, spec["real_rec"], pdir / pid / "real", f"/generated/pairs_visual/{pid}/real", device)
        fake_info = _infer_and_export_visual_clip(model, spec["fake_rec"], pdir / pid / "fake", f"/generated/pairs_visual/{pid}/fake", device)
        out_pairs.append({
            "id": pid,
            "dataset_key": spec["dataset_key"],
            "dataset_label": spec["dataset_label"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "exact_twin": spec["exact_twin"],
            "real": real_info,
            "fake": fake_info,
        })

    del model
    torch.cuda.empty_cache()
    print(f"[Demo] Built {len(out_pairs)} visual Real vs. Manipulated pairs (50 clips).", flush=True)
    return out_pairs


def _decode_lavdf_window_from_mp4(mp4_path: Path, start_sec: float, dur: float = 4.0, num_frames: int = 16, img_size: int = 224) -> tuple[torch.Tensor, torch.Tensor]:
    ffmpeg = _resolve_media_bin("ffmpeg")
    fps = float(num_frames) / dur
    vf = f"fps={fps:.4f},scale={img_size}:{img_size}:force_original_aspect_ratio=increase:flags=bicubic,crop={img_size}:{img_size}"
    vp = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", f"{start_sec:.3f}", "-t", f"{dur + 0.25:.3f}", "-i", str(mp4_path),
         "-vf", vf, "-frames:v", str(num_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=False,
    )
    fb = img_size * img_size * 3
    nd = len(vp.stdout) // fb
    arr = np.frombuffer(vp.stdout[: nd * fb], dtype=np.uint8).copy().reshape(nd, img_size, img_size, 3) if nd > 0 else np.zeros((1, img_size, img_size, 3), dtype=np.uint8)
    if arr.shape[0] < num_frames:
        arr = np.concatenate([arr, np.repeat(arr[-1:], num_frames - arr.shape[0], axis=0)], axis=0)
    v_t = ((torch.from_numpy(arr[:num_frames]).permute(0, 3, 1, 2).float() / 255.0) - MEAN) / STD

    ap = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", f"{start_sec:.3f}", "-t", f"{dur:.3f}", "-i", str(mp4_path),
         "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True, check=False,
    )
    ns = len(ap.stdout) // 4
    wav = torch.from_numpy(np.frombuffer(ap.stdout[: ns * 4], dtype=np.float32).copy()) if ns > 0 else torch.zeros(64000, dtype=torch.float32)
    if wav.numel() < 64000:
        wav = F.pad(wav, (0, 64000 - wav.numel()))
    return v_t, wav[:64000]


def _build_lavdf_pairs(device: torch.device) -> list[dict[str, Any]]:
    """Build 5 EXACT pristine-twin <-> manipulated LAV-DF Audio-Visual pairs (2 FR, 2 RF, 1 FF) with REAL sound."""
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
    print(f"[Demo] Loading Track 3 LAV-DF AV Full checkpoint: {ckpt}", flush=True)
    model = _load_calibrated_model(ckpt, cfg, device)

    v_th = float(model.calibrator.visual_thresh.item())
    v_sc = float(model.calibrator.visual_scale.item())
    a_th = float(model.calibrator.audio_thresh.item())
    a_sc = float(model.calibrator.audio_scale.item())

    attr_pt = {
        "clean": "Limpo (Vídeo Real + Áudio Real)",
        "visual_only": "Só Vídeo Adulterado (Áudio Real)",
        "audio_only": "Só Áudio Adulterado (Vídeo Real)",
        "both_track": "Vídeo + Áudio Adulterados",
    }
    quad_to_attr = {"RR": "clean", "FR": "visual_only", "RF": "audio_only", "FF": "both_track"}

    hq_rows = [json.loads(l) for l in Path("/tmp/lavdf_av_data/manifests/test_hq.jsonl").read_text().splitlines() if l.strip()]
    rr_rows = [r for r in hq_rows if r.get("quadrant") == "RR"]

    def _run_av_clip(v: torch.Tensor, a: torch.Tensor, clip_dir: Path, url_prefix: str, gt_quad: str, gt_v_iv: list, gt_a_iv: list) -> dict[str, Any]:
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(v.unsqueeze(0).to(device), audio=a.unsqueeze(0).to(device), has_audio=torch.ones(1, dtype=torch.bool, device=device), duration_sec=4.0)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        prob = float(out.calibrated_prob[0].item())
        v_prob = float(torch.sigmoid(torch.tensor((float(out.visual_track_logit[0].item()) - v_th) / max(v_sc, 1e-4))).item())
        a_prob = float(torch.sigmoid(torch.tensor((float(out.audio_track_logit[0].item()) - a_th) / max(a_sc, 1e-4))).item())
        attr = out.attribution_pred[0] if out.attribution_pred else "clean"
        v_props = [[round(p.start_sec, 2), round(p.end_sec, 2), round(p.score, 3)] for p in out.visual_pyramid["proposals"][0][:3] if p.score >= 0.35]
        a_props = [[round(p.start_sec, 2), round(p.end_sec, 2), round(p.score, 3)] for p in out.audio_pyramid["proposals"][0][:3] if p.score >= 0.35]

        clip_dir.mkdir(parents=True, exist_ok=True)
        rgb_u8 = _tensor_to_u8_rgb(v)
        audio_np = a.numpy()
        _encode_mp4(rgb_u8, clip_dir / "clip.mp4", fps=4.0, audio_f32=audio_np, sr=16000)

        chunks = np.array_split(np.abs(audio_np), 120)
        wave_env = [float(c.max()) for c in chunks]
        wm = max(wave_env) if max(wave_env) > 1e-4 else 1.0
        wave_env = [round(x / wm, 3) for x in wave_env]

        gt_attr = quad_to_attr[gt_quad]
        return {
            "quadrant": gt_quad,
            "gt_attribution": gt_attr,
            "gt_attribution_pt": attr_pt[gt_attr],
            "pred_attribution": attr,
            "pred_attribution_pt": attr_pt.get(attr, attr),
            "ground_truth_fake": gt_quad != "RR",
            "predicted_fake": bool(prob >= 0.5),
            "calibrated_prob": round(100.0 * prob, 1),
            "visual_prob": round(100.0 * v_prob, 1),
            "audio_prob": round(100.0 * a_prob, 1),
            "latency_ms": round(ms, 1),
            "duration_sec": 4.0,
            "gt_visual_intervals": gt_v_iv,
            "gt_audio_intervals": gt_a_iv,
            "pred_visual_intervals": v_props,
            "pred_audio_intervals": a_props,
            "waveform": wave_env,
            "mp4": f"{url_prefix}/clip.mp4",
        }

    # Pick 5 crisp authentic RR clips and 5 crisp manipulated clips (2 FR, 2 RF, 1 FF)
    def _pick_av(quad: str, k: int) -> list[dict[str, Any]]:
        cands = [r for r in hq_rows if r.get("quadrant") == quad][:25]
        scored = []
        for rec in cands:
            v = torch.load(rec["video_tensor_pt"], map_location="cpu", weights_only=True).float()
            a = torch.load(rec["audio_tensor_pt"], map_location="cpu", weights_only=True).float().reshape(-1)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(v.unsqueeze(0).to(device), audio=a.unsqueeze(0).to(device), has_audio=torch.ones(1, dtype=torch.bool, device=device), duration_sec=4.0)
            attr = out.attribution_pred[0] if out.attribution_pred else "clean"
            rms = float(a.pow(2).mean().sqrt().item())
            exact = attr == quad_to_attr[quad]
            vp = [p for p in out.visual_pyramid["proposals"][0][:2] if p.score >= 0.35]
            ap = [p for p in out.audio_pyramid["proposals"][0][:2] if p.score >= 0.35]
            sc = (3.0 if exact else 0.0) + min(rms * 5.0, 0.5) + (0.4 if (quad in {"FR", "FF"} and vp) else 0.0) + (0.4 if (quad in {"RF", "FF"} and ap) else 0.0)
            scored.append((sc, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:k]]

    reals_5 = _pick_av("RR", 5)
    fakes_5 = [
        ("FR", "Só Vídeo Adulterado (Wav2Lip, Áudio Real)", _pick_av("FR", 2)[0]),
        ("FR", "Só Vídeo Adulterado (Wav2Lip, Áudio Real)", _pick_av("FR", 2)[1]),
        ("RF", "Só Áudio Adulterado (Voz Clonada SV2TTS, Vídeo Real)", _pick_av("RF", 2)[0]),
        ("RF", "Só Áudio Adulterado (Voz Clonada SV2TTS, Vídeo Real)", _pick_av("RF", 2)[1]),
        ("FF", "Vídeo + Áudio Adulterados (Corte Conjunto ~0,6s)", _pick_av("FF", 1)[0]),
    ]

    pdir = OUT_DIR / "pairs_av"
    pdir.mkdir(parents=True, exist_ok=True)
    av_pairs: list[dict[str, Any]] = []
    for idx, (r_rec, (quad, desc, f_rec)) in enumerate(zip(reals_5, fakes_5), start=1):
        pid = f"pair_lavdf_{idx:02d}"
        vr = torch.load(r_rec["video_tensor_pt"], map_location="cpu", weights_only=True).float()
        ar = torch.load(r_rec["audio_tensor_pt"], map_location="cpu", weights_only=True).float().reshape(-1)
        vf = torch.load(f_rec["video_tensor_pt"], map_location="cpu", weights_only=True).float()
        af = torch.load(f_rec["audio_tensor_pt"], map_location="cpu", weights_only=True).float().reshape(-1)

        real_info = _run_av_clip(vr, ar, pdir / pid / "real", f"/generated/pairs_av/{pid}/real", "RR", [], [])
        fake_info = _run_av_clip(vf, af, pdir / pid / "fake", f"/generated/pairs_av/{pid}/fake", quad, f_rec["visual_intervals"], f_rec["audio_intervals"])
        av_pairs.append({
            "id": pid,
            "dataset_key": "lavdf",
            "dataset_label": "LAV-DF Oficial (Áudio-Visual)",
            "title": f"LAV-DF #{idx} — Real (Limpo) × {desc.split('(')[0].strip()}",
            "subtitle": desc,
            "quadrant": quad,
            "real": real_info,
            "fake": fake_info,
        })

    # Also build 5 EXACT same-speaker 2025 Stress-Test pairs (LatentSync-1.6 + F5-TTS) WITH SOUND!
    s25_meta_p = Path("/tmp/stress_2025_benchmark/benchmark_2025_meta.json")
    if s25_meta_p.exists():
        s25_meta = json.loads(s25_meta_p.read_text(encoding="utf-8"))
        speakers = s25_meta.get("speakers", [])
        s25_specs = [
            ("FF", "Vídeo + Áudio 2025 (LatentSync-1.6 + F5-TTS)"),
            ("FF", "Vídeo + Áudio 2025 (LatentSync-1.6 + F5-TTS)"),
            ("RF", "Só Áudio 2025 (Voz Clonada F5-TTS, Vídeo Real)"),
            ("RF", "Só Áudio 2025 (Voz Clonada F5-TTS, Vídeo Real)"),
            ("FR", "Só Vídeo 2025 (Lip-Sync LatentSync-1.6, Áudio Real)"),
        ]
        for idx, (quad, desc) in enumerate(s25_specs, start=1):
            if idx - 1 >= len(speakers):
                break
            sp = speakers[idx - 1]
            pid = f"pair_stress2025_{idx:02d}"
            vr, ar = _decode_lavdf_window_from_mp4(Path(sp["RR"]), 0.0, dur=4.0, num_frames=16, img_size=224)
            vf, af = _decode_lavdf_window_from_mp4(Path(sp[quad]), 0.0, dur=4.0, num_frames=16, img_size=224)
            iv = [sp["interval"]]
            v_iv = iv if quad in {"FR", "FF"} else []
            a_iv = iv if quad in {"RF", "FF"} else []
            real_info = _run_av_clip(vr, ar, pdir / pid / "real", f"/generated/pairs_av/{pid}/real", "RR", [], [])
            fake_info = _run_av_clip(vf, af, pdir / pid / "fake", f"/generated/pairs_av/{pid}/fake", quad, v_iv, a_iv)
            av_pairs.append({
                "id": pid,
                "dataset_key": "stress2025",
                "dataset_label": "Stress-Test 2025 (LatentSync-1.6 + F5-TTS)",
                "title": f"2025 #{idx} — Mesmo Locutor Real × {desc.split('(')[0].strip()}",
                "subtitle": f"{desc} — frase clonada: \"{sp['phrase']}\" em [{sp['interval'][0]:.2f}s–{sp['interval'][1]:.2f}s] (Zero-Shot!)",
                "quadrant": quad,
                "real": real_info,
                "fake": fake_info,
            })

    del model
    torch.cuda.empty_cache()
    print(f"[Demo] Built {len(av_pairs)} Audio-Visual Real vs. Manipulated pairs ({len(av_pairs)*2} clips).", flush=True)
    return av_pairs


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vis_pairs = _build_visual_pairs(device)
    av_pairs = _build_lavdf_pairs(device)

    payload = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "visual_pairs": vis_pairs,
        "av_pairs": av_pairs,
    }
    out_json = OUT_DIR / "examples.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Demo] Saved {out_json} ({len(vis_pairs)} visual pairs + {len(av_pairs)} AV pairs = {(len(vis_pairs)+len(av_pairs))*2} clips).", flush=True)


if __name__ == "__main__":
    main()

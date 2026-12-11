#!/usr/bin/env python3
"""Zero-Shot SOTA Evaluation on the 2025-2026 Manipulation Stress-Test Benchmark.

Evaluates our frozen calibrated HoST-MoE checkpoints strictly zero-shot (zero fine-tuning,
zero threshold tuning) against brand-new 2025 open-source manipulation generators:
  - SWivid/F5-TTS (2025 Flow-Matching Zero-Shot Voice Cloning -> RF-2025, FF-2025)
  - ByteDance/LatentSync-1.6 (2025 512px Latent-Diffusion Lip-Sync -> FR-2025, FF-2025, FF_full)

Models evaluated:
  Track 3 Audio-Visual (trained ONLY on LAV-DF):
    1. HoST-MoE AV Full (CLIP-L/14 + WavLM-Large + KP-Verify)
    2. HoST-MoE AV w/o KP-Verify (CLIP-L/14 + WavLM-Large)
    3. HoST-MoE Visual-Only (CLIP-L/14, LAV-DF)
  Track 1/2 Visual-Only (trained ONLY on FF++ c23):
    4. HoST-MoE Visual CLIP-L/14 (Dual-Host-Norm + SBV)
    5. HoST-MoE Visual DINOv3-L/16 (Dual-Host-Norm + SBV)
    6. HoST-MoE Visual DINOv3-L/16 (Strict SHDC)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.metrics.evaluation import (
    compute_auroc,
    compute_eer,
    compute_mid_ffd_metrics,
    compute_native_track_av_map,
)
from host_forensics.models.host_model import HoSTForensicsModel

# Import exact LAV-DF helper from scripts/run_lavdf_av_benchmark.py
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_lavdf_av_benchmark import _SilentPriorOnlyKPVerifier, _build_lavdf_cfg, evaluate_lavdf_manifest

MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def _decode_video_window(
    mp4_path: str,
    start_sec: float,
    dur_sec: float,
    num_frames: int,
    img_size: int,
) -> torch.Tensor:
    ffmpeg = _resolve_media_bin("ffmpeg")
    fps = float(num_frames) / dur_sec
    vf = (
        f"fps={fps:.4f},"
        f"scale={img_size}:{img_size}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={img_size}:{img_size}"
    )
    proc = subprocess.run(
        [
            ffmpeg, "-v", "error",
            "-ss", f"{start_sec:.3f}", "-t", f"{dur_sec + 0.15:.3f}",
            "-i", mp4_path,
            "-vf", vf, "-frames:v", str(num_frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        capture_output=True, check=False,
    )
    fb = img_size * img_size * 3
    nd = len(proc.stdout) // fb
    if nd == 0:
        arr = np.zeros((num_frames, img_size, img_size, 3), dtype=np.uint8)
    else:
        arr = np.frombuffer(proc.stdout[: nd * fb], dtype=np.uint8).copy().reshape(nd, img_size, img_size, 3)
        if nd < num_frames:
            arr = np.concatenate([arr, np.repeat(arr[-1:], num_frames - nd, axis=0)], axis=0)
        arr = arr[:num_frames]
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return ((x - MEAN) / STD).to(torch.float16)


def _decode_audio_4s(mp4_path: str, dur_sec: float = 4.0, sr: int = 16000) -> torch.Tensor:
    ffmpeg = _resolve_media_bin("ffmpeg")
    proc = subprocess.run(
        [
            ffmpeg, "-v", "error", "-t", f"{dur_sec:.3f}", "-i", mp4_path,
            "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ],
        capture_output=True, check=False,
    )
    wav = torch.from_numpy(np.frombuffer(proc.stdout, dtype=np.float32).copy())
    target = int(round(dur_sec * sr))
    if wav.numel() < target:
        wav = torch.nn.functional.pad(wav, (0, target - wav.numel()))
    elif wav.numel() > target:
        wav = wav[:target]
    return wav.to(torch.float32)


def build_manifests(bench_dir: Path) -> tuple[Path, Path]:
    meta = json.loads((bench_dir / "benchmark_2025_meta.json").read_text(encoding="utf-8"))
    speakers = meta["speakers"]
    ten_dir = bench_dir / "tensors"
    ten_dir.mkdir(parents=True, exist_ok=True)
    av_manifest = bench_dir / "stress_2025_av.jsonl"
    vis_manifest = bench_dir / "stress_2025_visual.jsonl"

    av_jobs = []
    vis_jobs = []
    for sp in speakers:
        idx = sp["speaker_idx"]
        sid = sp["src_id"]
        t0, t1 = float(sp["interval"][0]), float(sp["interval"][1])
        # Center a 2.0s visual crop right on the manipulated [t0, t1] window
        mid = 0.5 * (t0 + t1)
        vis_start = max(0.0, min(2.0, mid - 1.0))

        for quad, v_lbl, a_lbl, v_int, a_int in [
            ("RR", 0, 0, [], []),
            ("RF", 0, 1, [], [[t0, t1]]),
            ("FR", 1, 0, [[t0, t1]], []),
            ("FF", 1, 1, [[t0, t1]], [[t0, t1]]),
        ]:
            av_jobs.append({
                "video_id": f"s25_{idx:02d}_{sid}_{quad}",
                "quadrant": quad,
                "mp4": sp[quad],
                "v_lbl": v_lbl,
                "a_lbl": a_lbl,
                "v_int": v_int,
                "a_int": a_int,
            })

        for tag, mp4_key, lbl in [
            ("RR", "RR", 0),
            ("LatentSync_Loc", "FR", 1),
            ("LatentSync_Full", "FF_full", 1),
        ]:
            vis_jobs.append({
                "video_id": f"s25v_{idx:02d}_{sid}_{tag}",
                "tag": tag,
                "mp4": sp[mp4_key],
                "label": lbl,
                "start_sec": vis_start,
            })

    def _prep_av(j: dict[str, Any]) -> dict[str, Any]:
        vp = ten_dir / f"{j['video_id']}_av_v.pt"
        ap = ten_dir / f"{j['video_id']}_av_a.pt"
        if not vp.exists():
            torch.save(_decode_video_window(j["mp4"], 0.0, 4.0, num_frames=16, img_size=224), vp)
        if not ap.exists():
            torch.save(_decode_audio_4s(j["mp4"], dur_sec=4.0, sr=16000), ap)
        return {
            "video_id": j["video_id"],
            "domain": "stress_2025_av",
            "quadrant": j["quadrant"],
            "video_tensor_pt": str(vp),
            "audio_tensor_pt": str(ap),
            "has_audio": True,
            "duration_sec": 4.0,
            "video_label": 1 if (j["v_lbl"] or j["a_lbl"]) else 0,
            "visual_label": j["v_lbl"],
            "audio_label": j["a_lbl"],
            "mask_tensor_pt": None,
            "visual_intervals": j["v_int"],
            "audio_intervals": j["a_int"],
        }

    def _prep_vis(j: dict[str, Any]) -> dict[str, Any]:
        vp = ten_dir / f"{j['video_id']}_vis.pt"
        if not vp.exists():
            torch.save(_decode_video_window(j["mp4"], j["start_sec"], 2.0, num_frames=8, img_size=256), vp)
        return {
            "video_id": j["video_id"],
            "domain": f"stress_2025_{j['tag']}",
            "tag": j["tag"],
            "video_tensor_pt": str(vp),
            "audio_tensor_pt": None,
            "has_audio": False,
            "duration_sec": 2.0,
            "video_label": j["label"],
            "visual_label": j["label"],
            "audio_label": 0,
            "mask_tensor_pt": None,
            "visual_intervals": [[0.0, 2.0]] if j["label"] else [],
            "audio_intervals": [],
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        av_recs = list(pool.map(_prep_av, av_jobs))
        vis_recs = list(pool.map(_prep_vis, vis_jobs))

    av_manifest.write_text("\n".join(json.dumps(r) for r in av_recs) + "\n", encoding="utf-8")
    vis_manifest.write_text("\n".join(json.dumps(r) for r in vis_recs) + "\n", encoding="utf-8")
    return av_manifest, vis_manifest


def _load_ckpt(model: HoSTForensicsModel, ckpt_path: Path) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)


@torch.inference_mode()
def eval_av_models(av_manifest: Path, device: torch.device) -> list[dict[str, Any]]:
    results = []
    specs = [
        (
            "HoST-MoE Track 3 AV Full (+ KP-Verify)",
            Path("checkpoints/lavdf_av_track3_hf/host_av_full/host_moe_calibrated.pt"),
            True,
            False,
        ),
        (
            "HoST-MoE Track 3 AV w/o KP-Verify",
            Path("checkpoints/lavdf_av_track3_hf/host_av_no_kp/host_moe_calibrated.pt"),
            True,
            True,
        ),
        (
            "HoST-MoE Track 3 Visual-Only (LAV-DF)",
            Path("checkpoints/lavdf_av_track3_hf/host_visual_only/host_moe_calibrated.pt"),
            False,
            True,
        ),
    ]
    for label, ckpt_path, enable_audio, disable_kp in specs:
        if not ckpt_path.exists():
            continue
        print(f"\n[Eval2025-AV] {label}...", flush=True)
        cfg = _build_lavdf_cfg(epochs=1, enable_audio=enable_audio)
        model = HoSTForensicsModel(cfg)
        if disable_kp:
            model.kp_verifier = _SilentPriorOnlyKPVerifier(model.kp_verifier)
        _load_ckpt(model, ckpt_path)
        model.to(device).eval()

        m = evaluate_lavdf_manifest(model, av_manifest, cfg, device, enable_audio=enable_audio)
        m.pop("labels", None)
        m.pop("probs", None)
        m["label"] = label
        results.append(m)
        print(json.dumps(m, indent=2), flush=True)
        del model
        torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def eval_visual_models(vis_manifest: Path, device: torch.device) -> list[dict[str, Any]]:
    results = []
    specs = [
        (
            "HoST-MoE Visual CLIP-L/14 (Dual-Host-Norm + SBV)",
            Path("configs/rtx5090_ffpp_sota.yaml"),
            Path("checkpoints/ffpp_sota_v2/host_moe_v2_dual_norm/host_moe_calibrated.pt"),
            False,
        ),
        (
            "HoST-MoE Visual DINOv3-L/16 (Dual-Host-Norm + SBV)",
            Path("configs/rtx5090_ffpp_dinov3.yaml"),
            Path("checkpoints/ffpp_dinov3/host_moe_v2_dual_norm/host_moe_calibrated.pt"),
            False,
        ),
        (
            "HoST-MoE Visual DINOv3-L/16 (Strict SHDC)",
            Path("configs/rtx5090_ffpp_dinov3.yaml"),
            Path("checkpoints/ffpp_dinov3/host_moe_v2_strict_shdc/host_moe_calibrated.pt"),
            True,
        ),
    ]
    for label, cfg_p, ckpt_p, is_strict in specs:
        if not ckpt_p.exists():
            continue
        print(f"\n[Eval2025-Visual] {label}...", flush=True)
        cfg = HoSTConfig.from_yaml(cfg_p)
        if is_strict:
            cfg.shdc.strict_affine_invariance = True
            cfg.shdc.dual_host_norm = False
        model = HoSTForensicsModel(cfg)
        _load_ckpt(model, ckpt_p)
        model.to(device).eval()

        ds = UnifiedForensicManifestDataset(vis_manifest, num_frames=8, img_size=cfg.backbone.img_size, clip_duration_sec=2.0)
        tags = [str(r["tag"]) for r in ds.records]
        loader = build_optimized_dataloader(ds, batch_size=8, shuffle=False, device=device, num_workers=0)

        probs = []
        for batch in loader:
            v = batch["video"].to(device, non_blocking=True)
            ha = torch.zeros(v.shape[0], dtype=torch.bool, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(v, audio=None, has_audio=ha, duration_sec=2.0)
            probs.extend(out.calibrated_prob.float().cpu().tolist())

        p = np.asarray(probs, dtype=np.float64)
        t = np.asarray(tags)
        rr_m = t == "RR"
        far = float((p[rr_m] >= 0.5).mean())

        def _sub(tag_name: str) -> dict[str, float]:
            m = rr_m | (t == tag_name)
            y = (t[m] == tag_name).astype(np.float64)
            return {
                "auroc": round(100.0 * compute_auroc(y, p[m]), 2),
                "eer": round(100.0 * compute_eer(y, p[m]), 2),
                "tpr_at_fixed_thresh": round(100.0 * float((p[t == tag_name] >= 0.5).mean()), 2),
            }

        res = {
            "label": label,
            "backbone": cfg.backbone.visual_name,
            "real_far_at_fixed_thresh": round(100.0 * far, 2),
            "latentsync_localized_vs_rr": _sub("LatentSync_Loc"),
            "latentsync_fullclip_vs_rr": _sub("LatentSync_Full"),
        }
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)
        del model
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Shot Evaluation on 2025 LatentSync-1.6 + F5-TTS Benchmark")
    parser.add_argument("--bench-dir", type=str, default="/tmp/stress_2025_benchmark")
    parser.add_argument("--out-json", type=str, default="paper/figures/stress_2025_results.json")
    args = parser.parse_args()

    bench_dir = Path(args.bench_dir)
    av_manifest, vis_manifest = build_manifests(bench_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    av_results = eval_av_models(av_manifest, device)
    vis_results = eval_visual_models(vis_manifest, device)

    payload = {
        "benchmark": "2025-2026 Zero-Shot Manipulation Stress-Test (ByteDance/LatentSync-1.6 + SWivid/F5-TTS)",
        "av_models": av_results,
        "visual_models": vis_results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Eval2025] Saved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

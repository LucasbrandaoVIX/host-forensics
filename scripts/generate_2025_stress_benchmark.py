#!/usr/bin/env python3
"""Generate a genuine 2025-2026 SOTA Manipulation Stress-Test Benchmark on RTX 5090.

Uses two real, open-source 2025 state-of-the-art manipulation generators on held-out
pristine LAV-DF test speakers (zero identity overlap with training):
  1. SWivid/F5-TTS (F5TTS_v1_Base, 2025 Flow-Matching Zero-Shot Voice Cloning)
  2. ByteDance/LatentSync-1.6 (2025 512px Latent Diffusion Lip-Sync)

Constructs a balanced 4-quadrant localized AV benchmark (N=25 speakers x 4 = 100 clips,
each 4.0s @ 25fps, 16kHz mono, identical H.264/AAC encoding across all quadrants):
  - RR-2025 (V=0, A=0): Pristine original camera-captured video + authentic audio
  - RF-2025 (V=0, A=1): Pristine video + localized F5-TTS voice-cloned splice [t0, t1]
  - FR-2025 (V=1, A=0): Localized LatentSync-1.6 lip-sync [t0, t1] + untouched real audio
  - FF-2025 (V=1, A=1): Localized LatentSync-1.6 lip-sync [t0, t1] driven by F5-TTS cloned audio

Run inside `/tmp/venv_gen2025`:
  PATH="/tmp/venv_gen2025/bin:$PATH" /tmp/venv_gen2025/bin/python scripts/generate_2025_stress_benchmark.py --n-speakers 25
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import wave

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _sf_torchaudio_load(filepath, *args, **kwargs):
    """Bypass broken torchcodec in torchaudio 2.11 by loading cleanly via soundfile."""
    data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), int(sr)


torchaudio.load = _sf_torchaudio_load

LATENTSYNC_ROOT = Path("/tmp/LatentSync")
LAVDF_RAW_TEST = Path("/tmp/lavdf_av_data/raw_mp4/test")
LAVDF_REPO = "HasiniSachintha/lav-df-ds"

REPLACEMENT_PHRASES = [
    "that is completely false",
    "we never agreed to that",
    "the final report is wrong",
    "they changed all the numbers",
    "nobody approved this deal",
    "this statement was fabricated",
    "we have to cancel everything",
    "the meeting never happened",
    "all of those claims are fake",
    "the results were altered",
    "she rejected the proposal",
    "he never signed that paper",
]


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-600:]}")


def _extract_audio_f32(mp4_path: Path, sr: int = 16000) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
        capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _write_wav(wav_path: Path, audio_f32: np.ndarray, sr: int = 16000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _normalize_video_4s(src_mp4: Path, dst_mp4: Path, dur: float = 4.0, fps: int = 25) -> None:
    """Normalize source real video to exact 4.0s @ 25fps H.264 + 16kHz mono AAC."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src_mp4),
        "-t", f"{dur:.3f}",
        "-r", str(fps),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", "128k",
        "-movflags", "+faststart",
        str(dst_mp4),
    ])


def _read_video_frames_rgb(mp4_path: Path, target_frames: int = 100) -> tuple[np.ndarray, int, int]:
    """Decode all frames as RGB uint8 (N, H, W, 3) and pad/trim to exact target_frames."""
    import cv2
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {mp4_path}")
    h, w, _ = frames[0].shape
    while len(frames) < target_frames:
        frames.append(frames[-1].copy())
    frames = frames[:target_frames]
    return np.stack(frames, axis=0), h, w


def _encode_frames_and_audio(frames_rgb: np.ndarray, audio_f32: np.ndarray, out_mp4: Path, fps: int = 25, sr: int = 16000) -> None:
    """Encode RGB frames + 16kHz mono audio with identical H.264/AAC params across all quadrants."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    _, h, w, _ = frames_rgb.shape
    wav_tmp = out_mp4.with_suffix(".tmp_mux.wav")
    try:
        _write_wav(wav_tmp, audio_f32, sr=sr)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "pipe:0",
            "-i", str(wav_tmp),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-ac", "1", "-ar", str(sr), "-b:a", "128k",
            "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.run(cmd, input=frames_rgb.tobytes(), capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed: {proc.stderr.decode(errors='ignore')[-500:]}")
    finally:
        if wav_tmp.exists():
            wav_tmp.unlink()


def _splice_audio_crossfade(
    orig_wav: np.ndarray,
    clone_wav: np.ndarray,
    t0_sec: float,
    sr: int = 16000,
    fade_ms: float = 30.0,
) -> tuple[np.ndarray, float, float]:
    """RMS-match and cosine-crossfade clone_wav into orig_wav at t0_sec."""
    total_n = len(orig_wav)
    # Trim leading/trailing silence from synthesized clip
    nz = np.where(np.abs(clone_wav) > 0.015)[0]
    if len(nz) > int(0.4 * sr):
        pad = int(0.04 * sr)
        clone_wav = clone_wav[max(0, nz[0] - pad): min(len(clone_wav), nz[-1] + pad)]

    # Clamp splice duration to [0.9s, 1.65s] for realistic sparse manipulation
    max_len = int(1.65 * sr)
    min_len = int(0.85 * sr)
    if len(clone_wav) > max_len:
        clone_wav = clone_wav[:max_len]
    if len(clone_wav) < min_len:
        # Repeat tail gently or pad slightly if unusually short
        clone_wav = np.pad(clone_wav, (0, min_len - len(clone_wav)))

    start_idx = int(round(t0_sec * sr))
    end_idx = min(total_n - int(0.25 * sr), start_idx + len(clone_wav))
    if end_idx - start_idx < int(0.6 * sr):
        start_idx = max(int(0.4 * sr), total_n - int(0.25 * sr) - len(clone_wav))
        end_idx = min(total_n - int(0.25 * sr), start_idx + len(clone_wav))
    seg_len = end_idx - start_idx
    seg = clone_wav[:seg_len].astype(np.float32).copy()

    # Match RMS loudness to local original speech segment
    orig_rms = float(np.sqrt(np.mean(orig_wav[start_idx:end_idx] ** 2) + 1e-8))
    global_rms = float(np.sqrt(np.mean(orig_wav ** 2) + 1e-8))
    target_rms = max(orig_rms, global_rms * 0.75, 0.03)
    seg_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-8))
    seg = np.clip(seg * (target_rms / seg_rms), -0.95, 0.95)

    out = orig_wav.copy()
    fade_n = min(int(round(fade_ms * 1e-3 * sr)), seg_len // 4)
    if fade_n > 8:
        t = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(t))
        fade_out = 1.0 - fade_in
        out[start_idx:start_idx + fade_n] = out[start_idx:start_idx + fade_n] * fade_out + seg[:fade_n] * fade_in
        out[start_idx + fade_n:end_idx - fade_n] = seg[fade_n:seg_len - fade_n]
        out[end_idx - fade_n:end_idx] = out[end_idx - fade_n:end_idx] * fade_in + seg[seg_len - fade_n:] * fade_out
    else:
        out[start_idx:end_idx] = seg

    return np.clip(out, -0.98, 0.98), round(start_idx / sr, 3), round(end_idx / sr, 3)


def _select_candidate_rr_videos(n_pool: int = 80) -> list[Path]:
    from huggingface_hub import hf_hub_download
    meta_path = hf_hub_download(LAVDF_REPO, "metadata.min.json", repo_type="dataset")
    meta = {x["file"]: x for x in json.loads(Path(meta_path).read_text(encoding="utf-8"))}
    local = sorted(LAVDF_RAW_TEST.glob("*.mp4"))
    cands = []
    for p in local:
        m = meta.get(f"test/{p.name}")
        if m and (not m["modify_video"]) and (not m["modify_audio"]) and float(m["duration"]) >= 4.4:
            cands.append(p)
    rng = random.Random(2025)
    rng.shuffle(cands)
    return cands[:n_pool]


def _load_latentsync_pipeline(enable_deepcache: bool = True):
    sys.path.insert(0, str(LATENTSYNC_ROOT))
    from omegaconf import OmegaConf
    from diffusers import AutoencoderKL, DDIMScheduler
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature
    from DeepCache import DeepCacheSDHelper

    prev_cwd = os.getcwd()
    os.chdir(str(LATENTSYNC_ROOT))
    try:
        config = OmegaConf.load("configs/unet/stage2_512.yaml")
        dtype = torch.float16
        scheduler = DDIMScheduler.from_pretrained("configs")
        whisper_model_path = (
            "checkpoints/whisper/small.pt"
            if config.model.cross_attention_dim == 768
            else "checkpoints/whisper/tiny.pt"
        )
        audio_encoder = Audio2Feature(
            model_path=whisper_model_path,
            device="cuda",
            num_frames=config.data.num_frames,
            audio_feat_length=config.data.audio_feat_length,
        )
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
        vae.config.scaling_factor = 0.18215
        vae.config.shift_factor = 0

        unet, _ = UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(config.model),
            "checkpoints/latentsync_unet.pt",
            device="cpu",
        )
        unet = unet.to(dtype=dtype)

        pipe = LipsyncPipeline(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        ).to("cuda")

        if enable_deepcache:
            helper = DeepCacheSDHelper(pipe=pipe)
            helper.set_params(cache_interval=3, cache_branch_id=0)
            helper.enable()
        return pipe, config
    finally:
        os.chdir(prev_cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2025 LatentSync-1.6 + F5-TTS Stress-Test Benchmark")
    parser.add_argument("--out-dir", type=str, default="/tmp/stress_2025_benchmark")
    parser.add_argument("--n-speakers", type=int, default=25)
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_mp4"
    work_dir = out_dir / f"work_s{args.shard_idx}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_json = (
        out_dir / f"benchmark_2025_meta_shard{args.shard_idx}.json"
        if args.num_shards > 1
        else out_dir / "benchmark_2025_meta.json"
    )

    all_candidates = _select_candidate_rr_videos(n_pool=max(120, args.n_speakers * args.num_shards * 4))
    candidates = all_candidates[args.shard_idx :: args.num_shards]
    print(f"[Gen2025 shard {args.shard_idx}/{args.num_shards}] Found {len(candidates)} held-out LAV-DF test RR candidates >= 4.4s", flush=True)

    # ---- STAGE 1: F5-TTS (2025 Flow-Matching Zero-Shot Voice Cloning) ----
    print("[Gen2025] Loading SWivid/F5-TTS (F5TTS_v1_Base) on CUDA...", flush=True)
    from f5_tts.api import F5TTS
    f5 = F5TTS(model="F5TTS_v1_Base", device="cuda")

    rng = random.Random(202505 + args.shard_idx * 97)
    prepared: list[dict[str, Any]] = []
    target_pool = args.n_speakers + (1 if args.n_speakers <= 2 else 6)  # extra buffer in case LatentSync rejects a profile face

    for cand in candidates:
        if len(prepared) >= target_pool:
            break
        idx = len(prepared)
        src_id = cand.stem
        norm_rr = work_dir / f"norm_rr_{idx:02d}_{src_id}.mp4"
        ref_wav = work_dir / f"ref_{idx:02d}.wav"
        clone_wav_p = work_dir / f"f5_raw_{idx:02d}.wav"
        spliced_wav_p = work_dir / f"rf_audio_{idx:02d}.wav"

        try:
            _normalize_video_4s(cand, norm_rr, dur=4.0, fps=25)
            orig_audio = _extract_audio_f32(norm_rr, sr=16000)
            if len(orig_audio) < 60000:
                continue
            orig_audio = orig_audio[:64000]
            if len(orig_audio) < 64000:
                orig_audio = np.pad(orig_audio, (0, 64000 - len(orig_audio)))
            # Ensure real speech energy (skip silent clips)
            if float(np.sqrt(np.mean(orig_audio ** 2))) < 0.015:
                continue

            # Save 2.6s speaker reference clip for F5-TTS zero-shot voice cloning
            _write_wav(ref_wav, orig_audio[: int(2.6 * 16000)], sr=16000)
            phrase = REPLACEMENT_PHRASES[idx % len(REPLACEMENT_PHRASES)]

            wav_out, sr_out, _ = f5.infer(
                ref_file=str(ref_wav),
                ref_text="",
                gen_text=phrase,
                file_wave=str(clone_wav_p),
                seed=2025 + idx,
            )
            # Resample to 16kHz mono via ffmpeg for exact precision
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(clone_wav_p), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                capture_output=True, check=True,
            )
            clone_16k = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            if len(clone_16k) < int(0.5 * 16000):
                continue

            t0_sec = round(rng.uniform(1.05, 1.85), 3)
            rf_audio, t0_real, t1_real = _splice_audio_crossfade(orig_audio, clone_16k, t0_sec=t0_sec, sr=16000)
            _write_wav(spliced_wav_p, rf_audio, sr=16000)

            prepared.append({
                "pool_idx": idx,
                "src_id": src_id,
                "src_mp4": str(cand),
                "norm_rr": str(norm_rr),
                "spliced_wav": str(spliced_wav_p),
                "phrase": phrase,
                "t0": t0_real,
                "t1": t1_real,
            })
            print(f"  [F5-TTS {len(prepared):02d}/{target_pool}] {src_id}: spliced '{phrase}' at [{t0_real:.2f}s, {t1_real:.2f}s]", flush=True)
        except Exception as exc:
            print(f"  [F5-TTS skip {src_id}] {exc}", flush=True)

    # Free F5-TTS VRAM cleanly before loading LatentSync-1.6 (4.8GB UNet)
    del f5
    torch.cuda.empty_cache()
    print(f"[Gen2025] Stage 1 (F5-TTS) finished {len(prepared)} speakers in {time.time() - t_start:.1f}s", flush=True)

    # ---- STAGE 2: ByteDance/LatentSync-1.6 (2025 Latent-Diffusion Lip-Sync) ----
    print("[Gen2025] Loading ByteDance/LatentSync-1.6 (stage2_512 + DeepCache) on CUDA...", flush=True)
    pipe, ls_cfg = _load_latentsync_pipeline(enable_deepcache=True)

    completed_speakers: list[dict[str, Any]] = []
    ls_temp = work_dir / "ls_temp"
    ls_temp.mkdir(parents=True, exist_ok=True)
    prev_cwd = os.getcwd()
    os.chdir(str(LATENTSYNC_ROOT))
    try:
        for item in prepared:
            if len(completed_speakers) >= args.n_speakers:
                break
            spk_idx = args.shard_idx * 100 + len(completed_speakers)
            src_id = item["src_id"]
            t_clip = time.time()
            ls_full_mp4 = work_dir / f"ls_full_{spk_idx:02d}_{src_id}.mp4"
            try:
                with torch.inference_mode():
                    pipe(
                        video_path=item["norm_rr"],
                        audio_path=item["spliced_wav"],
                        video_out_path=str(ls_full_mp4),
                        num_frames=ls_cfg.data.num_frames,
                        num_inference_steps=args.inference_steps,
                        guidance_scale=args.guidance_scale,
                        weight_dtype=torch.float16,
                        width=ls_cfg.data.resolution,
                        height=ls_cfg.data.resolution,
                        mask_image_path=ls_cfg.data.mask_image_path,
                        temp_dir=str(ls_temp),
                    )
                if not ls_full_mp4.exists() or ls_full_mp4.stat().st_size < 10_000:
                    raise RuntimeError("LatentSync produced empty output")

                # Decode RR frames and LatentSync frames (exact 100 frames @ 25fps)
                rr_frames, h, w = _read_video_frames_rgb(Path(item["norm_rr"]), target_frames=100)
                ls_frames, lh, lw = _read_video_frames_rgb(ls_full_mp4, target_frames=100)
                if (lh, lw) != (h, w):
                    import cv2
                    ls_frames = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) for f in ls_frames], axis=0)

                # Decode exact 4.0s original audio & F5-TTS spliced audio
                orig_audio = _extract_audio_f32(Path(item["norm_rr"]), sr=16000)[:64000]
                if len(orig_audio) < 64000:
                    orig_audio = np.pad(orig_audio, (0, 64000 - len(orig_audio)))
                rf_audio, _ = sf.read(item["spliced_wav"], dtype="float32")
                rf_audio = rf_audio[:64000]
                if len(rf_audio) < 64000:
                    rf_audio = np.pad(rf_audio, (0, 64000 - len(rf_audio)))

                # Build localized LatentSync-1.6 video frames: pristine outside [t0, t1], LatentSync inside [t0, t1]
                # with 2-frame smooth alpha blend at boundaries so no hard frame jump occurs
                f0 = max(0, min(95, int(round(item["t0"] * 25.0))))
                f1 = max(f0 + 5, min(100, int(round(item["t1"] * 25.0))))
                loc_frames = rr_frames.copy()
                loc_frames[f0:f1] = ls_frames[f0:f1]
                # 2-frame feather at boundaries
                if f0 > 0:
                    loc_frames[f0] = (0.5 * rr_frames[f0].astype(np.float32) + 0.5 * ls_frames[f0].astype(np.float32)).round().astype(np.uint8)
                if f1 < 100:
                    loc_frames[f1 - 1] = (0.5 * rr_frames[f1 - 1].astype(np.float32) + 0.5 * ls_frames[f1 - 1].astype(np.float32)).round().astype(np.uint8)

                # Encode all 4 quadrants + full-clip LatentSync through IDENTICAL H.264/AAC pipeline
                rr_out = raw_dir / f"s25_{spk_idx:02d}_{src_id}_RR.mp4"
                rf_out = raw_dir / f"s25_{spk_idx:02d}_{src_id}_RF.mp4"
                fr_out = raw_dir / f"s25_{spk_idx:02d}_{src_id}_FR.mp4"
                ff_out = raw_dir / f"s25_{spk_idx:02d}_{src_id}_FF.mp4"
                ff_full_out = raw_dir / f"s25_{spk_idx:02d}_{src_id}_FF_full.mp4"

                _encode_frames_and_audio(rr_frames, orig_audio, rr_out, fps=25, sr=16000)
                _encode_frames_and_audio(rr_frames, rf_audio, rf_out, fps=25, sr=16000)
                _encode_frames_and_audio(loc_frames, orig_audio, fr_out, fps=25, sr=16000)
                _encode_frames_and_audio(loc_frames, rf_audio, ff_out, fps=25, sr=16000)
                _encode_frames_and_audio(ls_frames, rf_audio, ff_full_out, fps=25, sr=16000)

                completed_speakers.append({
                    "speaker_idx": spk_idx,
                    "src_id": src_id,
                    "phrase": item["phrase"],
                    "interval": [item["t0"], item["t1"]],
                    "RR": str(rr_out),
                    "RF": str(rf_out),
                    "FR": str(fr_out),
                    "FF": str(ff_out),
                    "FF_full": str(ff_full_out),
                })
                print(
                    f"  [LatentSync-1.6 {len(completed_speakers):02d}/{args.n_speakers}] {src_id} "
                    f"[{item['t0']:.2f}s-{item['t1']:.2f}s] done in {time.time() - t_clip:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [LatentSync-1.6 skip {src_id}] {exc}", flush=True)
    finally:
        os.chdir(prev_cwd)

    meta_json.write_text(
        json.dumps(
            {
                "benchmark": "2025-2026 SOTA Manipulation Stress-Test (ByteDance/LatentSync-1.6 + SWivid/F5-TTS)",
                "generators": {
                    "audio": "SWivid/F5-TTS (F5TTS_v1_Base, Flow-Matching Zero-Shot Voice Cloning)",
                    "visual": "ByteDance/LatentSync-1.6 (512px Latent-Diffusion Lip-Sync, DDIM 20 steps + DeepCache)",
                },
                "n_speakers": len(completed_speakers),
                "total_clips": len(completed_speakers) * 4,
                "elapsed_sec": round(time.time() - t_start, 1),
                "speakers": completed_speakers,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Gen2025] COMPLETE: {len(completed_speakers)} speakers ({len(completed_speakers)*4} clips) saved to {meta_json} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

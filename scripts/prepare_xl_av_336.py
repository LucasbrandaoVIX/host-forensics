#!/usr/bin/env python3
"""Prepare Full-Budget Native 336x336 (16-frame, 4.0s) Track 3 AV-XL Corpus.

100% ZERO-LEAKAGE: Uses ONLY official `LAV-DF` train shards (`train_0000..train_0003`)
and `dev_0000` for training/val. Never touches `test` speakers or 2025 generators!

Two stages:
  Stage 1 (`--stage decode`, run with `.venv/bin/python`):
    - Extracts & decodes 6,000 official LAV-DF train clips (1,500 per quadrant across all 4 shards)
      at native 336x336 (16 frames, 4.0s) + 16kHz audio
    - Extracts & decodes 400 official LAV-DF dev clips + 800 HQ test + 800 Degraded test at 336x336
    - Decodes Stress-Test 2025 AV (100 clips) at native 336x336 directly from raw 512px mp4s
  Stage 2 (`--stage vae`, run with `/tmp/venv_gen2025/bin/python`):
    - Generates 2,000 Multi-VAE Diff-SBV + Prosody-Disrupted Vocos-SBV clips (500 per quadrant)
      from LAV-DF train RR speakers + 200 dev clips from LAV-DF dev RR:
      * FR-MultiVAE: 512px SD-1.5/SDXL VAE mouth splice on [t0, t1] + lip-motion jitter
      * RF-ProsodyVocos: Audio slice from a DIFFERENT timestamp of the SAME speaker (or
        time-stretched 0.84x/1.18x) passed through Vocos 24kHz mel-vocoder + RMS-matched
        30ms cross-fade splice into [t0, t1] -> triggers BOTH WavLM vocoder detection AND KP-Verify!
      * FF-DiffProsodyVocos: Joint Multi-VAE mouth + Prosody-Vocos splice on [t0, t1]
      * RR-Clean: Clean flipped pristine LAV-DF train RR
    - Final balanced manifests:
      * `train_xl_av_336.jsonl`: 8,000 clips (2,000 RR / 2,000 FR / 2,000 RF / 2,000 FF)
      * `val_xl_av_336.jsonl`: 600 clips (150 per quadrant)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

ROOT_OUT = Path("/tmp/host_xl_av_336")
LAVDF_REPO = "HasiniSachintha/lav-df-ds"
IMG_SIZE = 336
NUM_FRAMES = 16
DUR_SEC = 4.0


def _resolve_ffmpeg() -> str:
    for cand in ("/home/lucasbrandao/host-forensics/.venv/bin/ffmpeg", "/tmp/venv_gen2025/bin/ffmpeg", shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return str(cand)
    return "ffmpeg"


def _decode_av_336(
    v_mp4_path: str,
    a_mp4_path: str | None = None,
    start_sec: float = 0.0,
    dur: float = DUR_SEC,
    n_frames: int = NUM_FRAMES,
    sz: int = IMG_SIZE,
    degraded: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if a_mp4_path is None:
        a_mp4_path = v_mp4_path
    ffmpeg = _resolve_ffmpeg()
    fps = float(n_frames) / dur
    if degraded:
        vf = (
            f"fps={fps:.4f},"
            f"scale={sz}:{sz}:force_original_aspect_ratio=increase:flags=bicubic,"
            f"crop={sz}:{sz},scale=192:192:flags=bilinear,scale={sz}:{sz}:flags=bilinear,"
            f"gblur=sigma=0.8"
        )
        af = "lowpass=f=3600,aresample=16000"
    else:
        vf = f"fps={fps:.4f},scale={sz}:{sz}:force_original_aspect_ratio=increase:flags=bicubic,crop={sz}:{sz}"
        af = "aresample=16000"

    vcmd = [ffmpeg, "-v", "error"]
    if start_sec > 0.01:
        vcmd.extend(["-ss", f"{start_sec:.3f}"])
    vcmd.extend(["-t", f"{dur + 0.25:.3f}", "-i", v_mp4_path, "-vf", vf, "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    vp = subprocess.run(vcmd, capture_output=True, check=False)
    fb = sz * sz * 3
    nd = len(vp.stdout) // fb
    if nd == 0:
        arr = np.zeros((n_frames, sz, sz, 3), dtype=np.uint8)
    else:
        arr = np.frombuffer(vp.stdout[: nd * fb], dtype=np.uint8).copy().reshape(nd, sz, sz, 3)
        if nd < n_frames:
            arr = np.concatenate([arr, np.repeat(arr[-1:], n_frames - nd, axis=0)], axis=0)
        arr = arr[:n_frames]
    v_t = ((torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0) - IMAGENET_MEAN) / IMAGENET_STD

    acmd = [ffmpeg, "-v", "error"]
    if start_sec > 0.01:
        acmd.extend(["-ss", f"{start_sec:.3f}"])
    acmd.extend(["-t", f"{dur:.3f}", "-i", a_mp4_path, "-vn", "-ac", "1", "-af", af, "-ar", "16000", "-f", "f32le", "pipe:1"])
    ap = subprocess.run(acmd, capture_output=True, check=False)
    ns = len(ap.stdout) // 4
    wav = torch.from_numpy(np.frombuffer(ap.stdout[: ns * 4], dtype=np.float32).copy()) if ns > 0 else torch.zeros(64000, dtype=torch.float32)
    if wav.numel() < 64000:
        wav = F.pad(wav, (0, 64000 - wav.numel()))
    else:
        wav = wav[:64000]
    if degraded:
        g = torch.Generator().manual_seed(abs(hash(a_mp4_path)) % (2**31 - 1))
        rms = wav.pow(2).mean().sqrt().clamp(min=1e-4)
        wav = (wav + torch.randn(wav.shape, generator=g) * (rms * 0.08)).clamp(-1.0, 1.0)
    return v_t.to(torch.float16), wav.to(torch.float32)


def _select_window(duration: float, fake_periods: list[list[float]], win_dur: float, rng: random.Random) -> tuple[float, list[list[float]]]:
    max_start = max(0.0, float(duration) - win_dur)
    if not fake_periods:
        return round(rng.uniform(0.0, max_start) if max_start > 0.1 else 0.0, 3), []
    fs, fe = float(fake_periods[0][0]), float(fake_periods[0][1])
    mid = 0.5 * (fs + fe)
    ideal = mid - 0.5 * win_dur + rng.uniform(-0.85, 0.85)
    lo = max(0.0, min(max_start, fe - win_dur + 0.25))
    hi = max(lo, min(max_start, max(0.0, fs - 0.25)))
    start = min(max(ideal, lo), hi)
    shifted = []
    for s, e in fake_periods:
        ns, ne = max(0.0, float(s) - start), min(win_dur, float(e) - start)
        if ne - ns >= 0.08:
            shifted.append([round(ns, 3), round(ne, 3)])
    if not shifted:
        start = min(max(0.0, mid - 0.5 * win_dur), max_start)
        ns, ne = max(0.0, fs - start), min(win_dur, fe - start)
        if ne - ns >= 0.05:
            shifted.append([round(ns, 3), round(ne, 3)])
    return round(start, 3), shifted


def stage_decode() -> None:
    t0 = time.time()
    from huggingface_hub import hf_hub_download

    man_dir = ROOT_OUT / "manifests"
    ten_dir = ROOT_OUT / "tensors_336"
    raw_dir = Path("/tmp/lavdf_xl_raw")
    for d in (man_dir, ten_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    sentinel = man_dir / "_DECODE_AV_336_DONE.json"
    if sentinel.exists():
        print(f"[AV-XL-336] Stage 1 already complete: {sentinel}", flush=True)
        return

    meta_path = hf_hub_download(LAVDF_REPO, "metadata.min.json", repo_type="dataset")
    meta_map = {m["file"]: m for m in json.loads(Path(meta_path).read_text())}

    def _collect_split(split_name: str, shard_rels: list[str], n_per_quad: int, seed: int) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        name_to_shard: dict[str, str] = {}
        for sh in shard_rels:
            tp = hf_hub_download(LAVDF_REPO, sh, repo_type="dataset")
            with tarfile.open(tp, "r") as tf:
                for mem in tf.getmembers():
                    if mem.isfile() and mem.name.endswith(".mp4"):
                        name_to_shard[mem.name] = sh

        all_names = sorted(name_to_shard.keys())
        rr_pool = [n for n in all_names if n in meta_map and float(meta_map[n]["duration"]) >= 2.8 and not meta_map[n]["modify_video"] and not meta_map[n]["modify_audio"]]
        fr_pool = [n for n in all_names if n in meta_map and float(meta_map[n]["duration"]) >= 2.8 and meta_map[n]["modify_video"] and not meta_map[n]["modify_audio"] and meta_map[n]["fake_periods"]]
        ff_pool_all = [n for n in all_names if n in meta_map and float(meta_map[n]["duration"]) >= 2.8 and meta_map[n]["modify_video"] and meta_map[n]["modify_audio"] and meta_map[n]["fake_periods"]]
        ff_with_twin = [n for n in ff_pool_all if meta_map[n].get("original") in name_to_shard]

        rng.shuffle(rr_pool)
        rng.shuffle(fr_pool)
        rng.shuffle(ff_with_twin)
        rng.shuffle(ff_pool_all)

        # Strictly disjoint selection across quadrants (official LAV-DF paired RF protocol!)
        rf_src = ff_with_twin[:n_per_quad]
        rf_src_set = set(rf_src)
        rf_orig_set = {meta_map[n]["original"] for n in rf_src}

        ff_sel = [n for n in ff_pool_all if n not in rf_src_set][:n_per_quad]
        fr_sel = fr_pool[:n_per_quad]
        rr_sel = [n for n in rr_pool if n not in rf_orig_set][:n_per_quad]
        if len(rr_sel) < n_per_quad:
            rr_sel.extend([n for n in rr_pool if n not in set(rr_sel)][: n_per_quad - len(rr_sel)])

        print(f"  [AV-XL-336] {split_name}: RR={len(rr_sel)}, FR={len(fr_sel)}, RF={len(rf_src)}, FF={len(ff_sel)}", flush=True)
        needed_by_shard: dict[str, set[str]] = {}
        jobs: list[dict[str, Any]] = []

        def _add(quad: str, v_rel: str, a_rel: str, idx: int) -> None:
            needed_by_shard.setdefault(name_to_shard[v_rel], set()).add(v_rel)
            needed_by_shard.setdefault(name_to_shard[a_rel], set()).add(a_rel)
            m = meta_map[a_rel]
            start_s, shifted = _select_window(float(m["duration"]), m["fake_periods"], DUR_SEC, rng)
            jobs.append({
                "video_id": f"{split_name}_{quad}_{idx:04d}",
                "quadrant": quad,
                "v_mp4": str(raw_dir / v_rel),
                "a_mp4": str(raw_dir / a_rel),
                "start_sec": start_s,
                "v_iv": shifted if quad in ("FR", "FF") else [],
                "a_iv": shifted if quad in ("RF", "FF") else [],
            })

        for idx, n in enumerate(rr_sel):
            _add("RR", n, n, idx)
        for idx, n in enumerate(fr_sel):
            _add("FR", n, n, idx)
        for idx, n in enumerate(rf_src):
            _add("RF", meta_map[n]["original"], n, idx)
        for idx, n in enumerate(ff_sel):
            _add("FF", n, n, idx)

        # Extract missing mp4s from tar shards
        for sh, want in needed_by_shard.items():
            missing = {w for w in want if not (raw_dir / w).exists()}
            if not missing:
                continue
            tp = hf_hub_download(LAVDF_REPO, sh, repo_type="dataset")
            with tarfile.open(tp, "r") as tf:
                for mem in tf.getmembers():
                    if mem.name in missing:
                        dst = raw_dir / mem.name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(mem) as sf:
                            if sf is not None:
                                dst.write_bytes(sf.read())
        return jobs

    print("[AV-XL-336] Stage 1A: Collecting 6,000 train + 400 dev + 800 test LAV-DF clips...", flush=True)
    tr_jobs = _collect_split("tr", [f"tar_shards/train/train_000{i}.tar" for i in range(4)], n_per_quad=1500, seed=101)
    va_jobs = _collect_split("va", ["tar_shards/dev/dev_0000.tar"], n_per_quad=100, seed=202)
    te_jobs = _collect_split("te", ["tar_shards/test/test_0000.tar"], n_per_quad=200, seed=303)

    def _run_jobs(jobs: list[dict[str, Any]], tag: str, degraded: bool) -> list[dict[str, Any]]:
        def _one(j: dict[str, Any]) -> dict[str, Any]:
            vid_id = f"{j['video_id']}_{tag}"
            vp = ten_dir / f"{vid_id}_v.pt"
            ap = ten_dir / f"{vid_id}_a.pt"
            if not (vp.exists() and ap.exists()):
                vt, at = _decode_av_336(j["v_mp4"], j["a_mp4"], start_sec=j["start_sec"], degraded=degraded)
                torch.save(vt, vp)
                torch.save(at, ap)
            q = j["quadrant"]
            return {
                "video_id": vid_id,
                "domain": f"lavdf_{tag}",
                "quadrant": q,
                "video_tensor_pt": str(vp),
                "audio_tensor_pt": str(ap),
                "has_audio": True,
                "duration_sec": DUR_SEC,
                "video_label": 0 if q == "RR" else 1,
                "visual_label": 1 if q in ("FR", "FF") else 0,
                "audio_label": 1 if q in ("RF", "FF") else 0,
                "mask_tensor_pt": None,
                "visual_intervals": j["v_iv"],
                "audio_intervals": j["a_iv"],
            }

        with ThreadPoolExecutor(max_workers=12) as pool:
            return list(pool.map(_one, jobs))

    print("[AV-XL-336] Stage 1B: Decoding 6,000 train clips at native 336x336 (16f)...", flush=True)
    tr_recs = _run_jobs(tr_jobs, "hq", degraded=False)
    print(f"[AV-XL-336] Train decoded ({len(tr_recs)}) in {time.time() - t0:.1f}s", flush=True)
    va_recs = _run_jobs(va_jobs, "hq", degraded=False)
    te_hq_recs = _run_jobs(te_jobs, "hq", degraded=False)
    te_deg_recs = _run_jobs(te_jobs, "deg", degraded=True)

    (man_dir / "_lav_train_base_336.jsonl").write_text("\n".join(json.dumps(r) for r in tr_recs) + "\n", encoding="utf-8")
    (man_dir / "_lav_val_base_336.jsonl").write_text("\n".join(json.dumps(r) for r in va_recs) + "\n", encoding="utf-8")
    (man_dir / "test_lavdf_hq_336.jsonl").write_text("\n".join(json.dumps(r) for r in te_hq_recs) + "\n", encoding="utf-8")
    (man_dir / "test_lavdf_deg_336.jsonl").write_text("\n".join(json.dumps(r) for r in te_deg_recs) + "\n", encoding="utf-8")

    # Decode Stress-Test 2025 AV (100 clips) at native 336x336 directly from raw 512px mp4s
    s25_meta = json.loads(Path("/tmp/stress_2025_benchmark/benchmark_2025_meta.json").read_text())
    s25_recs = []
    for sp in s25_meta["speakers"]:
        idx, sid = sp["speaker_idx"], sp["src_id"]
        iv = [sp["interval"]]
        for quad, vl, al, vi, ai in [
            ("RR", 0, 0, [], []),
            ("RF", 0, 1, [], iv),
            ("FR", 1, 0, iv, []),
            ("FF", 1, 1, iv, iv),
        ]:
            vid_id = f"s25_336_{idx:02d}_{sid}_{quad}"
            vp = ten_dir / f"{vid_id}_v.pt"
            ap = ten_dir / f"{vid_id}_a.pt"
            if not (vp.exists() and ap.exists()):
                vt, at = _decode_av_336(sp[quad], start_sec=0.0, degraded=False)
                torch.save(vt, vp)
                torch.save(at, ap)
            s25_recs.append({
                "video_id": vid_id,
                "domain": "stress_2025_av_336",
                "quadrant": quad,
                "video_tensor_pt": str(vp),
                "audio_tensor_pt": str(ap),
                "has_audio": True,
                "duration_sec": DUR_SEC,
                "video_label": 1 if (vl or al) else 0,
                "visual_label": vl,
                "audio_label": al,
                "mask_tensor_pt": None,
                "visual_intervals": vi,
                "audio_intervals": ai,
            })
    (man_dir / "test_stress25_av_336.jsonl").write_text("\n".join(json.dumps(r) for r in s25_recs) + "\n", encoding="utf-8")
    sentinel.write_text(json.dumps({"train_base": len(tr_recs), "val_base": len(va_recs), "elapsed_sec": round(time.time() - t0, 1)}, indent=2))
    print(f"[AV-XL-336] Stage 1 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


def _norm_to_01(x: torch.Tensor) -> torch.Tensor:
    return (x * IMAGENET_STD.to(x.device, dtype=x.dtype) + IMAGENET_MEAN.to(x.device, dtype=x.dtype)).clamp(0.0, 1.0)


def _zero1_to_norm(x: torch.Tensor) -> torch.Tensor:
    return (x - IMAGENET_MEAN.to(x.device, dtype=x.dtype)) / IMAGENET_STD.to(x.device, dtype=x.dtype)


def _feathered_oval(h: int, w: int, cy: float, cx: float, ry: float, rx: float, feather: float, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(0.0, 1.0, h, device=device).view(h, 1)
    xs = torch.linspace(0.0, 1.0, w, device=device).view(1, w)
    dist = torch.sqrt(((ys - cy) / max(ry, 1e-3)) ** 2 + ((xs - cx) / max(rx, 1e-3)) ** 2)
    soft = torch.clamp((1.0 + feather - dist) / max(2.0 * feather, 1e-3), 0.0, 1.0)
    return (soft * soft * (3.0 - 2.0 * soft)).view(1, 1, h, w)


@torch.inference_mode()
def _vae_mouth_segment(vae: Any, vt_seg: torch.Tensor, rng: random.Random, device: torch.device) -> torch.Tensor:
    t_len, _, h, w = vt_seg.shape
    x01 = _norm_to_01(vt_seg.to(device=device, dtype=torch.float32))
    vae_res = 512 if rng.random() < 0.7 else 384
    x_in = F.interpolate(x01, size=(vae_res, vae_res), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    x_in = (x_in * 2.0 - 1.0).to(torch.float16)
    g = torch.Generator(device=device).manual_seed(rng.randint(1, 2**30 - 1))
    z = vae.encode(x_in).latent_dist.mean
    shared = torch.randn((1, z.shape[1], z.shape[2], z.shape[3]), generator=g, device=device, dtype=z.dtype)
    feps = torch.randn(z.shape, generator=g, device=device, dtype=z.dtype)
    sigma_z = rng.uniform(0.03, 0.14)
    dec = vae.decode(z + sigma_z * (0.65 * shared + 0.35 * feps)).sample
    rec = F.interpolate(((dec.float() + 1.0) * 0.5).clamp(0.0, 1.0), size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    # Lip/jaw micro-motion warp simulating neural lip-sync velocity discrepancy
    warp_px = rng.uniform(1.0, 2.8)
    gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, h, device=device), torch.linspace(-1.0, 1.0, w, device=device), indexing="ij")
    warped = []
    for ti in range(t_len):
        dx = (2.0 * rng.uniform(-warp_px, warp_px)) / w
        dy = (2.0 * rng.uniform(-warp_px, warp_px)) / h
        grid = torch.stack([gx + dx, gy + dy], dim=-1).unsqueeze(0)
        warped.append(F.grid_sample(rec[ti : ti + 1], grid, mode="bilinear", padding_mode="border", align_corners=False))
    rec = torch.cat(warped, dim=0)

    soft = _feathered_oval(h, w, rng.uniform(0.54, 0.67), rng.uniform(0.46, 0.54), rng.uniform(0.12, 0.19), rng.uniform(0.14, 0.22), rng.uniform(0.12, 0.24), device)
    blended = x01 * (1.0 - soft) + rec * soft
    return _zero1_to_norm(blended).to(torch.float16).cpu()


@torch.inference_mode()
def _prosody_vocos_splice(vocos: Any, wav_16k: torch.Tensor, t0: float, t1: float, rng: random.Random, device: torch.device, sr: int = 16000) -> torch.Tensor:
    """Prosody-Disrupted Vocos-SBV: splice a DIFFERENT timestamp of the SAME speaker through Vocos 24kHz!

    Preserves exact speaker timbre (zero-shot voice clone physics) while introducing BOTH:
      1. Authentic neural mel-vocoder (Vocos) spectral reconstruction artifacts, AND
      2. Real lip-prosody timing discrepancy inside [t0, t1] so KP-Verify stays razor-sharp!
    """
    w = wav_16k.float().clone()
    total_n = w.numel()
    s0 = max(0, min(total_n - 1600, int(round(t0 * sr))))
    s1 = max(s0 + 1600, min(total_n, int(round(t1 * sr))))
    seg_len = s1 - s0

    # Pick a donor speech slice from a DIFFERENT part of the SAME speaker's 4.0s clip (same voice, wrong words/prosody!)
    if s0 >= seg_len + int(0.15 * sr):
        d0 = rng.randint(0, s0 - seg_len - int(0.1 * sr))
        donor = w[d0 : d0 + seg_len].clone()
    elif (total_n - s1) >= seg_len + int(0.15 * sr):
        d0 = rng.randint(s1 + int(0.1 * sr), total_n - seg_len)
        donor = w[d0 : d0 + seg_len].clone()
    else:
        # Roll donor by at least 0.65s so prosody & syllables shift relative to lip kinematics
        shift = rng.choice([-1, 1]) * int(rng.uniform(0.65, 1.4) * sr)
        donor = torch.roll(w, shifts=shift)[s0:s1].clone()

    # Pass donor through Vocos 24kHz mel encoder -> mild flow-matching mel smoothing/time-stretch -> Vocos decoder
    seg_24k = torchaudio.functional.resample(donor.unsqueeze(0).to(device), orig_freq=16000, new_freq=24000)
    feats = vocos.feature_extractor(seg_24k)
    # Mild temporal speed/prosody warp (0.88x..1.14x) in mel frame space
    if rng.random() < 0.75:
        scale = rng.uniform(0.88, 1.14)
        new_l = max(8, int(round(feats.shape[-1] * scale)))
        feats = F.interpolate(feats, size=new_l, mode="linear", align_corners=False)
    if rng.random() < 0.7:
        sm = F.avg_pool1d(feats, kernel_size=3, stride=1, padding=1)
        a = rng.uniform(0.15, 0.40)
        feats = (1.0 - a) * feats + a * sm
    g = torch.Generator(device=device).manual_seed(rng.randint(1, 2**30 - 1))
    feats = feats + torch.randn(feats.shape, generator=g, device=device, dtype=feats.dtype) * rng.uniform(0.025, 0.12)
    rec_24k = vocos.decode(feats)
    rec_16k = torchaudio.functional.resample(rec_24k, orig_freq=24000, new_freq=16000).squeeze(0).cpu()
    if rec_16k.numel() < seg_len:
        rec_16k = F.pad(rec_16k, (0, seg_len - rec_16k.numel()))
    else:
        rec_16k = rec_16k[:seg_len]

    # RMS match to local speech loudness + 30ms cosine cross-fade
    orig_rms = float(w[s0:s1].pow(2).mean().sqrt().clamp(min=1e-4))
    glob_rms = float(w.pow(2).mean().sqrt().clamp(min=1e-4))
    target_rms = max(orig_rms, glob_rms * 0.75, 0.025)
    rec_rms = float(rec_16k.pow(2).mean().sqrt().clamp(min=1e-4))
    rec_16k = (rec_16k * (target_rms / rec_rms)).clamp(-0.98, 0.98)

    fade_n = min(int(0.03 * sr), seg_len // 4)
    out = w.clone()
    if fade_n > 8:
        t = torch.linspace(0.0, math.pi, fade_n)
        fi = 0.5 * (1.0 - torch.cos(t))
        fo = 1.0 - fi
        out[s0 : s0 + fade_n] = out[s0 : s0 + fade_n] * fo + rec_16k[:fade_n] * fi
        out[s0 + fade_n : s1 - fade_n] = rec_16k[fade_n : seg_len - fade_n]
        out[s1 - fade_n : s1] = out[s1 - fade_n : s1] * fi + rec_16k[seg_len - fade_n :] * fo
    else:
        out[s0:s1] = rec_16k
    return out.clamp(-0.98, 0.98).to(torch.float32)


def stage_vae() -> None:
    t0 = time.time()
    man_dir = ROOT_OUT / "manifests"
    ten_dir = ROOT_OUT / "tensors_dv_336"
    ten_dir.mkdir(parents=True, exist_ok=True)
    ready_p = ROOT_OUT / "_READY_XL_AV_336.json"
    if ready_p.exists():
        print(f"[AV-XL-336] Stage 2 already complete: {ready_p}", flush=True)
        return

    device = torch.device("cuda")
    from diffusers import AutoencoderKL
    from vocos import Vocos

    print("[AV-XL-336] Stage 2: Loading SD-1.5 VAE, SDXL-VAE fp16-fix, and Vocos 24kHz on CUDA...", flush=True)
    vae_sd15 = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(device).eval()
    vae_sdxl = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16).to(device).eval()
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()

    tr_base = [json.loads(l) for l in (man_dir / "_lav_train_base_336.jsonl").read_text().splitlines() if l.strip()]
    va_base = [json.loads(l) for l in (man_dir / "_lav_val_base_336.jsonl").read_text().splitlines() if l.strip()]
    tr_rr = [r for r in tr_base if r["quadrant"] == "RR"]
    va_rr = [r for r in va_base if r["quadrant"] == "RR"]
    rng = random.Random(202605)

    def _gen_quads(rr_pool: list[dict[str, Any]], n_per_q: int, prefix: str) -> list[dict[str, Any]]:
        pool = list(rr_pool)
        rng.shuffle(pool)
        out_recs = []
        for qi, quad in enumerate(("RR", "FR", "RF", "FF")):
            for i in range(n_per_q):
                src = pool[(qi * n_per_q + i) % len(pool)]
                vt = torch.load(src["video_tensor_pt"], map_location="cpu", weights_only=True)
                at = torch.load(src["audio_tensor_pt"], map_location="cpu", weights_only=True).float().reshape(-1)
                vid_id = f"{prefix}_{quad}_{i:04d}"
                if quad == "RR":
                    v_out, a_out, v_iv, a_iv = torch.flip(vt, dims=[-1]).to(torch.float16), at.clone(), [], []
                else:
                    dur = rng.uniform(0.75, 1.65)
                    t0_s = round(rng.uniform(0.35, 3.65 - dur), 3)
                    t1_s = round(min(3.85, t0_s + dur), 3)
                    if quad in ("FR", "FF"):
                        f0 = max(0, min(14, int(math.floor(t0_s * 4.0))))
                        f1 = max(f0 + 2, min(16, int(math.ceil(t1_s * 4.0))))
                        vae = vae_sdxl if (i % 2 == 1) else vae_sd15
                        v_out = vt.clone()
                        v_out[f0:f1] = _vae_mouth_segment(vae, vt[f0:f1], rng, device)
                        v_iv = [[t0_s, t1_s]]
                    else:
                        v_out, v_iv = vt.clone(), []

                    if quad in ("RF", "FF"):
                        a_out = _prosody_vocos_splice(vocos, at, t0_s, t1_s, rng, device)
                        a_iv = [[t0_s, t1_s]]
                    else:
                        a_out, a_iv = at.clone(), []

                vp = ten_dir / f"{vid_id}_v.pt"
                ap = ten_dir / f"{vid_id}_a.pt"
                torch.save(v_out.to(torch.float16), vp)
                torch.save(a_out.to(torch.float32), ap)
                out_recs.append({
                    "video_id": vid_id,
                    "domain": "lavdf_mvae_pvocos",
                    "quadrant": quad,
                    "video_tensor_pt": str(vp),
                    "audio_tensor_pt": str(ap),
                    "has_audio": True,
                    "duration_sec": DUR_SEC,
                    "video_label": 0 if quad == "RR" else 1,
                    "visual_label": 1 if quad in ("FR", "FF") else 0,
                    "audio_label": 1 if quad in ("RF", "FF") else 0,
                    "mask_tensor_pt": None,
                    "visual_intervals": v_iv,
                    "audio_intervals": a_iv,
                })
            print(f"  [AV-XL-336 {prefix}] {quad} ({n_per_q}) done ({time.time() - t0:.1f}s)", flush=True)
        return out_recs

    tr_extra = _gen_quads(tr_rr, n_per_q=500, prefix="tr_dv336")
    va_extra = _gen_quads(va_rr, n_per_q=50, prefix="va_dv336")

    tr_all = tr_base + tr_extra
    va_all = va_base + va_extra
    (man_dir / "train_xl_av_336.jsonl").write_text("\n".join(json.dumps(r) for r in tr_all) + "\n", encoding="utf-8")
    (man_dir / "val_xl_av_336.jsonl").write_text("\n".join(json.dumps(r) for r in va_all) + "\n", encoding="utf-8")
    summary = {"train_total": len(tr_all), "val_total": len(va_all), "elapsed_sec": round(time.time() - t0, 1)}
    ready_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[AV-XL-336] Stage 2 COMPLETE: {json.dumps(summary)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["decode", "vae"], required=True)
    args = parser.parse_args()
    if args.stage == "decode":
        stage_decode()
    else:
        stage_vae()


if __name__ == "__main__":
    main()

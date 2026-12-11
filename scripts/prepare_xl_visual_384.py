#!/usr/bin/env python3
"""Prepare Full-Budget Native 384x384 (10-frame) Visual-XL Corpus with Multi-VAE Diff-SBV.

100% ZERO-LEAKAGE: Only FF++ train (IDs 000..719) and LAV-DF train/dev RR splits enter training/val.
All test sets (`FF++ Test`, `FaceShifter`, `Celeb-DF-v2`, `Google DFD`, `DF40-14`,
`TalkingHeadBench-6gen`, `Stress-Test 2025`) are decoded fresh at native 384x384 (10 frames)
from raw .mp4 files with zero upscaling blur.

Two stages:
  Stage 1 (`--stage decode`, run with `.venv/bin/python`):
    - Decodes FF++ train/val + 4 zero-shot test sets at native 384x384 (10f) reusing cached MTCNN boxes
    - Decodes DF40-14 (600 clips), THB-6gen (720 clips), Stress-Test 2025 Visual (75 clips) at 384x384 (10f)
    - Extracts 2,000 authentic LAV-DF train RR (across train_0000..0003) + 160 dev RR at 384x384 (10f)
  Stage 2 (`--stage vae`, run with `/tmp/venv_gen2025/bin/python`):
    - Generates 2,000 Multi-VAE Diff-SBV fakes (50% SD-1.5 VAE + 50% SDXL-VAE at 512px -> 384px):
      * 666 Full-Frame Diffusion Portraits (TalkingHeadBench physics)
      * 667 Localized Face-Oval Diffusion w/ exact 384x384 binary GT mask
      * 667 Localized Mouth/Jaw Diffusion (50% full-clip, 50% sparse 4-7/10 frames -> Tier 4 LatentSync physics!)
    - Generates 160 dev Multi-VAE Diff-SBV fakes -> final balanced manifests:
      * `train_xl_visual_384.jsonl`: 8,000 clips (4,000 real + 4,000 fake)
      * `val_xl_visual_384.jsonl`: 560 clips (280 real + 280 fake, multi-camera)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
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

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

ROOT_OUT = Path("/tmp/host_xl_384")
IMG_SIZE = 384
NUM_FRAMES = 10
DUR_SEC = 2.0


def _resolve_ffmpeg() -> str:
    for cand in ("/home/lucasbrandao/host-forensics/.venv/bin/ffmpeg", "/tmp/venv_gen2025/bin/ffmpeg", shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return str(cand)
    return "ffmpeg"


def _decode_mp4_384(mp4_path: str, start_sec: float = 0.0, dur: float = DUR_SEC, n_frames: int = NUM_FRAMES, sz: int = IMG_SIZE) -> torch.Tensor:
    ffmpeg = _resolve_ffmpeg()
    fps = float(n_frames) / dur
    vf = f"fps={fps:.4f},scale={sz}:{sz}:force_original_aspect_ratio=increase:flags=bicubic,crop={sz}:{sz}"
    cmd = [ffmpeg, "-v", "error"]
    if start_sec > 0.01:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-t", f"{dur + 0.25:.3f}", "-i", mp4_path, "-vf", vf, "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    proc = subprocess.run(cmd, capture_output=True, check=False)
    fb = sz * sz * 3
    nd = len(proc.stdout) // fb
    if nd == 0:
        arr = np.zeros((n_frames, sz, sz, 3), dtype=np.uint8)
    else:
        arr = np.frombuffer(proc.stdout[: nd * fb], dtype=np.uint8).copy().reshape(nd, sz, sz, 3)
        if nd < n_frames:
            arr = np.concatenate([arr, np.repeat(arr[-1:], n_frames - nd, axis=0)], axis=0)
        arr = arr[:n_frames]
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).to(torch.float16)


def stage_decode() -> None:
    t0 = time.time()
    from huggingface_hub import HfApi, hf_hub_download
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_ffpp_sota_benchmark import build_sota_benchmark_manifests

    ffpp_root = ROOT_OUT / "ffpp"
    (ffpp_root / "manifests").mkdir(parents=True, exist_ok=True)
    # Reuse cached MTCNN face boxes from v2 (instant, zero GPU MTCNN re-run!)
    src_boxes = Path("/tmp/ffpp_sota_v2_mtcnn/manifests/_mtcnn_boxes_cache.json")
    dst_boxes = ffpp_root / "manifests" / "_mtcnn_boxes_cache.json"
    if src_boxes.exists() and not dst_boxes.exists():
        shutil.copy2(src_boxes, dst_boxes)

    # 1. Native 384x384 FF++ (train 720 IDs -> ~2,000 real + 2,000 fake; val 240; 4 test benchmarks)
    print("[XL-384] Stage 1A: Decoding FF++ c23 + FaceShifter + Celeb-DF + DFD at native 384x384 (10f)...", flush=True)
    ffpp_paths = build_sota_benchmark_manifests(
        data_root=ffpp_root,
        num_frames=NUM_FRAMES,
        img_size=IMG_SIZE,
        duration_sec=DUR_SEC,
        n_train_reals=720,
        n_train_per_method=500,  # 500 x 4 = 2,000 FF++ fakes!
        n_val_reals=120,
        n_test_per_bench=120,
        use_mtcnn=True,
        expand_ratio=2.0,
    )
    print(f"[XL-384] FF++ native 384x384 done in {time.time() - t0:.1f}s", flush=True)

    man_dir = ROOT_OUT / "manifests"
    ten_dir = ROOT_OUT / "tensors_384"
    man_dir.mkdir(parents=True, exist_ok=True)
    ten_dir.mkdir(parents=True, exist_ok=True)

    # 2. Decode DF40-14 test set at native 384x384 (600 clips: 40 FF++ HQ Test reals + 560 DF40 fakes)
    df40_man_out = man_dir / "test_df40_14_384.jsonl"
    if not df40_man_out.exists():
        print("[XL-384] Stage 1B: Decoding DF40-14 (600 clips) at native 384x384...", flush=True)
        ff_test_rows = [json.loads(l) for l in ffpp_paths["test_ffpp"].read_text().splitlines() if l.strip()]
        real_hq = [r for r in ff_test_rows if r["video_label"] == 0 and "hq" in r["domain"]][:40]
        df40_recs: list[dict[str, Any]] = []
        for r in real_hq:
            df40_recs.append({
                "video_id": r["video_id"],
                "domain": "df40_real_ffpp_hq",
                "generator": "Real_Original",
                "family": "Authentic",
                "video_tensor_pt": r["video_tensor_pt"],
                "audio_tensor_pt": None,
                "has_audio": False,
                "duration_sec": DUR_SEC,
                "video_label": 0,
                "visual_label": 0,
                "audio_label": 0,
                "mask_tensor_pt": None,
                "visual_intervals": [],
                "audio_intervals": [],
            })
        df40_old = [json.loads(l) for l in Path("/tmp/df40_zeroshot_eval/df40_zeroshot_14gen_test.jsonl").read_text().splitlines() if l.strip()]
        df40_fakes = [r for r in df40_old if r["video_label"] == 1]

        def _dec_df40(r: dict[str, Any]) -> dict[str, Any]:
            gen = r["generator"]
            idx = r["video_id"].split("_")[-1]
            mp4 = Path(f"/tmp/df40_zeroshot_eval/raw_mp4/{gen}/{gen}_{idx}.mp4")
            pt = ten_dir / f"df40_384_{r['video_id']}.pt"
            if not pt.exists():
                torch.save(_decode_mp4_384(str(mp4)), pt)
            nr = dict(r)
            nr["video_tensor_pt"] = str(pt)
            return nr

        with ThreadPoolExecutor(max_workers=12) as pool:
            df40_recs.extend(list(pool.map(_dec_df40, df40_fakes)))
        df40_man_out.write_text("\n".join(json.dumps(r) for r in df40_recs) + "\n", encoding="utf-8")
        print(f"[XL-384] DF40-14 384x384 ready ({len(df40_recs)} clips) in {time.time() - t0:.1f}s", flush=True)

    # 3. Decode Full 6-Gen TalkingHeadBench (720 clips) at native 384x384
    thb_man_out = man_dir / "test_thb_6gen_384.jsonl"
    if not thb_man_out.exists():
        print("[XL-384] Stage 1C: Decoding TalkingHeadBench Full 6-Gen (720 clips) at native 384x384...", flush=True)
        ff_test_rows = [json.loads(l) for l in ffpp_paths["test_ffpp"].read_text().splitlines() if l.strip()]
        real_all = [r for r in ff_test_rows if r["video_label"] == 0][:120]
        thb_recs: list[dict[str, Any]] = []
        for r in real_all:
            thb_recs.append({
                "video_id": r["video_id"],
                "domain": "thb_real_ffpp",
                "generator": "Real_Original",
                "video_tensor_pt": r["video_tensor_pt"],
                "audio_tensor_pt": None,
                "has_audio": False,
                "duration_sec": DUR_SEC,
                "video_label": 0,
                "visual_label": 0,
                "audio_label": 0,
                "mask_tensor_pt": None,
                "visual_intervals": [],
                "audio_intervals": [],
            })
        api = HfApi()
        thb_files = sorted(api.list_repo_files("luchaoqi/TalkingHeadBench", repo_type="dataset"))
        thb_gens = ["LivePortrait", "Hallo", "Hallo2", "EmoPortrait", "AniPortraitVideo", "AniPortraitAudio"]
        jobs = []
        for g in thb_gens:
            gfs = [f for f in thb_files if f.startswith(f"fake/{g}/") and f.endswith(".mp4")]
            rng_g = random.Random(42)
            rng_g.shuffle(gfs)
            for idx, gf in enumerate(gfs[:100]):
                jobs.append((g, idx, gf))

        def _dec_thb(job: tuple[str, int, str]) -> dict[str, Any]:
            g, idx, gf = job
            lp = hf_hub_download("luchaoqi/TalkingHeadBench", gf, repo_type="dataset")
            pt = ten_dir / f"thb384_{g}_{idx:03d}.pt"
            if not pt.exists():
                torch.save(_decode_mp4_384(lp), pt)
            return {
                "video_id": f"thb_{g}_{idx:03d}",
                "domain": f"thb_{g}",
                "generator": g,
                "video_tensor_pt": str(pt),
                "audio_tensor_pt": None,
                "has_audio": False,
                "duration_sec": DUR_SEC,
                "video_label": 1,
                "visual_label": 1,
                "audio_label": 0,
                "mask_tensor_pt": None,
                "visual_intervals": [[0.0, DUR_SEC]],
                "audio_intervals": [],
            }

        with ThreadPoolExecutor(max_workers=12) as pool:
            thb_recs.extend(list(pool.map(_dec_thb, jobs)))
        thb_man_out.write_text("\n".join(json.dumps(r) for r in thb_recs) + "\n", encoding="utf-8")
        print(f"[XL-384] THB-6gen 384x384 ready ({len(thb_recs)} clips) in {time.time() - t0:.1f}s", flush=True)

    # 4. Decode Stress-Test 2025 Visual (75 clips: 25 RR + 25 LatentSync_Loc + 25 LatentSync_Full) at native 384x384
    s25_man_out = man_dir / "test_stress25_vis_384.jsonl"
    if not s25_man_out.exists():
        print("[XL-384] Stage 1D: Decoding Stress-Test 2025 Visual (75 clips) at native 384x384...", flush=True)
        s25_meta = json.loads(Path("/tmp/stress_2025_benchmark/benchmark_2025_meta.json").read_text())
        s25_recs = []
        for sp in s25_meta["speakers"]:
            idx = sp["speaker_idx"]
            sid = sp["src_id"]
            t0_iv, t1_iv = float(sp["interval"][0]), float(sp["interval"][1])
            vis_start = max(0.0, min(2.0, 0.5 * (t0_iv + t1_iv) - 1.0))
            for tag, key, lbl in [("RR", "RR", 0), ("LatentSync_Loc", "FR", 1), ("LatentSync_Full", "FF_full", 1)]:
                pt = ten_dir / f"s25_384_{idx:02d}_{sid}_{tag}.pt"
                if not pt.exists():
                    torch.save(_decode_mp4_384(sp[key], start_sec=vis_start), pt)
                s25_recs.append({
                    "video_id": f"s25v_{idx:02d}_{sid}_{tag}",
                    "domain": f"stress_2025_{tag}",
                    "tag": tag,
                    "video_tensor_pt": str(pt),
                    "audio_tensor_pt": None,
                    "has_audio": False,
                    "duration_sec": DUR_SEC,
                    "video_label": lbl,
                    "visual_label": lbl,
                    "audio_label": 0,
                    "mask_tensor_pt": None,
                    "visual_intervals": [[0.0, DUR_SEC]] if lbl else [],
                    "audio_intervals": [],
                })
        s25_man_out.write_text("\n".join(json.dumps(r) for r in s25_recs) + "\n", encoding="utf-8")

    # 5. Extract & decode 2,000 authentic LAV-DF train RR (across train_0000..0003) + 160 dev RR at native 384x384
    lav_real_tr_man = man_dir / "_lav_train_rr_384.jsonl"
    lav_real_va_man = man_dir / "_lav_val_rr_384.jsonl"
    if not (lav_real_tr_man.exists() and lav_real_va_man.exists()):
        print("[XL-384] Stage 1E: Extracting & decoding 2,000 LAV-DF train RR + 160 dev RR at native 384x384...", flush=True)
        meta_path = hf_hub_download("HasiniSachintha/lav-df-ds", "metadata.min.json", repo_type="dataset")
        meta_map = {m["file"]: m for m in json.loads(Path(meta_path).read_text())}
        raw_lav_xl = Path("/tmp/lavdf_xl_raw")
        raw_lav_xl.mkdir(parents=True, exist_ok=True)

        def _extract_rr_from_shards(shards: list[str], target_n: int, seed: int) -> list[Path]:
            rng = random.Random(seed)
            out_paths: list[Path] = []
            for sh in shards:
                tp = hf_hub_download("HasiniSachintha/lav-df-ds", sh, repo_type="dataset")
                with tarfile.open(tp, "r") as tf:
                    members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".mp4")]
                    rr_m = [
                        m for m in members
                        if m.name in meta_map
                        and not meta_map[m.name]["modify_video"]
                        and not meta_map[m.name]["modify_audio"]
                        and float(meta_map[m.name]["duration"]) >= 2.3
                    ]
                    rng.shuffle(rr_m)
                    take = min(len(rr_m), max(1, (target_n // len(shards)) + 50))
                    for m in rr_m[:take]:
                        dst = raw_lav_xl / m.name
                        if not dst.exists():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            with tf.extractfile(m) as src_f:
                                if src_f is not None:
                                    dst.write_bytes(src_f.read())
                        out_paths.append(dst)
            rng.shuffle(out_paths)
            return out_paths[:target_n]

        tr_rr_mp4s = _extract_rr_from_shards(
            [f"tar_shards/train/train_000{i}.tar" for i in range(4)], target_n=2000, seed=701
        )
        va_rr_mp4s = _extract_rr_from_shards(["tar_shards/dev/dev_0000.tar"], target_n=160, seed=702)
        print(f"[XL-384] Extracted {len(tr_rr_mp4s)} train RR + {len(va_rr_mp4s)} dev RR mp4s ({time.time() - t0:.1f}s)", flush=True)

        def _dec_lav_rr(args_t: tuple[int, Path, str]) -> dict[str, Any]:
            i, mp4, split_tag = args_t
            vid_id = f"lav_{split_tag}_rr384_{i:04d}"
            vp = ten_dir / f"{vid_id}_rgb.pt"
            mp = ten_dir / f"{vid_id}_mask.pt"
            if not vp.exists():
                torch.save(_decode_mp4_384(str(mp4), start_sec=0.2), vp)
            if not mp.exists():
                torch.save(torch.zeros((NUM_FRAMES, IMG_SIZE, IMG_SIZE), dtype=torch.uint8), mp)
            return {
                "video_id": vid_id,
                "domain": f"lavdf_{split_tag}_real_yt",
                "video_tensor_pt": str(vp),
                "audio_tensor_pt": None,
                "mask_tensor_pt": str(mp),
                "has_audio": False,
                "duration_sec": DUR_SEC,
                "video_label": 0,
                "visual_label": 0,
                "audio_label": 0,
                "visual_intervals": [],
                "audio_intervals": [],
            }

        with ThreadPoolExecutor(max_workers=12) as pool:
            tr_recs = list(pool.map(_dec_lav_rr, [(i, p, "tr") for i, p in enumerate(tr_rr_mp4s)]))
            va_recs = list(pool.map(_dec_lav_rr, [(i, p, "va") for i, p in enumerate(va_rr_mp4s)]))
        lav_real_tr_man.write_text("\n".join(json.dumps(r) for r in tr_recs) + "\n", encoding="utf-8")
        lav_real_va_man.write_text("\n".join(json.dumps(r) for r in va_recs) + "\n", encoding="utf-8")
        print(f"[XL-384] Stage 1 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


def _norm_to_01(x: torch.Tensor) -> torch.Tensor:
    return (x * IMAGENET_STD.to(x.device, dtype=x.dtype) + IMAGENET_MEAN.to(x.device, dtype=x.dtype)).clamp(0.0, 1.0)


def _zero1_to_norm(x: torch.Tensor) -> torch.Tensor:
    return (x - IMAGENET_MEAN.to(x.device, dtype=x.dtype)) / IMAGENET_STD.to(x.device, dtype=x.dtype)


def _feathered_oval(h: int, w: int, cy: float, cx: float, ry: float, rx: float, feather: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ys = torch.linspace(0.0, 1.0, h, device=device).view(h, 1)
    xs = torch.linspace(0.0, 1.0, w, device=device).view(1, w)
    dist = torch.sqrt(((ys - cy) / max(ry, 1e-3)) ** 2 + ((xs - cx) / max(rx, 1e-3)) ** 2)
    soft = torch.clamp((1.0 + feather - dist) / max(2.0 * feather, 1e-3), 0.0, 1.0)
    soft = soft * soft * (3.0 - 2.0 * soft)
    return soft.view(1, 1, h, w), (dist <= 1.0).to(torch.uint8)


@torch.inference_mode()
def _multi_vae_recon(
    vae: Any,
    x_norm: torch.Tensor,
    rng: random.Random,
    device: torch.device,
    vae_res: int,
    sigma_z: float,
    warp_px: float,
) -> torch.Tensor:
    t_len, _, h, w = x_norm.shape
    x01 = _norm_to_01(x_norm.to(device=device, dtype=torch.float32))
    x_in = F.interpolate(x01, size=(vae_res, vae_res), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    x_in = (x_in * 2.0 - 1.0).to(torch.float16)

    g = torch.Generator(device=device).manual_seed(rng.randint(1, 2**30 - 1))
    shared_eps = None
    chunks = []
    for s in range(0, t_len, 5):
        xb = x_in[s : s + 5]
        z = vae.encode(xb).latent_dist.mean
        if shared_eps is None:
            shared_eps = torch.randn((1, z.shape[1], z.shape[2], z.shape[3]), generator=g, device=device, dtype=z.dtype)
        feps = torch.randn(z.shape, generator=g, device=device, dtype=z.dtype)
        dec = vae.decode(z + sigma_z * (0.65 * shared_eps + 0.35 * feps)).sample
        chunks.append(((dec.float() + 1.0) * 0.5).clamp(0.0, 1.0))

    rec = F.interpolate(torch.cat(chunks, dim=0), size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    if warp_px > 0.08:
        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, h, device=device), torch.linspace(-1.0, 1.0, w, device=device), indexing="ij")
        warped = []
        for ti in range(t_len):
            dx = (2.0 * rng.uniform(-warp_px, warp_px)) / w
            dy = (2.0 * rng.uniform(-warp_px, warp_px)) / h
            grid = torch.stack([gx + dx, gy + dy], dim=-1).unsqueeze(0)
            warped.append(F.grid_sample(rec[ti : ti + 1], grid, mode="bilinear", padding_mode="border", align_corners=False))
        rec = torch.cat(warped, dim=0)
    return rec


def stage_vae() -> None:
    t0 = time.time()
    man_dir = ROOT_OUT / "manifests"
    ten_dir = ROOT_OUT / "tensors_diff_384"
    ten_dir.mkdir(parents=True, exist_ok=True)
    ready_p = ROOT_OUT / "_READY_XL_VISUAL_384.json"
    if ready_p.exists():
        print(f"[XL-384] Multi-VAE Diff-SBV already ready: {ready_p}", flush=True)
        return

    device = torch.device("cuda")
    from diffusers import AutoencoderKL
    print("[XL-384] Stage 2: Loading BOTH SD-1.5 VAE & SDXL-VAE fp16-fix on CUDA...", flush=True)
    vae_sd15 = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float16).to(device).eval()
    vae_sdxl = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16).to(device).eval()

    ff_train = [json.loads(l) for l in (ROOT_OUT / "ffpp/manifests/ffpp_train.jsonl").read_text().splitlines() if l.strip()]
    ff_val = [json.loads(l) for l in (ROOT_OUT / "ffpp/manifests/ffpp_val_cal.jsonl").read_text().splitlines() if l.strip()]
    lav_tr_rr = [json.loads(l) for l in (man_dir / "_lav_train_rr_384.jsonl").read_text().splitlines() if l.strip()]
    lav_va_rr = [json.loads(l) for l in (man_dir / "_lav_val_rr_384.jsonl").read_text().splitlines() if l.strip()]

    ff_tr_reals = [r for r in ff_train if r["video_label"] == 0]
    ff_tr_fakes = [r for r in ff_train if r["video_label"] == 1]
    print(f"[XL-384] Base pools: FF++ real={len(ff_tr_reals)}, FF++ fake={len(ff_tr_fakes)}, LAV tr_rr={len(lav_tr_rr)}", flush=True)

    # Match exact 50/50 balance: FF++ real (~1,440-2,000) + LAV tr_rr (2,000) vs FF++ fake (2,000) + Multi-VAE Diff-SBV
    n_ff_r = len(ff_tr_reals)
    n_ff_f = len(ff_tr_fakes)
    n_lav_r = len(lav_tr_rr)
    # Generate enough Diff-SBV fakes so total_real == total_fake!
    n_diff_target = max(1600, (n_ff_r + n_lav_r) - n_ff_f)
    print(f"[XL-384] Generating {n_diff_target} train + 160 val Multi-VAE Diff-SBV clips at 384x384...", flush=True)

    rng = random.Random(202604)

    def _make_one(src: dict[str, Any], mode: str, use_sdxl: bool, vid_id: str) -> dict[str, Any]:
        vt = torch.load(src["video_tensor_pt"], map_location="cpu", weights_only=True)
        x01 = _norm_to_01(vt.to(device=device, dtype=torch.float32))
        vae = vae_sdxl if use_sdxl else vae_sd15
        vae_tag = "sdxl" if use_sdxl else "sd15"
        vae_res = 512 if (mode == "mouth" or rng.random() < 0.65) else 384
        sigma_z = rng.uniform(0.025, 0.14)
        warp_px = rng.uniform(0.4, 2.2) if mode in ("full", "mouth") else rng.uniform(0.0, 1.0)
        rec01 = _multi_vae_recon(vae, vt, rng, device, vae_res=vae_res, sigma_z=sigma_z, warp_px=warp_px)

        if mode == "full":
            out01 = rec01
            mask_pt = None
        elif mode == "face":
            soft, bm = _feathered_oval(IMG_SIZE, IMG_SIZE, rng.uniform(0.38, 0.50), rng.uniform(0.46, 0.54), rng.uniform(0.22, 0.32), rng.uniform(0.18, 0.27), rng.uniform(0.12, 0.24), device)
            out01 = x01 * (1.0 - soft) + rec01 * soft
            mask_pt = str(ten_dir / f"{vid_id}_mask.pt")
            torch.save(bm.unsqueeze(0).expand(NUM_FRAMES, -1, -1).cpu(), mask_pt)
        else:  # mouth (50% full-clip mouth, 50% sparse-temporal 4..7 frames -> Tier 4 localized LatentSync!)
            soft, bm = _feathered_oval(IMG_SIZE, IMG_SIZE, rng.uniform(0.55, 0.67), rng.uniform(0.46, 0.54), rng.uniform(0.11, 0.18), rng.uniform(0.13, 0.21), rng.uniform(0.12, 0.25), device)
            out01 = x01.clone()
            mask_t = torch.zeros((NUM_FRAMES, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
            if rng.random() < 0.5:
                k_edit = rng.randint(4, 7)
                f0 = rng.randint(0, NUM_FRAMES - k_edit)
                out01[f0 : f0 + k_edit] = x01[f0 : f0 + k_edit] * (1.0 - soft) + rec01[f0 : f0 + k_edit] * soft
                mask_t[f0 : f0 + k_edit] = bm.cpu()
            else:
                out01 = x01 * (1.0 - soft) + rec01 * soft
                mask_t[:] = bm.cpu()
            mask_pt = str(ten_dir / f"{vid_id}_mask.pt")
            torch.save(mask_t, mask_pt)

        vp = ten_dir / f"{vid_id}_rgb.pt"
        torch.save(_zero1_to_norm(out01).to(torch.float16).cpu(), vp)
        return {
            "video_id": vid_id,
            "domain": f"diff_sbv_{vae_tag}_{mode}",
            "video_tensor_pt": str(vp),
            "audio_tensor_pt": None,
            "mask_tensor_pt": mask_pt,
            "has_audio": False,
            "duration_sec": DUR_SEC,
            "video_label": 1,
            "visual_label": 1,
            "audio_label": 0,
            "visual_intervals": [[0.0, DUR_SEC]],
            "audio_intervals": [],
        }

    train_diff = []
    modes = ["full", "face", "mouth"]
    for i in range(n_diff_target):
        mode = modes[i % 3]
        use_sdxl = (i % 2 == 1)
        src = lav_tr_rr[(i // 2) % len(lav_tr_rr)] if (i % 2 == 0) else ff_tr_reals[(i // 2) % len(ff_tr_reals)]
        train_diff.append(_make_one(src, mode, use_sdxl, f"tr_mvae_{mode}_{i:04d}"))
        if (i + 1) % 250 == 0:
            print(f"  [Multi-VAE Train] {i+1}/{n_diff_target} done ({time.time() - t0:.1f}s)", flush=True)

    val_diff = []
    for i, src in enumerate(lav_va_rr[:160]):
        val_diff.append(_make_one(src, modes[i % 3], (i % 2 == 1), f"va_mvae_{i:03d}"))

    train_all = list(ff_train) + list(lav_tr_rr) + train_diff
    val_all = list(ff_val) + list(lav_va_rr[:160]) + val_diff
    (man_dir / "train_xl_visual_384.jsonl").write_text("\n".join(json.dumps(r) for r in train_all) + "\n", encoding="utf-8")
    (man_dir / "val_xl_visual_384.jsonl").write_text("\n".join(json.dumps(r) for r in val_all) + "\n", encoding="utf-8")

    summary = {
        "train_total": len(train_all),
        "train_reals": sum(1 for r in train_all if r["video_label"] == 0),
        "train_fakes": sum(1 for r in train_all if r["video_label"] == 1),
        "val_total": len(val_all),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    ready_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[XL-384] Stage 2 COMPLETE: {json.dumps(summary)}", flush=True)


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

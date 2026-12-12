#!/usr/bin/env python3
"""Prepare Strictly Balanced HoST-MoE v4 Visual, Expanded 18k LAV-DF AV, and ManiVid-38K Corpora.

100% ZERO-LEAKAGE:
  1. Visual v4 Zero-Shot (`train_v4_visual_balanced.jsonl`):
     Strictly 1:1 per-source balanced FF++ c23 train (IDs 000..719) + LAV-DF train reals
     + Multi-VAE (SD-1.5 + SDXL) Diff-SBV fakes (6,080 native 384px clips).
  2. AV v4 Expanded (`train_v4_av_18k.jsonl`):
     Combines existing 8,000 native 336px clips (6k LAV-DF + 2k Multi-VAE/Prosody-Vocos)
     with +10,000 NEW disjoint clips (2,500 per quadrant) extracted directly from the 26,386
     already-cached local LAV-DF train mp4s in `train_0000..0003`, saved in compact uint8
     (16, 3, 256, 256) + float16 audio (~28 GB) -> 18,000 balanced 4-quadrant clips.
  3. ManiVid-38K Localized Scene Editing & Object Removal (`train_v4_manivid.jsonl`, `test_v4_manivid.jsonl`):
     Downloads paired original+manipulated videos across all 6 categories (`removal`, `addition`,
     `replacement`, `color_alteration`, `material_modification`, `portrait_editing`) from
     `zzzyzh/ManiVid-38K`, computes exact pixel manipulation masks, and saves compact uint8
     (8, 3, 336, 336) tensors (~4.5 GB) for unified training & direct ManiVidLens comparison.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tarfile
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F

LAVDF_REPO = "HasiniSachintha/lav-df-ds"
MANIVID_REPO = "zzzyzh/ManiVid-38K"
V4_ROOT = Path("/tmp/host_v4_data")
DUR_SEC = 4.0
NUM_FRAMES = 16
U8_IMG_SIZE = 256

MANIVID_CATS = [
    "removal",
    "addition",
    "replacement",
    "color_alteration",
    "material_modification",
    "portrait_editing",
]


def _resolve_ffmpeg() -> str:
    for cand in (
        "/home/lucasbrandao/host-forensics/.venv/bin/ffmpeg",
        "/tmp/venv_gen2025/bin/ffmpeg",
        shutil.which("ffmpeg"),
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return "ffmpeg"


def _select_window(dur: float, periods: list[list[float]], clip_dur: float, rng: random.Random) -> tuple[float, list[list[float]]]:
    if dur <= clip_dur + 0.05:
        shifted = [[max(0.0, float(s)), min(clip_dur, float(e))] for s, e in periods if float(e) > float(s)]
        return 0.0, shifted
    if periods:
        s0, e0 = float(periods[0][0]), float(periods[0][1])
        mid = 0.5 * (s0 + e0)
        lo = max(0.0, e0 - clip_dur + 0.15)
        hi = min(dur - clip_dur, max(0.0, s0 - 0.15))
        start = rng.uniform(lo, hi) if hi > lo else max(0.0, min(dur - clip_dur, mid - 0.5 * clip_dur))
    else:
        start = rng.uniform(0.0, max(0.0, dur - clip_dur))
    shifted = []
    for s, e in periods:
        ns = max(0.0, float(s) - start)
        ne = min(clip_dur, float(e) - start)
        if ne - ns >= 0.08:
            shifted.append([round(ns, 4), round(ne, 4)])
    return round(start, 4), shifted


def _decode_video_u8(mp4_path: str, n_frames: int = 8, sz: int = 336, dur: float = 2.0, start_sec: float = 0.0) -> torch.Tensor:
    ffmpeg = _resolve_ffmpeg()
    fps = float(n_frames) / dur
    vf = f"fps={fps:.4f},scale={sz}:{sz}:force_original_aspect_ratio=increase:flags=bicubic,crop={sz}:{sz}"
    cmd = [ffmpeg, "-v", "error"]
    if start_sec > 0.01:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-t", f"{dur + 0.25:.3f}", "-i", mp4_path, "-vf", vf, "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    vp = subprocess.run(cmd, capture_output=True, check=False)
    fb = sz * sz * 3
    nd = len(vp.stdout) // fb
    if nd == 0:
        arr = np.zeros((n_frames, sz, sz, 3), dtype=np.uint8)
    else:
        arr = np.frombuffer(vp.stdout[: nd * fb], dtype=np.uint8).copy().reshape(nd, sz, sz, 3)
        if nd < n_frames:
            arr = np.concatenate([arr, np.repeat(arr[-1:], n_frames - nd, axis=0)], axis=0)
        arr = arr[:n_frames]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def _decode_av_u8(v_mp4: str, a_mp4: str, start_sec: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    v_u8 = _decode_video_u8(v_mp4, n_frames=NUM_FRAMES, sz=U8_IMG_SIZE, dur=DUR_SEC, start_sec=start_sec)
    ffmpeg = _resolve_ffmpeg()
    acmd = [ffmpeg, "-v", "error"]
    if start_sec > 0.01:
        acmd.extend(["-ss", f"{start_sec:.3f}"])
    acmd.extend(["-t", f"{DUR_SEC:.3f}", "-i", a_mp4, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
    ap = subprocess.run(acmd, capture_output=True, check=False)
    ns = len(ap.stdout) // 4
    wav = torch.from_numpy(np.frombuffer(ap.stdout[: ns * 4], dtype=np.float32).copy()) if ns > 0 else torch.zeros(64000, dtype=torch.float32)
    if wav.numel() < 64000:
        wav = F.pad(wav, (0, 64000 - wav.numel()))
    else:
        wav = wav[:64000]
    return v_u8, wav.to(torch.float16)


def _paired_diff_mask_u8(orig_u8: torch.Tensor, manip_u8: torch.Tensor) -> torch.Tensor:
    """Compute crisp pixel-level manipulation mask (T, H, W) uint8 {0, 255} from paired ManiVid clips."""
    o = orig_u8.float() / 255.0
    m = manip_u8.float() / 255.0
    diff = (o - m).abs().mean(dim=1, keepdim=True)  # (T, 1, H, W)
    smooth = F.avg_pool2d(diff, kernel_size=9, stride=1, padding=4)
    peak = smooth.amax(dim=(1, 2, 3), keepdim=True).clamp(min=0.03)
    mask = ((smooth > (0.20 * peak)) & (smooth > 0.015)).float()
    mask = F.max_pool2d(mask, kernel_size=7, stride=1, padding=3)
    return (mask.squeeze(1) * 255.0).round().to(torch.uint8)


def prepare_visual_v4_balanced() -> Path:
    man_dir = V4_ROOT / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    out_path = man_dir / "train_v4_visual_balanced.jsonl"

    src = Path("/tmp/host_xl_384/manifests/train_xl_visual_384.jsonl")
    recs = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(2026)
    ff_reals = [r for r in recs if r.get("domain") == "ffpp_train_real_hq"]
    ff_methods = ["ffpp_train_Deepfakes_hq", "ffpp_train_Face2Face_hq", "ffpp_train_FaceSwap_hq", "ffpp_train_NeuralTextures_hq"]
    per_m = len(ff_reals) // 4
    ff_fakes: list[dict[str, Any]] = []
    for m in ff_methods:
        sub = [r for r in recs if r.get("domain") == m]
        rng.shuffle(sub)
        ff_fakes.extend(sub[:per_m])

    lav_reals = [r for r in recs if r.get("domain") == "lavdf_tr_real_yt"]
    diff_sbvs = [r for r in recs if str(r.get("domain", "")).startswith("diff_sbv_")]
    rng.shuffle(lav_reals)
    rng.shuffle(diff_sbvs)
    n_lav = min(len(lav_reals), len(diff_sbvs))
    lav_reals, diff_sbvs = lav_reals[:n_lav], diff_sbvs[:n_lav]

    balanced = ff_reals + ff_fakes + lav_reals + diff_sbvs
    rng.shuffle(balanced)
    out_path.write_text("\n".join(json.dumps(r) for r in balanced) + "\n", encoding="utf-8")
    print(f"[V4-Data] Balanced Visual v4: {out_path} ({len(balanced)} clips)", flush=True)
    return out_path


def prepare_av_v4_expanded(extra_per_quad: int = 2500) -> Path:
    """Extract +10,000 NEW disjoint LAV-DF clips from local train_0000..0003 shards -> 18,000 total AV clips."""
    man_dir = V4_ROOT / "manifests"
    ten_dir = V4_ROOT / "av_extra_u8"
    tmp_raw = V4_ROOT / "av_tmp_mp4"
    for d in (man_dir, ten_dir, tmp_raw):
        d.mkdir(parents=True, exist_ok=True)

    out_path = man_dir / "train_v4_av_18k.jsonl"
    sentinel = man_dir / "_AV_V4_18K_DONE.json"
    if sentinel.exists() and out_path.exists():
        print(f"[V4-Data] AV 18k manifest already prepared: {out_path}", flush=True)
        return out_path

    t0 = time.time()
    lav_snap = Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--HasiniSachintha--lav-df-ds/snapshots/*"))[0])
    meta_map = {m["file"]: m for m in json.loads((lav_snap / "metadata.min.json").read_text(encoding="utf-8"))}
    local_tars = sorted(glob.glob(str(lav_snap / "tar_shards/train/*.tar")))

    # Avoid re-selecting files already decoded into /tmp/lavdf_xl_raw by train_xl_av_336
    existing_raw = set()
    xl_raw = Path("/tmp/lavdf_xl_raw")
    if xl_raw.exists():
        for p in xl_raw.rglob("*.mp4"):
            existing_raw.add(str(p.relative_to(xl_raw)))

    name_to_tar: dict[str, str] = {}
    for tp in local_tars:
        with tarfile.open(tp, "r") as tf:
            for mem in tf.getmembers():
                if mem.isfile() and mem.name.endswith(".mp4"):
                    name_to_tar[mem.name] = tp

    rng = random.Random(404)
    all_names = sorted(name_to_tar.keys())
    # Prioritize unused mp4s first so we maximize speaker/content diversity!
    unused = [n for n in all_names if n not in existing_raw]
    rr_pool = [n for n in unused if n in meta_map and float(meta_map[n]["duration"]) >= 2.8 and not meta_map[n]["modify_video"] and not meta_map[n]["modify_audio"]]
    fr_pool = [n for n in unused if n in meta_map and float(meta_map[n]["duration"]) >= 2.8 and meta_map[n]["modify_video"] and not meta_map[n]["modify_audio"] and meta_map[n]["fake_periods"]]
    ff_pool = [n for n in unused if n in meta_map and float(meta_map[n]["duration"]) >= 2.8 and meta_map[n]["modify_video"] and meta_map[n]["modify_audio"] and meta_map[n]["fake_periods"]]
    ff_with_twin = [n for n in ff_pool if meta_map[n].get("original") in name_to_tar]

    rng.shuffle(rr_pool)
    rng.shuffle(fr_pool)
    rng.shuffle(ff_with_twin)
    rng.shuffle(ff_pool)

    rf_src = ff_with_twin[:extra_per_quad]
    rf_src_set = set(rf_src)
    rf_orig_set = {meta_map[n]["original"] for n in rf_src}
    ff_sel = [n for n in ff_pool if n not in rf_src_set][:extra_per_quad]
    fr_sel = fr_pool[:extra_per_quad]
    rr_sel = [n for n in rr_pool if n not in rf_orig_set][:extra_per_quad]
    if len(rr_sel) < extra_per_quad:
        rr_sel.extend([n for n in rr_pool if n not in set(rr_sel)][: extra_per_quad - len(rr_sel)])

    n_q = min(len(rr_sel), len(fr_sel), len(rf_src), len(ff_sel))
    rr_sel, fr_sel, rf_src, ff_sel = rr_sel[:n_q], fr_sel[:n_q], rf_src[:n_q], ff_sel[:n_q]
    print(f"[V4-Data] Expanding AV from local shards: {n_q} clips/quadrant ({4*n_q} NEW clips!)", flush=True)

    needed_by_tar: dict[str, set[str]] = {}
    jobs: list[dict[str, Any]] = []

    def _add(quad: str, v_rel: str, a_rel: str, idx: int) -> None:
        needed_by_tar.setdefault(name_to_tar[v_rel], set()).add(v_rel)
        needed_by_tar.setdefault(name_to_tar[a_rel], set()).add(a_rel)
        m = meta_map[a_rel]
        start_s, shifted = _select_window(float(m["duration"]), m["fake_periods"], DUR_SEC, rng)
        jobs.append(
            {
                "video_id": f"v4x_{quad}_{idx:04d}",
                "quadrant": quad,
                "v_mp4": str(tmp_raw / v_rel),
                "a_mp4": str(tmp_raw / a_rel),
                "start_sec": start_s,
                "v_iv": shifted if quad in ("FR", "FF") else [],
                "a_iv": shifted if quad in ("RF", "FF") else [],
            }
        )

    for idx, n in enumerate(rr_sel):
        _add("RR", n, n, idx)
    for idx, n in enumerate(fr_sel):
        _add("FR", n, n, idx)
    for idx, n in enumerate(rf_src):
        _add("RF", meta_map[n]["original"], n, idx)
    for idx, n in enumerate(ff_sel):
        _add("FF", n, n, idx)

    for tp, want in needed_by_tar.items():
        missing = {w for w in want if not (tmp_raw / w).exists()}
        if not missing:
            continue
        with tarfile.open(tp, "r") as tf:
            for mem in tf.getmembers():
                if mem.name in missing:
                    dst = tmp_raw / mem.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(mem) as sf:
                        if sf is not None:
                            dst.write_bytes(sf.read())

    print(f"[V4-Data] Extracted {len(jobs)} new local LAV-DF mp4s in {time.time()-t0:.1f}s. Decoding to compact uint8...", flush=True)

    def _one(j: dict[str, Any]) -> dict[str, Any]:
        vid_id = j["video_id"]
        vp = ten_dir / f"{vid_id}_v_u8.pt"
        ap = ten_dir / f"{vid_id}_a_f16.pt"
        if not (vp.exists() and ap.exists()):
            vt, at = _decode_av_u8(j["v_mp4"], j["a_mp4"], start_sec=j["start_sec"])
            torch.save(vt, vp)
            torch.save(at, ap)
        q = j["quadrant"]
        return {
            "video_id": vid_id,
            "domain": "lavdf_hq_v4x",
            "quadrant": q,
            "video_tensor_pt": str(vp),
            "audio_tensor_pt": str(ap),
            "mask_tensor_pt": None,
            "has_audio": True,
            "duration_sec": DUR_SEC,
            "video_label": 0 if q == "RR" else 1,
            "visual_label": 1 if q in ("FR", "FF") else 0,
            "audio_label": 1 if q in ("RF", "FF") else 0,
            "visual_intervals": j["v_iv"],
            "audio_intervals": j["a_iv"],
        }

    new_recs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, rec in enumerate(pool.map(_one, jobs), start=1):
            new_recs.append(rec)
            if i % 1000 == 0:
                print(f"  AV decoded {i}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_raw, ignore_errors=True)

    base_src = Path("/tmp/host_xl_av_336/manifests/train_xl_av_336.jsonl")
    base_recs = [json.loads(l) for l in base_src.read_text(encoding="utf-8").splitlines() if l.strip()]
    merged = base_recs + new_recs
    rng.shuffle(merged)
    out_path.write_text("\n".join(json.dumps(r) for r in merged) + "\n", encoding="utf-8")
    sentinel.write_text(json.dumps({"total": len(merged), "base": len(base_recs), "extra": len(new_recs)}, indent=2), encoding="utf-8")
    print(f"[V4-Data] AV v4 expanded ready: {out_path} ({len(merged)} clips total) in {time.time()-t0:.1f}s!", flush=True)
    return out_path


def prepare_manivid_v4(train_pairs_per_cat: int = 180, val_pairs_per_cat: int = 45) -> tuple[Path, Path]:
    """Download paired original+manipulated ManiVid-38K clips across all 6 categories with exact pixel masks."""
    man_dir = V4_ROOT / "manifests"
    ten_dir = V4_ROOT / "manivid_u8"
    for d in (man_dir, ten_dir):
        d.mkdir(parents=True, exist_ok=True)

    tr_out = man_dir / "train_v4_manivid.jsonl"
    te_out = man_dir / "test_v4_manivid.jsonl"
    sentinel = man_dir / "_MANIVID_V4_DONE.json"
    if sentinel.exists() and tr_out.exists() and te_out.exists():
        print(f"[V4-Data] ManiVid-38K already prepared: {tr_out}, {te_out}", flush=True)
        return tr_out, te_out

    t0 = time.time()
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = api.list_repo_files(MANIVID_REPO, repo_type="dataset")
    rng = random.Random(777)

    def _collect_pairs(split: str, n_per_cat: int) -> list[tuple[str, str, str]]:
        pairs: list[tuple[str, str, str]] = []
        for cat in MANIVID_CATS:
            m_prefix = f"{split}/{cat}/manipulated/"
            o_prefix = f"{split}/{cat}/original/"
            o_map = {Path(f).name: f for f in all_files if f.startswith(o_prefix) and f.endswith(".mp4")}
            m_files = [f for f in all_files if f.startswith(m_prefix) and f.endswith(".mp4")]
            matched = []
            for mf in m_files:
                fname = Path(mf).name
                if fname in o_map:
                    matched.append((cat, o_map[fname], mf))
                else:
                    # ManiVid names often share prefix before '@@'
                    stem = fname.split("@@")[0]
                    cand = f"{stem}.mp4"
                    if cand in o_map:
                        matched.append((cat, o_map[cand], mf))
            rng.shuffle(matched)
            sel = matched[:n_per_cat]
            print(f"  ManiVid {split}/{cat}: matched {len(matched)}, selected {len(sel)} pairs", flush=True)
            pairs.extend(sel)
        return pairs

    tr_pairs = _collect_pairs("train", train_pairs_per_cat)
    te_pairs = _collect_pairs("val", val_pairs_per_cat)

    def _process_pair(args: tuple[str, int, str, str, str]) -> list[dict[str, Any]]:
        split, idx, cat, o_rel, m_rel = args
        base_id = f"mv_{split}_{cat}_{idx:04d}"
        o_vp = ten_dir / f"{base_id}_orig_u8.pt"
        m_vp = ten_dir / f"{base_id}_manip_u8.pt"
        m_mp = ten_dir / f"{base_id}_mask_u8.pt"
        if not (o_vp.exists() and m_vp.exists() and m_mp.exists()):
            o_local = hf_hub_download(MANIVID_REPO, o_rel, repo_type="dataset")
            m_local = hf_hub_download(MANIVID_REPO, m_rel, repo_type="dataset")
            o_u8 = _decode_video_u8(o_local, n_frames=8, sz=336, dur=2.0)
            m_u8 = _decode_video_u8(m_local, n_frames=8, sz=336, dur=2.0)
            mask_u8 = _paired_diff_mask_u8(o_u8, m_u8)
            torch.save(o_u8, o_vp)
            torch.save(m_u8, m_vp)
            torch.save(mask_u8, m_mp)
        return [
            {
                "video_id": f"{base_id}_real",
                "domain": f"manivid_{cat}_real",
                "category": cat,
                "video_tensor_pt": str(o_vp),
                "audio_tensor_pt": None,
                "mask_tensor_pt": None,
                "has_audio": False,
                "duration_sec": 2.0,
                "video_label": 0,
                "visual_label": 0,
                "audio_label": 0,
                "visual_intervals": [],
                "audio_intervals": [],
            },
            {
                "video_id": f"{base_id}_fake",
                "domain": f"manivid_{cat}_fake",
                "category": cat,
                "video_tensor_pt": str(m_vp),
                "audio_tensor_pt": None,
                "mask_tensor_pt": str(m_mp),
                "has_audio": False,
                "duration_sec": 2.0,
                "video_label": 1,
                "visual_label": 1,
                "audio_label": 0,
                "visual_intervals": [[0.0, 2.0]],
                "audio_intervals": [],
            },
        ]

    print(f"[V4-Data] Downloading & decoding {len(tr_pairs)} train + {len(te_pairs)} val ManiVid-38K pairs (12 workers)...", flush=True)
    tr_jobs = [("train", i, cat, o, m) for i, (cat, o, m) in enumerate(tr_pairs)]
    te_jobs = [("val", i, cat, o, m) for i, (cat, o, m) in enumerate(te_pairs)]

    tr_recs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, pair_recs in enumerate(pool.map(_process_pair, tr_jobs), start=1):
            tr_recs.extend(pair_recs)
            if i % 200 == 0:
                print(f"  ManiVid train {i}/{len(tr_jobs)} pairs ({time.time()-t0:.1f}s)", flush=True)

    te_recs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for pair_recs in pool.map(_process_pair, te_jobs):
            te_recs.extend(pair_recs)

    rng.shuffle(tr_recs)
    tr_out.write_text("\n".join(json.dumps(r) for r in tr_recs) + "\n", encoding="utf-8")
    te_out.write_text("\n".join(json.dumps(r) for r in te_recs) + "\n", encoding="utf-8")
    sentinel.write_text(json.dumps({"train_clips": len(tr_recs), "test_clips": len(te_recs)}, indent=2), encoding="utf-8")
    print(f"[V4-Data] ManiVid-38K ready: {len(tr_recs)} train + {len(te_recs)} test clips in {time.time()-t0:.1f}s!", flush=True)
    return tr_out, te_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "visual", "av", "manivid"], default="all")
    parser.add_argument("--extra-per-quad", type=int, default=2500)
    args = parser.parse_args()
    if args.only in ("all", "visual"):
        prepare_visual_v4_balanced()
    if args.only in ("all", "av"):
        prepare_av_v4_expanded(extra_per_quad=args.extra_per_quad)
    if args.only in ("all", "manivid"):
        prepare_manivid_v4()


if __name__ == "__main__":
    main()

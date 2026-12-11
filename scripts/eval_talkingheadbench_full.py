#!/usr/bin/env python3
"""Full 6-Generator Official TalkingHeadBench (2024-2026) Zero-Shot Evaluation on RTX 5090.

Evaluates trained FF++-only CLIP-ViT-L/14 and DINOv3-ViT-L/16 checkpoints strictly zero-shot
across ALL SIX TalkingHeadBench (Xiong et al., arXiv:2505.24866) manipulation generators:
  1. LivePortrait (2024)
  2. Hallo (2024 Diffusion)
  3. Hallo2 (2025 Diffusion)
  4. EmoPortrait (Diffusion)
  5. AniPortraitVideo (Video-Driven Diffusion)
  6. AniPortraitAudio (Audio-Driven Diffusion)

Paired against the official held-out FaceForensics++ Test pristine reals (120 clips, IDs 860..999,
matching `real/real_dataset_split_official_ff++.json`) under each model's frozen conformal threshold.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import torch

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.metrics.evaluation import compute_auroc, compute_eer
from host_forensics.models.host_model import HoSTForensicsModel

THB_REPO = "luchaoqi/TalkingHeadBench"
THB_GENERATORS = [
    "LivePortrait",
    "Hallo",
    "Hallo2",
    "EmoPortrait",
    "AniPortraitVideo",
    "AniPortraitAudio",
]

MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def _decode_video_tensor(mp4_path: str, num_frames: int = 8, img_size: int = 256, dur: float = 2.0) -> torch.Tensor:
    ffmpeg = _resolve_media_bin("ffmpeg")
    fps = float(num_frames) / dur
    vf = (
        f"fps={fps:.4f},"
        f"scale={img_size}:{img_size}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={img_size}:{img_size}"
    )
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-t", f"{dur + 0.3:.2f}", "-i", mp4_path,
         "-vf", vf, "-frames:v", str(num_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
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


def prepare_thb_full_manifest(data_root: Path, n_per_gen: int = 100) -> Path:
    ready = data_root / "_READY_THB_FULL_6GEN.json"
    man_path = data_root / "thb_full_6gen_test.jsonl"
    if ready.exists() and man_path.exists():
        print(f"[THB-Full] Reusing cached manifest: {man_path}", flush=True)
        return man_path

    t0 = time.time()
    ten_dir = data_root / "tensors"
    ten_dir.mkdir(parents=True, exist_ok=True)

    # Reuse all 120 held-out FF++ Test HQ reals (IDs 860..999) from test_talkingheadbench.jsonl
    thb_prev = Path("/tmp/ffpp_sota_v2_mtcnn/manifests/test_talkingheadbench.jsonl")
    prev_rows = [json.loads(l) for l in thb_prev.read_text().splitlines() if l.strip()]
    reals = [r for r in prev_rows if r["video_label"] == 0]

    records: list[dict[str, Any]] = []
    for r in reals:
        records.append({
            "video_id": r["video_id"],
            "domain": "thb_real_ffpp_hq",
            "generator": "Real_Original",
            "video_tensor_pt": r["video_tensor_pt"],
            "audio_tensor_pt": None,
            "has_audio": False,
            "duration_sec": 2.0,
            "video_label": 0,
            "visual_label": 0,
            "audio_label": 0,
            "mask_tensor_pt": None,
            "visual_intervals": [],
            "audio_intervals": [],
        })

    api = HfApi()
    all_files = api.list_repo_files(THB_REPO, repo_type="dataset")
    jobs: list[tuple[str, int, str]] = []
    for g in THB_GENERATORS:
        prefix = f"fake/{g}/"
        mp4s = sorted(f for f in all_files if f.startswith(prefix) and f.lower().endswith(".mp4"))
        rng = random.Random(42)
        rng.shuffle(mp4s)
        for idx, rel in enumerate(mp4s[:n_per_gen]):
            jobs.append((g, idx, rel))
    print(f"[THB-Full] Downloading & decoding {len(jobs)} clips across 6 TalkingHeadBench generators...", flush=True)

    def _dl_and_decode(job: tuple[str, int, str]) -> dict[str, Any]:
        g, idx, rel = job
        vid = f"thb_{g}_{idx:03d}"
        pt_path = ten_dir / f"{vid}.pt"
        if not pt_path.exists():
            local_mp4 = hf_hub_download(THB_REPO, rel, repo_type="dataset")
            t = _decode_video_tensor(local_mp4, num_frames=8, img_size=256, dur=2.0)
            torch.save(t, pt_path)
        return {
            "video_id": vid,
            "domain": f"thb_{g}",
            "generator": g,
            "video_tensor_pt": str(pt_path),
            "audio_tensor_pt": None,
            "has_audio": False,
            "duration_sec": 2.0,
            "video_label": 1,
            "visual_label": 1,
            "audio_label": 0,
            "mask_tensor_pt": None,
            "visual_intervals": [[0.0, 2.0]],
            "audio_intervals": [],
        }

    with ThreadPoolExecutor(max_workers=12) as pool:
        fake_recs = list(pool.map(_dl_and_decode, jobs))
    records.extend(fake_recs)

    with open(man_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    ready.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "total_clips": len(records)}, indent=2))
    print(f"[THB-Full] Ready: {len(records)} clips ({len(reals)} real + {len(fake_recs)} fake) in {time.time() - t0:.1f}s", flush=True)
    return man_path


@torch.inference_mode()
def eval_ckpt(label: str, cfg_path: Path, ckpt_path: Path, manifest: Path, device: torch.device, strict_shdc: bool = False) -> dict[str, Any]:
    cfg = HoSTConfig.from_yaml(cfg_path)
    if strict_shdc:
        cfg.shdc.strict_affine_invariance = True
        cfg.shdc.dual_host_norm = False
    model = HoSTForensicsModel(cfg)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    ds = UnifiedForensicManifestDataset(manifest, num_frames=8, img_size=cfg.backbone.img_size, clip_duration_sec=2.0)
    gens = [str(r["generator"]) for r in ds.records]
    loader = build_optimized_dataloader(ds, batch_size=8, shuffle=False, device=device, num_workers=0)

    probs, labels = [], []
    for batch in loader:
        v = batch["video"].to(device, non_blocking=True)
        ha = torch.zeros(v.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(v, audio=None, has_audio=ha, duration_sec=2.0)
        probs.extend(out.calibrated_prob.float().cpu().tolist())
        labels.extend(batch["targets"].video_label.tolist())

    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.float64)
    g_arr = np.asarray(gens)

    real_mask = y_arr < 0.5
    real_far = float((p_arr[real_mask] >= 0.5).mean())
    per_gen, aucs = {}, []
    for g in THB_GENERATORS:
        m = real_mask | (g_arr == g)
        auc = compute_auroc(y_arr[m], p_arr[m])
        tpr = float((p_arr[g_arr == g] >= 0.5).mean())
        aucs.append(auc)
        per_gen[g] = {"auroc": round(100.0 * auc, 2), "tpr_at_fixed_thresh": round(100.0 * tpr, 2)}

    del model
    torch.cuda.empty_cache()
    return {
        "label": label,
        "backbone": cfg.backbone.visual_name,
        "mean_6gen_auroc": round(100.0 * float(np.mean(aucs)), 2),
        "pooled_auroc": round(100.0 * compute_auroc(y_arr, p_arr), 2),
        "pooled_eer": round(100.0 * compute_eer(y_arr, p_arr), 2),
        "real_far_at_fixed_thresh": round(100.0 * real_far, 2),
        "per_generator": per_gen,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 6-Generator TalkingHeadBench Zero-Shot Evaluation")
    parser.add_argument("--data-root", type=str, default="/tmp/thb_full_eval")
    parser.add_argument("--out-json", type=str, default="paper/figures/thb_full_6gen_results.json")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    manifest = prepare_thb_full_manifest(Path(args.data_root), n_per_gen=100)
    if args.prepare_only:
        print("[THB-Full] --prepare-only complete.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = [
        ("HoST-MoE CLIP-L/14 (Dual-Host-Norm + SBV)", Path("configs/rtx5090_ffpp_sota.yaml"), Path("checkpoints/ffpp_sota_v2/host_moe_v2_dual_norm/host_moe_calibrated.pt"), False),
        ("HoST-MoE CLIP-L/14 (Strict SHDC)", Path("configs/rtx5090_ffpp_sota.yaml"), Path("checkpoints/ffpp_sota_v2/host_moe_v2_strict_shdc/host_moe_calibrated.pt"), True),
        ("HoST-MoE DINOv3-L/16 (Dual-Host-Norm + SBV)", Path("configs/rtx5090_ffpp_dinov3.yaml"), Path("checkpoints/ffpp_dinov3/host_moe_v2_dual_norm/host_moe_calibrated.pt"), False),
        ("HoST-MoE DINOv3-L/16 (Strict SHDC)", Path("configs/rtx5090_ffpp_dinov3.yaml"), Path("checkpoints/ffpp_dinov3/host_moe_v2_strict_shdc/host_moe_calibrated.pt"), True),
    ]
    results = []
    for label, cfg_p, ckpt_p, is_strict in candidates:
        if ckpt_p.exists():
            print(f"\n[THB-Full] Evaluating {label}...", flush=True)
            res = eval_ckpt(label, cfg_p, ckpt_p, manifest, device, strict_shdc=is_strict)
            results.append(res)
            print(json.dumps(res, indent=2), flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"benchmark": "TalkingHeadBench Full 6-Generator (720 clips, Zero-Shot)", "models": results}, indent=2), encoding="utf-8")
    print(f"[THB-Full] Saved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

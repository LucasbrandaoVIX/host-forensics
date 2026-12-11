#!/usr/bin/env python3
"""Zero-Shot SOTA Evaluation on Modern DF40 Manipulation Generators (InSwapper, HeyGen, FaceDancer, etc.).

Downloads 9 diverse modern test generators from `ohjoonhee/DF40-Fake-Videos` (NeurIPS 2024 DF40):
  - Face Swaps: InSwapper (InsightFace), FaceDancer, DeepFaceLab
  - Commercial Avatar / Talking Head: HeyGen, SadTalker, One-Shot
  - Neural Reenactment / Motion Transfer: HyperReenact, MCNet, TPSM

Pairs them with held-out FF++ Test pristine reals (IDs 860..999, zero identity overlap) and evaluates
our trained CLIP-ViT-L/14 and DINOv3-ViT-L/16 checkpoints strictly zero-shot under their frozen
conformal thresholds (zero test-time tuning).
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
import zipfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download
import numpy as np
import torch

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD, _resolve_media_bin
from host_forensics.metrics.evaluation import compute_auroc, compute_eer, compute_mid_ffd_metrics
from host_forensics.models.host_model import HoSTForensicsModel

DF40_REPO = "ohjoonhee/DF40-Fake-Videos"
DF40_GENERATORS = [
    ("InSwapper", "test/inswap.zip", "Face Swap"),
    ("HeyGen", "test/heygen.zip", "Commercial Avatar/Lip-Sync"),
    ("FaceDancer", "test/facedancer.zip", "Face Swap"),
    ("BlendFace", "test/blendface.zip", "Face Swap"),
    ("SimSwap", "test/simswap.zip", "Face Swap"),
    ("UniFace", "test/uniface.zip", "Unified Swap"),
    ("MobileSwap", "test/mobileswap.zip", "Face Swap"),
    ("FSGAN", "test/fsgan.zip", "Face Swap/Reenact"),
    ("DeepFaceLab", "test/deepfacelab.zip", "Production Face Swap"),
    ("SadTalker", "test/sadtalker.zip", "Audio Talking Head"),
    ("HyperReenact", "test/hyperreenact.zip", "Neural Reenactment"),
    ("MCNet", "test/mcnet.zip", "Neural Reenactment"),
    ("TPSM", "test/tpsm.zip", "Motion Transfer"),
    ("OneShot", "test/one_shot.zip", "Talking Head"),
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


def prepare_df40_manifests(data_root: Path, n_per_gen: int = 40) -> Path:
    ready = data_root / "_READY_DF40_14_V2.json"
    man_path = data_root / "df40_zeroshot_14gen_test.jsonl"
    if ready.exists() and man_path.exists():
        print(f"[DF40] Reusing cached manifest: {man_path}", flush=True)
        return man_path

    t0 = time.time()
    raw_dir = data_root / "raw_mp4"
    ten_dir = data_root / "tensors"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ten_dir.mkdir(parents=True, exist_ok=True)

    # Reuse held-out FF++ Test HQ reals (IDs 860..999, 40 clips) as clean reference reals
    ffpp_test = Path("/tmp/ffpp_sota_v2_mtcnn/manifests/test_ffpp.jsonl")
    real_rows = [json.loads(l) for l in ffpp_test.read_text().splitlines() if l.strip()]
    real_hq = [r for r in real_rows if r["video_label"] == 0 and "hq" in r["domain"]][:40]

    records: list[dict[str, Any]] = []
    for r in real_hq:
        records.append({
            "video_id": r["video_id"],
            "domain": "df40_real_ffpp_hq",
            "generator": "Real_Original",
            "family": "Authentic",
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

    jobs: list[dict[str, Any]] = []
    for gen_name, zip_rel, family in DF40_GENERATORS:
        print(f"[DF40] Downloading {gen_name} ({zip_rel})...", flush=True)
        zpath = hf_hub_download(DF40_REPO, zip_rel, repo_type="dataset")
        gdir = raw_dir / gen_name
        gdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            mp4s = sorted(m for m in zf.namelist() if m.lower().endswith(".mp4") and not m.startswith("__MACOSX"))
            rng = random.Random(42)
            rng.shuffle(mp4s)
            sel = mp4s[:n_per_gen]
            for idx, mem in enumerate(sel):
                dst = gdir / f"{gen_name}_{idx:03d}.mp4"
                if not dst.exists():
                    dst.write_bytes(zf.read(mem))
                jobs.append({
                    "video_id": f"df40_{gen_name}_{idx:03d}",
                    "generator": gen_name,
                    "family": family,
                    "mp4": str(dst),
                })
        print(f"[DF40] Extracted {min(len(sel), n_per_gen)}/{len(mp4s)} clips for {gen_name}", flush=True)

    def _proc(job: dict[str, Any]) -> dict[str, Any]:
        pt_path = ten_dir / f"{job['video_id']}.pt"
        if not pt_path.exists():
            t = _decode_video_tensor(job["mp4"], num_frames=8, img_size=256, dur=2.0)
            torch.save(t, pt_path)
        return {
            "video_id": job["video_id"],
            "domain": f"df40_{job['generator']}",
            "generator": job["generator"],
            "family": job["family"],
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
        fake_recs = list(pool.map(_proc, jobs))
    records.extend(fake_recs)

    with open(man_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    ready.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "total_clips": len(records)}, indent=2))
    print(f"[DF40] Manifest ready with {len(records)} clips ({len(real_hq)} real + {len(fake_recs)} fake across {len(DF40_GENERATORS)} generators) in {time.time() - t0:.1f}s", flush=True)
    return man_path


@torch.inference_mode()
def evaluate_ckpt_on_df40(
    label: str,
    cfg_path: Path,
    ckpt_path: Path,
    manifest: Path,
    device: torch.device,
    strict_shdc: bool = False,
) -> dict[str, Any]:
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
    per_gen = {}
    aucs = []
    for gname, _, fam in DF40_GENERATORS:
        m = real_mask | (g_arr == gname)
        auc = compute_auroc(y_arr[m], p_arr[m])
        tpr = float((p_arr[g_arr == gname] >= 0.5).mean())
        aucs.append(auc)
        per_gen[gname] = {"family": fam, "auroc": round(100.0 * auc, 2), "tpr_at_fixed_thresh": round(100.0 * tpr, 2)}

    del model
    torch.cuda.empty_cache()
    return {
        "label": label,
        "backbone": cfg.backbone.visual_name,
        "mean_14gen_auroc": round(100.0 * float(np.mean(aucs)), 2),
        "pooled_auroc": round(100.0 * compute_auroc(y_arr, p_arr), 2),
        "pooled_eer": round(100.0 * compute_eer(y_arr, p_arr), 2),
        "real_far_at_fixed_thresh": round(100.0 * real_far, 2),
        "per_generator": per_gen,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Shot DF40 9-Generator SOTA Evaluation")
    parser.add_argument("--data-root", type=str, default="/tmp/df40_zeroshot_eval")
    parser.add_argument("--out-json", type=str, default="paper/figures/df40_zeroshot_results.json")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    manifest = prepare_df40_manifests(Path(args.data_root), n_per_gen=40)
    if args.prepare_only:
        print("[DF40] --prepare-only complete.", flush=True)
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
            print(f"\n[DF40] Evaluating {label}...", flush=True)
            res = evaluate_ckpt_on_df40(label, cfg_p, ckpt_p, manifest, device, strict_shdc=is_strict)
            results.append(res)
            print(json.dumps(res, indent=2), flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"benchmark": "DF40 14 Modern Unseen Generators (Zero-Shot)", "models": results}, indent=2), encoding="utf-8")
    print(f"[DF40] Saved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

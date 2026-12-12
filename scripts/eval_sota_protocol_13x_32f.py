#!/usr/bin/env python3
"""Streaming RTX 5090 evaluation under exact SOTA Binary Protocol (1.3x tight face crop + 32 frames).

Streams raw HQ MP4 videos in 64-video chunks (<1.5 GB RAM peak, zero OpenCV thread deadlocks via
ProcessPoolExecutor + sequential cap.grab()) and evaluates BOTH models (`HoST-MoE v3 CLIP-L/14` and
`HoST-MoE v2 DINOv3-L/16`) simultaneously on the RTX 5090 across all 6 visual benchmarks:
  - Celeb-DF-v2 (240 HQ videos)
  - Google DFD (240 HQ videos)
  - FaceShifter (240 HQ videos)
  - DF40-14 Modern Generators (680 HQ videos)
  - TalkingHeadBench-6 Official Test (318 HQ videos)
  - 2025 ByteDance/LatentSync-1.6 (75 HQ videos)

Protocols compared on the exact same videos:
  1. 2.0x / 8f         : Native host-context framing, 8 uniform frames
  2. 2.0x / 32f        : Native host-context framing, 32 frames (4x8 windows mean)
  3. 1.3x / 32f        : Exact SOTA binary protocol (1.3x tight MTCNN face crop + 32 frames)
  4. Dual / 32f        : Zero-retraining 50/50 fusion of 1.3x + 2.0x scores (32 frames)
  5. Dual / 32f (Max)  : Window-max pooling (for short localized splices like 1.1s LatentSync)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import os
from pathlib import Path
import random
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2
from facenet_pytorch import MTCNN
import numpy as np
import torch
import torch.nn.functional as F

from host_forensics.config import HoSTConfig
from host_forensics.data.video_io import IMAGENET_MEAN, IMAGENET_STD
from host_forensics.metrics.evaluation import compute_auroc, compute_eer
from host_forensics.models.host_model import HoSTForensicsModel

MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

DF40_GENS = [
    ("InSwapper", "Face Swap"),
    ("FaceDancer", "Face Swap"),
    ("BlendFace", "Face Swap"),
    ("SimSwap", "Face Swap"),
    ("UniFace", "Face Swap"),
    ("MobileSwap", "Face Swap"),
    ("FSGAN", "Face Swap"),
    ("DeepFaceLab", "Face Swap"),
    ("HeyGen", "Reenactment/Avatar"),
    ("SadTalker", "Reenactment/Avatar"),
    ("HyperReenact", "Reenactment/Avatar"),
    ("MCNet", "Reenactment/Avatar"),
    ("TPSM", "Reenactment/Avatar"),
    ("OneShot", "Reenactment/Avatar"),
]

THB_GENS = [
    "LivePortrait",
    "Hallo",
    "Hallo2",
    "EmoPortrait",
    "AniPortraitVideo",
    "AniPortraitAudio",
]


def _load_model(cfg: HoSTConfig, ckpt: Path, device: torch.device) -> HoSTForensicsModel:
    model = HoSTForensicsModel(cfg)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def _decode_32_frames_worker(mp4_path: str) -> tuple[str, np.ndarray | None]:
    """Sequential grab-based decoder (fast, never stalls on H.264 random seek, caps at 400 frames)."""
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        return mp4_path, None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    num_frames = 32
    max_short_side = 384

    # Cap span to first 320 frames (~10-13 seconds) so long DFD/CelebDF clips decode in <30ms
    effective_total = min(total, 320) if total > 0 else 160
    if effective_total < num_frames:
        target_set = None
    else:
        target_idxs = np.linspace(0, effective_total - 1, num_frames, dtype=int)
        target_set = set(int(i) for i in target_idxs)

    frames: list[np.ndarray] = []
    idx = 0
    while idx < effective_total:
        if target_set is None or idx in target_set:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            h, w = bgr.shape[:2]
            sc = min(1.0, float(max_short_side) / float(max(1, min(h, w))))
            if sc < 0.99:
                bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()

    if not frames:
        return mp4_path, None
    if len(frames) > num_frames:
        sel = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
        frames = [frames[i] for i in sel]
    elif len(frames) < num_frames:
        sel = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
        frames = [frames[i] for i in sel]
    return mp4_path, np.stack(frames, axis=0)


def _detect_face_box(mtcnn: MTCNN, frames_rgb: np.ndarray) -> tuple[float, float, float]:
    t, h, w, _ = frames_rgb.shape
    det_scale = min(1.0, 240.0 / float(max(h, w)))
    dw = max(64, int(round(w * det_scale)))
    dh = max(64, int(round(h * det_scale)))
    img = frames_rgb[t // 2]
    if det_scale < 0.99:
        img = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_LINEAR)
    boxes, probs = mtcnn.detect(img)
    if boxes is not None and len(boxes) > 0:
        best_i = int(np.argmax(probs)) if probs is not None else 0
        x1, y1, x2, y2 = boxes[best_i]
        inv = 1.0 / det_scale
        cx = 0.5 * (x1 + x2) * inv
        cy = 0.5 * (y1 + y2) * inv
        fs = max((x2 - x1) * inv, (y2 - y1) * inv)
        if fs >= 16.0:
            return float(cx), float(cy), float(fs)
    m = float(min(h, w))
    return 0.5 * w, 0.45 * h, 0.42 * m


def _make_crop_tensor_gpu(
    frames_rgb: np.ndarray,
    cx: float,
    cy: float,
    face_side: float,
    expand_ratio: float,
    out_size: int,
    device: torch.device,
    mean_gpu: torch.Tensor,
    std_gpu: torch.Tensor,
) -> torch.Tensor:
    _, h, w, _ = frames_rgb.shape
    side = int(round(face_side * expand_ratio))
    side = max(32, min(side, h, w))
    x0 = max(0, min(int(round(cx - 0.5 * side)), w - side))
    y0 = max(0, min(int(round(cy - 0.5 * side)), h - side))
    crop = np.ascontiguousarray(frames_rgb[:, y0 : y0 + side, x0 : x0 + side, :])
    ten = torch.from_numpy(crop).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    if side != out_size:
        ten = F.interpolate(ten, size=(out_size, out_size), mode="bicubic", align_corners=False)
    return ten.clamp_(0.0, 1.0).sub_(mean_gpu).div_(std_gpu)


def _collect_benchmarks() -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    rng = random.Random(42)
    cd_root = Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--gonnerthetooner--deepfake_video_data/snapshots/*"))[0])
    ff_root = Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--gonnerthetooner--FaceForensics/snapshots/*"))[0])
    thb_root = Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--luchaoqi--TalkingHeadBench/snapshots/*"))[0])

    cd_real = sorted(glob.glob(str(cd_root / "celebdf_v2/Celeb-real/*.mp4")) + glob.glob(str(cd_root / "celebdf_v2/YouTube-real/*.mp4")))
    cd_fake = sorted(glob.glob(str(cd_root / "celebdf_v2/Celeb-synthesis/*.mp4")))
    rng.shuffle(cd_real)
    rng.shuffle(cd_fake)
    celebdf = (
        [{"path": p, "label": 0, "gen": "Real"} for p in cd_real[:120]]
        + [{"path": p, "label": 1, "gen": "Celeb-DF-v2"} for p in cd_fake[:120]]
    )

    dfd_real = sorted(glob.glob(str(cd_root / "google_dfd/DFD_original sequences/*.mp4")))
    dfd_fake = sorted(glob.glob(str(cd_root / "google_dfd/DFD_manipulated_sequences/**/*.mp4"), recursive=True))
    rng.shuffle(dfd_real)
    rng.shuffle(dfd_fake)
    dfd = (
        [{"path": p, "label": 0, "gen": "Real"} for p in dfd_real[:120]]
        + [{"path": p, "label": 1, "gen": "Google_DFD"} for p in dfd_fake[:120]]
    )

    orig_all = sorted(glob.glob(str(ff_root / "**/original/*.mp4"), recursive=True))
    ff_test_reals = sorted([p for p in orig_all if Path(p).stem.isdigit() and int(Path(p).stem) >= 860])[:120]

    fs_all = sorted(glob.glob(str(ff_root / "**/FaceShifter/*.mp4"), recursive=True))
    faceshifter = (
        [{"path": p, "label": 0, "gen": "Real"} for p in ff_test_reals]
        + [{"path": p, "label": 1, "gen": "FaceShifter"} for p in fs_all[:120]]
    )

    df40 = [{"path": p, "label": 0, "gen": "Real"} for p in ff_test_reals]
    for gname, fam in DF40_GENS:
        for p in sorted(glob.glob(f"/tmp/df40_zeroshot_eval/raw_mp4/{gname}/*.mp4")):
            df40.append({"path": p, "label": 1, "gen": gname, "family": fam})

    thb = [{"path": p, "label": 0, "gen": "Real"} for p in ff_test_reals]
    for gname in THB_GENS:
        for p in sorted(glob.glob(str(thb_root / f"fake/{gname}/test/*.mp4"))):
            thb.append({"path": p, "label": 1, "gen": gname})

    s25_rr = sorted(glob.glob("/tmp/stress_2025_benchmark/raw_mp4/*_RR.mp4"))
    s25_loc = sorted(glob.glob("/tmp/stress_2025_benchmark/raw_mp4/*_FR.mp4"))
    s25_full = sorted(glob.glob("/tmp/stress_2025_benchmark/raw_mp4/*_FF_full.mp4"))
    latentsync = (
        [{"path": p, "label": 0, "gen": "Real"} for p in s25_rr]
        + [{"path": p, "label": 1, "gen": "LatentSync_Loc"} for p in s25_loc]
        + [{"path": p, "label": 1, "gen": "LatentSync_Full"} for p in s25_full]
    )

    benches = {
        "celebdf": celebdf,
        "dfd": dfd,
        "faceshifter": faceshifter,
        "df40_14": df40,
        "thb_6gen": thb,
        "latentsync_2025": latentsync,
    }
    unique_paths = sorted({r["path"] for recs in benches.values() for r in recs})
    return unique_paths, benches


def _eval_bench_scores(
    benches: dict[str, list[dict[str, Any]]],
    scores: dict[str, dict[str, float]],
    key_logit: str,
    key_prob: str | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for bname, recs in benches.items():
        valid = [r for r in recs if r["path"] in scores]
        y = np.asarray([r["label"] for r in valid], dtype=np.float64)
        s = np.asarray([scores[r["path"]][key_logit] for r in valid], dtype=np.float64)
        gens = np.asarray([r["gen"] for r in valid])
        real_m = y < 0.5
        far = None
        if key_prob is not None:
            pr = np.asarray([scores[r["path"]][key_prob] for r in valid], dtype=np.float64)
            far = round(100.0 * float((pr[real_m] >= 0.5).mean()), 2)

        if bname in ("celebdf", "dfd", "faceshifter"):
            summary[bname] = {
                "n_videos": len(valid),
                "auroc": round(100.0 * compute_auroc(y, s), 2),
                "eer": round(100.0 * compute_eer(y, s), 2),
                "real_far": far,
            }
        elif bname == "df40_14":
            per_gen, all_aucs, swap_aucs, reenact_aucs = {}, [], [], []
            for gname, fam in DF40_GENS:
                m = real_m | (gens == gname)
                if not (gens == gname).any():
                    continue
                auc = compute_auroc(y[m], s[m])
                all_aucs.append(auc)
                if fam == "Face Swap":
                    swap_aucs.append(auc)
                else:
                    reenact_aucs.append(auc)
                per_gen[gname] = round(100.0 * auc, 2)
            summary[bname] = {
                "mean_14gen_auroc": round(100.0 * float(np.mean(all_aucs)), 2),
                "mean_swap_8gen": round(100.0 * float(np.mean(swap_aucs)), 2),
                "mean_reenact_6gen": round(100.0 * float(np.mean(reenact_aucs)), 2),
                "real_far": far,
                "per_generator": per_gen,
            }
        elif bname == "thb_6gen":
            per_gen, aucs = {}, []
            for gname in THB_GENS:
                m = real_m | (gens == gname)
                if not (gens == gname).any():
                    continue
                auc = compute_auroc(y[m], s[m])
                aucs.append(auc)
                per_gen[gname] = round(100.0 * auc, 2)
            summary[bname] = {
                "mean_6gen_auroc": round(100.0 * float(np.mean(aucs)), 2),
                "real_far": far,
                "per_generator": per_gen,
            }
        elif bname == "latentsync_2025":
            out_ls: dict[str, Any] = {"real_far": far}
            for tag in ("LatentSync_Full", "LatentSync_Loc"):
                m = real_m | (gens == tag)
                if (gens == tag).any():
                    out_ls[tag] = round(100.0 * compute_auroc(y[m], s[m]), 2)
            summary[bname] = out_ls
    return summary


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unique_paths, benches = _collect_benchmarks()
    print(f"[SOTA-Protocol] Collected {len(unique_paths)} unique raw HQ MP4 videos across 6 benchmarks.", flush=True)

    # Load MTCNN + BOTH models onto RTX 5090 once (~2 GB VRAM total)
    mtcnn = MTCNN(keep_all=False, device=device)
    specs = [
        ("v3_clip", "HoST-MoE v3 CLIP-L/14 (Diff-SBV)", Path("configs/rtx5090_ffpp_sota.yaml"), Path("checkpoints/diff_sbv_v3/host_moe_v3_clip/host_moe_calibrated.pt")),
        ("v2_dinov3", "HoST-MoE v2 DINOv3-L/16 (Dual-Host)", Path("configs/rtx5090_ffpp_dinov3.yaml"), Path("checkpoints/ffpp_dinov3/host_moe_v2_dual_norm/host_moe_calibrated.pt")),
    ]
    models: dict[str, tuple[HoSTForensicsModel, int]] = {}
    scores_by_model: dict[str, dict[str, dict[str, float]]] = {}
    for key, label, cfg_p, ckpt_p in specs:
        cfg = HoSTConfig.from_yaml(cfg_p)
        cfg.shdc.strict_affine_invariance = False
        cfg.shdc.dual_host_norm = True
        models[key] = (_load_model(cfg, ckpt_p, device), cfg.backbone.img_size)
        scores_by_model[key] = {}
        print(f"  Loaded {label} (img_size={cfg.backbone.img_size})", flush=True)

    mean_gpu = MEAN.to(device)
    std_gpu = STD.to(device)
    chunk_size = 64
    mini_bs = 8
    done = 0

    with ProcessPoolExecutor(max_workers=16) as pool:
        for start in range(0, len(unique_paths), chunk_size):
            tc0 = time.time()
            batch_paths = unique_paths[start : start + chunk_size]
            decoded = [(p, arr) for p, arr in pool.map(_decode_32_frames_worker, batch_paths) if arr is not None]
            if not decoded:
                continue
            tc_dec = time.time() - tc0

            # Detect face boxes for chunk (1 frame on GPU)
            tm0 = time.time()
            chunk_items: list[tuple[str, np.ndarray, tuple[float, float, float]]] = []
            for p, arr in decoded:
                box = _detect_face_box(mtcnn, arr)
                chunk_items.append((p, arr, box))
            tc_mtcnn = time.time() - tm0

            # Score each model on chunk in mini-batches of 16 videos (= 64 clips/forward on RTX 5090!)
            tf0 = time.time()
            for key, (model, img_size) in models.items():
                for ms in range(0, len(chunk_items), mini_bs):
                    sub = chunk_items[ms : ms + mini_bs]
                    c20_8, c20_32, c13_32 = [], [], []
                    for _, arr, (cx, cy, fs) in sub:
                        t20 = _make_crop_tensor_gpu(arr, cx, cy, fs, 2.0, img_size, device, mean_gpu, std_gpu)
                        t13 = _make_crop_tensor_gpu(arr, cx, cy, fs, 1.3, img_size, device, mean_gpu, std_gpu)
                        c20_8.append(t20[0::4])
                        for w_i in range(4):
                            c20_32.append(t20[w_i * 8 : (w_i + 1) * 8])
                            c13_32.append(t13[w_i * 8 : (w_i + 1) * 8])

                    def _fwd(clist: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
                        x = torch.stack(clist, dim=0)
                        ha = torch.zeros(x.shape[0], dtype=torch.bool, device=device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(x, audio=None, has_audio=ha, duration_sec=2.0)
                        return out.visual_track_logit.float().cpu().numpy(), out.calibrated_prob.float().cpu().numpy()

                    l20_8, p20_8 = _fwd(c20_8)
                    l20_32, p20_32 = _fwd(c20_32)
                    l13_32, p13_32 = _fwd(c13_32)
                    l20_32 = l20_32.reshape(len(sub), 4)
                    p20_32 = p20_32.reshape(len(sub), 4)
                    l13_32 = l13_32.reshape(len(sub), 4)
                    p13_32 = p13_32.reshape(len(sub), 4)

                    for i, (p, _, _) in enumerate(sub):
                        scores_by_model[key][p] = {
                            "logit_20_8f": float(l20_8[i]),
                            "prob_20_8f": float(p20_8[i]),
                            "logit_20_32f": float(l20_32[i].mean()),
                            "prob_20_32f": float(p20_32[i].mean()),
                            "logit_20_32f_max": float(l20_32[i].max()),
                            "logit_13_32f": float(l13_32[i].mean()),
                            "prob_13_32f": float(p13_32[i].mean()),
                            "logit_13_32f_max": float(l13_32[i].max()),
                            "logit_dual_32f": float(0.5 * l20_32[i].mean() + 0.5 * l13_32[i].mean()),
                            "prob_dual_32f": float(0.5 * p20_32[i].mean() + 0.5 * p13_32[i].mean()),
                            "logit_dual_32f_max": float(0.5 * l20_32[i].max() + 0.5 * l13_32[i].max()),
                        }
            tc_fwd = time.time() - tf0

            done += len(decoded)
            print(
                f"  Processed {done}/{len(unique_paths)} ({time.time()-t0:.1f}s) "
                f"[dec={tc_dec:.1f}s mtcnn={tc_mtcnn:.1f}s fwd={tc_fwd:.1f}s]",
                flush=True,
            )

    all_results: dict[str, Any] = {}
    for key, label, _, _ in specs:
        sc = scores_by_model[key]
        all_results[key] = {
            "label": label,
            "proto_20x_8f": _eval_bench_scores(benches, sc, "logit_20_8f", "prob_20_8f"),
            "proto_20x_32f": _eval_bench_scores(benches, sc, "logit_20_32f", "prob_20_32f"),
            "proto_13x_32f": _eval_bench_scores(benches, sc, "logit_13_32f", "prob_13_32f"),
            "proto_dual_32f": _eval_bench_scores(benches, sc, "logit_dual_32f", "prob_dual_32f"),
            "proto_dual_32f_max": _eval_bench_scores(benches, sc, "logit_dual_32f_max", None),
        }

    out_path = Path("paper/figures/sota_protocol_13x_32f_results.json")
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full results to {out_path} in {time.time()-t0:.1f}s total!\n", flush=True)

    for key in ("v3_clip", "v2_dinov3"):
        print(f"=== {all_results[key]['label']} ===")
        for pname in ("proto_20x_8f", "proto_20x_32f", "proto_13x_32f", "proto_dual_32f", "proto_dual_32f_max"):
            d = all_results[key][pname]
            print(
                f"  {pname:18s} | CDF={d['celebdf']['auroc']:5.2f} | DFD={d['dfd']['auroc']:5.2f} | "
                f"FS={d['faceshifter']['auroc']:5.2f} | DF40={d['df40_14']['mean_14gen_auroc']:5.2f} "
                f"(Swap={d['df40_14']['mean_swap_8gen']:5.2f}, Reen={d['df40_14']['mean_reenact_6gen']:5.2f}) | "
                f"THB={d['thb_6gen']['mean_6gen_auroc']:5.2f} | "
                f"LS_Full={d['latentsync_2025']['LatentSync_Full']:5.2f} | LS_Loc={d['latentsync_2025']['LatentSync_Loc']:5.2f}"
            )


if __name__ == "__main__":
    main()

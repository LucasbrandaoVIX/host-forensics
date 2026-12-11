#!/usr/bin/env python3
"""Evaluate Flagship HoST-MoE-XL Models (SigLIP-SO400M-384 + Track 3 AV CLIP-336) across all 4 tiers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.metrics.evaluation import (
    compute_auroc,
    compute_eer,
    compute_mid_ffd_metrics,
    compute_polarization_cross_auc,
    compute_spatial_grounding_metrics,
)
from host_forensics.models.host_model import HoSTForensicsModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_df40_zero_shot import DF40_GENERATORS
from run_lavdf_av_benchmark import evaluate_lavdf_manifest
from train_host_xl import build_av_clip336_cfg, build_siglip384_cfg


def _load_ckpt(model: HoSTForensicsModel, ckpt: Path) -> None:
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)


@torch.inference_mode()
def _eval_vis_manifest(model: HoSTForensicsModel, manifest: Path, num_frames: int, img_size: int, device: torch.device, do_mask: bool = False) -> dict[str, Any]:
    ds = UnifiedForensicManifestDataset(manifest, num_frames=num_frames, img_size=img_size, clip_duration_sec=2.0)
    loader = build_optimized_dataloader(ds, batch_size=4, shuffle=False, device=device, num_workers=0)
    probs, labels, domains = [], [], []
    pred_masks, gt_masks = [], []
    for batch in loader:
        v = batch["video"].to(device, non_blocking=True)
        ha = torch.zeros(v.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(v, audio=None, has_audio=ha, duration_sec=2.0)
        probs.extend(out.calibrated_prob.float().cpu().tolist())
        t = batch["targets"]
        labels.extend(t.video_label.tolist())
        domains.extend(batch["domains"])
        if do_mask and t.has_mask_gt is not None and t.gt_masks is not None and bool(t.has_mask_gt.any().item()):
            vm = t.has_mask_gt.bool()
            pred_masks.append(torch.sigmoid(out.mask_logits[vm].float()).cpu().numpy())
            gt_masks.append(t.gt_masks[vm].cpu().numpy())
    out_d: dict[str, Any] = {
        "records": ds.records,
        "probs": np.asarray(probs, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.float64),
        "domains": domains,
    }
    if pred_masks:
        seg = compute_spatial_grounding_metrics(np.concatenate(pred_masks, axis=0), np.concatenate(gt_masks, axis=0))
        out_d["spatial"] = {k: round(100.0 * v, 2) for k, v in seg.items()}
    return out_d


def _sum_std(pred: dict[str, Any]) -> dict[str, Any]:
    y, p, doms = pred["labels"], pred["probs"], pred["domains"]
    buckets: dict[str, tuple[list[float], list[float]]] = {}
    for yi, pi, di in zip(y.tolist(), p.tolist(), doms):
        buckets.setdefault(di, ([], []))
        buckets[di][0].append(yi)
        buckets[di][1].append(pi)
    vdoms = {k: v for k, v in buckets.items() if len(set(v[0])) == 2}
    cross = compute_polarization_cross_auc(vdoms) if len(vdoms) >= 2 else {"cross_auc": compute_auroc(y, p), "polarization_w1": 0.0}
    mid = compute_mid_ffd_metrics(y, p, threshold=0.5)
    r: dict[str, Any] = {
        "auroc": round(100.0 * compute_auroc(y, p), 2),
        "eer": round(100.0 * compute_eer(y, p), 2),
        "cross_auc": round(100.0 * cross["cross_auc"], 2),
        "mid_acc": round(100.0 * mid["mid_acc"], 2),
        "realized_far": round(100.0 * mid["realized_far"], 2),
    }
    if "spatial" in pred:
        r["spatial"] = pred["spatial"]
    return r


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_payload: dict[str, Any] = {}

    # 1. Visual Flagship: HoST-MoE-XL SigLIP-SO400M-384
    vis_ckpt = Path("checkpoints/host_xl/host_xl_siglip384/host_moe_calibrated.pt")
    if vis_ckpt.exists():
        print("\n[Eval-XL] Evaluating HoST-MoE-XL Visual (SigLIP-SO400M-384, native 384x384, 10f)...", flush=True)
        cfg = build_siglip384_cfg(epochs=1, lr=1e-4)
        model = HoSTForensicsModel(cfg)
        _load_ckpt(model, vis_ckpt)
        model.to(device).eval()

        root = Path("/tmp/host_xl_384")
        vis_res: dict[str, Any] = {
            "label": "HoST-MoE-XL Visual (SigLIP-SO400M-384, Native 384px, 10f, Multi-VAE Diff-SBV)",
            "ffpp_test": _sum_std(_eval_vis_manifest(model, root / "ffpp/manifests/test_ffpp.jsonl", 10, 384, device, do_mask=True)),
            "faceshifter": _sum_std(_eval_vis_manifest(model, root / "ffpp/manifests/test_ffpp_faceshifter.jsonl", 10, 384, device, do_mask=True)),
            "celebdf": _sum_std(_eval_vis_manifest(model, root / "ffpp/manifests/test_celebdf_v2.jsonl", 10, 384, device)),
            "dfd": _sum_std(_eval_vis_manifest(model, root / "ffpp/manifests/test_google_dfd.jsonl", 10, 384, device)),
        }

        # DF40-14
        df40_p = _eval_vis_manifest(model, root / "manifests/test_df40_14_384.jsonl", 10, 384, device)
        y, p = df40_p["labels"], df40_p["probs"]
        gens = np.asarray([str(r["generator"]) for r in df40_p["records"]])
        rm = y < 0.5
        per_g, aucs = {}, []
        for gname, _, fam in DF40_GENERATORS:
            m = rm | (gens == gname)
            auc = compute_auroc(y[m], p[m])
            aucs.append(auc)
            per_g[gname] = {"family": fam, "auroc": round(100.0 * auc, 2), "tpr": round(100.0 * float((p[gens == gname] >= 0.5).mean()), 2)}
        vis_res["df40_14"] = {"mean_14gen_auroc": round(100.0 * float(np.mean(aucs)), 2), "real_far": round(100.0 * float((p[rm] >= 0.5).mean()), 2), "per_generator": per_g}

        # THB-6gen
        thb_p = _eval_vis_manifest(model, root / "manifests/test_thb_6gen_384.jsonl", 10, 384, device)
        y, p = thb_p["labels"], thb_p["probs"]
        gens = np.asarray([str(r["generator"]) for r in thb_p["records"]])
        rm = y < 0.5
        per_g, aucs = {}, []
        for gname in ("EmoPortrait", "AniPortraitVideo", "Hallo2", "LivePortrait", "Hallo", "AniPortraitAudio"):
            m = rm | (gens == gname)
            auc = compute_auroc(y[m], p[m])
            aucs.append(auc)
            per_g[gname] = {"auroc": round(100.0 * auc, 2), "tpr": round(100.0 * float((p[gens == gname] >= 0.5).mean()), 2)}
        vis_res["thb_6gen"] = {"mean_6gen_auroc": round(100.0 * float(np.mean(aucs)), 2), "real_far": round(100.0 * float((p[rm] >= 0.5).mean()), 2), "per_generator": per_g}

        # Stress-Test 2025 Visual
        s25_p = _eval_vis_manifest(model, root / "manifests/test_stress25_vis_384.jsonl", 10, 384, device)
        p = s25_p["probs"]
        tags = np.asarray([str(r["tag"]) for r in s25_p["records"]])
        rm = tags == "RR"
        def _sub(tag: str) -> dict[str, float]:
            m = rm | (tags == tag)
            yt = (tags[m] == tag).astype(np.float64)
            return {"auroc": round(100.0 * compute_auroc(yt, p[m]), 2), "eer": round(100.0 * compute_eer(yt, p[m]), 2), "tpr": round(100.0 * float((p[tags == tag] >= 0.5).mean()), 2)}
        vis_res["stress25_vis"] = {"real_far": round(100.0 * float((p[rm] >= 0.5).mean()), 2), "latentsync_localized_vs_rr": _sub("LatentSync_Loc"), "latentsync_fullclip_vs_rr": _sub("LatentSync_Full")}

        out_payload["visual_xl"] = vis_res
        print(json.dumps(vis_res, indent=2), flush=True)
        del model
        torch.cuda.empty_cache()

    # 2. Track 3 AV Flagship: HoST-MoE-XL AV (CLIP-L/14-336 + WavLM-Large + KP-Verify)
    av_ckpt = Path("checkpoints/host_xl/host_xl_av_clip336/host_moe_calibrated.pt")
    if av_ckpt.exists():
        print("\n[Eval-XL] Evaluating HoST-MoE-XL Track 3 AV (CLIP-L/14-336 + WavLM-Large, native 336px, 16f)...", flush=True)
        av_cfg = build_av_clip336_cfg(epochs=1, lr=1e-4)
        av_model = HoSTForensicsModel(av_cfg)
        _load_ckpt(av_model, av_ckpt)
        av_model.to(device).eval()

        m_dir = Path("/tmp/host_xl_av_336/manifests")
        hq = evaluate_lavdf_manifest(av_model, m_dir / "test_lavdf_hq_336.jsonl", av_cfg, device, enable_audio=True)
        deg = evaluate_lavdf_manifest(av_model, m_dir / "test_lavdf_deg_336.jsonl", av_cfg, device, enable_audio=True)
        cross = compute_polarization_cross_auc({"hq": (hq["labels"], hq["probs"]), "deg": (deg["labels"], deg["probs"])})
        s25 = evaluate_lavdf_manifest(av_model, m_dir / "test_stress25_av_336.jsonl", av_cfg, device, enable_audio=True)
        for d in (hq, deg, s25):
            d.pop("labels", None)
            d.pop("probs", None)
        av_res = {
            "label": "HoST-MoE-XL Track 3 AV (CLIP-L/14-336 + WavLM-Large + KP-Verify, 8k Clips, Multi-VAE + Prosody-Vocos)",
            "lavdf_hq": hq,
            "lavdf_deg": deg,
            "lavdf_hq_deg_cross_auc": round(100.0 * cross["cross_auc"], 2),
            "lavdf_hq_deg_w1": round(100.0 * cross["polarization_w1"], 2),
            "stress25_av": s25,
        }
        out_payload["audio_visual_xl"] = av_res
        print(json.dumps(av_res, indent=2), flush=True)

    out_p = Path("paper/figures/host_xl_results.json")
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[Eval-XL] Saved Flagship XL results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

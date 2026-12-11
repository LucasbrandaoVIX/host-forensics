#!/usr/bin/env python3
"""Evaluate HoST-MoE v3 (Diff-SBV + Vocos-SBV) & Dual-Backbone Fusion across all 4 difficulty tiers.

Evaluates strictly under frozen validation-calibrated conformal thresholds (ZERO test-set tuning!):
  Visual models:
    1. HoST-MoE v3 CLIP-L/14 (Diff-SBV)
    2. HoST-MoE v3 DINOv3-L/16 (Diff-SBV)
    3. HoST-MoE v3 Dual-Backbone Fusion (CLIP-L/14 + DINOv3-L/16, calibrated strictly on val_visual_v3)
  Audio-Visual model:
    4. HoST-MoE Track 3 AV v2 (CLIP-L/14 + WavLM-Large + KP-Verify + Diff-SBV/Vocos-SBV)

Saves full structured JSON to `paper/figures/v3_diff_sbv_results.json`.
"""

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

from host_forensics.config import HoSTConfig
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
from run_lavdf_av_benchmark import _build_lavdf_cfg, evaluate_lavdf_manifest


def _load_model(cfg: HoSTConfig, ckpt: Path, device: torch.device) -> HoSTForensicsModel:
    model = HoSTForensicsModel(cfg)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def _predict_visual_manifest(
    model: HoSTForensicsModel,
    manifest: Path,
    cfg: HoSTConfig,
    device: torch.device,
    collect_masks: bool = False,
) -> dict[str, Any]:
    ds = UnifiedForensicManifestDataset(manifest, num_frames=8, img_size=cfg.backbone.img_size, clip_duration_sec=2.0)
    loader = build_optimized_dataloader(ds, batch_size=8, shuffle=False, device=device, num_workers=0)
    logits, probs, labels, domains = [], [], [], []
    pred_masks, gt_masks = [], []
    for batch in loader:
        v = batch["video"].to(device, non_blocking=True)
        ha = torch.zeros(v.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(v, audio=None, has_audio=ha, duration_sec=2.0)
        logits.extend(out.visual_track_logit.float().cpu().tolist())
        probs.extend(out.calibrated_prob.float().cpu().tolist())
        t = batch["targets"]
        labels.extend(t.video_label.tolist())
        domains.extend(batch["domains"])
        if collect_masks and t.has_mask_gt is not None and t.gt_masks is not None and bool(t.has_mask_gt.any().item()):
            vm = t.has_mask_gt.bool()
            pred_masks.append(torch.sigmoid(out.mask_logits[vm].float()).cpu().numpy())
            gt_masks.append(t.gt_masks[vm].cpu().numpy())

    out_d: dict[str, Any] = {
        "records": ds.records,
        "logits": np.asarray(logits, dtype=np.float64),
        "probs": np.asarray(probs, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.float64),
        "domains": domains,
    }
    if pred_masks:
        seg = compute_spatial_grounding_metrics(np.concatenate(pred_masks, axis=0), np.concatenate(gt_masks, axis=0))
        out_d["spatial"] = {k: round(100.0 * v, 2) for k, v in seg.items()}
    return out_d


def _summarize_visual(pred: dict[str, Any], probs_override: np.ndarray | None = None) -> dict[str, Any]:
    y = pred["labels"]
    p = probs_override if probs_override is not None else pred["probs"]
    doms = pred["domains"]
    dom_buckets: dict[str, tuple[list[float], list[float]]] = {}
    for yi, pi, di in zip(y.tolist(), p.tolist(), doms):
        dom_buckets.setdefault(di, ([], []))
        dom_buckets[di][0].append(yi)
        dom_buckets[di][1].append(pi)
    valid_doms = {k: v for k, v in dom_buckets.items() if len(set(v[0])) == 2}
    cross = (
        compute_polarization_cross_auc(valid_doms)
        if len(valid_doms) >= 2
        else {"cross_auc": compute_auroc(y, p), "polarization_w1": 0.0}
    )
    mid = compute_mid_ffd_metrics(y, p, threshold=0.5)
    res: dict[str, Any] = {
        "auroc": round(100.0 * compute_auroc(y, p), 2),
        "eer": round(100.0 * compute_eer(y, p), 2),
        "cross_auc": round(100.0 * cross["cross_auc"], 2),
        "mid_acc": round(100.0 * mid["mid_acc"], 2),
        "realized_far": round(100.0 * mid["realized_far"], 2),
    }
    if "spatial" in pred:
        res["spatial"] = pred["spatial"]
    return res


def _summarize_df40(pred: dict[str, Any], probs_override: np.ndarray | None = None) -> dict[str, Any]:
    y = pred["labels"]
    p = probs_override if probs_override is not None else pred["probs"]
    gens = np.asarray([str(r["generator"]) for r in pred["records"]])
    real_m = y < 0.5
    per_gen, aucs = {}, []
    for gname, _, fam in DF40_GENERATORS:
        m = real_m | (gens == gname)
        auc = compute_auroc(y[m], p[m])
        aucs.append(auc)
        per_gen[gname] = {
            "family": fam,
            "auroc": round(100.0 * auc, 2),
            "tpr": round(100.0 * float((p[gens == gname] >= 0.5).mean()), 2),
        }
    return {
        "mean_14gen_auroc": round(100.0 * float(np.mean(aucs)), 2),
        "real_far": round(100.0 * float((p[real_m] >= 0.5).mean()), 2),
        "per_generator": per_gen,
    }


def _summarize_thb6(pred: dict[str, Any], probs_override: np.ndarray | None = None) -> dict[str, Any]:
    y = pred["labels"]
    p = probs_override if probs_override is not None else pred["probs"]
    gens = np.asarray([str(r.get("generator", "Real")) for r in pred["records"]])
    real_m = y < 0.5
    thb_gens = ["EmoPortrait", "AniPortraitVideo", "Hallo2", "LivePortrait", "Hallo", "AniPortraitAudio"]
    per_gen, aucs = {}, []
    for gname in thb_gens:
        m = real_m | (gens == gname)
        if not (gens == gname).any():
            continue
        auc = compute_auroc(y[m], p[m])
        aucs.append(auc)
        per_gen[gname] = {
            "auroc": round(100.0 * auc, 2),
            "tpr": round(100.0 * float((p[gens == gname] >= 0.5).mean()), 2),
        }
    return {
        "mean_6gen_auroc": round(100.0 * float(np.mean(aucs)), 2),
        "real_far": round(100.0 * float((p[real_m] >= 0.5).mean()), 2),
        "per_generator": per_gen,
    }


def _summarize_stress25_vis(pred: dict[str, Any], probs_override: np.ndarray | None = None) -> dict[str, Any]:
    p = probs_override if probs_override is not None else pred["probs"]
    tags = np.asarray([str(r["tag"]) for r in pred["records"]])
    rr_m = tags == "RR"
    far = float((p[rr_m] >= 0.5).mean())

    def _sub(tag: str) -> dict[str, float]:
        m = rr_m | (tags == tag)
        y = (tags[m] == tag).astype(np.float64)
        return {
            "auroc": round(100.0 * compute_auroc(y, p[m]), 2),
            "eer": round(100.0 * compute_eer(y, p[m]), 2),
            "tpr": round(100.0 * float((p[tags == tag] >= 0.5).mean()), 2),
        }

    return {
        "real_far": round(100.0 * far, 2),
        "latentsync_localized_vs_rr": _sub("LatentSync_Loc"),
        "latentsync_fullclip_vs_rr": _sub("LatentSync_Full"),
    }


def _fit_val_conformal_fusion(
    val_clip: dict[str, Any],
    val_dino: dict[str, Any],
    far_budget: float = 0.05,
) -> tuple[float, float, float]:
    """Select fusion weight w and conformal 5% FAR threshold STRICTLY on val_visual_v3."""
    y = val_clip["labels"]
    # Standardize each model's logits on val reals so weights are scale-invariant
    rc = val_clip["logits"][y < 0.5]
    rd = val_dino["logits"][y < 0.5]
    c_mu, c_sd = float(rc.mean()), max(float(rc.std()), 1e-4)
    d_mu, d_sd = float(rd.mean()), max(float(rd.std()), 1e-4)

    zc = (val_clip["logits"] - c_mu) / c_sd
    zd = (val_dino["logits"] - d_mu) / d_sd

    best_w, best_auc = 0.5, -1.0
    for w in (0.35, 0.45, 0.50, 0.55, 0.65):
        s = w * zc + (1.0 - w) * zd
        auc = compute_auroc(y, s)
        if auc > best_auc:
            best_auc = auc
            best_w = w

    s_val = best_w * zc + (1.0 - best_w) * zd
    real_s = np.sort(s_val[y < 0.5])
    n = len(real_s)
    k = min(n - 1, int(np.ceil((n + 1) * (1.0 - far_budget))) - 1)
    thresh = float(real_s[max(0, k)])
    return best_w, thresh, best_auc, (c_mu, c_sd, d_mu, d_sd)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vis_manifests = {
        "val_v3": (Path("/tmp/diff_sbv_v3/manifests/val_visual_v3.jsonl"), False),
        "ffpp_test": (Path("/tmp/ffpp_sota_v2_mtcnn/manifests/test_ffpp.jsonl"), True),
        "faceshifter": (Path("/tmp/ffpp_sota_v2_mtcnn/manifests/test_ffpp_faceshifter.jsonl"), True),
        "celebdf": (Path("/tmp/ffpp_sota_v2_mtcnn/manifests/test_celebdf_v2.jsonl"), False),
        "dfd": (Path("/tmp/ffpp_sota_v2_mtcnn/manifests/test_google_dfd.jsonl"), False),
        "df40_14": (Path("/tmp/df40_zeroshot_eval/df40_zeroshot_14gen_test.jsonl"), False),
        "thb_6gen": (Path("/tmp/thb_full_eval/thb_full_6gen_test.jsonl"), False),
        "stress25_vis": (Path("/tmp/stress_2025_benchmark/stress_2025_visual.jsonl"), False),
    }

    # 1. Evaluate Visual CLIP v3 & DINOv3 v3
    vis_specs = [
        ("v3_clip", "HoST-MoE v3 CLIP-L/14 (Diff-SBV)", Path("configs/rtx5090_ffpp_sota.yaml"), Path("checkpoints/diff_sbv_v3/host_moe_v3_clip/host_moe_calibrated.pt")),
        ("v3_dinov3", "HoST-MoE v3 DINOv3-L/16 (Diff-SBV)", Path("configs/rtx5090_ffpp_dinov3.yaml"), Path("checkpoints/diff_sbv_v3/host_moe_v3_dinov3/host_moe_calibrated.pt")),
    ]
    raw_preds: dict[str, dict[str, dict[str, Any]]] = {}
    visual_summaries: dict[str, dict[str, Any]] = {}

    for key, label, cfg_p, ckpt_p in vis_specs:
        print(f"\n[EvalV3] Evaluating {label}...", flush=True)
        cfg = HoSTConfig.from_yaml(cfg_p)
        cfg.shdc.strict_affine_invariance = False
        cfg.shdc.dual_host_norm = True
        model = _load_model(cfg, ckpt_p, device)
        raw_preds[key] = {}
        for mname, (mpath, do_mask) in vis_manifests.items():
            raw_preds[key][mname] = _predict_visual_manifest(model, mpath, cfg, device, collect_masks=do_mask)

        visual_summaries[key] = {
            "label": label,
            "ffpp_test": _summarize_visual(raw_preds[key]["ffpp_test"]),
            "faceshifter": _summarize_visual(raw_preds[key]["faceshifter"]),
            "celebdf": _summarize_visual(raw_preds[key]["celebdf"]),
            "dfd": _summarize_visual(raw_preds[key]["dfd"]),
            "df40_14": _summarize_df40(raw_preds[key]["df40_14"]),
            "thb_6gen": _summarize_thb6(raw_preds[key]["thb_6gen"]),
            "stress25_vis": _summarize_stress25_vis(raw_preds[key]["stress25_vis"]),
        }
        print(json.dumps(visual_summaries[key], indent=2), flush=True)
        del model
        torch.cuda.empty_cache()

    # 2. Val-Calibrated Dual-Backbone Fusion (CLIP v3 + DINOv3 v3)
    w_clip, thresh, val_auc, (c_mu, c_sd, d_mu, d_sd) = _fit_val_conformal_fusion(
        raw_preds["v3_clip"]["val_v3"], raw_preds["v3_dinov3"]["val_v3"], far_budget=0.05
    )
    print(f"\n[EvalV3-Fusion] Val-selected w_clip={w_clip:.2f}, val_auroc={100*val_auc:.2f}%, thresh={thresh:.3f}", flush=True)

    def _fuse_probs(mname: str) -> np.ndarray:
        zc = (raw_preds["v3_clip"][mname]["logits"] - c_mu) / c_sd
        zd = (raw_preds["v3_dinov3"][mname]["logits"] - d_mu) / d_sd
        s = w_clip * zc + (1.0 - w_clip) * zd
        return 1.0 / (1.0 + np.exp(-(s - thresh)))

    visual_summaries["v3_fusion"] = {
        "label": f"HoST-MoE v3 Fusion ({w_clip:.2f} CLIP + {1-w_clip:.2f} DINOv3, Val-Calibrated)",
        "val_auroc": round(100.0 * val_auc, 2),
        "ffpp_test": _summarize_visual(raw_preds["v3_clip"]["ffpp_test"], _fuse_probs("ffpp_test")),
        "faceshifter": _summarize_visual(raw_preds["v3_dinov3"]["faceshifter"], _fuse_probs("faceshifter")),
        "celebdf": _summarize_visual(raw_preds["v3_clip"]["celebdf"], _fuse_probs("celebdf")),
        "dfd": _summarize_visual(raw_preds["v3_clip"]["dfd"], _fuse_probs("dfd")),
        "df40_14": _summarize_df40(raw_preds["v3_clip"]["df40_14"], _fuse_probs("df40_14")),
        "thb_6gen": _summarize_thb6(raw_preds["v3_clip"]["thb_6gen"], _fuse_probs("thb_6gen")),
        "stress25_vis": _summarize_stress25_vis(raw_preds["v3_clip"]["stress25_vis"], _fuse_probs("stress25_vis")),
    }
    print(json.dumps(visual_summaries["v3_fusion"], indent=2), flush=True)

    # 3. Evaluate Track 3 AV v2 (+ Diff-SBV & Vocos-SBV) on LAV-DF HQ, Degraded, and Stress-Test 2025!
    print("\n[EvalV3-AV] Evaluating HoST-MoE Track 3 AV v2 (+ Diff-SBV / Vocos-SBV)...", flush=True)
    av_cfg = _build_lavdf_cfg(epochs=1, enable_audio=True)
    av_ckpt = Path("checkpoints/diff_sbv_v3/host_av_v2_diff_vocos/host_moe_calibrated.pt")
    av_model = _load_model(av_cfg, av_ckpt, device)

    av_hq = evaluate_lavdf_manifest(av_model, Path("/tmp/lavdf_av_data/manifests/test_hq.jsonl"), av_cfg, device, enable_audio=True)
    av_deg = evaluate_lavdf_manifest(av_model, Path("/tmp/lavdf_av_data/manifests/test_deg.jsonl"), av_cfg, device, enable_audio=True)
    av_cross = compute_polarization_cross_auc({
        "hq": (av_hq["labels"], av_hq["probs"]),
        "deg": (av_deg["labels"], av_deg["probs"]),
    })
    av_s25 = evaluate_lavdf_manifest(av_model, Path("/tmp/stress_2025_benchmark/stress_2025_av.jsonl"), av_cfg, device, enable_audio=True)

    for d in (av_hq, av_deg, av_s25):
        d.pop("labels", None)
        d.pop("probs", None)

    av_summary = {
        "label": "HoST-MoE Track 3 AV v2 (+ KP-Verify + Diff-SBV/Vocos-SBV)",
        "lavdf_hq": av_hq,
        "lavdf_deg": av_deg,
        "lavdf_hq_deg_cross_auc": round(100.0 * av_cross["cross_auc"], 2),
        "lavdf_hq_deg_w1": round(100.0 * av_cross["polarization_w1"], 2),
        "stress25_av": av_s25,
    }
    print(json.dumps(av_summary, indent=2), flush=True)

    out_p = Path("paper/figures/v3_diff_sbv_results.json")
    out_p.write_text(json.dumps({"visual": visual_summaries, "audio_visual": av_summary}, indent=2), encoding="utf-8")
    print(f"\n[EvalV3] Saved all v3 results to {out_p}", flush=True)


if __name__ == "__main__":
    main()

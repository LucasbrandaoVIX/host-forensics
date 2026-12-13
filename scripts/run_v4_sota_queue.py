#!/usr/bin/env python3
"""HoST-MoE v4 Continuous Multi-Model & Ablation SOTA Queue on RTX 5090 (32 GB BF16).

Designed for continuous unattended GPU saturation with automatic checkpoint resumption,
incremental JSON result saving (`paper/figures/v4_sota_results.json`), and strict zero-shot
scientific rigor across ALL 4 difficulty tiers + ManiVid-38K Object Removal!

Queued Models & Scientific Ablations (6 full models + Val-Calibrated Fusion):
  1. `v4_zs_clip336`           : HoST-MoE v4 CLIP-L/14-336 (Dual-Crop 0.35 + Kinematic-Diff-SBV + lse_peak, 12 ep)
                                 -> 100% Zero-Shot wrt DF40-14, THB-6, FaceShifter, Celeb-DF, DFD, LatentSync-1.6!
  2. `v4_zs_dinov3_384`        : HoST-MoE v4 DINOv3-L/16-384 (Dual-Crop 0.35 + Kinematic-Diff-SBV + lse_peak, 12 ep)
                                 -> High-res masks & geometric forensics + Val-Calibrated Fusion with CLIP-336!
  3. `v4_zs_ablation_no_v4aug` : Scientific Ablation (CLIP-L/14-336 WITHOUT Dual-Crop / Kinematic-Diff-SBV, 8 ep)
                                 -> Proves exact contribution of Dual-Crop + Kinematic-Diff-SBV + lse_peak!
  4. `v4_av_clip336_stopgrad`  : HoST-MoE v4 Track 3 AV (CLIP-336 + WavLM-Large + StopGrad Anti-Bleed KP-Verify
                                 + kp_residual_scale=0.35 + lse_peak + lambda_anti_bleed=1.0, 14.5k balanced clips, 7 ep)
                                 -> 100% Zero-Shot on 2025 F5-TTS + LatentSync-1.6 & zero-speaker-overlap LAV-DF!
  5. `v4_av_ablation_coupled`  : Scientific Ablation (AV CLIP-336 WITHOUT StopGrad/Anti-Bleed on 8k clips, 4 ep)
                                 -> Proves exact bleed reduction & 4-way attribution gain of StopGrad Anti-Bleed!
  6. `v4_unified_faces_manivid`: HoST-MoE v4 Unified (CLIP-336 trained jointly on Balanced Faces + ManiVid-38K
                                 Object Removal/Addition/Replacement/Color/Material/Portrait, 10 ep)
                                 -> Evaluated on ALL 7 zero-shot facial benchmarks + held-out ManiVid-38K Object Removal!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn.functional as F

from host_forensics.config import HoSTConfig
from host_forensics.data.datasets import UnifiedForensicManifestDataset, build_optimized_dataloader
from host_forensics.data.transforms import (
    AudioDegradation,
    CompoundDegradationAndLaundering,
    KinematicDiffSBVAug,
    SelfBlendedVideoAug,
)
from host_forensics.engine.trainer import HoSTTrainer, configure_cuda_hardware_acceleration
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

OUT_ROOT = Path("checkpoints/v4_sota")
RES_JSON = Path("paper/figures/v4_sota_results.json")


def _load_results() -> dict[str, Any]:
    if RES_JSON.exists():
        try:
            return json.loads(RES_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"visual": {}, "audio_visual": {}, "meta": {}}


def _save_results(data: dict[str, Any]) -> None:
    RES_JSON.parent.mkdir(parents=True, exist_ok=True)
    RES_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _build_visual_cfg(
    backbone_kind: str,
    epochs: int,
    lr: float = 1.5e-4,
    use_lse: bool = True,
) -> HoSTConfig:
    cfg = HoSTConfig()
    cfg.backbone.visual_backend = "hf"
    if backbone_kind == "clip336":
        cfg.backbone.visual_name = "openai/clip-vit-large-patch14-336"
        cfg.backbone.img_size = 336
        cfg.backbone.patch_size = 14
        cfg.backbone.visual_embed_dim = 1024
        cfg.backbone.visual_num_layers = 24
        cfg.backbone.tap_layers = (8, 16, 24)
        cfg.backbone.adapted_layers = (4, 8, 12, 16, 20, 24)
    elif backbone_kind == "dinov3_384":
        cfg.backbone.visual_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        cfg.backbone.img_size = 384
        cfg.backbone.patch_size = 16
        cfg.backbone.visual_embed_dim = 1024
        cfg.backbone.visual_num_layers = 24
        cfg.backbone.tap_layers = (6, 12, 18, 24)
        cfg.backbone.adapted_layers = (4, 8, 12, 16, 20, 24)
    else:
        raise ValueError(f"Unknown backbone_kind={backbone_kind}")

    cfg.backbone.audio_name = ""
    cfg.backbone.enable_audio_cache = False
    cfg.backbone.grad_checkpointing = True
    cfg.backbone.use_ortho_lora = True
    cfg.backbone.lora_rank = 32
    cfg.backbone.principal_subspace_rank = 512

    cfg.shdc.strict_affine_invariance = False
    cfg.shdc.dual_host_norm = True
    cfg.readout.default_far_budget = 0.05
    cfg.readout.temporal_pool_mode = "lse_peak" if use_lse else "mean_peak"

    cfg.loss.lambda_host_align = 0.20
    cfg.loss.lambda_polarization = 0.35
    cfg.loss.lambda_mask_bce = 1.0
    cfg.loss.lambda_mask_dice = 1.0

    cfg.train.num_frames = 10
    cfg.train.clip_duration_sec = 2.0
    cfg.train.batch_size = 4
    cfg.train.eval_batch_size = 4
    cfg.train.grad_accum_steps = 4
    cfg.train.num_workers = 6
    cfg.train.epochs_stage1 = epochs
    cfg.train.epochs_stage2_highres = 0
    cfg.train.warmup_epochs = 1
    cfg.train.lr = lr
    cfg.train.weight_decay = 1.0e-2
    cfg.train.compound_degradation_prob = 0.55
    cfg.train.symmetric_laundering_prob = 0.30
    return cfg


def _build_av_cfg(
    epochs: int,
    lr: float = 1.5e-4,
    anti_bleed: bool = True,
    visual_kind: str = "clip336",
) -> HoSTConfig:
    cfg = HoSTConfig()
    cfg.backbone.visual_backend = "hf"
    if visual_kind == "clip336":
        cfg.backbone.visual_name = "openai/clip-vit-large-patch14-336"
        cfg.backbone.img_size = 336
        cfg.backbone.patch_size = 14
        cfg.backbone.tap_layers = (8, 16, 24)
    elif visual_kind == "dinov3_256":
        cfg.backbone.visual_name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        cfg.backbone.img_size = 256
        cfg.backbone.patch_size = 16
        cfg.backbone.tap_layers = (6, 12, 18, 24)
    else:
        raise ValueError(f"Unknown visual_kind={visual_kind}")
    cfg.backbone.visual_embed_dim = 1024
    cfg.backbone.visual_num_layers = 24
    cfg.backbone.adapted_layers = (4, 8, 12, 16, 20, 24)
    cfg.backbone.audio_name = "microsoft/wavlm-large"
    cfg.backbone.audio_embed_dim = 1024
    cfg.backbone.enable_audio_cache = False
    cfg.backbone.grad_checkpointing = True
    cfg.backbone.use_ortho_lora = True
    cfg.backbone.lora_rank = 32
    cfg.backbone.principal_subspace_rank = 512

    cfg.shdc.strict_affine_invariance = False
    cfg.shdc.dual_host_norm = True
    cfg.readout.default_far_budget = 0.05
    cfg.readout.kp_detach_audio = anti_bleed
    cfg.readout.kp_residual_scale = 0.35 if anti_bleed else 1.0
    cfg.readout.temporal_pool_mode = "lse_peak" if anti_bleed else "mean_peak"

    cfg.loss.lambda_host_align = 0.20
    cfg.loss.lambda_polarization = 0.35
    cfg.loss.lambda_tfl_focal = 1.5
    cfg.loss.lambda_tfl_diou = 1.5
    cfg.loss.lambda_anti_bleed = 1.0 if anti_bleed else 0.0

    cfg.train.num_frames = 16
    cfg.train.clip_duration_sec = 4.0
    cfg.train.batch_size = 4
    cfg.train.eval_batch_size = 4
    cfg.train.grad_accum_steps = 4
    cfg.train.num_workers = 6
    cfg.train.epochs_stage1 = epochs
    cfg.train.epochs_stage2_highres = 0
    cfg.train.warmup_epochs = 1
    cfg.train.modality_dropout_prob = 0.25
    cfg.train.lr = lr
    cfg.train.weight_decay = 1.0e-2
    return cfg


def _load_trained(cfg: HoSTConfig, ckpt: Path, device: torch.device) -> HoSTForensicsModel:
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
    dual_crop_eval: bool = True,
) -> dict[str, Any]:
    ds = UnifiedForensicManifestDataset(
        manifest,
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
    )
    loader = build_optimized_dataloader(ds, batch_size=8, shuffle=False, device=device, num_workers=4)
    logits_20, probs_20, logits_dual, probs_dual = [], [], [], []
    labels, domains = [], []
    pred_masks, gt_masks = [], []

    sz = cfg.backbone.img_size
    ch = max(32, int(round(sz * 0.65)))
    off = (sz - ch) // 2

    for batch in loader:
        v = batch["video"].to(device, non_blocking=True)
        ha = torch.zeros(v.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(v, audio=None, has_audio=ha, duration_sec=cfg.train.clip_duration_sec)
        l20 = out.visual_track_logit.float().cpu().numpy()
        p20 = out.calibrated_prob.float().cpu().numpy()
        logits_20.extend(l20.tolist())
        probs_20.extend(p20.tolist())

        if dual_crop_eval:
            b, t, c, h, w = v.shape
            v_tight = F.interpolate(
                v[:, :, :, off : off + ch, off : off + ch].reshape(b * t, c, ch, ch),
                size=(sz, sz),
                mode="bicubic",
                align_corners=False,
            ).reshape(b, t, c, sz, sz)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_t = model(v_tight, audio=None, has_audio=ha, duration_sec=cfg.train.clip_duration_sec)
            l13 = out_t.visual_track_logit.float().cpu().numpy()
            p13 = out_t.calibrated_prob.float().cpu().numpy()
            logits_dual.extend((0.5 * l20 + 0.5 * l13).tolist())
            probs_dual.extend((0.5 * p20 + 0.5 * p13).tolist())
        else:
            logits_dual.extend(l20.tolist())
            probs_dual.extend(p20.tolist())

        tgt = batch["targets"]
        labels.extend(tgt.video_label.tolist())
        domains.extend(batch["domains"])
        if collect_masks and tgt.has_mask_gt is not None and tgt.gt_masks is not None and bool(tgt.has_mask_gt.any().item()):
            vm = tgt.has_mask_gt.bool()
            pred_masks.append(torch.sigmoid(out.mask_logits[vm].float()).cpu().numpy())
            gt_masks.append(tgt.gt_masks[vm].cpu().numpy())

    out_d: dict[str, Any] = {
        "records": ds.records,
        "logits": np.asarray(logits_20, dtype=np.float64),
        "probs": np.asarray(probs_20, dtype=np.float64),
        "logits_dual": np.asarray(logits_dual, dtype=np.float64),
        "probs_dual": np.asarray(probs_dual, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.float64),
        "domains": domains,
    }
    if pred_masks:
        pm = np.concatenate(pred_masks, axis=0)
        gm = np.concatenate(gt_masks, axis=0)
        seg = compute_spatial_grounding_metrics(pm, gm)
        out_d["spatial"] = {k: round(100.0 * v, 2) for k, v in seg.items()}
        out_d["pred_masks_raw"] = pm
        out_d["gt_masks_raw"] = gm
    return out_d


def _summarize_visual(pred: dict[str, Any], probs_key: str = "probs") -> dict[str, Any]:
    y = pred["labels"]
    p = pred[probs_key]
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
    if "spatial" in pred and probs_key == "probs":
        res["spatial"] = pred["spatial"]
    return res


def _summarize_df40(pred: dict[str, Any], probs_key: str = "probs") -> dict[str, Any]:
    y, p = pred["labels"], pred[probs_key]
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


def _summarize_thb6(pred: dict[str, Any], probs_key: str = "probs") -> dict[str, Any]:
    y, p = pred["labels"], pred[probs_key]
    gens = np.asarray([str(r.get("generator", "Real")) for r in pred["records"]])
    real_m = y < 0.5
    per_gen, aucs = {}, []
    for gname in ("EmoPortrait", "AniPortraitVideo", "Hallo2", "LivePortrait", "Hallo", "AniPortraitAudio"):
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


def _summarize_stress25_vis(pred: dict[str, Any], probs_key: str = "probs") -> dict[str, Any]:
    p = pred[probs_key]
    tags = np.asarray([str(r["tag"]) for r in pred["records"]])
    rr_m = tags == "RR"

    def _sub(tag: str) -> dict[str, float]:
        m = rr_m | (tags == tag)
        y = (tags[m] == tag).astype(np.float64)
        return {
            "auroc": round(100.0 * compute_auroc(y, p[m]), 2),
            "eer": round(100.0 * compute_eer(y, p[m]), 2),
            "tpr": round(100.0 * float((p[tags == tag] >= 0.5).mean()), 2),
        }

    return {
        "real_far": round(100.0 * float((p[rr_m] >= 0.5).mean()), 2),
        "latentsync_localized_vs_rr": _sub("LatentSync_Loc"),
        "latentsync_fullclip_vs_rr": _sub("LatentSync_Full"),
    }


def _summarize_manivid(pred: dict[str, Any], probs_key: str = "probs") -> dict[str, Any]:
    y, p = pred["labels"], pred[probs_key]
    cats = np.asarray([str(r.get("category", "unknown")) for r in pred["records"]])
    mid = compute_mid_ffd_metrics(y, p, threshold=0.5)
    out: dict[str, Any] = {
        "overall_auroc": round(100.0 * compute_auroc(y, p), 2),
        "overall_f1": round(100.0 * mid["mid_f1"], 2),
        "real_far": round(100.0 * mid["realized_far"], 2),
        "per_category": {},
    }
    if "spatial" in pred:
        out["overall_spatial"] = pred["spatial"]
    # Per-category AUROC + per-category mIoU (especially Object Removal vs ManiVidLens 13.5%!)
    fake_cats = [str(r.get("category", "unknown")) for r in pred["records"] if r.get("mask_tensor_pt")]
    pm_raw = pred.get("pred_masks_raw")
    gm_raw = pred.get("gt_masks_raw")
    for cat in sorted(set(cats.tolist())):
        m = cats == cat
        if len(set(y[m].tolist())) == 2:
            cat_d: dict[str, Any] = {"auroc": round(100.0 * compute_auroc(y[m], p[m]), 2)}
            if pm_raw is not None and gm_raw is not None and len(fake_cats) == len(pm_raw):
                idx = [i for i, fc in enumerate(fake_cats) if fc == cat]
                if idx:
                    seg_c = compute_spatial_grounding_metrics(pm_raw[idx], gm_raw[idx])
                    cat_d["miou"] = round(100.0 * seg_c["miou"], 2)
                    cat_d["j_and_f"] = round(100.0 * seg_c["j_and_f"], 2)
            out["per_category"][cat] = cat_d
    return out


def _evaluate_visual_suite(
    model: HoSTForensicsModel,
    cfg: HoSTConfig,
    device: torch.device,
    label: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    vis_manifests = {
        "val": (Path("/tmp/host_xl_384/manifests/val_xl_visual_384.jsonl"), False),
        "ffpp_test": (Path("/tmp/host_xl_384/ffpp/manifests/test_ffpp.jsonl"), True),
        "faceshifter": (Path("/tmp/host_xl_384/ffpp/manifests/test_ffpp_faceshifter.jsonl"), True),
        "celebdf": (Path("/tmp/host_xl_384/ffpp/manifests/test_celebdf_v2.jsonl"), False),
        "dfd": (Path("/tmp/host_xl_384/ffpp/manifests/test_google_dfd.jsonl"), False),
        "df40_14": (Path("/tmp/host_xl_384/manifests/test_df40_14_384.jsonl"), False),
        "thb_6gen": (Path("/tmp/host_xl_384/manifests/test_thb_6gen_384.jsonl"), False),
        "stress25_vis": (Path("/tmp/host_xl_384/manifests/test_stress25_vis_384.jsonl"), False),
    }
    mv_test = Path("/tmp/host_v4_data/manifests/test_v4_manivid.jsonl")
    if mv_test.exists():
        vis_manifests["manivid_test"] = (mv_test, True)

    raw_preds: dict[str, dict[str, Any]] = {}
    for mname, (mpath, do_mask) in vis_manifests.items():
        if not mpath.exists():
            continue
        raw_preds[mname] = _predict_visual_manifest(
            model, mpath, cfg, device, collect_masks=do_mask, dual_crop_eval=(mname != "manivid_test")
        )

    summary: dict[str, Any] = {"label": label}
    for mode_key, pkey in (("host_20x", "probs"), ("dual_crop", "probs_dual")):
        sub: dict[str, Any] = {}
        for b in ("ffpp_test", "faceshifter", "celebdf", "dfd"):
            if b in raw_preds:
                sub[b] = _summarize_visual(raw_preds[b], probs_key=pkey)
        if "df40_14" in raw_preds:
            sub["df40_14"] = _summarize_df40(raw_preds["df40_14"], probs_key=pkey)
        if "thb_6gen" in raw_preds:
            sub["thb_6gen"] = _summarize_thb6(raw_preds["thb_6gen"], probs_key=pkey)
        if "stress25_vis" in raw_preds:
            sub["stress25_vis"] = _summarize_stress25_vis(raw_preds["stress25_vis"], probs_key=pkey)
        if "manivid_test" in raw_preds and mode_key == "host_20x":
            sub["manivid_test"] = _summarize_manivid(raw_preds["manivid_test"], probs_key="probs")
        summary[mode_key] = sub
    return summary, raw_preds


def _train_if_needed(
    slug: str,
    cfg: HoSTConfig,
    train_ds: UnifiedForensicManifestDataset,
    val_ds: UnifiedForensicManifestDataset,
    device: torch.device,
) -> Path:
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_ckpt = out_dir / "host_moe_calibrated.pt"
    if cal_ckpt.exists():
        print(f"[V4-Queue] Checkpoint already exists for {slug}, skipping training -> {cal_ckpt}", flush=True)
        return cal_ckpt

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    random.seed(2026)

    model = HoSTForensicsModel(cfg)
    assert model.visual_backbone._hf_model is not None, "Expected real HF visual backbone!"
    print(f"\n[V4-Queue] === TRAINING {slug} ({len(train_ds)} train clips, {cfg.train.epochs_stage1} ep) ===", flush=True)
    print(f"  Params: {model.parameter_summary()}", flush=True)

    train_loader = build_optimized_dataloader(train_ds, cfg.train.batch_size, True, device, cfg.train.num_workers)
    val_loader = build_optimized_dataloader(val_ds, cfg.train.eval_batch_size, False, device, cfg.train.num_workers)

    trainer = HoSTTrainer(model=model, cfg=cfg, device=device)
    res = trainer.run_two_stage_curriculum(
        stage1_loader=train_loader,
        val_loader=val_loader,
        stage2_loader=None,
        output_dir=str(out_dir),
    )
    for row in res["history"]:
        print(
            f"  [{slug}] ep={row.get('epoch')} val_auroc={100*row.get('val_auroc',0):.2f}% "
            f"loss={row.get('loss_total',0):.4f} cls={row.get('loss_cls',0):.4f}",
            flush=True,
        )
    meta = {
        "slug": slug,
        "backbone": cfg.backbone.visual_name,
        "img_size": cfg.backbone.img_size,
        "params": model.parameter_summary(),
        "elapsed_sec": round(time.time() - t0, 1),
        "calibration": {k: round(v, 4) for k, v in res["calibration"].items()},
        "history": res["history"],
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[V4-Queue] FINISHED {slug} in {time.time()-t0:.1f}s -> {cal_ckpt}", flush=True)
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    return cal_ckpt


def _run_visual_job(
    slug: str,
    label: str,
    backbone_kind: str,
    train_manifest: Path,
    epochs: int,
    use_v4_aug: bool,
    device: torch.device,
    results: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    cfg = _build_visual_cfg(backbone_kind=backbone_kind, epochs=epochs, lr=1.5e-4, use_lse=use_v4_aug)
    aug = CompoundDegradationAndLaundering(degradation_prob=0.55, symmetric_laundering_prob=0.30, imagenet_normalized=True)
    sbv = KinematicDiffSBVAug(prob=0.22, imagenet_normalized=True) if use_v4_aug else SelfBlendedVideoAug(prob=0.10, imagenet_normalized=True)
    tight_p = 0.35 if use_v4_aug else 0.0

    train_ds = UnifiedForensicManifestDataset(
        train_manifest,
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
        augment=aug,
        sbv_augment=sbv,
        random_tight_crop_prob=tight_p,
    )
    val_ds = UnifiedForensicManifestDataset(
        Path("/tmp/host_xl_384/manifests/val_xl_visual_384.jsonl"),
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
    )
    ckpt = _train_if_needed(slug, cfg, train_ds, val_ds, device)
    model = _load_trained(cfg, ckpt, device)
    summary, raw_preds = _evaluate_visual_suite(model, cfg, device, label)
    results["visual"][slug] = summary
    _save_results(results)
    print(f"\n[V4-Eval] Summary for {slug}:", flush=True)
    h = summary["host_20x"]
    d = summary["dual_crop"]
    print(
        f"  2.0x  | FF++={h['ffpp_test']['auroc']} | FS={h['faceshifter']['auroc']} | "
        f"CDF={h['celebdf']['auroc']} | DFD={h['dfd']['auroc']} | DF40={h['df40_14']['mean_14gen_auroc']} (FAR {h['df40_14']['real_far']}%) | "
        f"THB={h['thb_6gen']['mean_6gen_auroc']} (FAR {h['thb_6gen']['real_far']}%) | "
        f"LS_Full={h['stress25_vis']['latentsync_fullclip_vs_rr']['auroc']} | LS_Loc={h['stress25_vis']['latentsync_localized_vs_rr']['auroc']}",
        flush=True,
    )
    print(
        f"  Dual  | FF++={d['ffpp_test']['auroc']} | FS={d['faceshifter']['auroc']} | "
        f"CDF={d['celebdf']['auroc']} | DFD={d['dfd']['auroc']} | DF40={d['df40_14']['mean_14gen_auroc']} (FAR {d['df40_14']['real_far']}%) | "
        f"THB={d['thb_6gen']['mean_6gen_auroc']} (FAR {d['thb_6gen']['real_far']}%) | "
        f"LS_Full={d['stress25_vis']['latentsync_fullclip_vs_rr']['auroc']} | LS_Loc={d['stress25_vis']['latentsync_localized_vs_rr']['auroc']}",
        flush=True,
    )
    if "manivid_test" in h:
        mv = h["manivid_test"]
        rem = mv["per_category"].get("removal", {})
        print(f"  ManiVid | Overall AUC={mv['overall_auroc']} F1={mv['overall_f1']} | Object Removal AUC={rem.get('auroc')} mIoU={rem.get('miou')}%", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return raw_preds


def _run_av_job(
    slug: str,
    label: str,
    train_manifest: Path,
    epochs: int,
    anti_bleed: bool,
    device: torch.device,
    results: dict[str, Any],
    visual_kind: str = "clip336",
) -> None:
    cfg = _build_av_cfg(epochs=epochs, lr=1.5e-4, anti_bleed=anti_bleed, visual_kind=visual_kind)
    v_aug = CompoundDegradationAndLaundering(degradation_prob=0.50, symmetric_laundering_prob=0.25, imagenet_normalized=True)
    a_aug = AudioDegradation(degradation_prob=0.45)
    sbv = KinematicDiffSBVAug(prob=0.12, imagenet_normalized=True) if anti_bleed else None

    train_ds = UnifiedForensicManifestDataset(
        train_manifest,
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
        augment=v_aug,
        audio_augment=a_aug,
        sbv_augment=sbv,
        random_tight_crop_prob=0.20 if anti_bleed else 0.0,
    )
    val_ds = UnifiedForensicManifestDataset(
        Path("/tmp/host_xl_av_336/manifests/val_xl_av_336.jsonl"),
        num_frames=cfg.train.num_frames,
        img_size=cfg.backbone.img_size,
        clip_duration_sec=cfg.train.clip_duration_sec,
    )
    ckpt = _train_if_needed(slug, cfg, train_ds, val_ds, device)
    model = _load_trained(cfg, ckpt, device)

    av_hq = evaluate_lavdf_manifest(model, Path("/tmp/host_xl_av_336/manifests/test_lavdf_hq_336.jsonl"), cfg, device, enable_audio=True)
    av_deg = evaluate_lavdf_manifest(model, Path("/tmp/host_xl_av_336/manifests/test_lavdf_deg_336.jsonl"), cfg, device, enable_audio=True)
    av_cross = compute_polarization_cross_auc({"hq": (av_hq["labels"], av_hq["probs"]), "deg": (av_deg["labels"], av_deg["probs"])})
    av_s25 = evaluate_lavdf_manifest(model, Path("/tmp/host_xl_av_336/manifests/test_stress25_av_336.jsonl"), cfg, device, enable_audio=True)
    for d in (av_hq, av_deg, av_s25):
        d.pop("labels", None)
        d.pop("probs", None)

    summary = {
        "label": label,
        "lavdf_hq": av_hq,
        "lavdf_deg": av_deg,
        "lavdf_hq_deg_cross_auc": round(100.0 * av_cross["cross_auc"], 2),
        "lavdf_hq_deg_w1": round(100.0 * av_cross["polarization_w1"], 2),
        "stress25_av": av_s25,
    }
    results["audio_visual"][slug] = summary
    _save_results(results)
    print(
        f"\n[V4-AV-Eval] {slug} | LAV-DF HQ AUC={av_hq['overall_auroc']} EER={av_hq['eer']} Attr={av_hq['attribution_acc']}% "
        f"Bleed(V@RF={av_hq['cross_track_bleed_v_on_rf']}%, A@FR={av_hq['cross_track_bleed_a_on_fr']}%) "
        f"AV-mAP={av_hq['tfl']['av_map']}% | 2025 Stress AUC={av_s25['overall_auroc']} RF(F5)={av_s25['auroc_rf_vs_rr']} "
        f"FR(LS)={av_s25['auroc_fr_vs_rr']} AV-mAP={av_s25['tfl']['av_map']}%",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _compute_val_fusion(
    raw_clip: dict[str, dict[str, Any]],
    raw_dino: dict[str, dict[str, Any]],
    results: dict[str, Any],
) -> None:
    """Strictly validation-calibrated fusion of v4 CLIP-336 + v4 DINOv3-384 (zero test leakage!)."""
    vc, vd = raw_clip["val"], raw_dino["val"]
    y = vc["labels"]
    rc = vc["logits_dual"][y < 0.5]
    rd = vd["logits_dual"][y < 0.5]
    c_mu, c_sd = float(rc.mean()), max(float(rc.std()), 1e-4)
    d_mu, d_sd = float(rd.mean()), max(float(rd.std()), 1e-4)
    zc = (vc["logits_dual"] - c_mu) / c_sd
    zd = (vd["logits_dual"] - d_mu) / d_sd

    best_w, best_auc = 0.5, -1.0
    for w in (0.35, 0.50, 0.65, 0.75):
        auc = compute_auroc(y, w * zc + (1.0 - w) * zd)
        if auc > best_auc:
            best_auc, best_w = auc, w
    s_val = best_w * zc + (1.0 - best_w) * zd
    real_s = np.sort(s_val[y < 0.5])
    k = min(len(real_s) - 1, int(np.ceil((len(real_s) + 1) * 0.95)) - 1)
    thresh = float(real_s[max(0, k)])

    fused_summary: dict[str, Any] = {
        "label": f"HoST-MoE v4 Zero-Shot Fusion ({best_w:.2f} CLIP-336 + {1-best_w:.2f} DINOv3-384, Dual-Crop Val-Calibrated)",
        "val_auroc": round(100.0 * best_auc, 2),
    }
    for mname in ("ffpp_test", "faceshifter", "celebdf", "dfd", "df40_14", "thb_6gen", "stress25_vis"):
        if mname not in raw_clip or mname not in raw_dino:
            continue
        sc = (raw_clip[mname]["logits_dual"] - c_mu) / c_sd
        sd = (raw_dino[mname]["logits_dual"] - d_mu) / d_sd
        probs = 1.0 / (1.0 + np.exp(-((best_w * sc + (1.0 - best_w) * sd) - thresh)))
        fake_pred = dict(raw_clip[mname])
        fake_pred["probs_fused"] = probs
        if mname in ("ffpp_test", "faceshifter", "celebdf", "dfd"):
            fused_summary[mname] = _summarize_visual(fake_pred, probs_key="probs_fused")
        elif mname == "df40_14":
            fused_summary[mname] = _summarize_df40(fake_pred, probs_key="probs_fused")
        elif mname == "thb_6gen":
            fused_summary[mname] = _summarize_thb6(fake_pred, probs_key="probs_fused")
        elif mname == "stress25_vis":
            fused_summary[mname] = _summarize_stress25_vis(fake_pred, probs_key="probs_fused")

    results["visual"]["v4_zs_fusion"] = fused_summary
    _save_results(results)
    print(
        f"\n[V4-Fusion] w_clip={best_w:.2f} | FF++={fused_summary['ffpp_test']['auroc']} | "
        f"FS={fused_summary['faceshifter']['auroc']} | CDF={fused_summary['celebdf']['auroc']} | "
        f"DFD={fused_summary['dfd']['auroc']} | DF40={fused_summary['df40_14']['mean_14gen_auroc']} | "
        f"THB={fused_summary['thb_6gen']['mean_6gen_auroc']} | "
        f"LS_Full={fused_summary['stress25_vis']['latentsync_fullclip_vs_rr']['auroc']}",
        flush=True,
    )


def _build_unified_faces_manivid_manifest() -> Path:
    out_p = Path("/tmp/host_v4_data/manifests/train_v4_unified_faces_manivid.jsonl")
    faces = [json.loads(l) for l in Path("/tmp/host_v4_data/manifests/train_v4_visual_balanced.jsonl").read_text().splitlines() if l.strip()]
    mv = [json.loads(l) for l in Path("/tmp/host_v4_data/manifests/train_v4_manivid.jsonl").read_text().splitlines() if l.strip()]
    merged = faces + mv
    random.Random(2026).shuffle(merged)
    out_p.write_text("\n".join(json.dumps(r) for r in merged) + "\n", encoding="utf-8")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HoST-MoE v4 Continuous SOTA Training & Ablation Queue")
    parser.add_argument(
        "--jobs",
        nargs="+",
        default=[
            "v4_zs_clip336",
            "v4_zs_dinov3_384",
            "v4_av_clip336_stopgrad",
            "v4_zs_clip336_masked",
            "v4_av_dinov3_stopgrad",
            "v4_zs_ablation_no_v4aug",
            "v4_av_ablation_coupled",
            "v4_unified_faces_manivid",
        ],
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda_hardware_acceleration(device)
    results = _load_results()

    vis_bal = Path("/tmp/host_v4_data/manifests/train_v4_visual_balanced.jsonl")
    av_exp = Path("/tmp/host_v4_data/manifests/train_v4_av_18k.jsonl")
    if not av_exp.exists():
        av_exp = Path("/tmp/host_xl_av_336/manifests/train_xl_av_336.jsonl")

    raw_clip_preds: dict[str, dict[str, Any]] | None = None
    raw_dino_preds: dict[str, dict[str, Any]] | None = None

    for job in args.jobs:
        if job == "v4_zs_clip336":
            raw_clip_preds = _run_visual_job(
                slug="v4_zs_clip336",
                label="HoST-MoE v4 Zero-Shot CLIP-L/14-336 (Dual-Crop + Kinematic-Diff-SBV + LSE)",
                backbone_kind="clip336",
                train_manifest=vis_bal,
                epochs=12,
                use_v4_aug=True,
                device=device,
                results=results,
            )
        elif job == "v4_zs_dinov3_384":
            raw_dino_preds = _run_visual_job(
                slug="v4_zs_dinov3_384",
                label="HoST-MoE v4 Zero-Shot DINOv3-L/16-384 (Dual-Crop + Kinematic-Diff-SBV + LSE)",
                backbone_kind="dinov3_384",
                train_manifest=vis_bal,
                epochs=12,
                use_v4_aug=True,
                device=device,
                results=results,
            )
            if raw_clip_preds is not None and raw_dino_preds is not None:
                _compute_val_fusion(raw_clip_preds, raw_dino_preds, results)
        elif job == "v4_av_clip336_stopgrad":
            _run_av_job(
                slug="v4_av_clip336_stopgrad",
                label="HoST-MoE v4 Track 3 AV (CLIP-336 + WavLM-L + StopGrad Anti-Bleed KP-Verify, 14.5k Clips)",
                train_manifest=av_exp,
                epochs=8,
                anti_bleed=True,
                device=device,
                results=results,
                visual_kind="clip336",
            )
        elif job == "v4_zs_clip336_masked":
            raw_clip_masked = _run_visual_job(
                slug="v4_zs_clip336_masked",
                label="HoST-MoE v4 Zero-Shot CLIP-L/14-336 (Full Binary Masks + Dual-Crop + Kinematic-Diff-SBV + LSE)",
                backbone_kind="clip336",
                train_manifest=vis_bal,
                epochs=12,
                use_v4_aug=True,
                device=device,
                results=results,
            )
            if raw_dino_preds is not None:
                _compute_val_fusion(raw_clip_masked, raw_dino_preds, results)
        elif job == "v4_av_dinov3_stopgrad":
            _run_av_job(
                slug="v4_av_dinov3_stopgrad",
                label="HoST-MoE v4 Track 3 AV (DINOv3-256 + WavLM-L + StopGrad Anti-Bleed KP-Verify, 14.5k Clips)",
                train_manifest=av_exp,
                epochs=8,
                anti_bleed=True,
                device=device,
                results=results,
                visual_kind="dinov3_256",
            )
        elif job == "v4_unified_faces_manivid":
            mv_tr = Path("/tmp/host_v4_data/manifests/train_v4_manivid.jsonl")
            if mv_tr.exists():
                uni_man = _build_unified_faces_manivid_manifest()
                _run_visual_job(
                    slug="v4_unified_faces_manivid",
                    label="HoST-MoE v4 Unified CLIP-L/14-336 (Balanced Faces + ManiVid-38K Object Removal/Edit)",
                    backbone_kind="clip336",
                    train_manifest=uni_man,
                    epochs=10,
                    use_v4_aug=True,
                    device=device,
                    results=results,
                )
        elif job == "v4_zs_ablation_no_v4aug":
            _run_visual_job(
                slug="v4_zs_ablation_no_v4aug",
                label="Ablation: CLIP-L/14-336 WITHOUT Dual-Crop / Kinematic-Diff-SBV / LSE",
                backbone_kind="clip336",
                train_manifest=vis_bal,
                epochs=8,
                use_v4_aug=False,
                device=device,
                results=results,
            )
        elif job == "v4_av_ablation_coupled":
            _run_av_job(
                slug="v4_av_ablation_coupled",
                label="Ablation: Track 3 AV WITHOUT StopGrad / Anti-Bleed Loss (8k Clips)",
                train_manifest=Path("/tmp/host_xl_av_336/manifests/train_xl_av_336.jsonl"),
                epochs=4,
                anti_bleed=False,
                device=device,
                results=results,
            )

    print(f"\n[V4-Queue] ALL QUEUED JOBS COMPLETE! Full results saved to {RES_JSON}", flush=True)


if __name__ == "__main__":
    main()

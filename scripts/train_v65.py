"""HoST v6.5 visual-only flagship training:
- Native-resolution 320x320 context + scale-matched 20 Hz mouth/upper-face/host-ring ROIs
- STHostSHDC (spatial + temporal host, supervised anchor gate, pristine host alignment)
- DualRefFastForensics (20 Hz auxiliary-supervised stream + 15% DINO dropout)
- Multi-SBV v2 (log-uniform 0.20-1.50s spans, sharpness-matched diffusion lip-sync) + Symmetric Perturbations
- Multi-axis dev selection (macro AUROC, lavdf_vis AP@50, perturbed AUROC, strict max-domain FAR penalty)
- Length-calibrated FP32 6-domain conformal calibration (for both best.pt and last.pt)
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from host_forensics.benchmark.adapters import suppress
from host_forensics.data import v65 as data
from host_forensics.metrics.evaluation import _single_track_ap
from host_forensics.models.v65 import (
    VISUAL_ENCODERS,
    HoSTV65,
    decide_tracks,
    fit_calibration,
    lowlevel_grid,
    masks,
    median_context,
    objective_v65,
)


def publish(path, payload):
    if shutil.disk_usage(path.parent).free < 2 * (1 << 30):
        raise OSError("Less than 2 GiB remaining for checkpoints")
    pending = path.with_suffix(".writing")
    if path.suffix == ".pt":
        torch.save(payload, pending)
    else:
        pending.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))
    pending.replace(path)


def combine_pairs_np(pair_list):
    views = [v for pair_xy in pair_list for v in pair_xy]
    return {k: np.stack([r[k] for r in views]) for k in views[0]}


def combine_views_np(views):
    return {k: np.stack([r[k] for r in views]) for k in views[0]}


def to_gpu(batch_np):
    return {k: torch.from_numpy(v).pin_memory().to("cuda", non_blocking=True)
            for k, v in batch_np.items()}


def _worker_init(_worker_id):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class StepPairDataset(Dataset):
    def __init__(self, groups, start_step, total_steps, paired_steps, n_groups, seed, yunet_path):
        self.groups = groups
        self.start_step = start_step
        self.total_steps = total_steps
        self.paired_steps = paired_steps
        self.n_groups = n_groups
        self.seed = seed
        self.yunet_path = yunet_path
        self.length = max(0, (total_steps - start_step) * n_groups)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        step = self.start_step + (idx // self.n_groups) + 1
        slot = idx % self.n_groups
        rng = random.Random(self.seed * 10**9 + step * 100 + slot)
        local = step > self.paired_steps
        group = data.draw(self.groups, rng, local)
        return data.training_pair(group, rng.getrandbits(64), yunet_path=self.yunet_path)


class EvalWindowDataset(Dataset):
    def __init__(self, todo, yunet_path):
        self.todo = todo
        self.yunet_path = yunet_path

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, idx):
        entry = self.todo[idx]
        if len(entry) == 4:
            item_idx, view, start, win_dur = entry
            return item_idx, start, win_dur, data.sample(view, start, max_dur=win_dur, yunet_path=self.yunet_path)
        item_idx, view, start = entry
        return item_idx, start, 4.0, data.sample(view, start, yunet_path=self.yunet_path)


def _collate_eval(batch):
    indices = [x[0] for x in batch]
    starts = [x[1] for x in batch]
    win_durs = [x[2] for x in batch]
    stacked = combine_views_np([x[3] for x in batch])
    return indices, starts, win_durs, stacked


def _auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        for vi in np.flatnonzero(counts > 1):
            m = inv == vi
            ranks[m] = ranks[m].mean()
    n_pos, n_neg = pos.sum(), neg.sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def estimate_scales(model, train, workers, yunet_path):
    """Calibrate reliability target scale/tau from realistic benign degradations across genuine hosts."""
    rng = random.Random(17)
    pool = []
    for m in ("ffpp", "mozaic", "liveportrait", "lavdf_vis"):
        gs = train.get(m) or []
        if gs:
            pool.extend(rng.sample(gs, min(40, len(gs))))
    todo = [(i, g.views[0], 0.0) for i, g in enumerate(pool)]
    loader = DataLoader(
        EvalWindowDataset(todo, yunet_path=yunet_path),
        batch_size=16,
        num_workers=min(workers, 8),
        collate_fn=_collate_eval,
        multiprocessing_context="spawn" if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
        pin_memory=False,
    )
    diffs = []
    min_sup = max(12, int(round(0.045 * model.n_patches)))
    for _, _, _, batch in loader:
        batch = to_gpu(batch)
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        idx = torch.linspace(0, batch["valid"].shape[1] - 1, rgb.shape[1], device="cuda").round().long()
        _, ref = masks(batch["track"], model.grid, batch["visible"][:, idx])
        clean = median_context(lowlevel_grid(rgb), ref)
        h = rgb.shape[-1]
        x = F.interpolate(rgb.flatten(0, 1), size=max(128, int(round(h * 0.65))), mode="area")
        x = F.interpolate(x, size=h, mode="bilinear", align_corners=False).view_as(rgb)
        benign = median_context(lowlevel_grid((x * 0.94 + 0.01).clamp(0, 1)), ref)
        diffs.append((clean - benign).abs()[ref.sum(-1) >= min_sup])
    delta = torch.cat(diffs)
    if len(delta) < 32:
        raise ValueError("Insufficient outside-face regions to calibrate reference targets")
    model.ref.scale.copy_(delta.median(dim=0).values.clamp_min(0.001))
    # Use 75th percentile (instead of 90th) so q varies meaningfully on degraded/cluttered clips
    model.ref.tau.copy_((delta / model.ref.scale).mean(-1).quantile(0.75).clamp_min(0.01))


def eval_items(sets, calibration, match_dev_duration=True):
    rows = []
    genuine_sources = set()
    # Prioritize lavdf_vis ahead of lavdf_joint so short visual-only LAV-DF gets full source coverage
    order = sorted(sets.items(), key=lambda kv: (0 if kv[0] == "lavdf_vis" else 1, kv[0]))
    for method, groups in order:
        m_seed = int(hashlib.sha256(f"173/{method}".encode()).hexdigest()[:8], 16)
        rng = random.Random(m_seed)
        groups = sorted(groups, key=lambda x: x.source)
        rng.shuffle(groups)
        unique = {}
        for group in groups:
            if group.source not in genuine_sources:
                unique.setdefault(group.source, group)
        limit = 80 if calibration else 64
        for g in list(unique.values())[:limit]:
            pair_cap = None
            if (not calibration) and match_dev_duration and len(g.views) >= 2:
                pair_cap = min(data.duration(g.views[0].file), data.duration(g.views[1].file))
            slots = [(0, "native")] if calibration else [(0, "native"), (1, "edit")]
            for i, tag in slots:
                if i >= len(g.views):
                    continue
                if i == 0:
                    if g.source in genuine_sources:
                        continue
                    genuine_sources.add(g.source)
                rows.append((method, tag, g.views[i], pair_cap))
    return rows


def predecode_eval(items, workers, yunet_path):
    todo = []
    win_counts = np.zeros(len(items), dtype=np.int64)
    for i, item in enumerate(items):
        v = item[2]
        cap = item[3] if len(item) > 3 else None
        ws = data.windows(v, max_dur=cap)
        win_counts[i] = len(ws)
        for t in ws:
            win_dur = 4.0 if cap is None else min(4.0, max(0.5, cap - t))
            todo.append((i, v, t, win_dur))
    loader = DataLoader(
        EvalWindowDataset(todo, yunet_path=yunet_path),
        batch_size=16,
        num_workers=workers,
        collate_fn=_collate_eval,
        multiprocessing_context="spawn" if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
        pin_memory=False,
    )
    return list(loader), win_counts


def make_perturbed_eval_cache(cached_batches, sbv_engine, seed=909):
    """Build a deterministic perturbed copy of a subset of dev batches (tracks perturbation robustness)."""
    if sbv_engine is None:
        return []
    rng = random.Random(seed)
    out = []
    # Perturb every 2nd batch (~50% of dev windows) deterministically on CPU/GPU copy
    for b_idx, (indices, starts, win_durs, batch_np) in enumerate(cached_batches):
        if b_idx % 2 != 0:
            continue
        b_gpu = to_gpu(batch_np)
        n = len(indices)
        c_all = torch.arange(16, device=sbv_engine.device)
        f_all = torch.arange(80, device=sbv_engine.device)
        for i in range(0, n, 2):
            hi = min(i + 2, n)
            ops = sbv_engine._sample_perturb_ops(rng)
            pseed = rng.getrandbits(31)
            for k in ("context", "mouth", "upper_face", "host_ring"):
                t_sel = c_all if k == "context" else f_all
                sbv_engine._apply_perturbation_to_tensor(b_gpu[k][i:hi], t_sel, ops, pseed)
        pert_np = {k: v.cpu().numpy() for k, v in b_gpu.items()}
        out.append((indices, starts, win_durs, pert_np))
        del b_gpu
    return out


@torch.no_grad()
def predict_cached(model, cached_batches, n_items, micro_eval=8, use_fp32=False, collect_proposals=False):
    model.eval()
    result = np.full((n_items, 2), -1e4, dtype=np.float64)
    has_valid = np.zeros((n_items, 2), dtype=bool)
    proposals = [[] for _ in range(n_items)] if collect_proposals else None
    for indices, starts, win_durs, full_batch in cached_batches:
        n = len(indices)
        for lo in range(0, n, micro_eval):
            hi = min(lo + micro_eval, n)
            x = to_gpu({k: v[lo:hi] for k, v in full_batch.items()})
            with torch.autocast("cuda", enabled=not use_fp32, dtype=torch.bfloat16):
                out = model(x)
            sc = out["score"].float().cpu().numpy()
            hv = out["has_valid"].cpu().numpy()
            if collect_proposals:
                logits_np = out["logits"][:, 0].float().cpu().numpy()
                valid_np = out["valid"][:, 0].cpu().numpy()
                bounds_np = out["bounds"][:, 0].float().cpu().numpy()
            for j, (idx_item, row_sc, row_hv) in enumerate(zip(indices[lo:hi], sc, hv)):
                if row_hv[0]:
                    if not has_valid[idx_item, 0]:
                        result[idx_item, 0] = row_sc[0]
                        has_valid[idx_item, 0] = True
                    else:
                        result[idx_item, 0] = max(result[idx_item, 0], row_sc[0])
                    if collect_proposals:
                        st = float(starts[lo + j])
                        end_cap = st + float(win_durs[lo + j])
                        lg = logits_np[j]
                        vl = valid_np[j]
                        offs = bounds_np[j]
                        for bi in np.argsort(-lg)[:12]:
                            t = st + (int(bi) + 0.5) / 20.0
                            if vl[bi] and t < end_cap:
                                dlo, dhi = offs[bi].tolist()
                                a, b = max(st, t - dlo), min(end_cap, t + dhi)
                                if b > a:
                                    proposals[idx_item].append((float(lg[bi]), a, b, t))
    model.train()
    if collect_proposals:
        proposals = [suppress(p) for p in proposals]
    return result, has_valid, proposals


def fit_length_gamma(raw_scores, has_valid, vis_labels, win_counts):
    """Fit extreme-value window-count adjustment gamma >= 0 strictly on genuine cal clips."""
    ok = (vis_labels == 0) & has_valid[:, 0]
    s = np.asarray(raw_scores[ok, 0], dtype=np.float64)
    w = np.maximum(1, np.asarray(win_counts[ok], dtype=np.float64))
    log_w = np.log(w)
    if len(s) < 20 or np.std(log_w) < 0.05:
        return 0.0

    med_w = float(np.median(w))
    long_m = w > med_w
    short_m = ~long_m
    best_gamma, best_loss = 0.0, float("inf")
    for gamma in np.linspace(0.0, 0.65, 66):
        adj = s - gamma * log_w
        sd = float(np.std(adj))
        corr = abs(float(np.corrcoef(adj, log_w)[0, 1])) if sd > 1e-6 else 0.0
        q95 = float(np.percentile(adj, 95))
        far_diff = 0.0
        if long_m.sum() >= 5 and short_m.sum() >= 5:
            far_diff = max(0.0, float((adj[long_m] > q95).mean() - (adj[short_m] > q95).mean()))
        loss = sd + 2.0 * corr + 2.5 * far_diff
        if loss < best_loss:
            best_loss = loss
            best_gamma = float(gamma)
    return round(best_gamma, 4)


def selection(items, scores, has_valid, proposals, pert_scores=None, pert_hv=None):
    vis_y = np.array([item[2].visual for item in items])
    vis_cal_labels = np.where(vis_y == 0, 0, -1)
    dev_cal = fit_calibration(scores, has_valid, vis_cal_labels, target_far=0.05, visual_only=True)
    dec = decide_tracks(scores, has_valid, dev_cal)

    vis_hits = defaultdict(list)
    vis_far = defaultdict(list)
    by_method_y = defaultdict(list)
    by_method_s = defaultdict(list)
    vis_eval_y, vis_eval_s = [], []

    lav_vis_preds, lav_vis_gts = [], []
    for i, item in enumerate(items):
        m, _, view = item[0], item[1], item[2]
        z_i = dec["z"][i]
        hv = has_valid[i]
        vis_m_flag = bool(hv[0] and (z_i[0] > dev_cal["visual"]))
        if hv[0]:
            if view.visual == 1:
                vis_hits[m].append(vis_m_flag)
                vis_eval_y.append(1)
                vis_eval_s.append(z_i[0])
                by_method_y[m].append(1)
                by_method_s[m].append(z_i[0])
            elif view.visual == 0:
                vis_far[m].append(vis_m_flag)
                vis_eval_y.append(0)
                vis_eval_s.append(z_i[0])
                by_method_y[m].append(0)
                by_method_s[m].append(z_i[0])
            if m == "lavdf_vis" and proposals is not None:
                cap = item[3] if len(item) > 3 else None
                gts = []
                if view.visual == 1 and view.periods:
                    for a, b in view.periods:
                        if cap is not None:
                            b = min(b, float(cap))
                        if b > a:
                            gts.append((float(a), float(b)))
                lav_vis_gts.append(gts)
                lav_vis_preds.append([(p["start"], p["end"], p["event_logit"]) for p in proposals[i]])

    vis_recalls = {m: float(np.mean(v)) for m, v in sorted(vis_hits.items())}
    vis_fars = {m: float(np.mean(v)) for m, v in sorted(vis_far.items())}
    vis_aurocs = {
        m: _auroc(by_method_y[m], by_method_s[m])
        for m in sorted(by_method_y)
        if len(set(by_method_y[m])) == 2
    }
    macro_vis = float(np.mean(list(vis_recalls.values())))
    macro_auroc = float(np.mean(list(vis_aurocs.values()))) if vis_aurocs else _auroc(vis_eval_y, vis_eval_s)
    vis_auroc = _auroc(vis_eval_y, vis_eval_s)
    max_domain_far = max(vis_fars.values()) if vis_fars else 0.0
    mean_domain_far = float(np.mean(list(vis_fars.values()))) if vis_fars else 0.0

    lavdf_vis_ap50 = float(_single_track_ap(lav_vis_preds, lav_vis_gts, 0.50)) if any(lav_vis_gts) else 0.0

    perturbed_auroc = macro_auroc
    if pert_scores is not None and pert_hv is not None:
        pmask = pert_hv[:, 0] & ((vis_y == 0) | (vis_y == 1))
        if pmask.any() and len(set(vis_y[pmask].tolist())) == 2:
            perturbed_auroc = _auroc(vis_y[pmask], pert_scores[pmask, 0])

    # Multi-axis selection favoring high AUROC, strong recall, perturbation resilience, tAP, and <=5% domain FAR
    composite = (
        0.40 * macro_auroc
        + 0.25 * macro_vis
        + 0.15 * perturbed_auroc
        + 0.10 * lavdf_vis_ap50
        + 0.10 * (1.0 - mean_domain_far)
        - 0.50 * max(0.0, max_domain_far - 0.07)
    )

    return dict(
        composite=composite,
        macro_auroc=macro_auroc,
        vis_auroc=vis_auroc,
        macro_vis=macro_vis,
        perturbed_auroc=perturbed_auroc,
        lavdf_vis_ap50=lavdf_vis_ap50,
        by_method=vis_recalls,
        auroc_by_method=vis_aurocs,
        real_far_by_method=vis_fars,
        mean_domain_far=mean_domain_far,
        max_domain_far=max_domain_far,
        dev_calibration=dev_cal,
    )


def learn_step(model, batch, optim, params, micro, args):
    optim.zero_grad(set_to_none=True)
    total = 2 * args.groups
    metrics = []
    for lo in range(0, total, micro):
        x = {k: v[lo:lo + micro] for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            loss, parts = objective_v65(
                out, x, model.ref,
                rank_weight=args.ranking,
                pol_weight=args.pol_weight,
                mask_weight=args.mask_weight,
                anchor_weight=args.anchor_weight,
                align_weight=args.align_weight,
                aux_fast_weight=args.aux_fast_weight,
            )
        (loss * (len(x["labels"]) / total)).backward()
        metrics.append(torch.cat((loss.detach()[None], parts)))
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optim.step()
    return torch.cat([torch.stack(metrics).mean(0), grad[None]])


def calibrate_snapshot(model, state_dict, cal_items, cal_cached, cal_win_counts):
    model.load_trainable_state_dict(state_dict)
    raw_preds, cal_hv, _ = predict_cached(
        model, cal_cached, len(cal_items), micro_eval=8, use_fp32=True, collect_proposals=False,
    )
    vis_labels = np.array([item[2].visual for item in cal_items])
    gamma = fit_length_gamma(raw_preds, cal_hv, vis_labels, cal_win_counts)
    adj_preds = raw_preds.copy()
    adj_preds[:, 0] = raw_preds[:, 0] - gamma * np.log(np.maximum(1, cal_win_counts))
    calibration = fit_calibration(adj_preds, cal_hv, vis_labels, target_far=0.05, visual_only=True)
    calibration["schema"] = "v6.5_visual_only"
    calibration["length_gamma"] = float(gamma)
    return calibration


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    yunet_path = str(data_root / "yunet.onnx")

    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(0)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)

    raw = data.manifests(
        args.lav_root, args.lav_meta,
        ffpp_root=args.ffpp_root, max_border_mae=args.max_border_mae, root=data_root,
    )
    groups = data.by_source(raw["train"])
    dev = eval_items(raw["dev"], calibration=False)
    cal = eval_items(raw["cal"], calibration=True)

    info = {p: {m: [asdict(g) for g in gs] for m, gs in sets.items()} for p, sets in raw.items()}
    manifest = json.dumps(info, sort_keys=True).encode()
    fingerprint = hashlib.sha256(manifest).hexdigest()
    code = hashlib.sha256()
    for file in (
        Path(__file__),
        Path(data.__file__),
        Path("src/host_forensics/models/v65.py"),
        Path("src/host_forensics/models/sbv_v65.py"),
    ):
        if file.exists():
            code.update(file.read_bytes())

    config = dict(
        vars(args),
        version="6.5",
        visual_only=True,
        manifest_sha256=fingerprint,
        code_sha256=code.hexdigest(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        encoders=VISUAL_ENCODERS,
        cuda=str(torch.version.cuda),
        packages={p: importlib.metadata.version(p) for p in ("transformers", "av", "pyarrow")},
    )
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Existing run configuration, sources or code differ. Use a fresh run ID.")
    publish(out / "config.json", config)
    publish(out / "manifest.json", info)
    del manifest, info

    model = HoSTV65(
        width=args.width,
        mode=args.mode,
        fast=not args.no_mouth,
        ctx_size=args.ctx_size,
        vision_chunk=args.vision_chunk,
        lora_rank=args.lora_rank,
        lora_blocks=args.lora_blocks,
        principal_rank=args.principal_rank,
        dino_drop_prob=args.dino_drop,
        sem_drop_prob=args.sem_drop,
    ).cuda().train()
    model.mouth.stem.to(memory_format=torch.channels_last)

    sbv_engine = None
    if args.sbv_prob > 0 or args.perturb_prob > 0 or args.webcam_prob > 0:
        from host_forensics.models.sbv_v65 import MultiFamilyVisualSBV65
        sbv_engine = MultiFamilyVisualSBV65(
            device="cuda",
            sbv_prob=args.sbv_prob,
            perturb_prob=args.perturb_prob,
            webcam_prob=args.webcam_prob,
            ctx_size=args.ctx_size,
        )
        print(
            f"GPU MultiFamilyVisualSBV65 active (vaes={list(sbv_engine.vaes.keys())}, "
            f"sbv_prob={args.sbv_prob}, perturb_prob={args.perturb_prob}, webcam_prob={args.webcam_prob})",
            flush=True,
        )

    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".lora_" in name:
            lora_params.append(p)
        else:
            head_params.append(p)
    params = head_params + lora_params
    print(
        f"HoST v6.5 trainable={sum(p.numel() for p in params):,} "
        f"(head={sum(p.numel() for p in head_params):,}, ortho_lora={sum(p.numel() for p in lora_params):,}) "
        f"ctx={args.ctx_size} dev/cal={len(dev)}/{len(cal)} groups={args.groups} workers={args.workers}",
        flush=True,
    )

    param_groups = [{"params": head_params, "lr": args.lr, "base_lr": args.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr})
    optim = torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)

    total = args.paired_steps + args.local_steps
    warm = round(total * 0.05)
    step, micro = 0, min(args.groups * 2, args.micro)
    best = (-1.0, -2.0)

    latest = out / "last.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(saved["model"])
        optim.load_state_dict(saved["optim"])
        step, micro, best = saved["step"], saved["micro"], saved["best"]
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
        del saved
        print("resumed at step", step, flush=True)
    else:
        estimate_scales(model, raw["train"], args.workers, yunet_path=yunet_path)
        print("reference scales calibrated tau=", float(model.ref.tau), flush=True)

    dev_cached = None
    pert_dev_cached = None
    if step < total:
        t_pre = time.monotonic()
        dev_cached, _ = predecode_eval(dev, args.workers, yunet_path=yunet_path)
        pert_dev_cached = make_perturbed_eval_cache(dev_cached, sbv_engine, seed=909)
        print(
            f"predecoded {len(dev)} dev items ({len(dev_cached)} clean + {len(pert_dev_cached)} pert batches) "
            f"in {time.monotonic() - t_pre:.1f}s",
            flush=True,
        )

        dataset = StepPairDataset(
            groups=groups,
            start_step=step,
            total_steps=total,
            paired_steps=args.paired_steps,
            n_groups=args.groups,
            seed=args.seed,
            yunet_path=yunet_path,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.groups,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=combine_pairs_np,
            pin_memory=False,
            prefetch_factor=2 if args.workers > 0 else None,
            multiprocessing_context="spawn" if args.workers > 0 else None,
            worker_init_fn=_worker_init if args.workers > 0 else None,
            persistent_workers=False,
        )

        records = []
        tick = time.monotonic()
        for raw_batch in loader:
            batch = to_gpu(raw_batch)
            del raw_batch
            step += 1
            if sbv_engine is not None:
                batch = sbv_engine.apply_batch(batch, step_seed=args.seed * 10**7 + step)
            rate = (step / warm if step <= warm else
                    0.5 + 0.5 * math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for pg in optim.param_groups:
                pg["lr"] = pg["base_lr"] * rate
            while True:
                try:
                    metrics = learn_step(model, batch, optim, params, micro, args)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro <= 2:
                        raise
                    optim.zero_grad(set_to_none=True)
                    micro = max(2, (micro // 4) * 2)
                    print("GPU microbatch reduced to", micro, "at step", step, flush=True)
                torch.cuda.empty_cache()
            records.append(metrics)
            del batch

            if step % 25 == 0 or step == 1:
                secs = max(1e-3, time.monotonic() - tick)
                vals = [round(x, 4) for x in torch.stack(records).mean(0).tolist()]
                print(
                    f"step {step}/{total} p{1 + int(step > args.paired_steps)} "
                    f"lr={optim.param_groups[0]['lr']:.2e} "
                    f"[loss,det,fast,evt,diou,rnk,msk,anc,aln,pol,ref,grad]={vals} "
                    f"clips/s={len(records) * 2 * args.groups / secs:.2f} "
                    f"peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                    flush=True,
                )
                records.clear()
                tick = time.monotonic()

            if step % 500 == 0 or step == total:
                scores, hv, props = predict_cached(
                    model, dev_cached, len(dev), micro_eval=min(micro, 8),
                    use_fp32=False, collect_proposals=True,
                )
                p_scores, p_hv = (None, None)
                if pert_dev_cached:
                    p_scores, p_hv, _ = predict_cached(
                        model, pert_dev_cached, len(dev), micro_eval=min(micro, 8),
                        use_fp32=False, collect_proposals=False,
                    )
                report = selection(dev, scores, hv, props, pert_scores=p_scores, pert_hv=p_hv)
                print("development", step, json.dumps(report), flush=True)
                publish(out / f"dev-{step}.json", report)
                key = (report["composite"], -report["max_domain_far"])
                if step == args.paired_steps:
                    publish(out / "paired.pt", dict(model=model.trainable_state_dict(), step=step, dev=report))
                if (step > args.paired_steps or not args.local_steps) and key > best:
                    best = key
                    publish(out / "best.pt", dict(model=model.trainable_state_dict(), step=step, dev=report))
                tick = time.monotonic()

            if step % 250 == 0 or step in (total, args.paired_steps):
                publish(latest, dict(
                    model=model.trainable_state_dict(),
                    optim=optim.state_dict(),
                    step=step,
                    micro=micro,
                    best=best,
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ))
        del dev_cached, pert_dev_cached

    # Deterministic FP32 6-domain length-calibrated calibration on strictly disjoint cal split
    cal_cached, cal_win_counts = predecode_eval(cal, args.workers, yunet_path=yunet_path)
    selected = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    calibration = calibrate_snapshot(model, selected["model"], cal, cal_cached, cal_win_counts)
    publish(out / "calibrated.pt", dict(**selected, calibration=calibration, config=config))

    # Also calibrate step=total (last.pt) automatically for cheap diagnostic comparison!
    last_saved = torch.load(latest, map_location="cpu", weights_only=True)
    last_cal = calibrate_snapshot(model, last_saved["model"], cal, cal_cached, cal_win_counts)
    last_dev = json.loads((out / f"dev-{last_saved['step']}.json").read_text()) if (out / f"dev-{last_saved['step']}.json").exists() else {}
    publish(out / "calibrated_last.pt", dict(
        model=last_saved["model"], step=last_saved["step"], dev=last_dev,
        calibration=last_cal, config=config,
    ))

    publish(out / "complete.json", dict(
        steps=step,
        selected=selected["step"],
        dev=selected["dev"],
        calibration=calibration,
        last_calibration=last_cal,
    ))
    print("completed", out, calibration, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--data-root", default="data/v5")
    p.add_argument("--lav-root", default="/tmp/lavdf_xl_raw")
    p.add_argument("--lav-meta", required=True)
    p.add_argument("--ffpp-root", required=True)
    p.add_argument("--max-border-mae", type=float, default=data.MAX_BORDER_MAE)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--mode", choices=["paired", "free", "constant", "absolute"], default="paired")
    p.add_argument("--width", type=int, choices=[128, 256], default=256)
    p.add_argument("--ctx-size", type=int, default=320)
    p.add_argument("--no-mouth", action="store_true")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-blocks", type=int, default=8)
    p.add_argument("--principal-rank", type=int, default=512)
    p.add_argument("--lora-lr", type=float, default=5e-5)
    p.add_argument("--dino-drop", type=float, default=0.15)
    p.add_argument("--sem-drop", type=float, default=0.15)
    p.add_argument("--sbv-prob", type=float, default=0.35)
    p.add_argument("--perturb-prob", type=float, default=0.45)
    p.add_argument("--webcam-prob", type=float, default=0.12)
    p.add_argument("--ranking", type=float, default=0.25)
    p.add_argument("--pol-weight", type=float, default=0.60)
    p.add_argument("--mask-weight", type=float, default=0.25)
    p.add_argument("--anchor-weight", type=float, default=0.40)
    p.add_argument("--align-weight", type=float, default=0.20)
    p.add_argument("--aux-fast-weight", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--vision-chunk", type=int, default=64)
    p.add_argument("--paired-steps", type=int, default=2500)
    p.add_argument("--local-steps", type=int, default=7500)
    train(p.parse_args())

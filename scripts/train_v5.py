"""HoST v5.2 parallelized single-GPU flagship training with GPU Diff/Vocos-SBV, top-4 LoRA, and unified calibration."""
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

from host_forensics.data import v5 as data
from host_forensics.models.v5 import (
    ENCODERS,
    VISUAL_ENCODERS,
    HoSTV5,
    conformal_quantile,
    decide_tracks,
    fit_calibration,
    lowlevel,
    masks,
    median_context,
    objective,
)


def publish(path, payload):
    if shutil.disk_usage(path.parent).free < 3 * (1 << 30):
        raise OSError("Less than 3 GiB remaining for checkpoints")
    pending = path.with_suffix(".writing")
    if path.suffix == ".pt":
        torch.save(payload, pending)
    else:
        pending.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))
    pending.replace(path)


def combine_pairs_np(pair_list):
    """Stack into plain NumPy arrays inside workers so /dev/shm (64 MB cap) is never touched."""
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
    """Deterministic per-pair dataset so all DataLoader worker processes decode in parallel."""

    def __init__(self, groups, start_step, total_steps, paired_steps, n_groups, seed, no_legacy,
                 visual_only=False):
        self.groups = groups
        self.start_step = start_step
        self.total_steps = total_steps
        self.paired_steps = paired_steps
        self.n_groups = n_groups
        self.seed = seed
        self.no_legacy = no_legacy
        self.visual_only = visual_only
        self.length = max(0, (total_steps - start_step) * n_groups)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        step = self.start_step + (idx // self.n_groups) + 1
        slot = idx % self.n_groups
        rng = random.Random(self.seed * 10**9 + step * 100 + slot)
        local = step > self.paired_steps
        group = data.draw(self.groups, rng, local, visual_only=self.visual_only)
        while self.no_legacy and group.method == "lavdf":
            group = data.draw(self.groups, rng, local, visual_only=self.visual_only)
        return data.training_pair(group, rng.getrandbits(64), visual_only=self.visual_only)


class EvalWindowDataset(Dataset):
    def __init__(self, todo, visual_only=False):
        self.todo = todo
        self.visual_only = visual_only

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, idx):
        entry = self.todo[idx]
        if len(entry) == 4:
            item_idx, view, start, win_dur = entry
            return item_idx, data.sample(view, start, max_dur=win_dur, visual_only=self.visual_only)
        item_idx, view, start = entry
        return item_idx, data.sample(view, start, visual_only=self.visual_only)


def _collate_eval(batch):
    indices = [x[0] for x in batch]
    stacked = combine_views_np([x[1] for x in batch])
    return indices, stacked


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
def estimate_scales(model, train, workers, visual_only=False):
    """Calibrate reliability target scale/tau from benign degradations on training originals."""
    chosen = random.Random(17).sample(train["mozaic"], min(128, len(train["mozaic"])))
    todo = [(i, g.views[0], 0.0) for i, g in enumerate(chosen)]
    loader = DataLoader(
        EvalWindowDataset(todo, visual_only=visual_only),
        batch_size=16,
        num_workers=min(workers, 8),
        collate_fn=_collate_eval,
        multiprocessing_context="spawn" if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
        pin_memory=False,
    )
    diffs = []
    for _, batch in loader:
        batch = to_gpu(batch)
        rgb = batch["context"].permute(0, 1, 4, 2, 3).float() / 255.0
        idx = torch.linspace(0, batch["valid"].shape[1] - 1, rgb.shape[1], device="cuda").round().long()
        _, ref = masks(batch["track"], model.grid, batch["visible"][:, idx])
        clean = median_context(lowlevel(rgb), ref)
        x = F.interpolate(rgb.flatten(0, 1), size=192, mode="area")
        x = F.interpolate(x, size=256, mode="bilinear", align_corners=False).view_as(rgb)
        benign = median_context(lowlevel((x * 0.96).clamp(0, 1)), ref)
        diffs.append((clean - benign).abs()[ref.sum(-1) >= 12])
    delta = torch.cat(diffs)
    if len(delta) < 32:
        raise ValueError("Insufficient outside-face regions to calibrate reference targets")
    model.ref.scale.copy_(delta.median(dim=0).values.clamp_min(0.001))
    model.ref.tau.copy_((delta / model.ref.scale).mean(-1).quantile(0.9).clamp_min(0.01))


def eval_items(sets, calibration, visual_only=False, match_dev_duration=True):
    rows = []
    genuine_sources = set()
    for method, groups in sorted(sets.items()):
        if visual_only and method == "freevc":
            continue
        rng = random.Random(173)
        groups = sorted(groups, key=lambda x: x.source)
        rng.shuffle(groups)
        unique = {}
        for group in groups:
            unique.setdefault(group.source, group)
        limit = len(unique) if calibration else 64
        for g in list(unique.values())[:limit]:
            # Match paired dev duration so long genuine clips (e.g., 60s LivePortrait / 16s TalkLip)
            # are not unfairly max-pooled against shorter edited counterparts during selection.
            pair_cap = None
            if (not calibration) and match_dev_duration and len(g.views) >= 2:
                pair_cap = min(data.duration(g.views[0].file), data.duration(g.views[1].file))
            if calibration:
                slots = [(0, "native")]
            elif method == "mozaic" and not visual_only:
                slots = [(0, "native"), (1, "edit"), (2, "vocoded"), (4, "audio_edit")]
            else:
                slots = [(0, "native"), (1, "edit")]
            for i, tag in slots:
                if i == 0:
                    if g.source in genuine_sources:
                        continue
                    genuine_sources.add(g.source)
                rows.append((method, tag, g.views[i], pair_cap))
    return rows


def predecode_eval(items, workers, visual_only=False):
    """Decode all dev/cal windows once in parallel across CPU workers."""
    todo = []
    for i, item in enumerate(items):
        v = item[2]
        cap = item[3] if len(item) > 3 else None
        for t in data.windows(v, max_dur=cap):
            win_dur = 4.0 if cap is None else min(4.0, max(0.5, cap - t))
            todo.append((i, v, t, win_dur))
    loader = DataLoader(
        EvalWindowDataset(todo, visual_only=visual_only),
        batch_size=32,
        num_workers=workers,
        collate_fn=_collate_eval,
        multiprocessing_context="spawn" if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
        pin_memory=False,
    )
    return list(loader)


@torch.no_grad()
def predict_cached(model, cached_batches, n_items, micro_eval=16, use_fp32=False):
    model.eval()
    result = np.full((n_items, 2), -1e4, dtype=np.float64)
    has_valid = np.zeros((n_items, 2), dtype=bool)
    for indices, full_batch in cached_batches:
        n = len(indices)
        for lo in range(0, n, micro_eval):
            hi = min(lo + micro_eval, n)
            x = to_gpu({k: v[lo:hi] for k, v in full_batch.items()})
            with torch.autocast("cuda", enabled=not use_fp32, dtype=torch.bfloat16):
                out = model(x)
            sc = out["score"].float().cpu().numpy()
            hv = out["has_valid"].cpu().numpy()
            for idx_item, row_sc, row_hv in zip(indices[lo:hi], sc, hv):
                for k in range(2):
                    if row_hv[k]:
                        if not has_valid[idx_item, k]:
                            result[idx_item, k] = row_sc[k]
                            has_valid[idx_item, k] = True
                        else:
                            result[idx_item, k] = max(result[idx_item, k], row_sc[k])
    model.train()
    if not np.isfinite(result).all():
        raise FloatingPointError("Invalid evaluation logits")
    return result, has_valid


def selection(items, scores, has_valid, visual_only=False):
    vis_y = np.array([item[2].visual for item in items])
    aud_y = np.array([item[2].audio for item in items])
    tags = [item[1] for item in items]

    # Exclude vocoded duplicates from marginal visual calibration; keep them for audio calibration.
    if visual_only:
        vis_cal_labels = np.where((vis_y == 0) & np.array([t != "vocoded" for t in tags]), 0, -1)
        dev_cal = fit_calibration(scores, has_valid, vis_cal_labels, target_far=0.05, visual_only=True)
    else:
        vis_cal_labels = np.where((vis_y == 0) & (aud_y != 1) & np.array([t != "vocoded" for t in tags]), 0, -1)
        aud_cal_labels = np.where((aud_y == 0) & (vis_y != 1), 0, -1)
        dev_cal = fit_calibration(scores, has_valid, vis_cal_labels, aud_cal_labels, target_far=0.05)
    dec = decide_tracks(scores, has_valid, dev_cal)

    vis_hits = defaultdict(list)
    vis_far = defaultdict(list)
    aud_hits = defaultdict(list)
    vocoded_far = []
    v_bleed = []
    a_bleed = []
    vis_eval_y, vis_eval_s = [], []
    aud_eval_y, aud_eval_s = [], []

    for i, item in enumerate(items):
        m, tag, view = item[0], item[1], item[2]
        z_i = dec["z"][i]
        hv = has_valid[i]
        # Evaluate marginal visual recall at visual 5% FAR and cross-track bleed under unified AV rule.
        vis_m_flag = bool(hv[0] and (z_i[0] > dev_cal["visual"]))
        aud_m_flag = bool(hv[1] and (z_i[1] > dev_cal["audio"]))
        if hv[0]:
            if view.visual == 1 and (visual_only or view.audio != 1):
                vis_hits[m].append(vis_m_flag)
                vis_eval_y.append(1)
                vis_eval_s.append(z_i[0])
            elif view.visual == 0 and (visual_only or view.audio != 1) and tag != "vocoded":
                vis_far[m].append(vis_m_flag)
                vis_eval_y.append(0)
                vis_eval_s.append(z_i[0])
            elif (not visual_only) and view.visual == 0 and view.audio == 1:
                v_bleed.append(bool(dec["visual_flag"][i]))
        if (not visual_only) and hv[1]:
            if view.audio == 1:
                aud_hits[m].append(aud_m_flag)
                aud_eval_y.append(1)
                aud_eval_s.append(z_i[1])
            elif view.audio == 0 and view.visual == 0:
                if tag == "vocoded":
                    vocoded_far.append(aud_m_flag)
                aud_eval_y.append(0)
                aud_eval_s.append(z_i[1])
            elif view.audio == 0 and view.visual == 1:
                a_bleed.append(bool(dec["audio_flag"][i]))

    vis_recalls = {m: float(np.mean(v)) for m, v in sorted(vis_hits.items())}
    vis_fars = {m: float(np.mean(v)) for m, v in sorted(vis_far.items())}
    aud_recalls = {m: float(np.mean(v)) for m, v in sorted(aud_hits.items())}
    if not vis_recalls:
        raise ValueError("Development split missing visual label categories")
    if (not visual_only) and (not aud_recalls or not v_bleed):
        raise ValueError("Development split missing one or more label categories")

    macro_vis = float(np.mean(list(vis_recalls.values())))
    vis_auroc = _auroc(vis_eval_y, vis_eval_s)
    max_domain_far = max(vis_fars.values()) if vis_fars else 0.0
    if visual_only:
        macro_aud = None
        aud_auroc = None
        # Balance visual ranking (AUROC) and operating-point recall with a soft FAR stability guide.
        composite = 0.50 * vis_auroc + 0.50 * macro_vis - 0.15 * max(0.0, max_domain_far - 0.10)
    else:
        macro_aud = float(np.mean(list(aud_recalls.values())))
        aud_auroc = _auroc(aud_eval_y, aud_eval_s)
        composite = 0.75 * macro_vis + 0.25 * macro_aud - 0.15 * max(0.0, max_domain_far - 0.10)

    return dict(
        composite=composite,
        macro_vis=macro_vis,
        macro_aud=macro_aud,
        by_method=vis_recalls,
        real_far_by_method=vis_fars,
        audio_by_method=aud_recalls,
        vocoded_aud_far=float(np.mean(vocoded_far)) if vocoded_far else 0.0,
        v_bleed=float(np.mean(v_bleed)) if v_bleed else 0.0,
        a_bleed=float(np.mean(a_bleed)) if a_bleed else 0.0,
        vis_auroc=vis_auroc,
        aud_auroc=aud_auroc,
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
            loss, parts = objective(out, x, model.ref, args.ranking, args.pol_weight)
        (loss * (len(x["labels"]) / total)).backward()
        metrics.append(torch.cat((loss.detach()[None], parts)))
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optim.step()
    return torch.cat([torch.stack(metrics).mean(0), grad[None]])


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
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
        ffpp_root=args.ffpp_root, max_border_mae=args.max_border_mae,
    )
    groups = data.by_source(raw["train"])
    dev = eval_items(raw["dev"], False, visual_only=args.visual_only)
    cal = eval_items(raw["cal"], True, visual_only=args.visual_only)

    info = {p: {m: [asdict(g) for g in gs] for m, gs in sets.items()} for p, sets in raw.items()}
    manifest = json.dumps(info, sort_keys=True).encode()
    fingerprint = hashlib.sha256(manifest).hexdigest()
    code = hashlib.sha256()
    code_files = [Path(__file__), Path(data.__file__), Path("src/host_forensics/models/v5.py")]
    sbv_file = Path("src/host_forensics/models/sbv_v5.py")
    if sbv_file.exists():
        code_files.append(sbv_file)
    for file in code_files:
        code.update(file.read_bytes())

    config = dict(
        vars(args),
        version="5.3" if args.visual_only else "5.2",
        manifest_sha256=fingerprint,
        code_sha256=code.hexdigest(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        encoders=VISUAL_ENCODERS if args.visual_only else ENCODERS,
        cuda=str(torch.version.cuda),
        packages={p: importlib.metadata.version(p) for p in ("transformers", "av", "pyarrow")},
    )
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Existing run configuration, sources or code differ. Use a fresh run ID.")
    publish(out / "config.json", config)
    publish(out / "manifest.json", info)
    del manifest, info

    model = HoSTV5(
        width=args.width,
        mode=args.mode,
        fast=not args.no_mouth,
        vision_chunk=args.vision_chunk,
        lora_rank=args.lora_rank,
        dual_host=args.dual_host,
        visual_only=args.visual_only,
    ).cuda().train()
    model.mouth.stem.to(memory_format=torch.channels_last)

    sbv_engine = None
    if args.sbv_prob > 0 or args.launder_prob > 0:
        from host_forensics.models.sbv_v5 import OnTheFlySBV
        sbv_engine = OnTheFlySBV(
            device="cuda", sbv_prob=args.sbv_prob, launder_prob=args.launder_prob,
            visual_only=args.visual_only,
        )
        print(f"GPU OnTheFlySBV active (visual_only={args.visual_only}, "
              f"sbv_prob={args.sbv_prob}, launder_prob={args.launder_prob})", flush=True)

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
        f"v5.2 trainable={sum(p.numel() for p in params)} "
        f"(head={sum(p.numel() for p in head_params)}, lora={sum(p.numel() for p in lora_params)}) "
        f"dual_host={args.dual_host} dev/cal={len(dev)}/{len(cal)} "
        f"groups={args.groups} workers={args.workers}",
        flush=True,
    )

    param_groups = [{"params": head_params, "lr": args.lr, "base_lr": args.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "base_lr": args.lora_lr})
    optim = torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)

    total = args.paired_steps + args.local_steps
    warm = round(total * 0.05)
    step, micro = 0, (min(args.groups * 2, 16) if args.lora_rank > 0 else args.groups * 2)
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
        print("resumed at", step, flush=True)
    else:
        estimate_scales(model, raw["train"], args.workers, visual_only=args.visual_only)
        print("reference scales calibrated tau=", float(model.ref.tau), flush=True)

    dev_cached = None
    if step < total:
        t_pre = time.monotonic()
        dev_cached = predecode_eval(dev, args.workers, visual_only=args.visual_only)
        print(f"predecoded {len(dev)} dev items ({len(dev_cached)} batches) in {time.monotonic() - t_pre:.1f}s",
              flush=True)

        dataset = StepPairDataset(
            groups=groups,
            start_step=step,
            total_steps=total,
            paired_steps=args.paired_steps,
            n_groups=args.groups,
            seed=args.seed,
            no_legacy=args.no_legacy,
            visual_only=args.visual_only,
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
                    print("GPU microbatch reduced to", micro, "at", step, flush=True)
                torch.cuda.empty_cache()
            records.append(metrics)
            del batch

            if step % 25 == 0 or step == 1:
                secs = max(1e-3, time.monotonic() - tick)
                vals = [round(x, 4) for x in torch.stack(records).mean(0).tolist()]
                print(f"step {step}/{total} p{1 + int(step > args.paired_steps)} "
                      f"lr={optim.param_groups[0]['lr']:.2e} "
                      f"[loss,trk,evt,diou,rnk,ref,pol,grad]={vals} "
                      f"clips/s={len(records) * 2 * args.groups / secs:.2f} "
                      f"peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
                records.clear()
                tick = time.monotonic()

            if step % 500 == 0 or step == total:
                scores, hv = predict_cached(model, dev_cached, len(dev), micro_eval=min(micro, 16), use_fp32=False)
                report = selection(dev, scores, hv, visual_only=args.visual_only)
                print("development", step, json.dumps(report), flush=True)
                publish(out / f"dev-{step}.json", report)
                key = (report["composite"], -report["v_bleed"])
                if step == args.paired_steps:
                    publish(out / "paired.pt", dict(model=model.trainable_state_dict(), step=step, dev=report))
                if (step > args.paired_steps or not args.local_steps) and key > best:
                    best = key
                    publish(out / "best.pt", dict(model=model.trainable_state_dict(), step=step, dev=report))
                tick = time.monotonic()

            if step % 250 == 0 or step in (total, args.paired_steps):
                publish(latest, dict(model=model.trainable_state_dict(), optim=optim.state_dict(),
                                     step=step, micro=micro, best=best,
                                     cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        del dev_cached

    # Deterministic FP32 unified verified-only calibration on cal split
    selected = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(selected["model"])
    cal_cached = predecode_eval(cal, args.workers, visual_only=args.visual_only)
    preds, cal_hv = predict_cached(model, cal_cached, len(cal), micro_eval=8, use_fp32=True)
    vis_labels = np.array([item[2].visual for item in cal])
    aud_labels = np.array([item[2].audio for item in cal])
    calibration = fit_calibration(
        preds, cal_hv, vis_labels, aud_labels, target_far=0.05, visual_only=args.visual_only
    )

    publish(out / "calibrated.pt", dict(**selected, calibration=calibration, config=config))
    publish(out / "complete.json", dict(steps=step, selected=selected["step"],
                                        dev=selected["dev"], calibration=calibration))
    print("completed", out, calibration, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--lav-root", default="/tmp/lavdf_xl_raw")
    p.add_argument("--lav-meta", required=True)
    p.add_argument("--ffpp-root", default=None,
                   help="Optional FaceForensics++_C23 directory for strictly pair-disjoint train (<720) / dev (720..859) diversity.")
    p.add_argument("--max-border-mae", type=float, default=data.MAX_BORDER_MAE,
                   help="Drop misaligned training pairs with outer-border MAE above this threshold.")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--mode", choices=["paired", "free", "constant", "absolute"], default="paired")
    p.add_argument("--width", type=int, choices=[128, 256], default=256)
    p.add_argument("--no-mouth", action="store_true")
    p.add_argument("--no-legacy", action="store_true")
    p.add_argument("--visual-only", action="store_true",
                   help="Drop audio encoder, audio decoding, and audio losses (active visual-only scope).")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-lr", type=float, default=2e-5)
    p.add_argument("--dual-host", action="store_true")
    p.add_argument("--sbv-prob", type=float, default=0.30)
    p.add_argument("--launder-prob", type=float, default=0.15)
    p.add_argument("--ranking", type=float, default=0.25)
    p.add_argument("--pol-weight", type=float, default=0.35)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--vision-chunk", type=int, default=128)
    p.add_argument("--paired-steps", type=int, default=3000)
    p.add_argument("--local-steps", type=int, default=7000)
    train(p.parse_args())

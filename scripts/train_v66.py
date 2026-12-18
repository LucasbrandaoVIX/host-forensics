"""HoST v6.6 visual-only FF++ c23 flagship training:
- Strictly trained on FF++ c23 (<720 train, 720..799 dev, 800..859 cal; 0% overlap with test 860..999)
- Open-GOP-safe sequential decoding (eliminates v6.5's 55% FF++ fake seek corruption)
- GenD-style all-24-block DINOv3 LayerNorm tuning (~100K params) + HypersphericalGlobalHead
- CosineSTHostSHDC + SpatialPatchAggregatorV3 + CosineFastForensics + DualScoreTimelineV66
- Native-frame FF++ temporal splicing + pixel-consistent Multi-SBV v3 + stronger segment perturbations
- 3-axis dev selection: Clean FF++ AUROC, Perturbed FF++ AUROC & clean-cutoff FAR drift, Localized Splice AUROC & AP@50
- FP32 length-calibrated calibration saved for both best.pt (calibrated.pt) and last.pt (calibrated_last.pt).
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
from torch.utils.data import DataLoader, Dataset

from host_forensics.benchmark.adapters import suppress
from host_forensics.data import v66 as data
from host_forensics.metrics.evaluation import _single_track_ap
from host_forensics.models.v66 import (
    VISUAL_ENCODERS,
    HoSTV66,
    decide_tracks,
    fit_calibration,
    objective_v66,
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


class StepPairDatasetV66(Dataset):
    def __init__(self, groups, start_step, total_steps, paired_steps, n_groups, seed,
                 splice_prob_p1, splice_prob_p2, yunet_path):
        self.groups = groups
        self.start_step = start_step
        self.total_steps = total_steps
        self.paired_steps = paired_steps
        self.n_groups = n_groups
        self.seed = seed
        self.splice_prob_p1 = float(splice_prob_p1)
        self.splice_prob_p2 = float(splice_prob_p2)
        self.yunet_path = yunet_path
        self.length = max(0, (total_steps - start_step) * n_groups)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        step = self.start_step + (idx // self.n_groups) + 1
        slot = idx % self.n_groups
        rng = random.Random(self.seed * 10**9 + step * 100 + slot)
        local_phase = step > self.paired_steps
        group = data.draw_ffpp_group(self.groups, rng, local_phase=local_phase)
        sp_prob = self.splice_prob_p2 if local_phase else self.splice_prob_p1
        return data.training_pair_ffpp(
            group, rng.getrandbits(64), splice_prob=sp_prob, yunet_path=self.yunet_path,
        )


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


def build_ffpp_dev_items(dev_sets, dev_originals=None, max_per_method=40):
    """Build balanced duration-matched FF++ dev items across all 4 methods (720..799) plus all 720..799 originals."""
    rows = []
    genuine_sources = set()
    for method in sorted(dev_sets.keys()):
        m_seed = int(hashlib.sha256(f"v66_dev/{method}".encode()).hexdigest()[:8], 16)
        rng = random.Random(m_seed)
        gs = sorted(dev_sets[method], key=lambda g: (g.source, g.views[1].file))
        rng.shuffle(gs)
        unique = {}
        for g in gs:
            unique.setdefault(g.source, g)
        for g in list(unique.values())[:max_per_method]:
            pair_cap = min(data.duration(g.views[0].file), data.duration(g.views[1].file))
            if g.source not in genuine_sources:
                genuine_sources.add(g.source)
                rows.append((method, "native", g.views[0], pair_cap))
            rows.append((method, "edit", g.views[1], pair_cap))
    for v in (dev_originals or []):
        src = f"ff/{Path(v.file).stem}"
        if src not in genuine_sources:
            genuine_sources.add(src)
            rows.append(("original", "native", v, None))
    return rows


def build_ffpp_cal_items(cal_sets):
    rows = []
    for method, gs in sorted(cal_sets.items()):
        for g in sorted(gs, key=lambda x: x.source):
            rows.append((method, "native", g.views[0], None))
    return rows


class _RecordingDecodeDataset(Dataset):
    def __init__(self, items, yunet_path):
        self.items = items
        self.yunet_path = yunet_path

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        _, _, view, cap = self.items[idx]
        dur = data.duration(view.file)
        if cap is not None:
            dur = min(dur, float(cap))
        ws = data.windows(view, max_dur=cap)
        wins = data.decode_recording_windows_v66(
            view.file, dur, window_starts=ws, zoom=data.EVAL_ZOOM, yunet_path=self.yunet_path,
        )
        out = []
        for st, item in wins:
            win_dur = min(4.0, max(0.5, dur - st))
            out.append((idx, st, win_dur, item))
        return out


def _first_item(b):
    return b[0]


def predecode_eval_v66(items, workers, yunet_path, batch_size=16):
    """Single-pass sequential predecode of all dev or cal recordings (fast, zero seek corruption)."""
    loader = DataLoader(
        _RecordingDecodeDataset(items, yunet_path=yunet_path),
        batch_size=1,
        shuffle=False,
        num_workers=min(workers, 8),
        collate_fn=_first_item,
        multiprocessing_context="spawn" if workers > 0 else None,
        worker_init_fn=_worker_init if workers > 0 else None,
    )
    flat = []
    win_counts = np.zeros(len(items), dtype=np.int64)
    for rec_wins in loader:
        if rec_wins:
            win_counts[rec_wins[0][0]] = len(rec_wins)
            flat.extend(rec_wins)
    batches = []
    for lo in range(0, len(flat), batch_size):
        chunk = flat[lo:lo + batch_size]
        indices = [x[0] for x in chunk]
        starts = [x[1] for x in chunk]
        win_durs = [x[2] for x in chunk]
        stacked = combine_views_np([x[3] for x in chunk])
        batches.append((indices, starts, win_durs, stacked))
    return batches, win_counts


def build_localized_dev_cache(dev_sets, yunet_path, n_pairs=48, seed=661):
    """Build deterministic native-frame localized FF++ temporal-splice dev set (720..799)
    to directly monitor localized edit AUROC and AP@50 during FF++-only training."""
    rng = random.Random(seed)
    pool = []
    for m in ("NeuralTextures", "Face2Face", "FaceSwap", "Deepfakes"):
        gs = list(dev_sets.get(m) or [])
        rng.shuffle(gs)
        pool.extend(gs[:max(4, n_pairs // 4)])
    pool = pool[:n_pairs]
    items_meta = []
    flat = []
    for idx_p, g in enumerate(pool):
        a, b = g.views[0], g.views[1]
        length = min(data.duration(a.file), data.duration(b.file))
        st = min(max(0.0, length - 4.0), rng.uniform(0.0, max(0.0, length - 4.0)))
        win_dur = min(4.0, length)
        x, y = data.make_localized_splice_pair(
            a, b, st, rng, max_dur=win_dur, zoom=data.EVAL_ZOOM, yunet_path=yunet_path,
        )
        # Extract GT interval from y['event'] & y['bounds']
        ev = y["event"][0]
        pos = np.flatnonzero(ev > 0.5)
        gts = []
        if pos.size > 0:
            t0 = float(pos[0]) / data.FAST_HZ
            t1 = float(pos[-1] + 1) / data.FAST_HZ
            gts.append((t0, t1))
        i_real = len(items_meta)
        items_meta.append((g.method, 0, []))
        flat.append((i_real, 0.0, win_dur, x))
        i_fake = len(items_meta)
        items_meta.append((g.method, 1, gts))
        flat.append((i_fake, 0.0, win_dur, y))

    batches = []
    for lo in range(0, len(flat), 16):
        chunk = flat[lo:lo + 16]
        batches.append((
            [c[0] for c in chunk],
            [c[1] for c in chunk],
            [c[2] for c in chunk],
            combine_views_np([c[3] for c in chunk]),
        ))
    return items_meta, batches


def make_perturbed_eval_cache(cached_batches, sbv_engine, seed=909):
    """Build a deterministic perturbed copy (50% full-clip, 50% segment-level) of dev batches."""
    if sbv_engine is None:
        return []
    rng = random.Random(seed)
    out = []
    times = (torch.arange(80, device=sbv_engine.device, dtype=torch.float32) + 0.5) / 20.0
    ctx_idx = torch.linspace(0, 79, 16, device=sbv_engine.device).round().long()
    ctx_times = (ctx_idx.float() + 0.5) / 20.0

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
            if rng.random() < 0.50:
                p_span = rng.uniform(0.5, 2.2)
                pt0 = rng.uniform(0.0, max(0.0, 4.0 - p_span))
                pt1 = min(4.0, pt0 + p_span)
                c_sel = torch.nonzero((ctx_times >= pt0) & (ctx_times < pt1), as_tuple=False).flatten()
                f_sel = torch.nonzero((times >= pt0) & (times < pt1), as_tuple=False).flatten()
            else:
                c_sel, f_sel = c_all, f_all
            pseed = rng.getrandbits(31)
            sbv_engine._apply_perturbation_to_tensor(b_gpu["context"][i:hi], c_sel, ops, pseed, is_context=True)
            sbv_engine._apply_perturbation_to_tensor(b_gpu["mouth"][i:hi], f_sel, ops, pseed, is_context=False)
            sbv_engine._apply_perturbation_to_tensor(b_gpu["upper_face"][i:hi], f_sel, ops, pseed, is_context=False)
            sbv_engine._apply_perturbation_to_tensor(b_gpu["host_ring"][i:hi], f_sel, ops, pseed, is_context=False)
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
    for gamma in np.linspace(0.0, 0.50, 51):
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


def selection_v66(items, scores, hv, pert_scores=None, pert_hv=None, loc_meta=None, loc_scores=None, loc_hv=None, loc_props=None):
    vis_y = np.array([item[2].visual for item in items])
    vis_cal_labels = np.where(vis_y == 0, 0, -1)
    dev_cal = fit_calibration(scores, hv, vis_cal_labels, target_far=0.05, visual_only=True)
    dec = decide_tracks(scores, hv, dev_cal)

    # Clean FF++ metrics per method
    gen_scores_all = []
    by_method_fake_s = defaultdict(list)
    by_method_rec = defaultdict(list)
    clean_fars = []
    for i, item in enumerate(items):
        m, _, view = item[0], item[1], item[2]
        if not hv[i, 0]:
            continue
        z_i = dec["z"][i, 0]
        flag = bool(z_i > dev_cal["visual"])
        if view.visual == 0:
            gen_scores_all.append(z_i)
            clean_fars.append(flag)
        elif view.visual == 1:
            by_method_fake_s[m].append(z_i)
            by_method_rec[m].append(flag)

    ffpp_aurocs = {}
    for m, fs in sorted(by_method_fake_s.items()):
        y_m = [0] * len(gen_scores_all) + [1] * len(fs)
        s_m = gen_scores_all + fs
        ffpp_aurocs[m] = _auroc(y_m, s_m)
    ffpp_recalls = {m: float(np.mean(v)) for m, v in sorted(by_method_rec.items())}
    ffpp_macro_auroc = float(np.mean(list(ffpp_aurocs.values())))
    ffpp_macro_rec = float(np.mean(list(ffpp_recalls.values())))
    clean_far = float(np.mean(clean_fars)) if clean_fars else 0.0

    # Perturbed FF++ AUROC AND genuine FAR evaluated AT THE CLEAN THRESHOLD (direct FAR-drift meter!)
    pert_auroc = ffpp_macro_auroc
    pert_far_at_clean = clean_far
    if pert_scores is not None and pert_hv is not None:
        pmask = pert_hv[:, 0] & ((vis_y == 0) | (vis_y == 1))
        if pmask.any() and len(set(vis_y[pmask].tolist())) == 2:
            pert_auroc = _auroc(vis_y[pmask], pert_scores[pmask, 0])
        p_dec = decide_tracks(pert_scores, pert_hv, dev_cal)
        p_gen_mask = pert_hv[:, 0] & (vis_y == 0)
        if p_gen_mask.any():
            pert_far_at_clean = float((p_dec["z"][p_gen_mask, 0] > dev_cal["visual"]).mean())

    # Localized FF++ temporal splice AUROC & AP@50
    local_auroc = ffpp_macro_auroc
    local_ap50 = 0.0
    if loc_meta is not None and loc_scores is not None and loc_hv is not None:
        ly = np.array([m[1] for m in loc_meta])
        lmask = loc_hv[:, 0]
        if lmask.any() and len(set(ly[lmask].tolist())) == 2:
            local_auroc = _auroc(ly[lmask], loc_scores[lmask, 0])
        if loc_props is not None:
            preds_l = [[(p["start"], p["end"], p["event_logit"]) for p in loc_props[i]] for i in range(len(loc_meta))]
            gts_l = [m[2] for m in loc_meta]
            if any(gts_l):
                local_ap50 = float(_single_track_ap(preds_l, gts_l, 0.50))

    composite = (
        0.35 * ffpp_macro_auroc
        + 0.20 * pert_auroc
        + 0.20 * local_auroc
        + 0.15 * local_ap50
        + 0.10 * ffpp_macro_rec
        - 0.50 * max(0.0, pert_far_at_clean - 0.08)
    )

    return dict(
        composite=composite,
        ffpp_macro_auroc=ffpp_macro_auroc,
        ffpp_macro_rec=ffpp_macro_rec,
        clean_far=clean_far,
        pert_auroc=pert_auroc,
        pert_far_at_clean=pert_far_at_clean,
        local_auroc=local_auroc,
        local_ap50=local_ap50,
        auroc_by_method=ffpp_aurocs,
        recall_by_method=ffpp_recalls,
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
            loss, parts = objective_v66(
                out, x, model,
                rank_weight=args.ranking,
                tail_weight=args.tail_weight,
                mask_weight=args.mask_weight,
                anchor_weight=args.anchor_weight,
                align_weight=args.align_weight,
                aux_fast_weight=args.aux_fast_weight,
                ln_reg_weight=args.ln_reg_weight,
            )
        (loss * (len(x["labels"]) / total)).backward()
        metrics.append(torch.cat((loss.detach()[None], parts)))
    grad = torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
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
    calibration["schema"] = "v6.6_visual_only_ffpp"
    calibration["length_gamma"] = float(gamma)
    return calibration


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    yunet_path = str(Path(args.yunet_path))
    if not Path(yunet_path).is_file():
        raise FileNotFoundError(f"YuNet ONNX model not found: {yunet_path}")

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

    raw = data.manifests_ffpp(args.ffpp_root)
    groups = data.by_source(raw["train"])
    dev = build_ffpp_dev_items(raw["dev"], dev_originals=raw.get("dev_originals"), max_per_method=args.dev_per_method)
    cal = build_ffpp_cal_items(raw["cal"])

    info = {
        p: {m: [asdict(g) for g in gs] for m, gs in raw[p].items()}
        for p in ("train", "dev", "cal")
    }
    manifest = json.dumps(info, sort_keys=True).encode()
    fingerprint = hashlib.sha256(manifest).hexdigest()
    code = hashlib.sha256()
    for file in (
        Path(__file__),
        Path(data.__file__),
        Path("src/host_forensics/models/v66.py"),
        Path("src/host_forensics/models/sbv_v66.py"),
    ):
        if file.exists():
            code.update(file.read_bytes())

    config = dict(
        vars(args),
        version="6.6",
        visual_only=True,
        training_corpus="ffpp_c23_strict_lt720",
        manifest_sha256=fingerprint,
        code_sha256=code.hexdigest(),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        encoders=VISUAL_ENCODERS,
        cuda=str(torch.version.cuda),
        packages={p: importlib.metadata.version(p) for p in ("transformers", "av")},
    )
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Existing run configuration, sources or code differ. Use a fresh run ID.")
    publish(out / "config.json", config)
    publish(out / "manifest.json", info)
    del manifest, info

    model = HoSTV66(
        width=args.width,
        fast=not args.no_mouth,
        ctx_size=args.ctx_size,
        vision_chunk=args.vision_chunk,
        tune_ln=not args.freeze_ln,
        grad_checkpointing=not args.no_grad_ckpt,
        dino_drop_prob=args.dino_drop,
        sem_drop_prob=args.sem_drop,
        fuse_tau=args.fuse_tau,
    ).cuda().train()
    model.mouth.stem.to(memory_format=torch.channels_last)

    sbv_engine = None
    if args.sbv_prob_p1 > 0 or args.sbv_prob_p2 > 0 or args.perturb_prob > 0 or args.webcam_prob > 0:
        from host_forensics.models.sbv_v66 import MultiFamilyVisualSBV66
        sbv_engine = MultiFamilyVisualSBV66(
            device="cuda",
            sbv_prob=args.sbv_prob_p1,
            perturb_prob=args.perturb_prob,
            segment_perturb_frac=args.segment_perturb_frac,
            webcam_prob=args.webcam_prob,
            ctx_size=args.ctx_size,
            load_vaes=not args.no_vaes,
        )
        print(
            f"GPU MultiFamilyVisualSBV66 active (vaes={list(sbv_engine.vaes.keys())}, "
            f"sbv={args.sbv_prob_p1}/{args.sbv_prob_p2}, splice={args.splice_prob_p1}/{args.splice_prob_p2}, "
            f"perturb={args.perturb_prob}, seg_frac={args.segment_perturb_frac}, webcam={args.webcam_prob})",
            flush=True,
        )

    ln_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("frozen."):
            ln_params.append(p)
        else:
            head_params.append(p)
    params = head_params + ln_params
    print(
        f"HoST v6.6 trainable={sum(p.numel() for p in params):,} "
        f"(head={sum(p.numel() for p in head_params):,}, dino_ln={sum(p.numel() for p in ln_params):,}) "
        f"ctx={args.ctx_size} dev/cal={len(dev)}/{len(cal)} groups={args.groups} micro={args.micro} workers={args.workers}",
        flush=True,
    )

    param_groups = [{"params": head_params, "lr": args.lr, "base_lr": args.lr}]
    if ln_params:
        param_groups.append({"params": ln_params, "lr": args.ln_lr, "base_lr": args.ln_lr})
    optim = torch.optim.AdamW(param_groups, weight_decay=0.01, fused=True)

    total = args.paired_steps + args.local_steps
    warm = max(1, round(total * 0.05))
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

    if step < total:
        t_pre = time.monotonic()
        dev_cached, _ = predecode_eval_v66(dev, args.workers, yunet_path=yunet_path)
        pert_dev_cached = make_perturbed_eval_cache(dev_cached, sbv_engine, seed=909)
        loc_meta, loc_dev_cached = build_localized_dev_cache(
            raw["dev"], yunet_path=yunet_path, n_pairs=args.loc_dev_pairs, seed=661,
        )
        print(
            f"predecoded dev: {len(dev)} clean ({len(dev_cached)} batches), "
            f"{len(pert_dev_cached)} pert batches, {len(loc_meta)} localized splice clips "
            f"in {time.monotonic() - t_pre:.1f}s",
            flush=True,
        )

        dataset = StepPairDatasetV66(
            groups=groups,
            start_step=step,
            total_steps=total,
            paired_steps=args.paired_steps,
            n_groups=args.groups,
            seed=args.seed,
            splice_prob_p1=args.splice_prob_p1,
            splice_prob_p2=args.splice_prob_p2,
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
                sbv_engine.sbv_prob = args.sbv_prob_p2 if step > args.paired_steps else args.sbv_prob_p1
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

            if step % args.log_every == 0 or step == 1:
                secs = max(1e-3, time.monotonic() - tick)
                vals = [round(x, 4) for x in torch.stack(records).mean(0).tolist()]
                print(
                    f"step {step}/{total} p{1 + int(step > args.paired_steps)} "
                    f"lr={optim.param_groups[0]['lr']:.2e} "
                    f"[loss,det,fast,evt,diou,rnk,msk,anc,aln,tail,lnr,grad]={vals} "
                    f"clips/s={len(records) * 2 * args.groups / secs:.2f} "
                    f"peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                    flush=True,
                )
                records.clear()
                tick = time.monotonic()

            if step % args.eval_every == 0 or step == total:
                scores, hv, _ = predict_cached(
                    model, dev_cached, len(dev), micro_eval=min(micro, 8),
                    use_fp32=False, collect_proposals=False,
                )
                p_scores, p_hv = (None, None)
                if pert_dev_cached:
                    p_scores, p_hv, _ = predict_cached(
                        model, pert_dev_cached, len(dev), micro_eval=min(micro, 8),
                        use_fp32=False, collect_proposals=False,
                    )
                l_scores, l_hv, l_props = predict_cached(
                    model, loc_dev_cached, len(loc_meta), micro_eval=min(micro, 8),
                    use_fp32=False, collect_proposals=True,
                )
                report = selection_v66(
                    dev, scores, hv,
                    pert_scores=p_scores, pert_hv=p_hv,
                    loc_meta=loc_meta, loc_scores=l_scores, loc_hv=l_hv, loc_props=l_props,
                )
                print("development", step, json.dumps(report), flush=True)
                publish(out / f"dev-{step}.json", report)
                key = (report["composite"], -report["pert_far_at_clean"])
                if step == args.paired_steps:
                    publish(out / "paired.pt", dict(model=model.trainable_state_dict(), step=step, dev=report))
                if (step >= args.min_select_step or not args.local_steps) and key > best:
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
        del dev_cached, pert_dev_cached, loc_dev_cached

    if not (out / "best.pt").exists():
        last_saved = torch.load(latest, map_location="cpu", weights_only=True)
        publish(out / "best.pt", dict(model=last_saved["model"], step=last_saved["step"], dev={}))

    cal_cached, cal_win_counts = predecode_eval_v66(cal, args.workers, yunet_path=yunet_path)
    selected = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    calibration = calibrate_snapshot(model, selected["model"], cal, cal_cached, cal_win_counts)
    publish(out / "calibrated.pt", dict(**selected, calibration=calibration, config=config))

    last_saved = torch.load(latest, map_location="cpu", weights_only=True)
    last_cal = calibrate_snapshot(model, last_saved["model"], cal, cal_cached, cal_win_counts)
    last_dev_path = out / f"dev-{last_saved['step']}.json"
    last_dev = json.loads(last_dev_path.read_text()) if last_dev_path.exists() else {}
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
    p.add_argument("--ffpp-root", required=True)
    p.add_argument("--yunet-path", default="data/v5/yunet.onnx")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--width", type=int, choices=[128, 256], default=256)
    p.add_argument("--ctx-size", type=int, default=320)
    p.add_argument("--no-mouth", action="store_true")
    p.add_argument("--freeze-ln", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--no-vaes", action="store_true")
    p.add_argument("--ln-lr", type=float, default=1.0e-4)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--dino-drop", type=float, default=0.15)
    p.add_argument("--sem-drop", type=float, default=0.15)
    p.add_argument("--fuse-tau", type=float, default=1.5)
    p.add_argument("--splice-prob-p1", type=float, default=0.20)
    p.add_argument("--splice-prob-p2", type=float, default=0.28)
    p.add_argument("--sbv-prob-p1", type=float, default=0.30)
    p.add_argument("--sbv-prob-p2", type=float, default=0.40)
    p.add_argument("--perturb-prob", type=float, default=0.50)
    p.add_argument("--segment-perturb-frac", type=float, default=0.50)
    p.add_argument("--webcam-prob", type=float, default=0.12)
    p.add_argument("--ranking", type=float, default=0.25)
    p.add_argument("--tail-weight", type=float, default=0.40)
    p.add_argument("--mask-weight", type=float, default=0.20)
    p.add_argument("--anchor-weight", type=float, default=0.30)
    p.add_argument("--align-weight", type=float, default=0.15)
    p.add_argument("--aux-fast-weight", type=float, default=0.25)
    p.add_argument("--ln-reg-weight", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--vision-chunk", type=int, default=32)
    p.add_argument("--paired-steps", type=int, default=1500)
    p.add_argument("--local-steps", type=int, default=3500)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--min-select-step", type=int, default=1500)
    p.add_argument("--dev-per-method", type=int, default=40)
    p.add_argument("--loc-dev-pairs", type=int, default=48)
    train(p.parse_args())

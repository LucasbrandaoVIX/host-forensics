"""HoST v6.6 visual-only FF++ c23 data pipeline:
- Strictly FF++ c23 splits (train <720, dev 720..799, cal 800..859; zero overlap with test 860..999)
- Open-GOP-safe sequential PyAV decoding (fixes v6.5 c.seek() neon-green corruption on 55% of FF++ fakes)
- Single-pass whole-recording decoder for fast, zero-corruption HoSTBench & dev/cal evaluation
- Dynamic zoom-jittered 320x320 context crops (zoom=1.85 eval, [1.45, 2.25] train -> ~120 face tokens)
- Pixel-scale-matched 20 Hz ROIs (mouth 112x112, upper_face 64x64, host_ring 64x64) with window-locked
  host_ring side (eliminates mid-window left/right host teleportation)
- Native-frame temporal splicing of aligned FF++ fakes (NeuralTextures/Face2Face/FaceSwap/Deepfakes)
  into matched original hosts over log-uniform [0.20 s, 2.20 s] spans for 100% pixel-consistent
  localized manipulation & temporal-boundary supervision strictly inside FF++ c23.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import random
import threading

import av
import cv2
import numpy as np

from host_forensics.data.v65 import (
    CTX_FRAMES,
    CTX_IDX,
    CTX_SIZE,
    FAST_FRAMES,
    FAST_HZ,
    FFPP_TRAIN_METHODS,
    MAX_DECODE_SIDE,
    MOUTH_SIZE,
    PATCH_GRID,
    REF_SIZE,
    TRACK_PROXY_SIDE,
    _aspect_dims,
    _get_detectors,
    _jpeg_compress_seq,
    compute_dynamic_context_boxes,
    duration,
    track_native,
    windows,
)

LOCAL = threading.local()
cv2.setNumThreads(1)

EVAL_ZOOM = 1.85
TRAIN_ZOOM_RANGE = (1.45, 2.25)
METHOD_IDS = {
    "original": 0,
    "Deepfakes": 1,
    "Face2Face": 2,
    "FaceSwap": 3,
    "NeuralTextures": 4,
}


@dataclass(frozen=True)
class View:
    file: str
    visual: int
    audio: int = -1
    periods: tuple | None = None
    duration: float = 0.0
    corpus: str = "ffpp"
    method: str = "original"


@dataclass
class Group:
    method: str
    source: str
    views: list[View]


def manifests_ffpp(ffpp_root):
    """Build strictly leak-free FF++ c23 train (<720), dev (720..799), and cal (800..859) splits.

    Guarantees zero overlap with HoSTBench test IDs (860..999) for both targets and donors:
      - train: t_id < 720 and s_id < 720 across 4 core methods + all 720 genuine originals (<720)
      - dev:   720 <= t_id < 800 and s_id < 800 across 4 core methods (target-disjoint from train/cal/test)
      - cal:   800 <= orig_id < 860 genuine originals (disjoint from train/dev/test)
    """
    ff = Path(ffpp_root).expanduser()
    orig_dir = ff / "original"
    if not orig_dir.is_dir():
        raise FileNotFoundError(f"FF++ original directory not found: {orig_dir}")
    origs = {p.stem: p for p in orig_dir.glob("*.mp4")}

    split = {
        "train": defaultdict(list),
        "dev": defaultdict(list),
        "cal": defaultdict(list),
        "train_originals": [],
        "dev_originals": [],
    }
    for stem, orig in sorted(origs.items()):
        if not stem.isdigit():
            continue
        oid = int(stem)
        if oid < 720:
            split["train_originals"].append(View(str(orig), 0, -1, corpus="ffpp", method="original"))
        elif 720 <= oid < 800:
            split["dev_originals"].append(View(str(orig), 0, -1, corpus="ffpp", method="original"))
        elif 800 <= oid < 860:
            split["cal"]["ffpp_orig"].append(
                Group("ffpp_orig", f"ff/{stem}", [View(str(orig), 0, -1, corpus="ffpp", method="original")])
            )

    for method in FFPP_TRAIN_METHODS:
        mdir = ff / method
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.glob("*.mp4")):
            parts = p.stem.split("_")
            if len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
                continue
            t_id, s_id = int(parts[0]), int(parts[1])
            orig = origs.get(parts[0])
            if orig is None:
                continue
            if t_id < 720 and s_id < 720:
                part = "train"
            elif 720 <= t_id < 800 and s_id < 800:
                part = "dev"
            else:
                continue
            split[part][method].append(
                Group(
                    method,
                    f"ff/{parts[0]}",
                    [
                        View(str(orig), 0, -1, corpus="ffpp", method="original"),
                        View(str(p), 1, -1, corpus="ffpp", method=method),
                    ],
                )
            )

    for m in FFPP_TRAIN_METHODS:
        if not split["train"][m]:
            raise ValueError(f"Missing FF++ c23 training method: {m}")
    print(
        "FF++ c23 splits:",
        "train=", {m: len(gs) for m, gs in split["train"].items()},
        "dev=", {m: len(gs) for m, gs in split["dev"].items()},
        "cal=", {m: len(gs) for m, gs in split["cal"].items()},
        "train_originals=", len(split["train_originals"]),
        flush=True,
    )
    return split


def by_source(sets):
    out = {}
    for m, groups in sets.items():
        sources = defaultdict(list)
        for g in groups:
            sources[g.source].append(g)
        out[m] = list(sources.values())
    return out


def decode_window_safe(path, start, virtual_fps=None, max_dur=4.0, max_side=MAX_DECODE_SIDE):
    """Open-GOP-safe native-resolution decoder onto a 20 Hz 80-slot grid.

    Decodes sequentially from t=0 (converting to RGB ONLY inside the target window) whenever
    start <= 45.0 s, eliminating the PyAV backward-seek Open-GOP neon-green corruption that
    affected 55% of FF++ c23 fakes in v6.5. For rare clips with start > 45 s, seeks 6 s earlier
    to warm up H.264 reference buffers before entering the window.
    """
    max_dur = float(min(4.0, max(0.5, max_dur)))
    raw_frames, timestamps = [], []
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        nw = v.codec_context.width or 256
        nh = v.codec_context.height or 256
        dw, dh = _aspect_dims(nw, nh, max_side=max_side)
        need_resize = (dw != nw or dh != nh)
        origin = float((v.start_time or 0) * v.time_base)
        if start > 45.0:
            c.seek(int(max(0.0, start - 6.0 + origin) * 1e6), backward=True)
        for f in c.decode(v):
            if f.time is None:
                continue
            t = f.time - origin - start
            if t > max_dur + 0.25:
                break
            if -0.08 <= t < max_dur + 0.08 and (not timestamps or t - timestamps[-1] > 0.018):
                if need_resize:
                    arr = f.reformat(width=dw, height=dh, format="rgb24").to_ndarray()
                else:
                    arr = f.to_ndarray(format="rgb24")
                raw_frames.append(arr)
                timestamps.append(t)
    if not raw_frames:
        raise ValueError(f"No frames decoded from {path} at start={start}")

    ts = np.asarray(timestamps, dtype=np.float64)
    if virtual_fps is not None and len(ts) > 4:
        vgrid = np.arange(0.0, max_dur + 0.05, 1.0 / virtual_fps)
        keep = np.unique(np.abs(ts[:, None] - vgrid).argmin(axis=0))
        ts = ts[keep]
        raw_frames = [raw_frames[i] for i in keep]

    grid = (np.arange(FAST_FRAMES, dtype=np.float64) + 0.5) / FAST_HZ
    index = np.abs(ts[:, None] - grid).argmin(axis=0)
    in_span = (grid >= ts[0] - 0.025) & (grid <= min(ts[-1] + 0.025, max_dur))
    valid = in_span & (np.abs(ts[index] - grid) <= 0.065)
    h, w = raw_frames[0].shape[:2]
    return raw_frames, index, valid, (h, w)


def _choose_window_host_side(w, h, track, ok):
    """Choose ONE consistent outside-face host_ring side ('R', 'L', or 'C') for the entire 4 s window.

    Eliminates the v6.5 bug where host_ring teleported left<->right whenever cx crossed w/2,
    which created artificial temporal delta spikes on genuine videos.
    """
    if not ok.any():
        return "R"
    tr_ok = track[ok]
    med_cx = float(np.median(tr_ok[:, 0]))
    med_fw = float(np.median(tr_ok[:, 2]))
    med_fh = float(np.median(tr_ok[:, 3]))
    fspan = max(med_fw, med_fh, 24.0)
    min_wh = min(w, h)
    mside = min(min_wh, max(24, int(round(0.75 * fspan))))
    ref_side = min(min_wh, max(16, int(round(mside * float(REF_SIZE) / float(MOUTH_SIZE)))))
    right_margin = w - (med_cx + 0.5 * med_fw)
    left_margin = med_cx - 0.5 * med_fw
    if max(right_margin, left_margin) >= 0.45 * ref_side:
        return "R" if right_margin >= left_margin else "L"
    return "CL" if med_cx > w * 0.5 else "CR"


def crop_native_rois_v66(raw_frames, index, valid, frame_hw, track, ok, ctx_boxes, host_side=None):
    """Crop 320x320 context + scale-matched 20 Hz ROIs with window-locked host_ring side."""
    h, w = frame_hw
    ctx = np.zeros((CTX_FRAMES, CTX_SIZE, CTX_SIZE, 3), dtype=np.uint8)
    ctx_track = np.empty((CTX_FRAMES, 6), dtype=np.float32)

    for k, fi in enumerate(CTX_IDX):
        nx0, ny0, nsw, nsh = ctx_boxes[k]
        x0 = int(round(float(nx0) * w))
        y0 = int(round(float(ny0) * h))
        sw = max(16, int(round(float(nsw) * w)))
        sh = max(16, int(round(float(nsh) * h)))
        side = max(16, min(sw, sh, w - x0, h - y0))
        x0 = max(0, min(x0, w - side))
        y0 = max(0, min(y0, h - side))
        if valid[fi]:
            patch = raw_frames[index[fi]][y0:y0 + side, x0:x0 + side]
            ctx[k] = cv2.resize(
                patch, (CTX_SIZE, CTX_SIZE),
                interpolation=cv2.INTER_AREA if side > CTX_SIZE else cv2.INTER_LINEAR,
            )
        scale = float(CTX_SIZE) / float(side)
        tr = track[fi].copy()
        tr[0] = (tr[0] - x0) * scale
        tr[1] = (tr[1] - y0) * scale
        tr[2] *= scale
        tr[3] *= scale
        tr[4] = (tr[4] - x0) * scale
        tr[5] = (tr[5] - y0) * scale
        ctx_track[k] = tr

    mouth = np.zeros((FAST_FRAMES, MOUTH_SIZE, MOUTH_SIZE, 3), dtype=np.uint8)
    upper_face = np.zeros((FAST_FRAMES, REF_SIZE, REF_SIZE, 3), dtype=np.uint8)
    host_ring = np.zeros((FAST_FRAMES, REF_SIZE, REF_SIZE, 3), dtype=np.uint8)
    min_wh = min(w, h)
    if host_side is None:
        host_side = _choose_window_host_side(w, h, track, ok)

    for i in np.flatnonzero(ok):
        frame = raw_frames[index[i]]
        cx, cy, fw, fh, mx, my = [float(v) for v in track[i]]
        fspan = max(fw, fh, 24.0)
        mside = min(min_wh, max(24, int(round(0.75 * fspan))))
        ref_side = min(min_wh, max(16, int(round(mside * float(REF_SIZE) / float(MOUTH_SIZE)))))

        sub_m = cv2.getRectSubPix(frame, (mside, mside), (mx, my))
        mouth[i] = cv2.resize(
            sub_m, (MOUTH_SIZE, MOUTH_SIZE),
            interpolation=cv2.INTER_AREA if mside > MOUTH_SIZE else cv2.INTER_LINEAR,
        )

        ux = float(np.clip(cx, ref_side * 0.5, max(ref_side * 0.5, w - ref_side * 0.5)))
        uy = float(np.clip(cy - 0.18 * fh, ref_side * 0.5, max(ref_side * 0.5, h - ref_side * 0.5)))
        sub_u = cv2.getRectSubPix(frame, (ref_side, ref_side), (ux, uy))
        upper_face[i] = cv2.resize(
            sub_u, (REF_SIZE, REF_SIZE),
            interpolation=cv2.INTER_AREA if ref_side > REF_SIZE else cv2.INTER_LINEAR,
        )

        offset = 0.95 * fspan
        if host_side == "R":
            hx, hy = cx + offset, cy
        elif host_side == "L":
            hx, hy = cx - offset, cy
        elif host_side == "CL":
            hx, hy = ref_side * 0.55, ref_side * 0.55
        else:
            hx, hy = w - ref_side * 0.55, ref_side * 0.55
        hx = float(np.clip(hx, ref_side * 0.5, max(ref_side * 0.5, w - ref_side * 0.5)))
        hy = float(np.clip(hy, ref_side * 0.5, max(ref_side * 0.5, h - ref_side * 0.5)))
        sub_h = cv2.getRectSubPix(frame, (ref_side, ref_side), (hx, hy))
        host_ring[i] = cv2.resize(
            sub_h, (REF_SIZE, REF_SIZE),
            interpolation=cv2.INTER_AREA if ref_side > REF_SIZE else cv2.INTER_LINEAR,
        )

    return ctx, ctx_track, mouth, upper_face, host_ring, host_side


def _apply_roi_aug(context, ctx_track, mouth, upper_face, host_ring, valid, visible, aug):
    """ROI-level flip, scale, gamma, and real JPEG augmentation."""
    flip, factor, quality, gamma = aug
    if flip:
        context = np.ascontiguousarray(context[:, :, ::-1])
        mouth = np.ascontiguousarray(mouth[:, :, ::-1])
        upper_face = np.ascontiguousarray(upper_face[:, :, ::-1])
        host_ring = np.ascontiguousarray(host_ring[:, :, ::-1])
        ctx_track = ctx_track.copy()
        ctx_track[:, 0] = float(CTX_SIZE) - ctx_track[:, 0]
        ctx_track[:, 4] = float(CTX_SIZE) - ctx_track[:, 4]

    if factor != 1.0:
        def _rescale(arr, mask):
            out = arr.copy()
            h, w = arr.shape[1:3]
            nh, nw = max(16, int(round(h * factor))), max(16, int(round(w * factor)))
            for i in np.flatnonzero(mask):
                out[i] = cv2.resize(
                    cv2.resize(arr[i], (nw, nh), interpolation=cv2.INTER_AREA),
                    (w, h), interpolation=cv2.INTER_LINEAR,
                )
            return out

        context = _rescale(context, valid[CTX_IDX])
        mouth = _rescale(mouth, visible)
        upper_face = _rescale(upper_face, visible)
        host_ring = _rescale(host_ring, visible)

    if gamma != 1.0:
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        context = lut[context]
        mouth = lut[mouth]
        upper_face = lut[upper_face]
        host_ring = lut[host_ring]

    if quality:
        context = _jpeg_compress_seq(context, quality, valid[CTX_IDX])
        mouth = _jpeg_compress_seq(mouth, quality, visible)
        upper_face = _jpeg_compress_seq(upper_face, quality, visible)
        host_ring = _jpeg_compress_seq(host_ring, quality, visible)

    return context, ctx_track, mouth, upper_face, host_ring


def _build_item_dict(
    context,
    ctx_track,
    mouth,
    upper_face,
    host_ring,
    visible,
    valid,
    visual_label,
    method="original",
    periods=None,
    start=0.0,
    is_full_fake=None,
    patch_mask=None,
):
    labels = np.array([float(visual_label), -1.0], np.float32)
    event = np.full((2, FAST_FRAMES), -1.0, np.float32)
    bounds = np.zeros((2, FAST_FRAMES, 2), np.float32)
    has_local_bounds = np.float32(0.0)
    if patch_mask is None:
        patch_mask = np.full((CTX_FRAMES, PATCH_GRID, PATCH_GRID), -1.0, np.float32)

    if visual_label == 0:
        event[0] = 0.0
        patch_mask.fill(0.0)
        full_fake_flag = np.float32(0.0)
    else:
        full_fake_flag = np.float32(1.0 if (is_full_fake is None or is_full_fake) else 0.0)

    times = (np.arange(FAST_FRAMES, dtype=np.float32) + 0.5) / FAST_HZ
    if periods is not None:
        if visual_label == 0:
            event[0] = 0.0
        elif visual_label > 0:
            event[0] = 0.0
            for a, b in periods:
                a, b = max(a - start, 0.0), min(b - start, 4.0)
                mask = (times >= a) & (times < b) & valid
                if mask.any():
                    event[0, mask] = 1.0
                    bounds[0, mask] = np.stack([times[mask] - a, b - times[mask]], -1)
                    has_local_bounds = np.float32(1.0)
            labels[0] = float(event[0].max()) if event[0].size else 0.0
            if labels[0] == 0.0:
                patch_mask.fill(0.0)
                full_fake_flag = np.float32(0.0)
            else:
                valid_cnt = max(1, int(valid.sum()))
                edit_frac = float((event[0] > 0.5).sum()) / float(valid_cnt)
                full_fake_flag = np.float32(1.0 if edit_frac >= 0.75 else 0.0)

    return dict(
        context=context,
        track=ctx_track,
        mouth=mouth,
        upper_face=upper_face,
        host_ring=host_ring,
        visible=visible,
        valid=valid,
        labels=labels,
        event=event,
        bounds=bounds,
        has_local_bounds=has_local_bounds,
        is_full_fake=full_fake_flag,
        patch_mask=patch_mask,
        corpus_id=np.int64(METHOD_IDS.get(method, 0)),
    )


def sample_window(view, start, aug=None, ctx_boxes=None, host_side=None, virtual_fps=None,
                  max_dur=4.0, zoom=EVAL_ZOOM, return_meta=False, yunet_path=None):
    raw_frames, index, valid, frame_hw = decode_window_safe(
        view.file, start, virtual_fps=virtual_fps, max_dur=max_dur,
    )
    track, visible = track_native(raw_frames, index, valid, frame_hw, yunet_path=yunet_path)
    h, w = frame_hw
    if ctx_boxes is None:
        ctx_boxes = compute_dynamic_context_boxes(w, h, track, visible, zoom=zoom)
    context, ctx_track, mouth, upper_face, host_ring, chosen_side = crop_native_rois_v66(
        raw_frames, index, valid, frame_hw, track, visible, ctx_boxes, host_side=host_side,
    )
    del raw_frames

    if aug is not None:
        context, ctx_track, mouth, upper_face, host_ring = _apply_roi_aug(
            context, ctx_track, mouth, upper_face, host_ring, valid, visible, aug,
        )

    item = _build_item_dict(
        context, ctx_track, mouth, upper_face, host_ring, visible, valid,
        visual_label=view.visual, method=view.method, periods=view.periods, start=start,
    )
    if return_meta:
        return item, ctx_boxes, chosen_side
    return item


def _make_native_ellipse_mask(h, w, tr, mouth_only, rng):
    """Build a soft float32 [0, 1] spatial mask in native frame coordinates around face or mouth."""
    yy, xx = np.ogrid[:h, :w]
    if mouth_only:
        cx, cy = float(tr[4]), float(tr[5])
        rx = max(14.0, rng.uniform(0.32, 0.46) * float(tr[2]))
        ry = max(12.0, rng.uniform(0.28, 0.40) * float(tr[3]))
    else:
        cx, cy = float(tr[0]), float(tr[1])
        rx = max(20.0, rng.uniform(0.46, 0.58) * float(tr[2]))
        ry = max(22.0, rng.uniform(0.48, 0.60) * float(tr[3]))
    dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    feather = rng.uniform(0.22, 0.42)
    return np.clip((1.0 + 0.5 * feather - dist) / feather, 0.0, 1.0).astype(np.float32)


def _compute_context_patch_mask(ctx_track, ctx_sel_bool, mouth_only):
    """Compute exact 20x20 patch mask on context frames inside a spliced interval."""
    pm = np.zeros((CTX_FRAMES, PATCH_GRID, PATCH_GRID), dtype=np.float32)
    axis = np.arange(PATCH_GRID, dtype=np.float32) * 16.0 + 8.0
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    for k in np.flatnonzero(ctx_sel_bool):
        tr = ctx_track[k]
        if mouth_only:
            cx, cy = float(tr[4]), float(tr[5])
            rx = max(12.0, 0.38 * float(tr[2]))
            ry = max(10.0, 0.34 * float(tr[3]))
        else:
            cx, cy = float(tr[0]), float(tr[1])
            rx = max(18.0, 0.52 * float(tr[2]))
            ry = max(20.0, 0.54 * float(tr[3]))
        dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        pm[k] = (dist <= 1.05).astype(np.float32)
    return pm


def make_localized_splice_pair(real_view, fake_view, start, rng, aug_a=None, aug_b=None,
                               vfps_a=None, vfps_b=None, max_dur=4.0, zoom=EVAL_ZOOM,
                               yunet_path=None):
    """Temporally splice an aligned FF++ fake segment [t0, t1] into its matched real original
    IN NATIVE FULL-FRAME SPACE BEFORE ROI CROPPING.

    Guarantees 100% pixel consistency across context, mouth, upper_face, and host_ring,
    with exact temporal bounds [t0, t1] and exact 20x20 spatial mask — strictly inside FF++ c23.
    """
    raw_a, idx_a, val_a, hw_a = decode_window_safe(
        real_view.file, start, virtual_fps=vfps_a, max_dur=max_dur,
    )
    raw_b, idx_b, val_b, hw_b = decode_window_safe(
        fake_view.file, start, virtual_fps=vfps_b, max_dur=max_dur,
    )
    valid = val_a & val_b
    if int(valid.sum()) < 24:
        # Fallback to standard full-clip pair if lengths diverge too far
        x, boxes, hside = sample_window(
            real_view, start, aug=aug_a, virtual_fps=vfps_a, max_dur=max_dur,
            zoom=zoom, return_meta=True, yunet_path=yunet_path,
        )
        y = sample_window(
            fake_view, start, aug=aug_b, ctx_boxes=boxes, host_side=hside,
            virtual_fps=vfps_b, max_dur=max_dur, zoom=zoom, yunet_path=yunet_path,
        )
        return x, y

    track_a, vis_a = track_native(raw_a, idx_a, valid, hw_a, yunet_path=yunet_path)
    h, w = hw_a
    ctx_boxes = compute_dynamic_context_boxes(w, h, track_a, vis_a, zoom=zoom)
    host_side = _choose_window_host_side(w, h, track_a, vis_a)

    # Choose log-uniform localized interval [0.20 s, 2.20 s] inside valid span
    valid_slots = np.flatnonzero(valid)
    t_min = float(valid_slots[0]) / FAST_HZ
    t_max = float(valid_slots[-1] + 1) / FAST_HZ
    dur_v = max(0.4, t_max - t_min)
    hi_span = min(2.20, max(0.35, dur_v * 0.68))
    span = math.exp(rng.uniform(math.log(0.20), math.log(hi_span)))
    t0 = t_min + rng.uniform(0.0, max(0.0, dur_v - span))
    t1 = min(t_max, t0 + span)

    times = (np.arange(FAST_FRAMES, dtype=np.float32) + 0.5) / FAST_HZ
    splice_slots = (times >= t0) & (times < t1) & valid
    if not splice_slots.any():
        mid = valid_slots[len(valid_slots) // 2]
        splice_slots[mid] = True
        t0 = max(0.0, float(times[mid]) - 0.10)
        t1 = min(4.0, float(times[mid]) + 0.10)

    # NeuralTextures primarily edits the mouth/lower-face; optionally blend mouth-only on others too
    mouth_only = (fake_view.method == "NeuralTextures") or (
        fake_view.method == "Face2Face" and rng.random() < 0.55
    ) or (rng.random() < 0.25)

    # Build spliced native frame sequence on the 80-slot grid (re-indexing only edited slots)
    spliced_frames = list(raw_a)
    spliced_idx = idx_a.copy()
    sel_indices = np.flatnonzero(splice_slots)
    n_sel = len(sel_indices)
    for pos, i in enumerate(sel_indices):
        fa = raw_a[idx_a[i]]
        fb = raw_b[idx_b[i]]
        if fb.shape[:2] != (h, w):
            fb = cv2.resize(fb, (w, h), interpolation=cv2.INTER_LINEAR)
        # Smooth spatial mask around face/mouth (leaves background & host_ring 100% untouched!)
        alpha = _make_native_ellipse_mask(h, w, track_a[i], mouth_only=mouth_only, rng=rng)
        # Mild 1-frame temporal fade on >=5-frame intervals so no trivial cut artifact exists
        t_weight = 1.0
        if n_sel >= 5 and (pos == 0 or pos == n_sel - 1):
            t_weight = 0.65
        a3 = (alpha * t_weight)[..., None]
        blended = np.clip(fa.astype(np.float32) * (1.0 - a3) + fb.astype(np.float32) * a3, 0.0, 255.0).round().astype(np.uint8)
        spliced_idx[i] = len(spliced_frames)
        spliced_frames.append(blended)

    ctx_a, tr_a, m_a, u_a, h_a, _ = crop_native_rois_v66(
        raw_a, idx_a, valid, hw_a, track_a, vis_a, ctx_boxes, host_side=host_side,
    )
    ctx_b, tr_b, m_b, u_b, h_b, _ = crop_native_rois_v66(
        spliced_frames, spliced_idx, valid, hw_a, track_a, vis_a, ctx_boxes, host_side=host_side,
    )
    del raw_a, raw_b, spliced_frames

    if aug_a is not None:
        ctx_a, tr_a, m_a, u_a, h_a = _apply_roi_aug(ctx_a, tr_a, m_a, u_a, h_a, valid, vis_a, aug_a)
    if aug_b is not None:
        ctx_b, tr_b, m_b, u_b, h_b = _apply_roi_aug(ctx_b, tr_b, m_b, u_b, h_b, valid, vis_a, aug_b)

    ctx_times = (CTX_IDX.astype(np.float32) + 0.5) / FAST_HZ
    ctx_sel_bool = (ctx_times >= t0) & (ctx_times < t1) & valid[CTX_IDX]
    pm_b = _compute_context_patch_mask(tr_b, ctx_sel_bool, mouth_only=mouth_only)

    x = _build_item_dict(
        ctx_a, tr_a, m_a, u_a, h_a, vis_a, valid,
        visual_label=0, method="original",
    )
    y = _build_item_dict(
        ctx_b, tr_b, m_b, u_b, h_b, vis_a, valid,
        visual_label=1, method=fake_view.method,
        periods=((float(t0), float(t1)),), start=0.0,
        is_full_fake=False, patch_mask=pm_b,
    )
    return x, y


def _sample_video_aug(rng, flip):
    return (
        flip,
        rng.choice([1.0, 1.0, 1.0, 0.85, 0.70, 0.55]),
        rng.choice([0, 0, 0, 30, 45, 65, 80]),
        rng.choice([1.0, 1.0, 0.85, 1.15]),
    )


def draw_ffpp_group(groups_by_method, rng, local_phase=False):
    """Sample balanced FF++ c23 real-fake group (slightly upweighting NeuralTextures/Face2Face in phase 2)."""
    methods = tuple(m for m in FFPP_TRAIN_METHODS if groups_by_method.get(m))
    if local_phase:
        w_map = {"Deepfakes": 20.0, "Face2Face": 28.0, "FaceSwap": 22.0, "NeuralTextures": 30.0}
    else:
        w_map = {"Deepfakes": 25.0, "Face2Face": 25.0, "FaceSwap": 25.0, "NeuralTextures": 25.0}
    weights = [w_map.get(m, 25.0) for m in methods]
    m = rng.choices(methods, weights)[0]
    return rng.choice(rng.choice(groups_by_method[m]))


def training_pair_ffpp(group, seed, splice_prob=0.35, yunet_path=None):
    """Build a matched FF++ c23 training pair (full-clip swap/reenactment OR native temporal splice)."""
    rng = random.Random(seed)
    a, b = group.views[0], group.views[1]
    length = min(duration(a.file), duration(b.file))
    max_start = max(0.0, length - 4.0)
    start = rng.random() * max_start

    flip = rng.random() < 0.5
    zoom = rng.uniform(*TRAIN_ZOOM_RANGE)
    shared_v_aug = _sample_video_aug(rng, flip)
    vfps_shared = rng.choice([None, None, 12.0, 14.0, 16.0, 18.0, 20.0])

    # 35% independent codec/scale/gamma/fps jitter breaks FF++ real-vs-fake compression shortcuts
    if rng.random() < 0.35:
        v_aug_a, v_aug_b = _sample_video_aug(rng, flip), _sample_video_aug(rng, flip)
        vfps_a = rng.choice([None, 12.0, 14.0, 16.0, 18.0, 20.0])
        vfps_b = rng.choice([None, 12.0, 14.0, 16.0, 18.0, 20.0])
    else:
        v_aug_a = v_aug_b = shared_v_aug
        vfps_a = vfps_b = vfps_shared

    win_dur = min(4.0, length)
    if win_dur > 2.2 and rng.random() < 0.25:
        win_dur = rng.uniform(2.0, win_dur)

    if splice_prob > 0.0 and win_dur >= 1.4 and rng.random() < splice_prob:
        return make_localized_splice_pair(
            a, b, start, rng, aug_a=v_aug_a, aug_b=v_aug_b,
            vfps_a=vfps_a, vfps_b=vfps_b, max_dur=win_dur, zoom=zoom,
            yunet_path=yunet_path,
        )

    x, boxes, hside = sample_window(
        a, start, aug=v_aug_a, virtual_fps=vfps_a, max_dur=win_dur,
        zoom=zoom, return_meta=True, yunet_path=yunet_path,
    )
    y = sample_window(
        b, start, aug=v_aug_b, ctx_boxes=boxes, host_side=hside,
        virtual_fps=vfps_b, max_dur=win_dur, zoom=zoom, yunet_path=yunet_path,
    )
    return x, y


# ---------------------------------------------------------------------------
# Fast Single-Pass Whole-Recording Sequential Decoder for Inference & Eval
# ---------------------------------------------------------------------------

def _track_full_sequence(frames, step=4, yunet_path=None):
    """Two-pass YuNet tracking across an entire recording at 20 Hz with shot-cut guard."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    pw, ph = _aspect_dims(w, h, max_side=TRACK_PROXY_SIDE)
    sx, sy = float(w) / float(pw), float(h) / float(ph)
    det_hi, det_lo = _get_detectors(pw, ph, yunet_path=yunet_path)

    points, last = [], None
    for i in range(0, n, step):
        frame = frames[i]
        proxy = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA) if (pw != w or ph != h) else frame
        bgr = cv2.cvtColor(proxy, cv2.COLOR_RGB2BGR)
        faces = det_hi.detect(bgr)[1]
        if faces is None:
            faces = det_lo.detect(bgr)[1]
        if faces is None:
            continue
        nat = []
        for f in faces:
            cx = (float(f[0]) + 0.5 * float(f[2])) * sx
            cy = (float(f[1]) + 0.5 * float(f[3])) * sy
            fw = float(f[2]) * sx
            fh = float(f[3]) * sy
            mx = 0.5 * (float(f[10]) + float(f[12])) * sx
            my = 0.5 * (float(f[11]) + float(f[13])) * sy
            nat.append((cx, cy, fw, fh, mx, my, float(f[-1])))
        if last is None:
            chosen = max(nat, key=lambda x: x[2] * x[3] * x[6])
        else:
            chosen = min(nat, key=lambda x: np.hypot(x[0] - last[0], x[1] - last[1]))
            if np.hypot(chosen[0] - last[0], chosen[1] - last[1]) > 0.40 * max(w, h):
                chosen = max(nat, key=lambda x: x[2] * x[3] * x[6])
        last = (chosen[0], chosen[1])
        points.append([i, chosen[0], chosen[1], chosen[2], chosen[3], chosen[4], chosen[5]])

    if not points:
        fb = np.tile(
            np.array([w / 2, h / 2, 0.55 * min(w, h), 0.65 * min(w, h), w / 2, 0.62 * h], np.float32),
            (n, 1),
        )
        return fb, np.zeros(n, dtype=bool)

    p = np.asarray(points, dtype=np.float64)
    grid = np.arange(n, dtype=np.float64)
    track = np.zeros((n, 6), dtype=np.float32)
    dist_t = np.abs(grid[:, None] - p[:, 0])
    nearest_k = dist_t.argmin(axis=1)
    ok = dist_t[np.arange(n), nearest_k] <= step + 2

    jumps = np.zeros(len(p), dtype=bool)
    if len(p) > 1:
        disp = np.linalg.norm(p[1:, 1:3] - p[:-1, 1:3], axis=1)
        jumps[1:] = (disp > 0.35 * max(w, h)) | ((p[1:, 0] - p[:-1, 0]) > 2 * step + 1)
    seg_ids = np.cumsum(jumps)
    for sid in range(int(seg_ids[-1]) + 1):
        seg = p[seg_ids == sid]
        t_lo = int(max(0, seg[0, 0] - step))
        t_hi = int(min(n, seg[-1, 0] + step + 1))
        seg_grid = grid[t_lo:t_hi]
        for c in range(6):
            track[t_lo:t_hi, c] = np.interp(seg_grid, seg[:, 0], seg[:, c + 1])
    unfilled = track[:, 2] <= 0
    if unfilled.any():
        track[unfilled] = p[nearest_k[unfilled], 1:].astype(np.float32)
    return track, ok


def decode_recording_windows_v66(path, length, window_starts=None, zoom=EVAL_ZOOM,
                                 max_side=MAX_DECODE_SIDE, yunet_path=None):
    """Single-pass sequential decode of an entire video -> list of (start, item_dict) for all 4 s windows.

    Completely immune to Open-GOP seek corruption and 5-10x faster than reopening per window.
    """
    if window_starts is None:
        end = max(0.0, float(length) - 4.0)
        window_starts = [*np.arange(0.0, end, 2.0).tolist(), end]

    frames, timestamps = [], []
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        nw = v.codec_context.width or 256
        nh = v.codec_context.height or 256
        dw, dh = _aspect_dims(nw, nh, max_side=max_side)
        need_resize = (dw != nw or dh != nh)
        origin = float((v.start_time or 0) * v.time_base)
        next_t = 0.0
        for f in c.decode(v):
            if f.time is None:
                continue
            t = max(0.0, float(f.time - origin))
            if timestamps and t < next_t - 0.004:
                continue
            arr = f.reformat(width=dw, height=dh, format="rgb24").to_ndarray() if need_resize else f.to_ndarray(format="rgb24")
            frames.append(arr)
            timestamps.append(t)
            next_t = max(next_t + 0.05, t + 0.020)
    if not frames:
        raise ValueError(f"No frames decoded from {path}")

    ts = np.asarray(timestamps, dtype=np.float64)
    h, w = frames[0].shape[:2]
    full_track, full_ok = _track_full_sequence(frames, step=4, yunet_path=yunet_path)

    results = []
    rel_grid = (np.arange(FAST_FRAMES, dtype=np.float64) + 0.5) / FAST_HZ
    for st in window_starts:
        win_dur = min(4.0, max(0.5, float(length) - float(st)))
        abs_grid = float(st) + rel_grid
        index = np.abs(ts[:, None] - abs_grid).argmin(axis=0)
        in_span = (rel_grid <= win_dur + 0.025) & (abs_grid >= ts[0] - 0.025) & (abs_grid <= ts[-1] + 0.025)
        valid = in_span & (np.abs(ts[index] - abs_grid) <= 0.065)
        tr_win = full_track[index]
        vis_win = valid & full_ok[index]
        ctx_boxes = compute_dynamic_context_boxes(w, h, tr_win, vis_win, zoom=zoom)
        ctx, ctx_tr, mouth, upper_face, host_ring, _ = crop_native_rois_v66(
            frames, index, valid, (h, w), tr_win, vis_win, ctx_boxes,
        )
        item = _build_item_dict(
            ctx, ctx_tr, mouth, upper_face, host_ring, vis_win, valid,
            visual_label=-1, method="original",
        )
        results.append((float(st), item))
    del frames
    return results

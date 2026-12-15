"""HoST v5.1 source-grouped sampling, aspect-preserving decoding, and anti-shortcut augmentation."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import threading

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("data/v5")
LOCAL = threading.local()
cv2.setNumThreads(1)

FAST_HZ = 20
FAST_FRAMES = 80  # 4.0 s at 20 Hz (1:1 with 50 ms timeline bins; avoids 24 vs 25 fps duplicates)
CTX_FRAMES = 16   # 4.0 s at 4 Hz
CTX_IDX = np.round(np.linspace(0, FAST_FRAMES - 1, CTX_FRAMES)).astype(int)
MAX_DECODE_SIDE = 512
MAX_BORDER_MAE = 10.0
FFPP_TRAIN_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def bucket(s):
    return int(hashlib.sha256(("17/" + s).encode()).hexdigest(), 16) % 100


@dataclass(frozen=True)
class View:
    file: str
    visual: int
    audio: int
    periods: tuple | None = None
    duration: float = 0


@dataclass
class Group:
    method: str
    source: str
    views: list[View]


def paired_folds(max_border_mae=MAX_BORDER_MAE):
    """Reserve compact source/driver neighborhoods per language before seeing scores."""
    import re
    import pyarrow as pa

    rows = [
        r for r in json.loads((ROOT / "paired/pairs.json").read_text())
        if float(r.get("border_mae", 0.0)) <= max_border_mae
    ]
    table = pa.ipc.open_stream(str(ROOT / "data-00000-of-00001.arrow")).read_all()
    paths = {hashlib.sha256(p.encode()).hexdigest(): Path(p).stem
             for p in table["video_path"].to_pylist() if "/liveportrait/" in p}
    clips = pq.read_table(ROOT / "metadata_table.parquet",
                          columns=["source_clip", "target_face_clip", "target_voice_clip"])
    reserved = {s[8:19] for col in clips.columns for s in col.to_pylist() if s}
    reserved.update(json.loads((ROOT / "paired/sealed.json").read_text()))
    reserved.update(r["source"] for r in rows if r["method"] == "talklip")
    graph = defaultdict(list)
    excluded = set()
    for r in rows:
        if r["method"] != "liveportrait":
            continue
        name = paths[Path(r["files"][1]).stem]
        match = re.fullmatch(r"([\w-]{11})_.+?--(?:\d+-)?([\w-]{11})_.+", name)
        if not match or match[1] != r["source"] or match[2] in reserved:
            excluded.add(r["files"][1])
            continue
        r["driver"] = match[2]
        graph[r["language"]].append((r["source"], r["driver"]))
    held, linked = set(), set()
    for language, edges in sorted(graph.items()):
        hosts = {s for s, d in edges}
        nodes = hosts | {d for s, d in edges}
        linked.update(nodes)
        if len(hosts) < 6:
            continue
        target = (len(hosts) + 4) // 5
        selected = set()
        while len(selected & hosts) < target:
            def cost(edge):
                block = selected.union(edge)
                internal = sum(s in block and d in block for s, d in edges)
                cuts = sum((s in block) != (d in block) for s, d in edges)
                return cuts / max(internal, 1), -internal, edge
            choice = min((e for e in edges if e[0] not in selected), key=cost)
            selected.update(choice)
        held.update(selected)

    def fold(source):
        if source in linked:
            return "dev" if source in held else "train"
        b = bucket(source)
        return "dev" if b < 10 else "cal" if b < 20 else "train"

    used = defaultdict(set)
    output = []
    for r in rows:
        part = fold(r["source"])
        if r["files"][1] in excluded or (r["driver"] and fold(r["driver"]) != part):
            continue
        used[part].add(r["source"])
        if r["driver"]:
            used[part].add(r["driver"])
        output.append((part, r))
    for a, b in (("train", "dev"), ("train", "cal"), ("dev", "cal")):
        if used[a] & used[b]:
            raise ValueError(f"Source or driver overlap between {a} and {b}")
    return output


def _ffpp_strict_groups(ffpp_root):
    """Load strictly pair-disjoint FF++ c23 train (<720) and dev (720..859) groups.

    Excludes FaceShifter (kept zero-shot) and requires BOTH target and donor IDs to lie
    inside the same split so zero identities leak into HoSTBench test IDs (860..999).
    """
    ff = Path(ffpp_root).expanduser()
    orig_dir = ff / "original"
    if not orig_dir.is_dir():
        raise FileNotFoundError(f"FF++ original directory not found: {orig_dir}")
    origs = {p.stem: p for p in orig_dir.glob("*.mp4")}
    out = {"train": [], "dev": []}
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
            elif 720 <= t_id < 860 and 720 <= s_id < 860:
                part = "dev"
            else:
                continue
            out[part].append(Group("ffpp", f"ff/{parts[0]}", [View(str(orig), 0, -1), View(str(p), 1, -1)]))
    return out


def manifests(lav_root, lav_meta, ffpp_root=None, max_border_mae=MAX_BORDER_MAE):
    """Use development for selection, calibration once, and never read test media."""
    split = {k: defaultdict(list) for k in ("train", "dev", "cal")}

    def add(part, method, source, views):
        split[part][method].append(Group(method, source, views))

    moz = pq.read_table(ROOT / "metadata_table.parquet").to_pylist()
    blocked = set(json.loads((ROOT / "paired/sealed.json").read_text()))
    videos = defaultdict(set)
    groups = defaultdict(dict)
    for r in moz:
        ids = {r[k][8:19] for k in ("source_clip", "target_face_clip", "target_voice_clip") if r[k]}
        for key in ids:
            videos[key].add(r["split"])
        if r["split"] == "test" or r["video_generator"] not in ("real", "facefusion"):
            continue
        part = r["split"]
        if part == "val":
            if (bucket(r["source_id"]) < 50) != (bucket(r["target_id"]) < 50):
                continue
            part = "dev" if bucket(r["source_id"]) < 50 else "cal"
        path = ROOT / "mozaic" / r["split"] / (r["sha256"] + ".mov")
        v, a = int(not r["face_real"]), int(not r["voice_real"])
        groups[part, r["pair_id"], tuple(sorted(ids))][(v, a, r["arm"])] = View(str(path), v, a)
    blocked.update(k for k, parts in videos.items() if len(parts) > 1)
    for (part, name, ids), g in groups.items():
        if len(g) != 6 or blocked.intersection(ids):
            continue
        # Native RR/FR, vocoded RR/FR, converted RF/FF.
        views = [g[v, a, arm] for a, arm in ((0, "main"), (0, "vocoded"), (1, "main"))
                 for v in (0, 1)]
        add(part, "mozaic", name[8:19], views)

    for part, r in paired_folds(max_border_mae=max_border_mae):
        m = r["method"]
        real, fake = r["files"]
        # TalkLip swaps driving speech; omit audio supervision on TalkLip.
        a = -1 if m == "talklip" else 0
        add(part, m, r["source"], [View(real, 0, a), View(fake, int(m != "freevc"),
                                                         1 if m == "freevc" else a)])

    for r in json.loads(Path(lav_meta).read_text()):
        if r["split"] not in ("train", "dev") or not r["original"] or not r["modify_video"]:
            continue
        real, fake = [Path(lav_root) / r[k] for k in ("original", "file")]
        intervals = tuple(tuple(x) for x in r["fake_periods"])
        if intervals and real.is_file() and fake.is_file():
            add(r["split"], "lavdf", r["original"],
                [View(str(real), 0, 0, ()), View(str(fake), 1, int(r["modify_audio"]),
                                               intervals, r["duration"])])

    if ffpp_root:
        ff_groups = _ffpp_strict_groups(ffpp_root)
        for part, gs in ff_groups.items():
            split[part]["ffpp"].extend(gs)

    if any(not split["train"][m] for m in ("mozaic", "liveportrait", "talklip", "lavdf")):
        raise ValueError("Missing required v5.1 training group")
    for part, sets in split.items():
        print(part, {m: len(gs) for m, gs in sets.items()}, flush=True)
    return split


def pair(group, rng, visual_only=False):
    if group.method != "mozaic":
        return group.views
    v = group.views
    if visual_only:
        return v[0], v[1]
    base = 2 if rng.random() < 0.75 else 0
    if rng.random() < 0.5:
        i = rng.choice([base, 4])
        return v[i], v[i + 1]
    i = rng.randrange(2)
    return v[base + i], v[4 + i]


def draw(sets, rng, local, visual_only=False):
    # Sample the source first, then its derivative, so repeated clips don't dominate.
    if visual_only:
        has_ffpp = bool(sets.get("ffpp"))
        if local:
            if has_ffpp:
                methods = ("liveportrait", "talklip", "ffpp", "mozaic", "lavdf", "inswapper")
                weights = (26.0, 20.0, 20.0, 15.0, 13.0, 6.0)
            else:
                methods = ("liveportrait", "talklip", "mozaic", "lavdf", "inswapper")
                weights = (32.0, 24.0, 20.0, 16.0, 8.0)
        else:
            if has_ffpp:
                methods = ("ffpp", "mozaic", "liveportrait", "lavdf", "inswapper")
                weights = (30.0, 25.0, 20.0, 17.5, 7.5)
            else:
                methods = ("mozaic", "liveportrait", "lavdf", "inswapper")
                weights = (40.0, 28.0, 22.0, 10.0)
    elif local:
        methods = ("talklip", "liveportrait", "mozaic", "inswapper", "freevc", "lavdf")
        weights = (20.0, 30.0, 25.0, 7.5, 5.0, 12.5)
    else:
        methods = ("mozaic", "liveportrait", "inswapper", "freevc", "lavdf")
        weights = (55.0, 15.0, 7.5, 7.5, 15.0)
    m = rng.choices(methods, weights)[0]
    return rng.choice(rng.choice(sets[m]))


def by_source(sets):
    out = {}
    for m, groups in sets.items():
        sources = defaultdict(list)
        for g in groups:
            sources[g.source].append(g)
        out[m] = list(sources.values())
    return out


@lru_cache(65536)
def duration(path):
    with av.open(path) as c:
        v = c.streams.video[0]
        return float(v.duration * v.time_base) if v.duration else c.duration / 1e6


def _aspect_dims(w, h, max_side=MAX_DECODE_SIDE):
    scale = min(1.0, max_side / float(max(w, h)))
    nw = max(16, int(round(w * scale)) // 2 * 2)
    nh = max(16, int(round(h * scale)) // 2 * 2)
    return nw, nh


def decode_window(path, start, virtual_fps=None, max_dur=4.0, visual_only=False):
    """Decode a window up to max_dur (<=4s) preserving aspect ratio, without cross-stream break.

    Samples onto a 20 Hz (80-frame) grid so 24 fps, 25 fps, and 30 fps footage
    all advance >1 source frame per step (zero 24-vs-25 fps duplicate-frame leak).
    When visual_only=True, skips audio demuxing, decoding, and resampling entirely.
    """
    max_dur = float(min(4.0, max(0.5, max_dur)))
    raw_frames, timestamps = [], []
    samples = np.zeros(64000, np.float32)
    amask = np.zeros(64000, bool)
    max_aud = int(round(max_dur * 16000))
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        dw, dh = _aspect_dims(v.codec_context.width or 256, v.codec_context.height or 256)
        origin = float((v.start_time or 0) * v.time_base)
        streams = [v]
        has_aud = (not visual_only) and bool(c.streams.audio)
        if has_aud:
            streams.append(c.streams.audio[0])
        if start > 1:
            c.seek(int((start + origin) * 1e6), backward=True)
        resample = av.AudioResampler(format="fltp", layout="mono", rate=16000) if has_aud else None
        v_done = False
        a_done = not has_aud
        for f in c.decode(*streams):
            if f.time is None:
                continue
            t = f.time - origin - start
            if isinstance(f, av.VideoFrame):
                if t > max_dur + 0.25:
                    v_done = True
                elif -0.08 <= t < max_dur + 0.08 and (not timestamps or t - timestamps[-1] > 0.018):
                    raw_frames.append(f.reformat(width=dw, height=dh, format="rgb24").to_ndarray())
                    timestamps.append(t)
            else:
                if t > max_dur + 0.25:
                    a_done = True
                elif t > -1.0:
                    for y in resample.resample(f):
                        idx = round((y.time - origin - start) * 16000)
                        lo, hi = max(0, idx), min(idx + y.samples, max_aud)
                        if hi > lo:
                            samples[lo:hi] = y.to_ndarray()[0, lo - idx:hi - idx]
                            amask[lo:hi] = True
            if v_done and a_done:
                break
    if not raw_frames:
        raise ValueError(f"No frames decoded from {path}")

    ts = np.asarray(timestamps, dtype=np.float64)
    if virtual_fps is not None and len(ts) > 4:
        vgrid = np.arange(0.0, max_dur + 0.05, 1.0 / virtual_fps)
        keep = np.unique(np.abs(ts[:, None] - vgrid).argmin(axis=0))
        ts = ts[keep]
        raw_frames = [raw_frames[i] for i in keep]

    # Sample at 20 Hz bin centers (0.025, 0.075, ..., 3.975 s) matching the 80-bin timeline.
    grid = (np.arange(FAST_FRAMES, dtype=np.float64) + 0.5) / FAST_HZ
    index = np.abs(ts[:, None] - grid).argmin(axis=0)
    # Prevent tail/head frame repetition outside actual timestamps or max_dur.
    in_span = (grid >= ts[0] - 0.025) & (grid <= min(ts[-1] + 0.025, max_dur))
    valid = in_span & (np.abs(ts[index] - grid) <= 0.065)
    frames = np.stack([raw_frames[i] for i in index])
    # Zero out invalid tail frames so no stale frame leaks beyond valid mask.
    frames[~valid] = 0
    return frames, valid, samples, amask


def _get_detector(w, h):
    if not hasattr(LOCAL, "detector"):
        LOCAL.detector = cv2.FaceDetectorYN.create(str(ROOT / "yunet.onnx"), "", (w, h), 0.55)
        LOCAL.det_size = (w, h)
    elif LOCAL.det_size != (w, h):
        LOCAL.detector.setInputSize((w, h))
        LOCAL.det_size = (w, h)
    return LOCAL.detector


def track_native(rgb, valid):
    """Track dominant face & mouth on native aspect-preserving frames with shot-cut guard."""
    t_len, h, w = rgb.shape[:3]
    det = _get_detector(w, h)
    points, last = [], None
    step = 6  # every 0.30 s at 20 Hz
    for i in range(0, t_len, step):
        if not valid[i]:
            continue
        faces = det.detect(cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR))[1]
        if faces is None:
            continue
        if last is None:
            f = max(faces, key=lambda x: x[2] * x[3] * x[-1])
        else:
            f = min(faces, key=lambda x: np.linalg.norm(x[:2] + x[2:4] / 2 - last))
        center = f[:2] + f[2:4] / 2
        # Shot-cut guard: if face jumps wildly between keyframes, reset track smoothly.
        if last is not None and np.linalg.norm(center - last) > 0.40 * max(w, h):
            f = max(faces, key=lambda x: x[2] * x[3] * x[-1])
            center = f[:2] + f[2:4] / 2
        last = center
        mouth = (f[10:12] + f[12:14]) / 2
        points.append([i, float(center[0]), float(center[1]), float(f[2]), float(f[3]),
                       float(mouth[0]), float(mouth[1])])

    if not points:
        fallback = np.tile(np.array([w / 2, h / 2, 0.55 * min(w, h), 0.65 * min(w, h),
                                     w / 2, 0.62 * h], np.float32), (t_len, 1))
        return fallback, np.zeros(t_len, bool)

    p = np.asarray(points, dtype=np.float64)
    grid = np.arange(t_len, dtype=np.float64)
    # Shot-cut safe piecewise interpolation: break interpolation across large center jumps.
    track = np.zeros((t_len, 6), dtype=np.float32)
    ok = np.zeros(t_len, dtype=bool)
    dist_t = np.abs(grid[:, None] - p[:, 0])
    nearest_k = dist_t.argmin(axis=1)
    ok = valid & (dist_t[np.arange(t_len), nearest_k] <= step + 2)

    # Identify contiguous within-shot segments of keyframe detections
    jumps = np.zeros(len(p), dtype=bool)
    if len(p) > 1:
        step_disp = np.linalg.norm(p[1:, 1:3] - p[:-1, 1:3], axis=1)
        jumps[1:] = (step_disp > 0.35 * max(w, h)) | ((p[1:, 0] - p[:-1, 0]) > 2 * step + 1)
    seg_ids = np.cumsum(jumps)
    for sid in range(int(seg_ids[-1]) + 1):
        seg = p[seg_ids == sid]
        t_lo = int(max(0, seg[0, 0] - step))
        t_hi = int(min(t_len, seg[-1, 0] + step + 1))
        seg_grid = grid[t_lo:t_hi]
        for c in range(6):
            track[t_lo:t_hi, c] = np.interp(seg_grid, seg[:, 0], seg[:, c + 1])
    # Fill any unpopulated frames with nearest keyframe
    unfilled = (track[:, 2] <= 0)
    if unfilled.any():
        track[unfilled] = p[nearest_k[unfilled], 1:].astype(np.float32)
    return track, ok


def compute_context_box(w, h, track, ok):
    """Return normalized (x0, y0, size_x, size_y) square host-context crop in [0, 1] coords.

    For wide HD footage where the face is small, crops a ~2.6x host-context square around
    the median face center (never squashing aspect ratio). For close-up square footage,
    retains the full frame.
    """
    side_px = float(min(w, h))
    if ok.any():
        med = np.median(track[ok], axis=0)
        cx, cy, fw, fh = float(med[0]), float(med[1]), float(med[2]), float(med[3])
        face_span = max(fw, fh)
        # Keep generous host background ring (~2.6x face) while ensuring face occupies enough patches.
        if face_span < 0.36 * side_px:
            crop_side = max(2.6 * face_span, 0.50 * side_px)
        else:
            crop_side = side_px
        crop_side = min(crop_side, side_px)
    else:
        cx, cy = w / 2.0, h / 2.0
        crop_side = side_px

    x0 = float(np.clip(cx - crop_side / 2.0, 0.0, max(0.0, w - crop_side)))
    y0 = float(np.clip(cy - crop_side / 2.0, 0.0, max(0.0, h - crop_side)))
    return (x0 / w, y0 / h, crop_side / w, crop_side / h)


def crop_context_and_mouth(rgb, track, ok, ctx_box):
    """Extract aspect-preserved 256x256 context frames & native-res 112x112 mouth crops."""
    t_len, h, w = rgb.shape[:3]
    nx0, ny0, nsw, nsh = ctx_box
    x0 = int(round(nx0 * w))
    y0 = int(round(ny0 * h))
    sw = max(16, int(round(nsw * w)))
    sh = max(16, int(round(nsh * h)))
    # Enforce exact square pixel box within frame bounds
    side = min(sw, sh, w - x0, h - y0)
    side = max(16, side)
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))

    # 1. Context frames (16 x 256 x 256) with zero aspect distortion
    ctx = np.empty((CTX_FRAMES, 256, 256, 3), dtype=np.uint8)
    for k, fi in enumerate(CTX_IDX):
        patch = rgb[fi, y0:y0 + side, x0:x0 + side]
        ctx[k] = cv2.resize(patch, (256, 256), interpolation=cv2.INTER_AREA if side > 256 else cv2.INTER_LINEAR)

    # Map native face/mouth track coordinates into the 256x256 context coordinate frame
    scale = 256.0 / float(side)
    ctx_track = track[CTX_IDX].copy()
    ctx_track[:, 0] = (ctx_track[:, 0] - x0) * scale
    ctx_track[:, 1] = (ctx_track[:, 1] - y0) * scale
    ctx_track[:, 2] *= scale
    ctx_track[:, 3] *= scale
    ctx_track[:, 4] = (ctx_track[:, 4] - x0) * scale
    ctx_track[:, 5] = (ctx_track[:, 5] - y0) * scale

    # 2. Native-resolution mouth crops (80 x 112 x 112) directly from aspect-preserved frames
    mouth = np.zeros((FAST_FRAMES, 112, 112, 3), dtype=np.uint8)
    for i in np.flatnonzero(ok):
        _, _, fw, fh, mx, my = track[i]
        mside = max(24, int(round(0.75 * max(fw, fh))))
        sub = cv2.getRectSubPix(rgb[i], (mside, mside), (float(mx), float(my)))
        mouth[i] = cv2.resize(sub, (112, 112), interpolation=cv2.INTER_AREA if mside > 112 else cv2.INTER_LINEAR)
    return ctx, ctx_track.astype(np.float32), mouth


def _apply_video_aug(frames, aug):
    flip, factor, quality, gamma = aug
    if flip:
        frames = np.ascontiguousarray(frames[:, :, ::-1])
    if factor != 1.0:
        h, w = frames.shape[1:3]
        nh, nw = max(32, int(round(h * factor))), max(32, int(round(w * factor)))
        frames = np.stack([
            cv2.resize(cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA),
                       (w, h), interpolation=cv2.INTER_LINEAR)
            for f in frames
        ])
    if gamma != 1.0:
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        frames = lut[frames]
    if quality:
        # Correct RGB <-> BGR conversion for OpenCV JPEG encoding
        out = []
        for f in frames:
            bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
            enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1]
            out.append(cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        frames = np.stack(out)
    return frames


def _apply_audio_aug(audio, amask, audio_aug):
    gain, lowpass_factor, noise_std = audio_aug
    audio = audio * np.float32(gain)
    if lowpass_factor > 1:
        # Simulate bandwidth/sample-rate differences (e.g., 16 kHz vs 8 kHz / 44.1 kHz)
        n = len(audio)
        small = cv2.resize(audio[None, :], (n // lowpass_factor, 1), interpolation=cv2.INTER_AREA)
        audio = cv2.resize(small, (n, 1), interpolation=cv2.INTER_LINEAR)[0].astype(np.float32)
    if noise_std > 0:
        rng_np = np.random.default_rng(int(abs(gain * 1e6)) + int(noise_std * 1e6))
        audio = audio + rng_np.normal(0.0, noise_std, size=audio.shape).astype(np.float32)
    return audio * amask.astype(np.float32)


def sample(view, start, aug=None, audio_aug=None, ctx_box=None, virtual_fps=None,
           max_dur=4.0, return_box=False, visual_only=False):
    frames, valid, audio, amask = decode_window(
        view.file, start, virtual_fps=virtual_fps, max_dur=max_dur, visual_only=visual_only
    )
    if aug is not None:
        frames = _apply_video_aug(frames, aug)
    if (not visual_only) and audio_aug is not None and amask.any():
        audio = _apply_audio_aug(audio, amask, audio_aug)
    track, visible = track_native(frames, valid)
    h, w = frames.shape[1:3]
    if ctx_box is None:
        ctx_box = compute_context_box(w, h, track, visible)
    context, ctx_track, mouth = crop_context_and_mouth(frames, track, visible, ctx_box)

    labels = np.array([view.visual, view.audio], np.float32)
    # -1 = unknown / unannotated; only assign dense event targets on temporally-annotated corpora.
    event = np.full((2, FAST_FRAMES), -1, np.float32)
    bounds = np.zeros((2, FAST_FRAMES, 2), np.float32)
    times = (np.arange(FAST_FRAMES, dtype=np.float32) + 0.5) / FAST_HZ
    for k in range(2):
        if view.periods is not None:
            if labels[k] == 0:
                event[k] = 0
            elif labels[k] > 0:
                event[k] = 0
                for a, b in view.periods:
                    a, b = max(a - start, 0.0), min(b - start, 4.0)
                    mask = (times >= a) & (times < b)
                    if mask.any():
                        event[k, mask] = 1
                        bounds[k, mask] = np.stack([times[mask] - a, b - times[mask]], -1)
                labels[k] = float(event[k].max())
    if not amask.any():
        labels[1], event[1] = -1, -1
    out = dict(context=context, track=ctx_track, mouth=mouth, visible=visible,
               valid=valid, audio=audio, amask=amask, labels=labels, event=event, bounds=bounds)
    if return_box:
        return out, ctx_box
    return out


def _sample_video_aug(rng, flip):
    return (
        flip,
        rng.choice([1.0, 1.0, 0.85, 0.70, 0.55]),
        rng.choice([0, 0, 55, 70, 85]),
        rng.choice([1.0, 1.0, 0.92, 1.08]),
    )


def _sample_audio_aug(rng):
    return (
        rng.uniform(0.60, 1.20),
        rng.choice([1, 1, 1, 2, 3]),  # 16 kHz / 8 kHz / 5.3 kHz bandwidth simulation
        rng.choice([0.0, 0.0, 0.002, 0.005]),
    )


def training_pair(group, seed, visual_only=False):
    rng = random.Random(seed)
    a, b = pair(group, rng, visual_only=visual_only)
    length = min(duration(a.file), duration(b.file))
    max_start = max(0.0, length - 4.0)
    start = rng.random() * max_start
    if b.periods and rng.random() < 0.5:
        lo, hi = rng.choice(b.periods)
        start = min(max((lo + hi) / 2.0 - rng.uniform(0.5, 3.5), 0.0), max_start)

    flip = rng.random() < 0.5
    # Apply identical geometry (flip + shared ctx_box), but vary compression/fps/bandwidth
    # independently 40% of the time so the network cannot solve pairs via bitrate/fps/sample-rate.
    shared_v_aug = _sample_video_aug(rng, flip)
    shared_a_aug = None if visual_only else _sample_audio_aug(rng)
    vfps_shared = rng.choice([None, None, 14.0, 16.0, 18.0, 20.0])

    if rng.random() < 0.40:
        v_aug_a, v_aug_b = _sample_video_aug(rng, flip), _sample_video_aug(rng, flip)
        a_aug_a = None if visual_only else _sample_audio_aug(rng)
        a_aug_b = None if visual_only else _sample_audio_aug(rng)
        vfps_a = rng.choice([None, 14.0, 16.0, 18.0, 20.0])
        vfps_b = rng.choice([None, 14.0, 16.0, 18.0, 20.0])
    else:
        v_aug_a = v_aug_b = shared_v_aug
        a_aug_a = a_aug_b = shared_a_aug
        vfps_a = vfps_b = vfps_shared

    # Match paired duration strictly so shorter fakes (e.g. TalkLip 2-3s vs real 9s)
    # cannot be detected by trailing padding; also randomly vary duration across all corpora.
    win_dur = min(4.0, length)
    if win_dur > 2.2 and rng.random() < 0.35 and not b.periods:
        win_dur = rng.uniform(2.0, win_dur)

    x, ctx_box = sample(a, start, aug=v_aug_a, audio_aug=a_aug_a,
                        virtual_fps=vfps_a, max_dur=win_dur, return_box=True, visual_only=visual_only)
    y = sample(b, start, aug=v_aug_b, audio_aug=a_aug_b,
               ctx_box=ctx_box, virtual_fps=vfps_b, max_dur=win_dur, visual_only=visual_only)

    # Compositional audio-only training examples preserve exact authentic pixels.
    if (not visual_only) and group.method == "lavdf" and b.audio and rng.random() < 0.33:
        for k in ("context", "track", "mouth", "visible", "valid"):
            y[k] = x[k]
        for k in ("labels", "event", "bounds"):
            y[k][0] = x[k][0]
    return x, y


def windows(view, max_dur=None):
    dur = duration(view.file)
    if max_dur is not None:
        dur = min(dur, float(max_dur))
    end = max(0.0, dur - 4.0)
    return [*np.arange(0.0, end, 2.0).tolist(), end]

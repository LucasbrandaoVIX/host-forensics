"""HoST v6 visual-only data pipeline with dynamic face tracking, matched host-ring crops,
multi-domain calibration splits, and balanced manipulation-family sampling."""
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
FAST_FRAMES = 80  # 4.0 s at 20 Hz (1:1 with 50 ms timeline bins)
CTX_FRAMES = 16   # 4.0 s at 4 Hz
CTX_IDX = np.round(np.linspace(0, FAST_FRAMES - 1, CTX_FRAMES)).astype(int)
MAX_DECODE_SIDE = 512
MAX_BORDER_MAE = 10.0
FFPP_TRAIN_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
CORPUS_IDS = {
    "mozaic": 0,
    "inswapper": 1,
    "liveportrait": 2,
    "talklip": 3,
    "lavdf": 4,
    "ffpp": 5,
    "unknown": 6,
}


def bucket(s):
    return int(hashlib.sha256(("17/" + s).encode()).hexdigest(), 16) % 100


@dataclass(frozen=True)
class View:
    file: str
    visual: int
    audio: int = -1
    periods: tuple | None = None
    duration: float = 0.0
    corpus: str = "unknown"


@dataclass
class Group:
    method: str
    source: str
    views: list[View]


def paired_folds(max_border_mae=MAX_BORDER_MAE, root=ROOT):
    """Reserve compact source/driver neighborhoods per language before seeing scores."""
    import re
    import pyarrow as pa

    root = Path(root)
    rows = [
        r for r in json.loads((root / "paired/pairs.json").read_text())
        if float(r.get("border_mae", 0.0)) <= max_border_mae
    ]
    table = pa.ipc.open_stream(str(root / "data-00000-of-00001.arrow")).read_all()
    paths = {hashlib.sha256(p.encode()).hexdigest(): Path(p).stem
             for p in table["video_path"].to_pylist() if "/liveportrait/" in p}
    clips = pq.read_table(root / "metadata_table.parquet",
                          columns=["source_clip", "target_face_clip", "target_voice_clip"])
    reserved = {s[8:19] for col in clips.columns for s in col.to_pylist() if s}
    reserved.update(json.loads((root / "paired/sealed.json").read_text()))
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
        if r["method"] == "freevc":
            continue
        part = fold(r["source"])
        if r["files"][1] in excluded or (r.get("driver") and fold(r["driver"]) != part):
            continue
        used[part].add(r["source"])
        if r.get("driver"):
            used[part].add(r["driver"])
        output.append((part, r))
    for a, b in (("train", "dev"), ("train", "cal"), ("dev", "cal")):
        if used[a] & used[b]:
            raise ValueError(f"Source or driver overlap between {a} and {b}")
    return output


def _ffpp_strict_groups(ffpp_root):
    """Load strictly pair-disjoint FF++ c23 train (<720), dev (720..799), and cal (800..859).

    Excludes FaceShifter and all IDs 860..999 (sealed HoSTBench test split).
    Calibration split uses strictly disjoint genuine originals (IDs 800..859) so
    the frozen 5% FAR threshold reflects FF++ camera statistics alongside other corpora.
    """
    ff = Path(ffpp_root).expanduser()
    orig_dir = ff / "original"
    if not orig_dir.is_dir():
        raise FileNotFoundError(f"FF++ original directory not found: {orig_dir}")
    origs = {p.stem: p for p in orig_dir.glob("*.mp4")}
    out = {"train": [], "dev": [], "cal": []}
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
            elif 720 <= t_id < 800 and 720 <= s_id < 800:
                part = "dev"
            else:
                continue
            out[part].append(
                Group("ffpp", f"ff/{parts[0]}", [
                    View(str(orig), 0, -1, corpus="ffpp"),
                    View(str(p), 1, -1, corpus="ffpp"),
                ])
            )
    # Add strictly disjoint genuine FF++ originals (800..859) to calibration split
    for stem, orig in sorted(origs.items()):
        if stem.isdigit() and 800 <= int(stem) < 860:
            out["cal"].append(
                Group("ffpp", f"ff/{stem}", [View(str(orig), 0, -1, corpus="ffpp")])
            )
    return out


def manifests(lav_root, lav_meta, ffpp_root=None, max_border_mae=MAX_BORDER_MAE, root=ROOT):
    """Build strictly source-disjoint visual-only train, dev, and multi-domain cal manifests."""
    root = Path(root)
    split = {k: defaultdict(list) for k in ("train", "dev", "cal")}

    def add(part, method, source, views):
        split[part][method].append(Group(method, source, views))

    moz = pq.read_table(root / "metadata_table.parquet").to_pylist()
    blocked = set(json.loads((root / "paired/sealed.json").read_text()))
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
        path = root / "mozaic" / r["split"] / (r["sha256"] + ".mov")
        v, a = int(not r["face_real"]), int(not r["voice_real"])
        groups[part, r["pair_id"], tuple(sorted(ids))][(v, a, r["arm"])] = View(
            str(path), v, -1, corpus="mozaic"
        )
    blocked.update(k for k, parts in videos.items() if len(parts) > 1)
    for (part, name, ids), g in groups.items():
        if len(g) != 6 or blocked.intersection(ids):
            continue
        # Strictly native visual RR <-> FR pair (zero audio-only pairs)
        add(part, "mozaic", name[8:19], [g[0, 0, "main"], g[1, 0, "main"]])

    for part, r in paired_folds(max_border_mae=max_border_mae, root=root):
        m = r["method"]
        real, fake = r["files"]
        # Remap paths if staged under a non-default root
        if root != ROOT:
            real = str(root / "paired" / Path(real).name)
            fake = str(root / "paired" / Path(fake).name)
        add(part, m, r["source"], [
            View(real, 0, -1, corpus=m),
            View(fake, 1, -1, corpus=m),
        ])

    for r in json.loads(Path(lav_meta).read_text()):
        if r["split"] not in ("train", "dev") or not r["original"] or not r["modify_video"]:
            continue
        real, fake = [Path(lav_root) / r[k] for k in ("original", "file")]
        intervals = tuple(tuple(x) for x in r["fake_periods"])
        if intervals and real.is_file() and fake.is_file():
            part = r["split"]
            if part == "dev" and bucket(r["original"]) >= 70:
                # Reserve 30% of LAV-DF dev sources strictly for multi-domain calibration
                add("cal", "lavdf", r["original"], [
                    View(str(real), 0, -1, (), r["duration"], corpus="lavdf"),
                ])
                continue
            add(part, "lavdf", r["original"], [
                View(str(real), 0, -1, (), r["duration"], corpus="lavdf"),
                View(str(fake), 1, -1, intervals, r["duration"], corpus="lavdf"),
            ])

    if ffpp_root:
        ff_groups = _ffpp_strict_groups(ffpp_root)
        for part, gs in ff_groups.items():
            split[part]["ffpp"].extend(gs)

    if any(not split["train"][m] for m in ("mozaic", "liveportrait", "talklip", "lavdf")):
        raise ValueError("Missing required v6 visual training group")
    for part, sets in split.items():
        print(part, {m: len(gs) for m, gs in sets.items()}, flush=True)
    return split


def draw(sets, rng, local):
    """Balanced visual-only manipulation sampler (caps MOZAIC to prevent 224p domain bias)."""
    has_ffpp = bool(sets.get("ffpp"))
    if local:
        if has_ffpp:
            methods = ("liveportrait", "lavdf", "ffpp", "talklip", "mozaic", "inswapper")
            weights = (24.0, 20.0, 20.0, 16.0, 10.0, 10.0)
        else:
            methods = ("liveportrait", "lavdf", "talklip", "mozaic", "inswapper")
            weights = (30.0, 24.0, 20.0, 14.0, 12.0)
    else:
        if has_ffpp:
            methods = ("ffpp", "liveportrait", "lavdf", "talklip", "mozaic", "inswapper")
            weights = (28.0, 22.0, 18.0, 12.0, 12.0, 8.0)
        else:
            methods = ("liveportrait", "lavdf", "talklip", "mozaic", "inswapper")
            weights = (28.0, 24.0, 16.0, 20.0, 12.0)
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


def decode_window(path, start, virtual_fps=None, max_dur=4.0):
    """Decode a visual-only window up to max_dur (<=4s) onto a 20 Hz (80-frame) grid."""
    max_dur = float(min(4.0, max(0.5, max_dur)))
    raw_frames, timestamps = [], []
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        dw, dh = _aspect_dims(v.codec_context.width or 256, v.codec_context.height or 256)
        origin = float((v.start_time or 0) * v.time_base)
        if start > 1:
            c.seek(int((start + origin) * 1e6), backward=True)
        for f in c.decode(v):
            if f.time is None:
                continue
            t = f.time - origin - start
            if t > max_dur + 0.25:
                break
            if -0.08 <= t < max_dur + 0.08 and (not timestamps or t - timestamps[-1] > 0.018):
                raw_frames.append(f.reformat(width=dw, height=dh, format="rgb24").to_ndarray())
                timestamps.append(t)
    if not raw_frames:
        raise ValueError(f"No frames decoded from {path}")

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
    frames = np.stack([raw_frames[i] for i in index])
    frames[~valid] = 0
    return frames, valid


def _get_detector(w, h, yunet_path=None):
    model_path = str(yunet_path or (ROOT / "yunet.onnx"))
    if not hasattr(LOCAL, "detector") or getattr(LOCAL, "det_path", None) != model_path:
        LOCAL.detector = cv2.FaceDetectorYN.create(model_path, "", (w, h), 0.55)
        LOCAL.det_size = (w, h)
        LOCAL.det_path = model_path
    elif LOCAL.det_size != (w, h):
        LOCAL.detector.setInputSize((w, h))
        LOCAL.det_size = (w, h)
    return LOCAL.detector


def track_native(rgb, valid, yunet_path=None):
    """Track dominant face & mouth on native aspect-preserving frames with shot-cut guard."""
    t_len, h, w = rgb.shape[:3]
    det = _get_detector(w, h, yunet_path=yunet_path)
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
    track = np.zeros((t_len, 6), dtype=np.float32)
    dist_t = np.abs(grid[:, None] - p[:, 0])
    nearest_k = dist_t.argmin(axis=1)
    ok = valid & (dist_t[np.arange(t_len), nearest_k] <= step + 2)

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
    unfilled = (track[:, 2] <= 0)
    if unfilled.any():
        track[unfilled] = p[nearest_k[unfilled], 1:].astype(np.float32)
    return track, ok


def compute_dynamic_context_boxes(w, h, track, ok):
    """Return per-context-frame normalized square crop boxes (16, 4) [x0, y0, sw, sh].

    Follows moving actors smoothly in wide HD shots (e.g. Google DFD) so the face stays
    centered at ~40-45% of crop width (~45-64 DINOv3 patches) while preserving a full
    surrounding host background ring.
    """
    side_px = float(min(w, h))
    ctx_tr = track[CTX_IDX].astype(np.float64)
    ctx_ok = ok[CTX_IDX]

    if not ctx_ok.any():
        x0 = (w - side_px) / 2.0
        y0 = (h - side_px) / 2.0
        box = np.array([x0 / w, y0 / h, side_px / w, side_px / h], dtype=np.float32)
        return np.tile(box, (CTX_FRAMES, 1))

    # Median-stabilize face scale across the window while allowing smooth center tracking
    med_span = float(np.median(np.maximum(ctx_tr[ctx_ok, 2], ctx_tr[ctx_ok, 3])))
    target_side = float(np.clip(2.35 * med_span, 0.32 * side_px, side_px))

    # Light temporal smoothing of face centers (kernel=3) with jump preservation on shot cuts
    centers = ctx_tr[:, :2].copy()
    valid_idx = np.flatnonzero(ctx_ok)
    if len(valid_idx) < CTX_FRAMES:
        for k in range(CTX_FRAMES):
            if not ctx_ok[k]:
                nearest = valid_idx[np.argmin(np.abs(valid_idx - k))]
                centers[k] = centers[nearest]
    smoothed = centers.copy()
    for k in range(1, CTX_FRAMES - 1):
        d_prev = np.linalg.norm(centers[k] - centers[k - 1])
        d_next = np.linalg.norm(centers[k + 1] - centers[k])
        if d_prev < 0.25 * max(w, h) and d_next < 0.25 * max(w, h):
            smoothed[k] = 0.25 * centers[k - 1] + 0.50 * centers[k] + 0.25 * centers[k + 1]

    boxes = np.empty((CTX_FRAMES, 4), dtype=np.float32)
    for k in range(CTX_FRAMES):
        cx, cy = float(smoothed[k, 0]), float(smoothed[k, 1])
        x0 = float(np.clip(cx - target_side / 2.0, 0.0, max(0.0, w - target_side)))
        y0 = float(np.clip(cy - target_side / 2.0, 0.0, max(0.0, h - target_side)))
        boxes[k] = (x0 / w, y0 / h, target_side / w, target_side / h)
    return boxes


def crop_context_mouth_and_host(rgb, track, ok, ctx_boxes):
    """Extract dynamic 256x256 context frames, native 112x112 mouth crops, and
    matched native 64x64 outside-face host-ring reference crops."""
    t_len, h, w = rgb.shape[:3]
    ctx = np.empty((CTX_FRAMES, 256, 256, 3), dtype=np.uint8)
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
        patch = rgb[fi, y0:y0 + side, x0:x0 + side]
        ctx[k] = cv2.resize(
            patch, (256, 256),
            interpolation=cv2.INTER_AREA if side > 256 else cv2.INTER_LINEAR,
        )
        scale = 256.0 / float(side)
        tr = track[fi].copy()
        tr[0] = (tr[0] - x0) * scale
        tr[1] = (tr[1] - y0) * scale
        tr[2] *= scale
        tr[3] *= scale
        tr[4] = (tr[4] - x0) * scale
        tr[5] = (tr[5] - y0) * scale
        ctx_track[k] = tr

    mouth = np.zeros((FAST_FRAMES, 112, 112, 3), dtype=np.uint8)
    host_ring = np.zeros((FAST_FRAMES, 64, 64, 3), dtype=np.uint8)
    for i in np.flatnonzero(ok):
        cx, cy, fw, fh, mx, my = [float(v) for v in track[i]]
        fspan = max(fw, fh, 24.0)
        mside = max(24, int(round(0.75 * fspan)))
        sub_m = cv2.getRectSubPix(rgb[i], (mside, mside), (mx, my))
        mouth[i] = cv2.resize(
            sub_m, (112, 112),
            interpolation=cv2.INTER_AREA if mside > 112 else cv2.INTER_LINEAR,
        )
        # Matched native-resolution outside-face host-ring patch (same frame, same codec/sensor)
        hside = max(20, int(round(0.55 * fspan)))
        hside = min(hside, min(w, h))
        offset = 0.92 * fspan
        # Pick the horizontal side with more background margin; fall back to upper corners
        right_margin = w - (cx + 0.5 * fw)
        left_margin = cx - 0.5 * fw
        if max(right_margin, left_margin) >= 0.45 * hside:
            hx = (cx + offset) if right_margin >= left_margin else (cx - offset)
            hy = cy
        else:
            hx = hside * 0.55 if cx > w * 0.5 else w - hside * 0.55
            hy = hside * 0.55
        hx = float(np.clip(hx, hside * 0.5, max(hside * 0.5, w - hside * 0.5)))
        hy = float(np.clip(hy, hside * 0.5, max(hside * 0.5, h - hside * 0.5)))
        sub_h = cv2.getRectSubPix(rgb[i], (hside, hside), (hx, hy))
        host_ring[i] = cv2.resize(
            sub_h, (64, 64),
            interpolation=cv2.INTER_AREA if hside > 64 else cv2.INTER_LINEAR,
        )
    return ctx, ctx_track, mouth, host_ring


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
        out = []
        for f in frames:
            bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
            enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1]
            out.append(cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        frames = np.stack(out)
    return frames


def sample(view, start, aug=None, ctx_boxes=None, virtual_fps=None,
           max_dur=4.0, return_boxes=False, yunet_path=None):
    frames, valid = decode_window(
        view.file, start, virtual_fps=virtual_fps, max_dur=max_dur,
    )
    if aug is not None:
        frames = _apply_video_aug(frames, aug)
    track, visible = track_native(frames, valid, yunet_path=yunet_path)
    h, w = frames.shape[1:3]
    if ctx_boxes is None:
        ctx_boxes = compute_dynamic_context_boxes(w, h, track, visible)
    context, ctx_track, mouth, host_ring = crop_context_mouth_and_host(frames, track, visible, ctx_boxes)

    labels = np.array([view.visual, -1.0], np.float32)
    event = np.full((2, FAST_FRAMES), -1.0, np.float32)
    bounds = np.zeros((2, FAST_FRAMES, 2), np.float32)
    # Patch-level spatial mask target: -1 = unannotated, [0..1] = supervised (genuine or SBV)
    patch_mask = np.full((CTX_FRAMES, 16, 16), -1.0, np.float32)
    if view.visual == 0:
        patch_mask.fill(0.0)

    times = (np.arange(FAST_FRAMES, dtype=np.float32) + 0.5) / FAST_HZ
    if view.periods is not None:
        if labels[0] == 0:
            event[0] = 0.0
        elif labels[0] > 0:
            event[0] = 0.0
            for a, b in view.periods:
                a, b = max(a - start, 0.0), min(b - start, 4.0)
                mask = (times >= a) & (times < b)
                if mask.any():
                    event[0, mask] = 1.0
                    bounds[0, mask] = np.stack([times[mask] - a, b - times[mask]], -1)
            labels[0] = float(event[0].max())

    corpus_id = np.int64(CORPUS_IDS.get(view.corpus, CORPUS_IDS["unknown"]))
    out = dict(
        context=context,
        track=ctx_track,
        mouth=mouth,
        host_ring=host_ring,
        visible=visible,
        valid=valid,
        labels=labels,
        event=event,
        bounds=bounds,
        patch_mask=patch_mask,
        corpus_id=corpus_id,
    )
    if return_boxes:
        return out, ctx_boxes
    return out


def _sample_video_aug(rng, flip):
    return (
        flip,
        rng.choice([1.0, 1.0, 0.85, 0.70, 0.55]),
        rng.choice([0, 0, 50, 65, 80]),
        rng.choice([1.0, 1.0, 0.90, 1.10]),
    )


def training_pair(group, seed, yunet_path=None):
    rng = random.Random(seed)
    a, b = group.views[0], group.views[1]
    length = min(duration(a.file), duration(b.file))
    max_start = max(0.0, length - 4.0)
    start = rng.random() * max_start
    if b.periods and rng.random() < 0.5:
        lo, hi = rng.choice(b.periods)
        start = min(max((lo + hi) / 2.0 - rng.uniform(0.5, 3.5), 0.0), max_start)

    flip = rng.random() < 0.5
    shared_v_aug = _sample_video_aug(rng, flip)
    vfps_shared = rng.choice([None, None, 14.0, 16.0, 18.0, 20.0])

    # Vary codec/scale/gamma/fps independently 40% of the time to prevent metadata shortcuts
    if rng.random() < 0.40:
        v_aug_a, v_aug_b = _sample_video_aug(rng, flip), _sample_video_aug(rng, flip)
        vfps_a = rng.choice([None, 14.0, 16.0, 18.0, 20.0])
        vfps_b = rng.choice([None, 14.0, 16.0, 18.0, 20.0])
    else:
        v_aug_a = v_aug_b = shared_v_aug
        vfps_a = vfps_b = vfps_shared

    win_dur = min(4.0, length)
    if win_dur > 2.2 and rng.random() < 0.35 and not b.periods:
        win_dur = rng.uniform(2.0, win_dur)

    x, ctx_boxes = sample(
        a, start, aug=v_aug_a, virtual_fps=vfps_a, max_dur=win_dur,
        return_boxes=True, yunet_path=yunet_path,
    )
    y = sample(
        b, start, aug=v_aug_b, ctx_boxes=ctx_boxes, virtual_fps=vfps_b,
        max_dur=win_dur, yunet_path=yunet_path,
    )
    return x, y


def windows(view, max_dur=None):
    dur = duration(view.file)
    if max_dur is not None:
        dur = min(dur, float(max_dur))
    end = max(0.0, dur - 4.0)
    return [*np.arange(0.0, end, 2.0).tolist(), end]

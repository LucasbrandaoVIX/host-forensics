"""HoST v6.5 visual-only data pipeline:
- True native-resolution cropping (up to 1920 px; fast <=512 px YuNet proxy projected back to native coords)
- 320x320 dynamic zoom-jittered context crops (20x20 = 400 DINOv3 patches)
- Strictly pixel-scale-matched 20 Hz ROIs: mouth (112x112), upper-face (64x64), and host-ring (64x64)
- Two-pass YuNet tracking (0.55 -> 0.35 fallback, step=4) with shot-cut guard
- All-corpora genuine event=0 supervision, LAV-DF visual-only upweighting (85% edit-centered windows),
  and LivePortrait calibration split reservation with strict source/driver disjointness.
"""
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
FAST_FRAMES = 80   # 4.0 s at 20 Hz (1:1 with 50 ms timeline bins)
CTX_FRAMES = 16    # 4.0 s at 4 Hz
CTX_SIZE = 320     # 20x20 = 400 DINOv3 patch tokens
PATCH_GRID = CTX_SIZE // 16
MOUTH_SIZE = 112
REF_SIZE = 64
CTX_IDX = np.round(np.linspace(0, FAST_FRAMES - 1, CTX_FRAMES)).astype(int)
MAX_DECODE_SIDE = 1920
TRACK_PROXY_SIDE = 512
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
    """Reserve compact source/driver neighborhoods per language into disjoint train/dev/cal splits."""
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

    held_dev, held_cal, linked = set(), set(), set()
    for language, edges in sorted(graph.items()):
        hosts = {s for s, d in edges}
        nodes = hosts | {d for s, d in edges}
        linked.update(nodes)
        if len(hosts) < 6:
            continue

        def _pick_block(avail_edges, target_hosts):
            selected = set()
            while len(selected & {s for s, _ in avail_edges}) < target_hosts:
                cands = [e for e in avail_edges if e[0] not in selected]
                if not cands:
                    break

                def cost(edge):
                    block = selected.union(edge)
                    internal = sum(s in block and d in block for s, d in avail_edges)
                    cuts = sum((s in block) != (d in block) for s, d in avail_edges)
                    return cuts / max(internal, 1), -internal, edge

                selected.update(min(cands, key=cost))
            return selected

        # Reserve ~15% hosts for dev and ~10% disjoint hosts for cal so LivePortrait enters calibration.
        target_dev = max(1, (len(hosts) + 6) // 7)
        sel_dev = _pick_block(edges, target_dev)
        held_dev.update(sel_dev)

        rem_edges = [(s, d) for s, d in edges if s not in sel_dev and d not in sel_dev]
        rem_hosts = {s for s, _ in rem_edges}
        if len(rem_hosts) >= 4:
            target_cal = max(1, (len(hosts) + 9) // 10)
            sel_cal = _pick_block(rem_edges, min(target_cal, max(1, len(rem_hosts) // 3)))
            held_cal.update(sel_cal)

    def fold(source):
        if source in linked:
            if source in held_dev:
                return "dev"
            if source in held_cal:
                return "cal"
            return "train"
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
    """Load strictly pair-disjoint FF++ c23 train (<720), dev (720..799), and cal (800..859)."""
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
    for stem, orig in sorted(origs.items()):
        if stem.isdigit() and 800 <= int(stem) < 860:
            out["cal"].append(
                Group("ffpp", f"ff/{stem}", [View(str(orig), 0, -1, corpus="ffpp")])
            )
    return out


def manifests(lav_root, lav_meta, ffpp_root=None, max_border_mae=MAX_BORDER_MAE, root=ROOT):
    """Build strictly source-disjoint visual-only train, dev, and 6-domain cal manifests."""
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
        add(part, "mozaic", name[8:19], [g[0, 0, "main"], g[1, 0, "main"]])

    for part, r in paired_folds(max_border_mae=max_border_mae, root=root):
        m = r["method"]
        real, fake = r["files"]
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
                add("cal", "lavdf", r["original"], [
                    View(str(real), 0, -1, (), r["duration"], corpus="lavdf"),
                ])
                continue
            lav_key = "lavdf_vis" if not r.get("modify_audio", False) else "lavdf_joint"
            add(part, lav_key, r["original"], [
                View(str(real), 0, -1, (), r["duration"], corpus="lavdf"),
                View(str(fake), 1, -1, intervals, r["duration"], corpus="lavdf"),
            ])

    if ffpp_root:
        ff_groups = _ffpp_strict_groups(ffpp_root)
        for part, gs in ff_groups.items():
            split[part]["ffpp"].extend(gs)

    req = ("mozaic", "liveportrait", "talklip", "lavdf_vis")
    if any(not split["train"][m] for m in req):
        raise ValueError(f"Missing required v6.5 visual training group among {req}")
    for part, sets in split.items():
        print(part, {m: len(gs) for m, gs in sets.items()}, flush=True)
    return split


def draw(sets, rng, local):
    """Balanced visual-only sampler upweighting short visual-only LAV-DF edits (67% vis / 33% joint)."""
    has_ffpp = bool(sets.get("ffpp"))
    has_lav_joint = bool(sets.get("lavdf_joint"))
    if local:
        if has_ffpp and has_lav_joint:
            methods = ("liveportrait", "ffpp", "lavdf_vis", "lavdf_joint", "talklip", "inswapper", "mozaic")
            weights = (20.0, 20.0, 16.0, 8.0, 14.0, 12.0, 10.0)
        elif has_ffpp:
            methods = ("liveportrait", "ffpp", "lavdf_vis", "talklip", "inswapper", "mozaic")
            weights = (20.0, 20.0, 24.0, 14.0, 12.0, 10.0)
        else:
            methods = ("liveportrait", "lavdf_vis", "talklip", "inswapper", "mozaic")
            weights = (28.0, 28.0, 18.0, 14.0, 12.0)
    else:
        if has_ffpp and has_lav_joint:
            methods = ("ffpp", "liveportrait", "lavdf_vis", "lavdf_joint", "talklip", "inswapper", "mozaic")
            weights = (26.0, 20.0, 15.0, 7.0, 12.0, 10.0, 10.0)
        elif has_ffpp:
            methods = ("ffpp", "liveportrait", "lavdf_vis", "talklip", "inswapper", "mozaic")
            weights = (26.0, 20.0, 22.0, 12.0, 10.0, 10.0)
        else:
            methods = ("liveportrait", "lavdf_vis", "talklip", "inswapper", "mozaic")
            weights = (28.0, 26.0, 16.0, 14.0, 16.0)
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


def _aspect_dims(w, h, max_side):
    scale = min(1.0, max_side / float(max(w, h)))
    nw = max(16, int(round(w * scale)) // 2 * 2)
    nh = max(16, int(round(h * scale)) // 2 * 2)
    return nw, nh


def decode_window_native(path, start, virtual_fps=None, max_dur=4.0, max_side=MAX_DECODE_SIDE):
    """Decode visual frames at native resolution (capped only at max_side=1920) onto a 20 Hz index grid.

    Returns unique decoded frames (`raw_frames`) plus the 80-slot `index` and `valid` mask, avoiding
    allocating a giant stacked 80x1080p array before ROI cropping.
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
        if start > 1.0:
            c.seek(int((start + origin) * 1e6), backward=True)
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
    h, w = raw_frames[0].shape[:2]
    return raw_frames, index, valid, (h, w)


def _get_detectors(w, h, yunet_path=None):
    model_path = str(yunet_path or (ROOT / "yunet.onnx"))
    if not hasattr(LOCAL, "det_hi") or getattr(LOCAL, "det_path", None) != model_path:
        LOCAL.det_hi = cv2.FaceDetectorYN.create(model_path, "", (w, h), 0.55)
        LOCAL.det_lo = cv2.FaceDetectorYN.create(model_path, "", (w, h), 0.35)
        LOCAL.det_size = (w, h)
        LOCAL.det_path = model_path
    elif LOCAL.det_size != (w, h):
        LOCAL.det_hi.setInputSize((w, h))
        LOCAL.det_lo.setInputSize((w, h))
        LOCAL.det_size = (w, h)
    return LOCAL.det_hi, LOCAL.det_lo


def track_native(raw_frames, index, valid, frame_hw, yunet_path=None):
    """Run two-pass YuNet (0.55 -> 0.35 fallback, step=4) on a fast <=512 proxy and project to native coords."""
    h, w = frame_hw
    t_len = len(index)
    pw, ph = _aspect_dims(w, h, max_side=TRACK_PROXY_SIDE)
    sx, sy = float(w) / float(pw), float(h) / float(ph)
    det_hi, det_lo = _get_detectors(pw, ph, yunet_path=yunet_path)

    points, last = [], None
    step = 4  # every 0.20 s at 20 Hz
    for i in range(0, t_len, step):
        if not valid[i]:
            continue
        frame = raw_frames[index[i]]
        if pw != w or ph != h:
            proxy = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            proxy = frame
        bgr = cv2.cvtColor(proxy, cv2.COLOR_RGB2BGR)
        faces = det_hi.detect(bgr)[1]
        if faces is None:
            faces = det_lo.detect(bgr)[1]
        if faces is None:
            continue

        # Convert face detections back to native (w, h) coordinates immediately
        nat_faces = []
        for f in faces:
            cx = (float(f[0]) + 0.5 * float(f[2])) * sx
            cy = (float(f[1]) + 0.5 * float(f[3])) * sy
            fw = float(f[2]) * sx
            fh = float(f[3]) * sy
            mx = 0.5 * (float(f[10]) + float(f[12])) * sx
            my = 0.5 * (float(f[11]) + float(f[13])) * sy
            score = float(f[-1])
            nat_faces.append((cx, cy, fw, fh, mx, my, score))

        if last is None:
            chosen = max(nat_faces, key=lambda x: x[2] * x[3] * x[6])
        else:
            chosen = min(nat_faces, key=lambda x: np.hypot(x[0] - last[0], x[1] - last[1]))
            if np.hypot(chosen[0] - last[0], chosen[1] - last[1]) > 0.40 * max(w, h):
                chosen = max(nat_faces, key=lambda x: x[2] * x[3] * x[6])
        last = (chosen[0], chosen[1])
        points.append([i, chosen[0], chosen[1], chosen[2], chosen[3], chosen[4], chosen[5]])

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


def compute_dynamic_context_boxes(w, h, track, ok, zoom=2.15):
    """Return per-context-frame normalized square crop boxes (16, 4) [x0, y0, sw, sh]."""
    side_px = float(min(w, h))
    ctx_tr = track[CTX_IDX].astype(np.float64)
    ctx_ok = ok[CTX_IDX]

    if not ctx_ok.any():
        x0 = (w - side_px) / 2.0
        y0 = (h - side_px) / 2.0
        box = np.array([x0 / w, y0 / h, side_px / w, side_px / h], dtype=np.float32)
        return np.tile(box, (CTX_FRAMES, 1))

    med_span = float(np.median(np.maximum(ctx_tr[ctx_ok, 2], ctx_tr[ctx_ok, 3])))
    target_side = float(np.clip(float(zoom) * med_span, 0.22 * side_px, side_px))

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


def crop_native_rois(raw_frames, index, valid, frame_hw, track, ok, ctx_boxes):
    """Crop native-resolution 320x320 context plus strictly pixel-scale-matched 20 Hz ROIs:
    - mouth (112x112, 0.75 * fspan)
    - upper_face (64x64, exact same native px/output-px ratio as mouth!)
    - host_ring (64x64, exact same native px/output-px ratio as mouth!)
    """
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

    for i in np.flatnonzero(ok):
        frame = raw_frames[index[i]]
        cx, cy, fw, fh, mx, my = [float(v) for v in track[i]]
        fspan = max(fw, fh, 24.0)
        mside = min(min_wh, max(24, int(round(0.75 * fspan))))
        # Exact 1:1 native pixel-density match: ref_side / 64 == mside / 112
        ref_side = min(min_wh, max(16, int(round(mside * float(REF_SIZE) / float(MOUTH_SIZE)))))

        sub_m = cv2.getRectSubPix(frame, (mside, mside), (mx, my))
        mouth[i] = cv2.resize(
            sub_m, (MOUTH_SIZE, MOUTH_SIZE),
            interpolation=cv2.INTER_AREA if mside > MOUTH_SIZE else cv2.INTER_LINEAR,
        )

        # Upper-face reference (forehead/eyes/upper cheeks, untouched during lip-sync)
        ux = float(np.clip(cx, ref_side * 0.5, max(ref_side * 0.5, w - ref_side * 0.5)))
        uy = float(np.clip(cy - 0.18 * fh, ref_side * 0.5, max(ref_side * 0.5, h - ref_side * 0.5)))
        sub_u = cv2.getRectSubPix(frame, (ref_side, ref_side), (ux, uy))
        upper_face[i] = cv2.resize(
            sub_u, (REF_SIZE, REF_SIZE),
            interpolation=cv2.INTER_AREA if ref_side > REF_SIZE else cv2.INTER_LINEAR,
        )

        # Outside-face host-ring reference (same frame, exact same native pixel scale)
        offset = 0.95 * fspan
        right_margin = w - (cx + 0.5 * fw)
        left_margin = cx - 0.5 * fw
        if max(right_margin, left_margin) >= 0.45 * ref_side:
            hx = (cx + offset) if right_margin >= left_margin else (cx - offset)
            hy = cy
        else:
            hx = ref_side * 0.55 if cx > w * 0.5 else w - ref_side * 0.55
            hy = ref_side * 0.55
        hx = float(np.clip(hx, ref_side * 0.5, max(ref_side * 0.5, w - ref_side * 0.5)))
        hy = float(np.clip(hy, ref_side * 0.5, max(ref_side * 0.5, h - ref_side * 0.5)))
        sub_h = cv2.getRectSubPix(frame, (ref_side, ref_side), (hx, hy))
        host_ring[i] = cv2.resize(
            sub_h, (REF_SIZE, REF_SIZE),
            interpolation=cv2.INTER_AREA if ref_side > REF_SIZE else cv2.INTER_LINEAR,
        )

    return ctx, ctx_track, mouth, upper_face, host_ring


def _jpeg_compress_seq(seq, quality, valid_mask=None):
    out = seq.copy()
    idxs = range(len(seq)) if valid_mask is None else np.flatnonzero(valid_mask)
    for i in idxs:
        bgr = cv2.cvtColor(seq[i], cv2.COLOR_RGB2BGR)
        enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1]
        out[i] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def _apply_roi_aug(context, ctx_track, mouth, upper_face, host_ring, valid, visible, aug):
    """Fast ROI-level flip, scale, gamma, and real JPEG augmentation (50x faster than 1080p CPU aug)."""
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


def sample(view, start, aug=None, ctx_boxes=None, virtual_fps=None,
           max_dur=4.0, zoom=2.15, return_boxes=False, yunet_path=None):
    raw_frames, index, valid, frame_hw = decode_window_native(
        view.file, start, virtual_fps=virtual_fps, max_dur=max_dur,
    )
    track, visible = track_native(raw_frames, index, valid, frame_hw, yunet_path=yunet_path)
    h, w = frame_hw
    if ctx_boxes is None:
        ctx_boxes = compute_dynamic_context_boxes(w, h, track, visible, zoom=zoom)
    context, ctx_track, mouth, upper_face, host_ring = crop_native_rois(
        raw_frames, index, valid, frame_hw, track, visible, ctx_boxes,
    )
    del raw_frames

    if aug is not None:
        context, ctx_track, mouth, upper_face, host_ring = _apply_roi_aug(
            context, ctx_track, mouth, upper_face, host_ring, valid, visible, aug,
        )

    labels = np.array([view.visual, -1.0], np.float32)
    event = np.full((2, FAST_FRAMES), -1.0, np.float32)
    bounds = np.zeros((2, FAST_FRAMES, 2), np.float32)
    has_local_bounds = np.float32(0.0)
    patch_mask = np.full((CTX_FRAMES, PATCH_GRID, PATCH_GRID), -1.0, np.float32)

    # CRITICAL v6.5 FIX: supervise ALL genuine clips across all 6 corpora with event=0 & patch_mask=0
    if view.visual == 0:
        event[0] = 0.0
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
                    has_local_bounds = np.float32(1.0)
            labels[0] = float(event[0].max())
            if labels[0] == 0.0:
                patch_mask.fill(0.0)

    corpus_id = np.int64(CORPUS_IDS.get(view.corpus, CORPUS_IDS["unknown"]))
    out = dict(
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
        patch_mask=patch_mask,
        corpus_id=corpus_id,
    )
    if return_boxes:
        return out, ctx_boxes
    return out


def _sample_video_aug(rng, flip):
    return (
        flip,
        rng.choice([1.0, 1.0, 1.0, 0.85, 0.70, 0.55]),
        rng.choice([0, 0, 0, 30, 45, 65, 80]),
        rng.choice([1.0, 1.0, 0.85, 1.15]),
    )


def training_pair(group, seed, yunet_path=None):
    rng = random.Random(seed)
    a, b = group.views[0], group.views[1]
    length = min(duration(a.file), duration(b.file))
    max_start = max(0.0, length - 4.0)
    start = rng.random() * max_start
    # 85% edit-centered sampling on timed corpora (up from 50% in v6) so short <0.35s edits aren't wasted
    if b.periods and rng.random() < 0.85:
        lo, hi = rng.choice(b.periods)
        start = min(max((lo + hi) / 2.0 - rng.uniform(0.4, 3.6), 0.0), max_start)

    flip = rng.random() < 0.5
    zoom = rng.uniform(1.50, 2.55)
    shared_v_aug = _sample_video_aug(rng, flip)
    vfps_shared = rng.choice([None, None, 12.0, 14.0, 16.0, 18.0, 20.0])

    # Vary codec/scale/gamma/fps independently 35% of the time to prevent metadata shortcuts
    if rng.random() < 0.35:
        v_aug_a, v_aug_b = _sample_video_aug(rng, flip), _sample_video_aug(rng, flip)
        vfps_a = rng.choice([None, 12.0, 14.0, 16.0, 18.0, 20.0])
        vfps_b = rng.choice([None, 12.0, 14.0, 16.0, 18.0, 20.0])
    else:
        v_aug_a = v_aug_b = shared_v_aug
        vfps_a = vfps_b = vfps_shared

    win_dur = min(4.0, length)
    if win_dur > 2.2 and rng.random() < 0.30 and not b.periods:
        win_dur = rng.uniform(2.0, win_dur)

    x, ctx_boxes = sample(
        a, start, aug=v_aug_a, virtual_fps=vfps_a, max_dur=win_dur,
        zoom=zoom, return_boxes=True, yunet_path=yunet_path,
    )
    y = sample(
        b, start, aug=v_aug_b, ctx_boxes=ctx_boxes, virtual_fps=vfps_b,
        max_dur=win_dur, zoom=zoom, yunet_path=yunet_path,
    )
    return x, y


def windows(view, max_dur=None):
    dur = duration(view.file)
    if max_dur is not None:
        dur = min(dur, float(max_dur))
    end = max(0.0, dur - 4.0)
    return [*np.arange(0.0, end, 2.0).tolist(), end]

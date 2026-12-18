"""HoST v7o (OmniHost) visual-only data pipeline:
- Zero face-detector lock-in: native 12 Hz (48 frames / 4.0 s) aspect-preserving Global view
  plus motion-guided 1:1 Native Resolution tiles (zero downscaling on HD footage).
- Visually-audited multi-corpus manifests combining:
  * Face manipulations: FF++ c23 (<720), MAVOS-DD InSwapper (1080p), MAVOS-DD LivePortrait (HD), LAV-DF (localized)
  * General scene/object manipulations with exact pixel masks: ANAKIN (inpainting, splicing, swap; URL-disjoint)
  * Expanded genuine real-video host pool: ANAKIN trimmed, HDTF (84 unique speakers), VFHQ reals (no TalkLip fakes)
  * Strict removal of TalkLip fakes (24 vs 25 fps drift) and MOZAIC fakes (224x224 redundancy)
- Automatic pair geometry harmonization (resizes aspect-matched resolution gaps like LivePortrait 1080p->720p,
  and center-crops aspect-mismatched width crops like FF++ Face2Face/NeuralTextures) to prevent metadata shortcuts.
"""
from collections import defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

cv2.setNumThreads(1)

ROOT = Path("data/v5")
EXT_ROOT = Path("data/v7o_ext")

FPS = 12
T_FRAMES = 48         # 4.0 s at 12 Hz (83.3 ms / bin)
CLIP_DUR = 4.0
IMG_SIZE = 320        # 20x20 = 400 DINOv3-L/16 patch tokens
PATCH_SIZE = 16
PATCH_GRID = IMG_SIZE // PATCH_SIZE
MAX_DECODE_SIDE = 1920
NATIVE_TILE_THRESHOLD = 448
MAX_INTERVALS = 8
MAX_BORDER_MAE = 10.0

FFPP_TRAIN_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
ANAKIN_VIS_TYPES = ("inpainting", "splicing", "swap")

CORPUS_IDS = {
    "ffpp": 0,
    "inswapper": 1,
    "liveportrait": 2,
    "lavdf": 3,
    "anakin": 4,
    "hdtf": 5,
    "vfhq": 6,
    "unknown": 7,
}


_SPLIT_SALT = "v7/"  # Frozen split salt for seed-17 manifest & ANAKIN holdout compatibility


def bucket(s: str) -> int:
    return int(hashlib.sha256((_SPLIT_SALT + s).encode()).hexdigest(), 16) % 100


@dataclass(frozen=True)
class View:
    file: str
    visual: int
    periods: tuple | None = None
    duration: float = 0.0
    corpus: str = "unknown"
    mask_zip: str | None = None


@dataclass
class Group:
    method: str
    source: str
    views: list[View]


def _paired_folds(max_border_mae=MAX_BORDER_MAE, root=ROOT):
    """Source/driver-disjoint splits for MAVOS-DD (inswapper, liveportrait) and genuine VFHQ."""
    root = Path(root)
    rows = [
        r for r in json.loads((root / "paired/pairs.json").read_text())
        if float(r.get("border_mae", 0.0)) <= max_border_mae
    ]
    table = pa.ipc.open_stream(str(root / "data-00000-of-00001.arrow")).read_all()
    paths = {
        hashlib.sha256(p.encode()).hexdigest(): Path(p).stem
        for p in table["video_path"].to_pylist()
        if "/liveportrait/" in p
    }
    clips = pq.read_table(
        root / "metadata_table.parquet",
        columns=["source_clip", "target_face_clip", "target_voice_clip"],
    )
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
    for _language, edges in sorted(graph.items()):
        hosts = {s for s, _ in edges}
        nodes = hosts | {d for _, d in edges}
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
                Group(
                    "ffpp",
                    f"ff/{parts[0]}",
                    [View(str(orig), 0, corpus="ffpp"), View(str(p), 1, corpus="ffpp")],
                )
            )
    for stem, orig in sorted(origs.items()):
        if stem.isdigit() and 800 <= int(stem) < 860:
            out["cal"].append(Group("ffpp", f"ff/{stem}", [View(str(orig), 0, corpus="ffpp")]))
    return out


def _anakin_groups(anakin_root):
    """Load URL-disjoint ANAKIN general manipulations (inpainting, splicing, swap) and genuine trimmed hosts."""
    root = Path(anakin_root).expanduser()
    meta_p = root / "metadata.csv"
    out = {"train": [], "dev": [], "cal": [], "holdout": []}
    reals_out = {"train": [], "dev": [], "cal": []}
    if not meta_p.is_file():
        return out, reals_out

    rows = list(csv.DictReader(meta_p.open("r", encoding="utf-8", errors="ignore")))
    seen_real_urls = set()
    for r in rows:
        vid = r["video-id"].strip()
        url = (r.get("url") or vid).strip().rstrip("/")
        mtype = (r.get("manipulation-type") or "").strip()
        rp = root / "trimmed" / f"{vid}.mp4"
        if not rp.is_file():
            continue

        b = bucket(f"anakin/{url}")
        part = "train" if b < 80 else "dev" if b < 88 else "cal" if b < 92 else "holdout"
        src_key = f"anakin/{url}"

        if mtype in ANAKIN_VIS_TYPES:
            ep = root / "edited" / f"{vid}.mp4"
            mp = root / "masks" / f"{vid}.zip"
            if ep.is_file():
                mask_str = str(mp) if mp.is_file() else None
                if part == "cal":
                    reals_out["cal"].append(Group("anakin_real", src_key, [View(str(rp), 0, corpus="anakin")]))
                else:
                    out[part].append(
                        Group(
                            "anakin",
                            src_key,
                            [
                                View(str(rp), 0, corpus="anakin"),
                                View(str(ep), 1, corpus="anakin", mask_zip=mask_str),
                            ],
                        )
                    )
        else:
            # Non-visual rows (audio/frame-level): use ONLY their untouched trimmed real clip as genuine host
            if url not in seen_real_urls and part != "holdout":
                seen_real_urls.add(url)
                reals_out[part].append(Group("anakin_real", src_key, [View(str(rp), 0, corpus="anakin")]))
    return out, reals_out


def _hdtf_groups(hdtf_root):
    """Load unique-speaker genuine HDTF 1080p videos (split 80% train / 20% cal by speaker)."""
    root = Path(hdtf_root).expanduser()
    out = {"train": [], "cal": []}
    if not root.is_dir():
        return out
    for p in sorted(root.iterdir()):
        if p.suffix not in (".mp4", ".mkv") or not p.is_file():
            continue
        spk = re.sub(r"\d+$", "", p.stem)
        part = "cal" if bucket(f"hdtf/{spk}") < 18 else "train"
        out[part].append(Group("hdtf_real", f"hdtf/{spk}", [View(str(p), 0, corpus="hdtf")]))
    return out


def manifests(
    lav_root,
    lav_meta,
    ffpp_root,
    data_root=ROOT,
    ext_root=EXT_ROOT,
    max_border_mae=MAX_BORDER_MAE,
):
    """Build strictly source-disjoint v7o manifests (zero TalkLip fakes, zero MOZAIC fakes)."""
    data_root = Path(data_root)
    ext_root = Path(ext_root) if ext_root else None
    split = {k: defaultdict(list) for k in ("train", "dev", "cal", "holdout")}

    def add(part, method, source, views):
        split[part][method].append(Group(method, source, views))

    # 1. MAVOS-DD (inswapper + liveportrait) & genuine VFHQ reals (NO TalkLip fakes!)
    for part, r in _paired_folds(max_border_mae=max_border_mae, root=data_root):
        m = r["method"]
        real, fake = r["files"]
        if data_root != ROOT:
            real = str(data_root / "paired" / Path(real).name)
            fake = str(data_root / "paired" / Path(fake).name)
        if m == "talklip":
            # Keep strictly untouched genuine VFHQ videos as clean HD hosts & cal controls
            if part in ("train", "cal"):
                add(part, "vfhq_real", f"vfhq/{r['source']}", [View(real, 0, corpus="vfhq")])
            continue
        add(part, m, f"{m}/{r['source']}", [View(real, 0, corpus=m), View(fake, 1, corpus=m)])

    # 2. LAV-DF visual edits (exact timestamps)
    for r in json.loads(Path(lav_meta).expanduser().read_text()):
        if r["split"] not in ("train", "dev") or not r["original"] or not r["modify_video"]:
            continue
        real, fake = Path(lav_root) / r["original"], Path(lav_root) / r["file"]
        intervals = tuple(tuple(x) for x in r["fake_periods"])
        if intervals and real.is_file() and fake.is_file():
            part = r["split"]
            if part == "dev" and bucket(f"lav/{r['original']}") >= 70:
                add("cal", "lavdf", f"lav/{r['original']}", [View(str(real), 0, (), r["duration"], corpus="lavdf")])
                continue
            lav_key = "lavdf_vis" if not r.get("modify_audio", False) else "lavdf_joint"
            add(
                part,
                lav_key,
                f"lav/{r['original']}",
                [
                    View(str(real), 0, (), r["duration"], corpus="lavdf"),
                    View(str(fake), 1, intervals, r["duration"], corpus="lavdf"),
                ],
            )

    # 3. FF++ c23 (<720 train, 720-799 dev, 800-859 cal)
    if ffpp_root:
        for part, gs in _ffpp_strict_groups(ffpp_root).items():
            split[part]["ffpp"].extend(gs)

    # 4. External visually-audited general & real cohorts (ANAKIN + HDTF)
    if ext_root and ext_root.is_dir():
        anakin_pairs, anakin_reals = _anakin_groups(ext_root / "anakin")
        for part, gs in anakin_pairs.items():
            split[part]["anakin"].extend(gs)
        for part, gs in anakin_reals.items():
            split[part]["anakin_real"].extend(gs)

        for part, gs in _hdtf_groups(ext_root / "hdtf").items():
            split[part]["hdtf_real"].extend(gs)

    req = ("ffpp", "inswapper", "liveportrait", "lavdf_vis")
    if any(not split["train"][m] for m in req):
        raise ValueError(f"Missing required v7o training cohort among {req}")

    for part, sets in split.items():
        if sets:
            print(f"[v7o manifests] {part}:", {m: len(gs) for m, gs in sorted(sets.items())}, flush=True)
    return split


def by_source(sets):
    out = {}
    for m, groups in sets.items():
        sources = defaultdict(list)
        for g in groups:
            sources[g.source].append(g)
        out[m] = list(sources.values())
    return out


def draw(sets, rng, phase2=False):
    """Balanced visual sampler covering swaps, reenactment, localized edits, general ANAKIN, and genuine HD hosts."""
    base_weights = {
        "ffpp": 22.0 if not phase2 else 18.0,
        "inswapper": 20.0 if not phase2 else 16.0,
        "liveportrait": 16.0 if not phase2 else 16.0,
        "lavdf_vis": 12.0 if not phase2 else 18.0,
        "lavdf_joint": 5.0 if not phase2 else 6.0,
        "anakin": 13.0 if not phase2 else 13.0,
        # Genuine-only HD host cohorts -> paired with Omni-SBV or kept as clean genuine pairs
        "anakin_real": 5.0,
        "hdtf_real": 4.0,
        "vfhq_real": 3.0,
    }
    methods = [m for m in base_weights if sets.get(m)]
    weights = [base_weights[m] for m in methods]
    m = rng.choices(methods, weights)[0]
    return rng.choice(rng.choice(sets[m]))


@lru_cache(65536)
def duration(path: str) -> float:
    with av.open(path) as c:
        v = c.streams.video[0]
        return float(v.duration * v.time_base) if v.duration else float(c.duration or 0) / 1e6


def _aspect_dims(w: int, h: int, max_side: int) -> tuple[int, int]:
    scale = min(1.0, max_side / float(max(w, h)))
    nw = max(16, int(round(w * scale)) // 2 * 2)
    nh = max(16, int(round(h * scale)) // 2 * 2)
    return nw, nh


def decode_window_12hz(path: str, start: float, max_dur: float = CLIP_DUR, virtual_fps: float | None = None):
    """Decode frames at native resolution (<=1920px) mapped onto a 12 Hz (48-slot) grid.

    Returns:
      raw_frames: list of unique RGB uint8 arrays (native HxWx3)
      raw_frame_nums: list of 0-based source video frame indices (for ANAKIN PNG mask lookup)
      index: (48,) int index into raw_frames
      valid_t: (48,) bool slot validity
      frame_hw: (H, W)
    """
    max_dur = float(min(CLIP_DUR, max(0.5, max_dur)))
    raw_frames, timestamps, raw_fnums = [], [], []
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        nw = v.codec_context.width or 256
        nh = v.codec_context.height or 256
        dw, dh = _aspect_dims(nw, nh, MAX_DECODE_SIDE)
        need_resize = (dw != nw or dh != nh)
        origin = float((v.start_time or 0) * v.time_base)
        avg_fps = float(v.average_rate) if v.average_rate else 25.0
        if start > 1.0:
            c.seek(int((start + origin) * 1e6), backward=True)
        for f in c.decode(v):
            if f.time is None:
                continue
            t_abs = f.time - origin
            t = t_abs - start
            if t > max_dur + 0.30:
                break
            if -0.10 <= t < max_dur + 0.10 and (not timestamps or t - timestamps[-1] > 0.032):
                arr = (
                    f.reformat(width=dw, height=dh, format="rgb24").to_ndarray()
                    if need_resize
                    else f.to_ndarray(format="rgb24")
                )
                raw_frames.append(arr)
                timestamps.append(t)
                raw_fnums.append(max(0, int(round(t_abs * avg_fps))))
    if not raw_frames:
        raise ValueError(f"No frames decoded from {path}")

    ts = np.asarray(timestamps, dtype=np.float64)
    if virtual_fps is not None and len(ts) > 4:
        vgrid = np.arange(0.0, max_dur + 0.08, 1.0 / virtual_fps)
        keep = np.unique(np.abs(ts[:, None] - vgrid).argmin(axis=0))
        ts = ts[keep]
        raw_frames = [raw_frames[i] for i in keep]
        raw_fnums = [raw_fnums[i] for i in keep]

    grid = (np.arange(T_FRAMES, dtype=np.float64) + 0.5) / FPS
    index = np.abs(ts[:, None] - grid).argmin(axis=0)
    in_span = (grid >= ts[0] - 0.045) & (grid <= min(ts[-1] + 0.045, max_dur + 0.02))
    valid_t = in_span & (np.abs(ts[index] - grid) <= 0.11)
    h, w = raw_frames[0].shape[:2]
    return raw_frames, raw_fnums, index, valid_t, (h, w)


def harmonize_pair_geometry(frames_a, hw_a, frames_b, hw_b):
    """Eliminate resolution/crop metadata shortcuts between paired Real and Fake clips.

    - Same aspect ratio (within 3%) but different resolution (e.g. LivePortrait 1080p vs 720p, ANAKIN 720p vs 1080p):
      downscale the larger stream to match the smaller stream's exact (H, W).
    - Different aspect ratio (e.g. FF++ Face2Face/NeuralTextures width-cropped 854->832 or 600->576):
      center-crop both streams to (min(H), min(W)).
    """
    if hw_a == hw_b:
        return frames_a, frames_b, hw_a
    ha, wa = hw_a
    hb, wb = hw_b
    ar_a = wa / max(float(ha), 1.0)
    ar_b = wb / max(float(hb), 1.0)
    if abs(ar_a - ar_b) / max(ar_a, ar_b) <= 0.03:
        th, tw = (ha, wa) if (ha * wa <= hb * wb) else (hb, wb)
        if (ha, wa) != (th, tw):
            frames_a = [cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) for f in frames_a]
        if (hb, wb) != (th, tw):
            frames_b = [cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) for f in frames_b]
        return frames_a, frames_b, (th, tw)

    th, tw = min(ha, hb), min(wa, wb)

    def _ccrop(seq, h, w):
        y0, x0 = (h - th) // 2, (w - tw) // 2
        return [f[y0:y0 + th, x0:x0 + tw] for f in seq]

    return _ccrop(frames_a, ha, wa), _ccrop(frames_b, hb, wb), (th, tw)


def compute_motion_native_box(raw_frames, index, valid_t, frame_hw, tile_size=IMG_SIZE):
    """Find a 1:1 native-resolution square tile [x0, y0, side, side] centered on peak temporal motion.

    Works on ANY subject (faces, mouths, multiple people, moving objects) with zero face-detector lock-in.
    """
    h, w = frame_hw
    side = min(tile_size, h, w)
    valid_slots = np.flatnonzero(valid_t)
    if len(valid_slots) < 2 or (h <= tile_size and w <= tile_size):
        return (w - side) // 2, (h - side) // 2, side

    # Sample up to 16 evenly spaced valid frames at a tiny <=96px proxy for ultra-fast motion localization
    pick = valid_slots[np.linspace(0, len(valid_slots) - 1, min(16, len(valid_slots))).round().astype(int)]
    scale = min(1.0, 96.0 / float(max(h, w)))
    pw, ph = max(12, int(round(w * scale))), max(12, int(round(h * scale)))

    grays = []
    for s in pick:
        f = raw_frames[index[s]]
        sm = cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
        grays.append(g)

    diffs = [np.abs(grays[i] - grays[i - 1]) for i in range(1, len(grays))]
    # Use 85th percentile across time so even a brief 0.4 s edit stands out over static background
    motion = np.percentile(np.stack(diffs, axis=0), 85, axis=0)
    # Smooth with a window roughly half the tile footprint in proxy coords
    kw = max(3, int(round(side * scale * 0.6)) | 1)
    kh = max(3, int(round(side * scale * 0.6)) | 1)
    energy = cv2.GaussianBlur(motion, (kw, kh), 0)

    # Mild center tie-breaker for nearly static scenes
    yy, xx = np.mgrid[0:ph, 0:pw]
    center_prior = np.exp(-0.5 * (((xx - pw * 0.5) / max(pw * 0.35, 1.0)) ** 2 +
                                  ((yy - ph * 0.5) / max(ph * 0.35, 1.0)) ** 2))
    score_map = energy + 0.15 * (float(energy.max()) + 1.0) * center_prior
    py, px = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
    cx = (px + 0.5) * (w / float(pw))
    cy = (py + 0.5) * (h / float(ph))
    x0 = int(round(np.clip(cx - side * 0.5, 0, max(0, w - side))))
    y0 = int(round(np.clip(cy - side * 0.5, 0, max(0, h - side))))
    return x0, y0, side


def render_global_view(raw_frames, index, valid_t, frame_hw, out_size=IMG_SIZE):
    """Aspect-preserving letterbox resize of the full frame into (T, out_size, out_size, 3)."""
    h, w = frame_hw
    scale = out_size / float(max(h, w))
    nw = max(1, min(out_size, int(round(w * scale))))
    nh = max(1, min(out_size, int(round(h * scale))))
    x0 = (out_size - nw) // 2
    y0 = (out_size - nh) // 2
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    out = np.zeros((T_FRAMES, out_size, out_size, 3), dtype=np.uint8)
    cache = {}
    for t in np.flatnonzero(valid_t):
        fi = int(index[t])
        if fi not in cache:
            canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
            canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(raw_frames[fi], (nw, nh), interpolation=interp)
            cache[fi] = canvas
        out[t] = cache[fi]

    # Spatial patch validity mask (True where >= 25% of a 16x16 patch contains real image pixels)
    pix_valid = np.zeros((out_size, out_size), dtype=np.float32)
    pix_valid[y0:y0 + nh, x0:x0 + nw] = 1.0
    g = out_size // PATCH_SIZE
    valid_sp = pix_valid.reshape(g, PATCH_SIZE, g, PATCH_SIZE).mean(axis=(1, 3)) >= 0.25
    crop_box = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    meta = dict(mode="global", x0=x0, y0=y0, nw=nw, nh=nh, h=h, w=w)
    return out, valid_sp, crop_box, meta


def render_native_tile(raw_frames, index, valid_t, frame_hw, box, out_size=IMG_SIZE):
    """Cut a 1:1 native-resolution tile (ZERO resize when side == out_size!) from native frames."""
    h, w = frame_hw
    x0, y0, side = box
    x0 = max(0, min(int(x0), max(0, w - side)))
    y0 = max(0, min(int(y0), max(0, h - side)))
    out = np.zeros((T_FRAMES, out_size, out_size, 3), dtype=np.uint8)
    need_resize = side != out_size
    cache = {}
    for t in np.flatnonzero(valid_t):
        fi = int(index[t])
        if fi not in cache:
            patch = raw_frames[fi][y0:y0 + side, x0:x0 + side]
            if need_resize:
                patch = cv2.resize(
                    patch,
                    (out_size, out_size),
                    interpolation=cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR,
                )
            cache[fi] = patch
        out[t] = cache[fi]

    g = out_size // PATCH_SIZE
    valid_sp = np.ones((g, g), dtype=bool)
    crop_box = np.array([x0 / float(w), y0 / float(h), side / float(w), side / float(h)], dtype=np.float32)
    meta = dict(mode="native", x0=x0, y0=y0, side=side, h=h, w=w)
    return out, valid_sp, crop_box, meta


def _load_anakin_patch_mask(mask_zip, raw_fnums, index, valid_t, view_meta, out_size=IMG_SIZE):
    """Load exact frame-level binary PNG masks from ANAKIN zip and align to Global or Native view."""
    g = out_size // PATCH_SIZE
    patch_mask = np.full((T_FRAMES, g, g), -1.0, dtype=np.float32)
    if not mask_zip or not Path(mask_zip).is_file():
        return patch_mask, False

    try:
        with zipfile.ZipFile(mask_zip) as zf:
            avail = {}
            for name in zf.namelist():
                if name.endswith(".png"):
                    stem = Path(name).stem
                    if stem.isdigit():
                        avail[int(stem)] = name
            if not avail:
                return patch_mask, False
            avail_keys = np.array(sorted(avail.keys()), dtype=np.int64)
            h, w = view_meta["h"], view_meta["w"]
            cache = {}

            for t in np.flatnonzero(valid_t):
                fnum = raw_fnums[int(index[t])]
                # Nearest available mask frame within 2 frames
                pos = int(np.argmin(np.abs(avail_keys - fnum)))
                k = int(avail_keys[pos])
                if abs(k - fnum) > 2:
                    patch_mask[t] = 0.0
                    continue
                if k not in cache:
                    raw = cv2.imdecode(np.frombuffer(zf.read(avail[k]), np.uint8), cv2.IMREAD_GRAYSCALE)
                    if raw is None:
                        cache[k] = np.zeros((g, g), dtype=np.float32)
                    else:
                        if raw.shape[:2] != (h, w):
                            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
                        if view_meta["mode"] == "global":
                            canvas = np.zeros((out_size, out_size), dtype=np.float32)
                            m_rs = cv2.resize(
                                (raw > 127).astype(np.float32),
                                (view_meta["nw"], view_meta["nh"]),
                                interpolation=cv2.INTER_AREA,
                            )
                            canvas[view_meta["y0"]:view_meta["y0"] + view_meta["nh"],
                                   view_meta["x0"]:view_meta["x0"] + view_meta["nw"]] = m_rs
                        else:
                            x0, y0, side = view_meta["x0"], view_meta["y0"], view_meta["side"]
                            sub = (raw[y0:y0 + side, x0:x0 + side] > 127).astype(np.float32)
                            canvas = (
                                cv2.resize(sub, (out_size, out_size), interpolation=cv2.INTER_AREA)
                                if side != out_size
                                else sub
                            )
                        pooled = canvas.reshape(g, PATCH_SIZE, g, PATCH_SIZE).mean(axis=(1, 3))
                        cache[k] = (pooled > 0.08).astype(np.float32)
                patch_mask[t] = cache[k]
            return patch_mask, True
    except Exception:
        return patch_mask, False


def _extract_intervals_from_event(event_bin: np.ndarray) -> list[tuple[float, float]]:
    """Convert binary 12 Hz event vector into contiguous [start_s, end_s] spans."""
    intervals = []
    in_seg = False
    start_i = 0
    for i, val in enumerate(event_bin):
        if val > 0.5 and not in_seg:
            in_seg = True
            start_i = i
        elif val <= 0.5 and in_seg:
            intervals.append((start_i / float(FPS), i / float(FPS)))
            in_seg = False
    if in_seg:
        intervals.append((start_i / float(FPS), len(event_bin) / float(FPS)))
    return intervals


def _apply_roi_aug(frames, patch_mask, valid_t, aug):
    """Fast view-level flip, scale, gamma, and real JPEG augmentation."""
    flip, factor, quality, gamma = aug
    if flip:
        frames = np.ascontiguousarray(frames[:, :, ::-1])
        patch_mask = np.ascontiguousarray(patch_mask[:, :, ::-1])
    if factor != 1.0:
        out = frames.copy()
        h, w = frames.shape[1:3]
        nh, nw = max(32, int(round(h * factor))), max(32, int(round(w * factor)))
        for i in np.flatnonzero(valid_t):
            out[i] = cv2.resize(
                cv2.resize(frames[i], (nw, nh), interpolation=cv2.INTER_AREA),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
        frames = out
    if gamma != 1.0:
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        frames = lut[frames]
    if quality:
        out = frames.copy()
        for i in np.flatnonzero(valid_t):
            bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1]
            out[i] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        frames = out
    return frames, patch_mask


def _pack_sample(
    view: View,
    frames: np.ndarray,
    valid_t: np.ndarray,
    valid_sp: np.ndarray,
    crop_box: np.ndarray,
    is_native: bool,
    start: float,
    patch_mask: np.ndarray | None = None,
    has_exact_mask: bool = False,
):
    label = np.float32(view.visual)
    event = np.full((T_FRAMES,), -1.0, dtype=np.float32)
    intervals_arr = np.zeros((MAX_INTERVALS, 2), dtype=np.float32)
    n_intervals = np.int64(0)
    has_local_bounds = np.float32(0.0)
    if patch_mask is None:
        patch_mask = np.full((T_FRAMES, PATCH_GRID, PATCH_GRID), -1.0, dtype=np.float32)

    if view.visual == 0:
        event[:] = 0.0
        patch_mask[:] = 0.0
        has_exact_mask = True

    times = (np.arange(T_FRAMES, dtype=np.float32) + 0.5) / float(FPS)
    if view.periods is not None:
        if view.visual == 0:
            event[:] = 0.0
        elif view.visual > 0:
            event[:] = 0.0
            active_spans = []
            for a, b in view.periods:
                a_w, b_w = max(a - start, 0.0), min(b - start, CLIP_DUR)
                m = (times >= a_w) & (times < b_w) & valid_t
                if m.any():
                    event[m] = 1.0
                    active_spans.append((a_w, b_w))
            if active_spans:
                label = np.float32(1.0)
                has_local_bounds = np.float32(1.0)
                for idx_s, (a_w, b_w) in enumerate(active_spans[:MAX_INTERVALS]):
                    intervals_arr[idx_s] = (a_w, b_w)
                n_intervals = np.int64(min(len(active_spans), MAX_INTERVALS))
            else:
                label = np.float32(0.0)
                patch_mask[:] = 0.0
    elif has_exact_mask and view.visual == 1:
        # Derive exact frame-level activity from ANAKIN binary spatial masks!
        frame_pos = (patch_mask.reshape(T_FRAMES, -1).max(axis=1) > 0.5) & valid_t
        if frame_pos.any():
            event[:] = frame_pos.astype(np.float32)
            spans = _extract_intervals_from_event(event)
            # Only treat as localized temporal bounds if edit does not span the entire valid clip
            valid_dur = float(valid_t.sum()) / float(FPS)
            if spans and any((b - a) < 0.85 * valid_dur for a, b in spans):
                has_local_bounds = np.float32(1.0)
                for idx_s, (a_w, b_w) in enumerate(spans[:MAX_INTERVALS]):
                    intervals_arr[idx_s] = (a_w, b_w)
                n_intervals = np.int64(min(len(spans), MAX_INTERVALS))
        else:
            # Edited object was outside this 1:1 native crop or outside this 4 s window -> authentic view!
            label = np.float32(0.0)
            event[:] = 0.0
            patch_mask[:] = 0.0

    # Zero out padded spatial locations in patch_mask if mask is known
    known_m = patch_mask >= 0
    if known_m.any():
        patch_mask = np.where(valid_sp[None, :, :], patch_mask, 0.0) * known_m + (-1.0) * (~known_m)

    return dict(
        frames=frames,
        valid_t=valid_t,
        valid_sp=valid_sp,
        label=label,
        event=event,
        intervals=intervals_arr,
        n_intervals=n_intervals,
        has_local_bounds=has_local_bounds,
        patch_mask=patch_mask.astype(np.float32),
        is_native_crop=np.bool_(is_native),
        crop_box=crop_box,
        corpus_id=np.int64(CORPUS_IDS.get(view.corpus, CORPUS_IDS["unknown"])),
    )


def sample_inference_views(path: str, start: float, max_dur: float = CLIP_DUR):
    """Return [Global view] for <=448px videos, or [Global view, Motion-guided Native 1:1 tile] for HD videos."""
    raw_frames, _fnums, index, valid_t, hw = decode_window_12hz(path, start, max_dur=max_dur)
    view = View(path, -1)
    g_frames, g_vsp, g_box, _ = render_global_view(raw_frames, index, valid_t, hw)
    views = [_pack_sample(view, g_frames, valid_t, g_vsp, g_box, False, start)]

    if max(hw) > NATIVE_TILE_THRESHOLD:
        box = compute_motion_native_box(raw_frames, index, valid_t, hw)
        n_frames, n_vsp, n_box, _ = render_native_tile(raw_frames, index, valid_t, hw, box)
        views.append(_pack_sample(view, n_frames, valid_t, n_vsp, n_box, True, start))
    return views


def sample_eval_view(view: View, start: float, max_dur: float = CLIP_DUR, native_if_hd: bool = False):
    raw_frames, fnums, index, valid_t, hw = decode_window_12hz(view.file, start, max_dur=max_dur)
    if native_if_hd and max(hw) > NATIVE_TILE_THRESHOLD:
        box = compute_motion_native_box(raw_frames, index, valid_t, hw)
        frames, vsp, cbox, meta = render_native_tile(raw_frames, index, valid_t, hw, box)
        is_nat = True
    else:
        frames, vsp, cbox, meta = render_global_view(raw_frames, index, valid_t, hw)
        is_nat = False
    pm, has_m = _load_anakin_patch_mask(view.mask_zip, fnums, index, valid_t, meta)
    return _pack_sample(view, frames, valid_t, vsp, cbox, is_nat, start, patch_mask=pm, has_exact_mask=has_m)


def _sample_video_aug(rng, flip):
    return (
        flip,
        rng.choice([1.0, 1.0, 1.0, 0.85, 0.70, 0.55]),
        rng.choice([0, 0, 0, 35, 50, 70, 85]),
        rng.choice([1.0, 1.0, 0.85, 1.15]),
    )


def training_pair(group: Group, seed: int):
    """Sample a paired (real, edited) or (real, real-copy) 4 s training pair with geometry harmonization."""
    rng = random.Random(seed)
    a = group.views[0]
    b = group.views[1] if len(group.views) >= 2 else group.views[0]

    len_a = duration(a.file)
    len_b = len_a if b.file == a.file else duration(b.file)
    length = min(len_a, len_b)
    max_start = max(0.0, length - CLIP_DUR)
    start = rng.random() * max_start

    # 85% edit-centered sampling on timed corpora (LAV-DF)
    if b.periods and rng.random() < 0.85:
        lo, hi = rng.choice(b.periods)
        start = min(max((lo + hi) / 2.0 - rng.uniform(0.4, 3.6), 0.0), max_start)

    win_dur = min(CLIP_DUR, length)
    if win_dur > 2.2 and rng.random() < 0.25 and not b.periods:
        win_dur = rng.uniform(2.0, win_dur)

    vfps_shared = rng.choice([None, None, None, 10.0, 12.0, 15.0])
    if rng.random() < 0.30:
        vfps_a = rng.choice([None, 10.0, 12.0, 15.0])
        vfps_b = rng.choice([None, 10.0, 12.0, 15.0])
    else:
        vfps_a = vfps_b = vfps_shared

    ra, fna, ia, va, hwa = decode_window_12hz(a.file, start, max_dur=win_dur, virtual_fps=vfps_a)
    if b.file == a.file:
        rb, fnb, ib, vb, hwb = ra, fna, ia, va, hwa
    else:
        rb, fnb, ib, vb, hwb = decode_window_12hz(b.file, start, max_dur=win_dur, virtual_fps=vfps_b)
        ra, rb, hw = harmonize_pair_geometry(ra, hwa, rb, hwb)
        hwa = hwb = hw

    # 50% Native 1:1 crop on HD clips (>448 px) so the single backbone sees true native pixels!
    use_native = (max(hwa) > NATIVE_TILE_THRESHOLD) and (rng.random() < 0.50)
    if use_native:
        # Compute motion box on view b (the edited view if paired) so active edits stay inside the 1:1 crop
        box = compute_motion_native_box(rb, ib, vb, hwb)
        # Small random jitter (+/- 24 px) during training
        jx = rng.randint(-24, 24)
        jy = rng.randint(-24, 24)
        box = (box[0] + jx, box[1] + jy, box[2])
        fa, vspa, cba, meta_a = render_native_tile(ra, ia, va, hwa, box)
        fb, vspb, cbb, meta_b = render_native_tile(rb, ib, vb, hwb, box)
    else:
        fa, vspa, cba, meta_a = render_global_view(ra, ia, va, hwa)
        fb, vspb, cbb, meta_b = render_global_view(rb, ib, vb, hwb)

    pm_a = np.zeros((T_FRAMES, PATCH_GRID, PATCH_GRID), dtype=np.float32) if a.visual == 0 else None
    pm_b, has_mb = _load_anakin_patch_mask(b.mask_zip, fnb, ib, vb, meta_b)

    # Apply symmetric or mild independent codec/scale/gamma augmentation
    flip = rng.random() < 0.5
    aug_shared = _sample_video_aug(rng, flip)
    if rng.random() < 0.30:
        aug_a, aug_b = _sample_video_aug(rng, flip), _sample_video_aug(rng, flip)
    else:
        aug_a = aug_b = aug_shared

    fa, pm_a_aug = _apply_roi_aug(fa, pm_a if pm_a is not None else np.full((T_FRAMES, PATCH_GRID, PATCH_GRID), -1.0, np.float32), va, aug_a)
    fb, pm_b_aug = _apply_roi_aug(fb, pm_b, vb, aug_b)

    x = _pack_sample(a, fa, va, vspa, cba, use_native, start, patch_mask=pm_a_aug, has_exact_mask=(a.visual == 0))
    y = _pack_sample(b, fb, vb, vspb, cbb, use_native, start, patch_mask=pm_b_aug, has_exact_mask=has_mb or (b.visual == 0))
    return x, y


def windows(path: str, max_dur: float | None = None) -> list[float]:
    dur = duration(path)
    if max_dur is not None:
        dur = min(dur, float(max_dur))
    end = max(0.0, dur - CLIP_DUR)
    return [*np.arange(0.0, end, 2.0).tolist(), end]


def sample_inference_windows(path: str, win_starts: list[float]):
    """Decode a video once and build (start, view_dict) pairs for all 4 s windows."""
    if len(win_starts) > 30:
        out = []
        for st in win_starts:
            for v in sample_inference_views(path, st):
                out.append((st, v))
        return out

    max_end = max(win_starts) + CLIP_DUR + 0.30
    raw_frames, timestamps = [], []
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_count = 1
        nw = v.codec_context.width or 256
        nh = v.codec_context.height or 256
        dw, dh = _aspect_dims(nw, nh, MAX_DECODE_SIDE)
        need_resize = (dw != nw or dh != nh)
        origin = float((v.start_time or 0) * v.time_base)
        for f in c.decode(v):
            if f.time is None:
                continue
            t = f.time - origin
            if t > max_end:
                break
            if t >= -0.10 and (not timestamps or t - timestamps[-1] > 0.032):
                arr = (
                    f.reformat(width=dw, height=dh, format="rgb24").to_ndarray()
                    if need_resize
                    else f.to_ndarray(format="rgb24")
                )
                raw_frames.append(arr)
                timestamps.append(t)
    if not raw_frames:
        raise ValueError(f"No frames decoded from {path}")

    ts_all = np.asarray(timestamps, dtype=np.float64)
    hw = raw_frames[0].shape[:2]
    is_hd = max(hw) > NATIVE_TILE_THRESHOLD
    view_meta = View(path, -1)
    grid_base = (np.arange(T_FRAMES, dtype=np.float64) + 0.5) / FPS

    out = []
    for st in win_starts:
        ts_rel = ts_all - st
        sel = np.flatnonzero((ts_rel >= -0.10) & (ts_rel < CLIP_DUR + 0.10))
        if len(sel) == 0:
            nearest = int(np.argmin(np.abs(ts_rel)))
            sel = np.array([nearest], dtype=np.int64)
        sub_ts = ts_rel[sel]
        local_idx = np.abs(sub_ts[:, None] - grid_base).argmin(axis=0)
        index = sel[local_idx]
        in_span = (grid_base >= sub_ts[0] - 0.045) & (grid_base <= min(sub_ts[-1] + 0.045, CLIP_DUR + 0.02))
        valid_t = in_span & (np.abs(sub_ts[local_idx] - grid_base) <= 0.11)

        g_frames, g_vsp, g_box, _ = render_global_view(raw_frames, index, valid_t, hw)
        out.append((st, _pack_sample(view_meta, g_frames, valid_t, g_vsp, g_box, False, st)))
        if is_hd:
            box = compute_motion_native_box(raw_frames, index, valid_t, hw)
            n_frames, n_vsp, n_box, _ = render_native_tile(raw_frames, index, valid_t, hw, box)
            out.append((st, _pack_sample(view_meta, n_frames, valid_t, n_vsp, n_box, True, st)))
    return out

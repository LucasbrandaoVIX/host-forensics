"""Build once from pinned local staging areas. Runs consume the lock, never a glob."""
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import random


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).expanduser().read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(payload + "\n")


def roots(cfg):
    return {k: Path(v).expanduser() for k, v in cfg["roots"].items()}


def media(row, locations):
    return locations[row["root"]] / row["file"]


def validate(rows):
    ids, roles, hashes = set(), {}, {}
    for r in rows:
        if r["id"] in ids:
            raise ValueError(f"Duplicate sample {r['id']}")
        ids.add(r["id"])
        role = r["split"]
        if role not in ("norm", "cal", "test") or not r["source"]:
            raise ValueError("Invalid role or source")
        if roles.setdefault(r["source"], role) != role:
            raise ValueError("Source reused between splits")
        key = (r["panel"], r["sha256"])
        if key in hashes or hashes.setdefault(r["sha256"], role) != role:
            raise ValueError(f"Repeated media within panel or across splits: {r['id']}")
        hashes[key] = role
        v, a = r["visual"], r["audio"]
        if v not in (0, 1) or a not in (0, 1, None):
            raise ValueError("Invalid labels")
        if role != "test" and (v, a) != (0, 0):
            raise ValueError("Only known genuine controls may be used")
        if r["duration"] <= 0 or any(not (0 <= s < e <= r["duration"] + .05)
                                     for s, e in r["intervals"] or []):
            raise ValueError(f"Invalid timing: {r['id']}")
    if not rows or not any(r["split"] == "test" for r in rows):
        raise ValueError("Empty suite")


def identity(lock):
    return digest({k: lock[k] for k in ("version", "profile", "rows")})


def check(lock, cfg, verify_media=True):
    if identity(lock) != lock["digest"] or lock["version"] != cfg["version"]:
        raise ValueError("Suite identity mismatch")
    expected = cfg.get("digests", {}).get(lock["profile"])
    if expected and lock["digest"] != expected:
        raise ValueError("Different cohort from the released lock. Restore files or version the suite.")
    validate(lock["rows"])
    if verify_media:
        locations = roots(cfg)
        hashed = lru_cache(None)(sha)
        for r in lock["rows"]:
            if hashed(media(r, locations)) != r["sha256"]:
                raise ValueError(f"Changed input {r['id']}")


def build_av1mpp_rows(records, root_dir, seed, smoke=False, hashed=None, dur_fn=None):
    """Build deterministic visual-only AV-Deepfake1M++ panels with verified temporal bounds."""
    if dur_fn is None:
        from host_forensics.data.v5 import duration as dur_fn
    if hashed is None:
        hashed = lru_cache(None)(sha)
    root_dir = Path(root_dir).expanduser()
    rows = []

    def select_clean(panel_name, candidates, n, generator, visual_label):
        items = sorted(candidates, key=lambda r: r["rel_path"])
        random.Random(seed).shuffle(items)
        target = 1 if smoke else n
        picked = []
        seen_sha = {r["sha256"] for r in rows if r["panel"] == panel_name}
        for r in items:
            if len(picked) >= target:
                break
            path = root_dir / r["rel_path"]
            if not path.is_file():
                continue
            dur = round(float(dur_fn(str(path))), 6)
            if dur <= 0.5:
                continue
            if panel_name.startswith("av1mpp_lrs3_") and dur > 25.5:
                continue
            intervals = r["visual_fake_segments"] if visual_label else []
            if visual_label and (not intervals or any(not (0 <= s < e <= dur + 0.05) for s, e in intervals)):
                continue
            digest_sha = hashed(path)
            if digest_sha in seen_sha:
                continue
            seen_sha.add(digest_sha)
            rel = str(path.relative_to(root_dir))
            key = f"av1mpp/{rel}"
            picked.append(dict(
                id=f"{panel_name}/{key}",
                panel=panel_name,
                root="av1mpp",
                file=rel,
                split="test",
                source=r["source_group"],
                generator=generator,
                visual=visual_label,
                audio=None,
                intervals=intervals,
                duration=dur,
                sha256=digest_sha,
            ))
        if len(picked) < target:
            raise ValueError(f"Incomplete AV-Deepfake1M++ cohort {panel_name}/{generator}: need {target}, found {len(picked)}")
        rows.extend(picked)

    # 1. EngageNet HD silent Diff2Lip (unseen diffusion lip-sync)
    diff_reals = [r for r in records if r["panel"] == "av1mpp_diff2lip" and r["label"] == 0]
    diff_fakes = [r for r in records if r["panel"] == "av1mpp_diff2lip" and r["label"] == 1 and not r.get("is_pure_delete")]
    select_clean("av1mpp_diff2lip", diff_reals, 80, "real", 0)
    select_clean("av1mpp_diff2lip", diff_fakes, 80, "Diff2Lip", 1)

    # 2. LRS3 Clean (unseen TED-talk domain, TalkLip visual-modified)
    lrs_c_reals = [r for r in records if r["panel"] == "av1mpp_lrs3_clean" and r["label"] == 0 and r["video_frames"] <= 630]
    lrs_c_fakes = [r for r in records if r["panel"] == "av1mpp_lrs3_clean" and r["label"] == 1
                   and r["modify_type"] == "visual_modified" and not r.get("is_pure_delete") and r["video_frames"] <= 630]
    select_clean("av1mpp_lrs3_clean", lrs_c_reals, 80, "real", 0)
    select_clean("av1mpp_lrs3_clean", lrs_c_fakes, 80, "TalkLip", 1)

    # 3. LRS3 Perturbed (real-world video degradations p1 / p2 / p3, matched duration <= 25s)
    for bucket in ("p1", "p2", "p3"):
        p_reals = [r for r in records if r["panel"] == f"av1mpp_lrs3_{bucket}" and r["label"] == 0 and r["video_frames"] <= 630]
        p_fakes = [r for r in records if r["panel"] == f"av1mpp_lrs3_{bucket}" and r["label"] == 1
                   and r["modify_type"] == "visual_modified" and not r.get("is_pure_delete") and r["video_frames"] <= 630]
        select_clean("av1mpp_lrs3_perturbed", p_reals, 30, "real", 0)
        select_clean("av1mpp_lrs3_perturbed", p_fakes, 30, f"TalkLip-{bucket}", 1)

    return rows


def build(cfg, profile):
    from host_forensics.data.v5 import duration

    locations = roots(cfg)
    smoke = profile == "smoke"
    if profile not in ("smoke", "full"):
        raise ValueError("Unknown profile")
    rows = []
    hashed = lru_cache(None)(sha)

    def add(panel, root, path, generator, v, a=None, source=None, intervals=None, split="test"):
        rel = str(path.relative_to(locations[root]))
        key = f"{root}/{rel}"
        rows.append(dict(id=f"{panel}/{key}", panel=panel, root=root, file=rel, split=split,
                         source=source or key, generator=generator, visual=v, audio=a,
                         intervals=intervals, duration=round(duration(str(path)), 6), sha256=hashed(path)))

    def pick(seq, n):
        items = sorted(seq)
        random.Random(cfg["seed"]).shuffle(items)
        count = 1 if smoke else n
        if len(items) < count:
            raise ValueError(f"Incomplete cohort, need {count}, found {len(items)}")
        return items[:count]

    # Legacy project split by target ID, deliberately not called the official FF++ split.
    ff = locations["ff"]

    def targets(folder):
        for p in (ff / folder).glob("*.mp4"):
            target = p.stem.split("_")[0]
            if target.isdigit() and 860 <= int(target) <= 999:
                yield p

    for panel, root, methods, n in [
        ("ffpp_c23", "ff", cfg["generators"]["ff"], 30),
        ("faceshifter", "ff", ["FaceShifter"], 80),
        ("df40_14", "df40", cfg["generators"]["df40"], 40),
        ("thb_6", "thb", cfg["generators"]["thb"], 100),
    ]:
        for p in pick(targets("original"), 80):
            add(panel, "ff", p, "real", 0, source="ff/" + p.stem)
        for method in methods:
            files = targets(method) if root == "ff" else (locations[root] / method).rglob("*.mp4")
            for p in pick(files, n):
                src = "ff/" + p.stem.split("_")[0] if root == "ff" else None
                add(panel, root, p, method, 1, source=src)

    deep = locations["deep"]
    for panel, real_dirs, fake_dir in [
        ("celebdf_v2", ["Celeb-real", "YouTube-real"], "Celeb-synthesis"),
        ("google_dfd", ["DFD_original sequences"], "DFD_manipulated_sequences"),
    ]:
        base = deep / panel
        for p in pick((p for d in real_dirs for p in (base / d).glob("*.mp4")), 80):
            add(panel, "deep", p, "real", 0)
        for p in pick((base / fake_dir).rglob("*.mp4"), 80):
            add(panel, "deep", p, panel, 1)

    lip = locations["lip"]
    pairs = read(lip / "manifest.json")
    if len(pairs) != 60:
        raise ValueError("Expected 60 LipSync-A pairs")
    for pair in pairs[:1] if smoke else pairs:
        for v, field in enumerate(("real", "fake")):
            add("lipsync_a", "lip", lip / Path(pair[field]).name,
                "LatentSync" if v else "real", v, source=f"lip/{pair['idx']}")

    stress = locations["stress"]
    speakers = read(stress / "benchmark_2025_meta.json")["speakers"]
    if len({s["src_id"] for s in speakers}) != 25 or len(speakers) != 25:
        raise ValueError("Expected 25 stress sources")
    for sp in speakers[:1] if smoke else speakers:
        for tag, gen in [("RR", "real"), ("FR", "LatentSync"), ("RF", "F5-TTS"),
                         ("FF", "LatentSync+F5-TTS")]:
            add("stress25", "stress", stress / "raw_mp4" / Path(sp[tag]).name, gen,
                int(tag[0] == "F"), int(tag[1] == "F"), "lav/" + sp["src_id"],
                [] if tag == "RR" else [sp["interval"]])

    lav = locations["lav"]
    groups = defaultdict(dict)
    for r in read(cfg["lav_meta"]):
        if r["split"] == "test" and (lav / r["file"]).is_file():
            groups[int(r["modify_video"]), int(r["modify_audio"])][r["file"]] = r
    for v, a in ((0, 0), (1, 0), (1, 1)):
        for name in pick(groups[v, a], 150):
            r = groups[v, a][name]
            add("lavdf", "lav", lav / name, ("joint" if a else "visual") if v else "real",
                v, a, "lav/" + Path(r["original"] or name).stem, r["fake_periods"])

    if cfg.get("av1mpp_manifest") and "av1mpp" in locations:
        av1mpp_root = locations["av1mpp"]
        av_rows = build_av1mpp_rows(
            read(cfg["av1mpp_manifest"]), av1mpp_root, cfg["seed"], smoke=smoke, hashed=hashed, dur_fn=duration
        )
        rows.extend(av_rows)

    # One native RR recording per known source. Unknown TalkLip audio never enters either fit.
    if not smoke:
        controls = {}
        for method, groups in sorted(read(cfg["controls_manifest"])["cal"].items()):
            for group in groups:
                view = group["views"][0]
                if (view["visual"], view["audio"]) == (0, 0):
                    controls.setdefault(group["source"], (method, view["file"]))
        if len(controls) != 150:
            raise ValueError(f"Expected 150 genuine calibration sources, got {len(controls)}")
        for i, src in enumerate(pick(controls, 150)):
            method, file = controls[src]
            path = locations["controls"] / Path(file).relative_to("data/v5")
            add("controls", "controls", path, method, 0, 0, src, split="norm" if i < 50 else "cal")
    lock = dict(version=cfg["version"], profile=profile, rows=sorted(rows, key=lambda r: r["id"]))
    lock["digest"] = identity(lock)
    check(lock, cfg, verify_media=False)
    return lock


def inventory(lock):
    return dict(digest=lock["digest"], profile=lock["profile"],
                counts=dict(Counter(r["panel"] + "/" + r["split"] for r in lock["rows"])))

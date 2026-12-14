"""Stage paired v5 training media only. No model or GPU initialization."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stage_v5_mozaic import ROOT, fetch, atomic

LIP = ("AnsonShe/LipSync-A", "5bb08c0e41c5bea9d86c29a8ac7deac631cd5d01")
MAV = ("unibuc-cs/MAVOS-DD", "2886ce49df7ce3502ff8f48112e5eaf5fb30de29")
OUT = ROOT / "paired"


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def lip_source(row):
    stem = Path(row["identity_video_from"]).stem
    return stem.split("+")[1] if stem.startswith("Clip+") else stem


def collect():
    # Use only the identity video as the authentic host. Never count the driver as genuine.
    talk, latent = [json.loads(fetch(*LIP, m + "/selection.json")) for m in ("talklip", "LatentSync")]
    sealed = {lip_source(r) for r in latent}
    moz = pq.read_table(ROOT / "metadata_table.parquet",
                        columns=["source_clip", "target_face_clip", "target_voice_clip"])
    reserved = {x[8:19] for col in moz.columns for x in col.to_pylist() if x}
    reserved.update(sealed)
    atomic(OUT / "sealed.json", json.dumps(sorted(sealed)).encode())
    for r in talk:
        s = lip_source(r)
        if (s in reserved or not r["real_video_from"] == r["identity_video_from"]
                or "vfhq" not in r["variant"]):
            continue
        yield "talklip", s, "talklip/" + r["real_video"], "talklip/" + r["generated_video"], None
        reserved.add(s)
    arrow = ROOT / "data-00000-of-00001.arrow"
    if not arrow.exists():
        atomic(arrow, fetch(*MAV, arrow.name))
    if hashlib.sha256(arrow.read_bytes()).hexdigest() != "95913664e646e13c7a1e978099e7fdbff1aa5012716d500642e6dae2df1bb09f":
        raise ValueError("MAVOS revision mismatch")
    rows = pa.ipc.open_stream(str(arrow)).read_all().to_pylist()
    # This is a regrouped train-only protocol. Exclude every used source and driver
    # from downstream MAVOS tests. Do not present scores as official split results.
    train = [r for r in rows if r["split"] == "train"]
    genuine = {(r["language"], Path(r["video_path"]).stem): r["video_path"]
               for r in train if not r["audio_fake"] and not r["video_fake"]}
    for r in train:
        m = r["generative_method"] if r["video_fake"] else r["audio_generative_method"]
        if m not in ("inswapper", "freevc", "liveportrait"):
            continue
        fake = r["video_path"]
        parts = Path(fake).stem.split("--")
        stem = re.sub(r"^\d+-", "", parts[0]) if m == "inswapper" else parts[0]
        host = genuine.get((r["language"], stem))
        driver = parts[1][:11] if len(parts) > 1 else None
        if host and stem[:11] not in reserved and driver not in reserved:
            yield m, stem[:11], host, fake, driver


def thumb(path):
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_count = 1
        imgs = []
        start = None
        for f in c.decode(stream):
            if start is None:
                start = f.time
            if f.time - start >= len(imgs) * 0.20:
                imgs.append(f.reformat(width=64, height=64, format="gray").to_ndarray())
            if len(imgs) >= 10:
                break
        return np.array(imgs, dtype=np.float32)


def stage(row):
    method, source, base, edited, driver = row
    repo = LIP if method == "talklip" else MAV
    files = []
    for remote in (base, edited):
        path = OUT / (key(remote) + ".mp4")
        if not path.exists():
            data = fetch(*repo, remote)
            # Multiple edits may share a host, so publish each tempfile atomically.
            import threading
            tmp = path.with_suffix("." + str(threading.get_ident()))
            atomic(tmp, data)
            tmp.replace(path)
        files.append(str(path))
    a, b = map(thumb, files)
    n = min(len(a), len(b))
    if n < 3:
        return None
    # Check evidence of common footage on the outer border, independent of the face.
    border = np.ones((64, 64), bool)
    border[8:-8, 8:-8] = False
    err = np.median(np.mean(abs(a[:n, border] - b[:n, border]), axis=1))
    if err > 24:
        return None
    return dict(method=method, source=source, driver=driver, files=files,
                border_mae=round(float(err), 3), language=base.split("/")[0] if repo == MAV else None)


def main():
    os.umask(0o077)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    swaps = Counter()
    for row in collect():
        if row[0] == "inswapper":
            swaps[row[1]] += 1
            if swaps[row[1]] > 2:
                continue
        rows.append(row)
    print("candidate pairs", Counter(x[0] for x in rows))
    accepted, failed = [], Counter()
    with ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(stage, r) for r in rows]
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                r = job.result()
                if r is None:
                    failed["alignment"] += 1
                else:
                    accepted.append(r)
            except (RuntimeError, av.error.FFmpegError, IndexError, TypeError) as e:
                failed[type(e).__name__] += 1
            if i % 100 == 0:
                print(i, "processed", len(accepted), "matched", failed)
    counts = Counter(x["method"] for x in accepted)
    print("accepted", counts, "excluded", failed)
    if not counts["liveportrait"] or not counts["talklip"]:
        raise RuntimeError("No usable lip pairs")
    accepted.sort(key=lambda x: x["files"])
    atomic(OUT / "pairs.json", json.dumps(accepted).encode())


if __name__ == "__main__":
    main()

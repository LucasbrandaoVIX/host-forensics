"""Fetch pinned MOZAIC train and validation videos directly into a private cache."""
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tarfile
import time

import pyarrow.parquet as pq
import requests
from huggingface_hub import get_token, hf_hub_url

ROOT = Path("data/v5")
MOZ = "vector-institute/Mozaic"
REV = "c9c2d21171513074b85818c5810aab281149fffd"
BLOCK = 16 << 20


def fetch(repo, rev, name, span=None):
    url = hf_hub_url(repo, name, repo_type="dataset", revision=rev)
    headers = {}
    token = get_token()
    if token:
        headers["Authorization"] = "Bearer " + token
    if span:
        headers["Range"] = "bytes=%d-%d" % span
    for i in range(8):
        try:
            with requests.get(url, headers=headers, timeout=(15, 90)) as r:
                if span:
                    ok = r.status_code == 206 and r.headers.get("Content-Range", "").startswith(
                        "bytes %d-%d/" % span)
                    if ok and len(r.content) == span[1] - span[0] + 1:
                        return r.content
                elif r.status_code == 200 and r.content:
                    return r.content
                reason = r.status_code
        except requests.RequestException as exc:
            reason = type(exc).__name__
        time.sleep(min(2 ** i, 45))
    raise RuntimeError(f"Download failed for {repo} ({reason})")


def atomic(path, data):
    if shutil.disk_usage(ROOT).free < 16 * (1 << 30):
        raise OSError("Reserved disk space reached")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Archive:
    def __init__(self, pool, split, size):
        self.pool, self.split, self.size = pool, split, size
        self.parts = {}
        self.index = 0
        self.buf = io.BytesIO()

    def read(self, count):
        out = bytearray()
        while len(out) < count:
            out.extend(self.buf.read(count - len(out)))
            if len(out) == count or self.index >= self.size:
                break
            for offset in range(self.index, min(self.index + 6 * BLOCK, self.size), BLOCK):
                if offset not in self.parts:
                    self.parts[offset] = self.pool.submit(
                        fetch, MOZ, REV, f"videos/{self.split}.tar",
                        (offset, min(offset + BLOCK, self.size) - 1))
            self.buf = io.BytesIO(self.parts.pop(self.index).result())
            self.index += BLOCK
            if self.index % (32 * BLOCK) == 0:
                print(self.split, self.index >> 20, "MiB streamed", flush=True)
        return bytes(out)


def stage(split, size, table):
    out = ROOT / "mozaic" / split
    out.mkdir(exist_ok=True, parents=True)
    wanted = {r["file_name"]: r["sha256"] for r in table
              if r["split"] == split and r["video_generator"] in ("real", "facefusion")}
    def valid(name, digest):
        dest = out / (digest + ".mov")
        return dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest
    pending = {name: h for name, h in wanted.items() if not valid(name, h)}
    print(split, len(pending), "files remaining", flush=True)
    if pending:
        with ThreadPoolExecutor(6) as pool, tarfile.open(
                fileobj=Archive(pool, split, size), mode="r|", bufsize=1 << 20) as archive:
            for entry in archive:
                if entry.name not in pending:
                    continue
                data = archive.extractfile(entry).read()
                digest = pending.pop(entry.name)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("MOZAIC checksum mismatch")
                atomic(out / (digest + ".mov"), data)
                if not pending:
                    break
    if pending:
        raise RuntimeError(f"{len(pending)} missing files")
    atomic(out / "complete.json", json.dumps({"revision": REV, "files": len(wanted)}).encode())
    print(split, len(wanted), "verified", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True, parents=True)
    meta = ROOT / "metadata_table.parquet"
    if not meta.exists():
        atomic(meta, fetch(MOZ, REV, "metadata_table.parquet"))
    if hashlib.sha256(meta.read_bytes()).hexdigest() != "8137d30fe87fee44ae06c934b8a09f696e1377a34b21a65cb830b1f1e2985f6a":
        raise ValueError("Manifest revision mismatch")
    table = pq.read_table(meta, columns=["file_name", "sha256", "split", "video_generator"]).to_pylist()
    stage("val", 5576038400, table)
    stage("train", 26168043520, table)

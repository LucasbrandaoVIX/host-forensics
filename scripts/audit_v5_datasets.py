"""Offline v5 metadata audit. Requires pyarrow. Prints aggregate statistics only.

Input is a directory with Mozaic/, MAVOS-DD/ and rtfs-10k/ subdirectories
containing the manifests listed in docs/v5_research_plan.md. Never reads media.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def require(ok, message):
    if not ok:
        raise ValueError(message)


def intersections(groups):
    return {f"{a}_{b}": len(groups[a] & groups[b])
            for a, b in combinations(sorted(groups), 2)}


def counts_by_split(rows):
    result = defaultdict(Counter)
    for split, category in rows:
        result[split][category] += 1
    return result


def mozaic(path):
    columns = ["pair_id", "source_id", "target_id", "source_clip", "split", "arm",
               "video_generator", "label", "face_real", "voice_real", "sha256"]
    table = pq.read_table(path, columns=columns)
    people, clips, hashes = (defaultdict(set) for _ in range(3))
    pairs = defaultdict(list)
    by_gen = defaultdict(Counter)
    for batch in table.to_batches(max_chunksize=4096):
        for r in batch.to_pylist():
            split, gen = r["split"], r["video_generator"]
            people[split].update([r["source_id"], r["target_id"]])
            clips[split].add(r["source_clip"])
            hashes[split].add(r["sha256"])
            by_gen[split][gen] += 1
            label = ("RV" if r["face_real"] else "FV") + ("RA" if r["voice_real"] else "FA")
            require(label == r["label"], "MOZAIC label mismatch")
            if gen in {"real", "facefusion"}:
                pairs[(split, r["pair_id"])].append((label, r["arm"]))
    main = {(k, "main") for k in ("RVRA", "RVFA", "FVRA", "FVFA")}
    expected = main | {("RVRA", "vocoded"), ("FVRA", "vocoded")}
    complete = Counter(split for (split, _), rows in pairs.items()
                       if len(rows) == 6 and set(rows) == expected)
    return dict(rows=len(table), by_generator=by_gen,
                candidate_rows=sum(map(len, pairs.values())),
                six_view_pairs=complete, four_view_examples={s: 4*n for s, n in complete.items()},
                paired_controls={s: 2*n for s, n in complete.items()},
                shared_person_ids=intersections(people), shared_source_clips=intersections(clips),
                shared_file_hashes=intersections(hashes))


def mavos(path):
    table = pa.ipc.open_stream(str(path)).read_all()
    allowed = {"real", "inswapper", "hififace", "roop", "liveportrait"}
    rows = table.to_pylist()
    require(len({x["video_path"] for x in rows}) == len(rows), "MAVOS duplicate paths")
    keep = [x for x in rows if x["generative_method"] in allowed]
    # A filename prefix is a source proxy, not a verified speaker ID. Only use
    # confidently formatted clean clips. This test cannot rule out other overlaps.
    groups = defaultdict(set)
    source_splits = defaultdict(set)
    clean = []
    slots = defaultdict(Counter)
    for r in keep:
        require((r["video_fake"] or r["audio_fake"]) == (r["label"] == "fake"),
                "MAVOS inconsistent track labels")
        split = r["split"]
        slot = ("FV" if r["video_fake"] else "RV") + ("FA" if r["audio_fake"] else "RA")
        slots[split][slot] += 1
        if slot == "RVRA":
            match = re.fullmatch(r"([\w-]{11})_(?:\d+p_)?\d+_\d+\.mp4", Path(r["video_path"]).name)
            if match:
                source = match.group(1)
                groups[split].add(source)
                source_splits[source].add(split)
                clean.append((split, source))
    return dict(rows=len(rows), candidate_rows=len(keep), candidate_labels=slots,
                by_generator=counts_by_split((r["split"], r["generative_method"]) for r in rows),
                candidate_audio=counts_by_split((r["split"], r["audio_generative_method"]) for r in keep),
                test_cells=counts_by_split(
                    (f"open_model={r['open_set_model']},open_language={r['open_set_language']}",
                     r["label"]) for r in keep if r["split"] == "test"),
                clean_prefix_matches=len(clean), shared_clean_prefixes=intersections(groups),
                clean_rows_with_shared_prefix=Counter(
                    split for split, source in clean if len(source_splits[source]) > 1))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rtfs(originals, inswapper, uniface):
    hosts = read_csv(originals)
    index = {r["filename"]: r["id"] for r in hosts}
    require(len(index) == len(hosts), "RTFS duplicate host")
    edits = read_csv(inswapper) + read_csv(uniface)
    require(len({r["filename"] for r in edits}) == len(edits), "RTFS duplicate output")
    graph = defaultdict(set)
    labels = defaultdict(Counter)
    for r in edits:
        require(r["video"] in index and r["success"] == "True", "Unpaired or failed RTFS edit")
        x, y = ("video", index[r["video"]]), ("photo", r["photo"])
        graph[x].add(y)
        graph[y].add(x)
        labels[r["generator"]][r["additional_features"] or "none"] += 1
    # If grouping both hosts and donor photos collapses the split, reserve the
    # entire corpus for a transfer test instead of splitting derivatives at random.
    seen = set()
    sizes = []
    for node in graph:
        if node in seen:
            continue
        pending = [node]
        sources = 0
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                sources += current[0] == "video"
                pending.extend(graph[current] - seen)
        sizes.append(sources)
    return dict(real=len(hosts), edits=len(edits), unique_video_ids=len(set(index.values())),
                unique_donor_files=len({r["photo"] for r in edits}),
                unique_paired_hosts=len({r["video"] for r in edits}),
                variants=labels, components=len(sizes), largest_component_video_ids=max(sizes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    files = [root / name for name in (
        "Mozaic/metadata_table.parquet", "MAVOS-DD/data-00000-of-00001.arrow",
        "rtfs-10k/videos.csv", "rtfs-10k/inswapper.csv", "rtfs-10k/uniface.csv")]
    report = {"sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in files},
              "mozaic": mozaic(files[0]), "mavos": mavos(files[1]), "rtfs": rtfs(*files[2:])}
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

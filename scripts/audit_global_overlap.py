"""Count byte-identical locked videos in the available raw v5 manifests."""
from functools import lru_cache
from pathlib import Path

from host_forensics.benchmark.suite import check, media, read, roots, sha, save


def audit(lock, cfg):
    locations = roots(cfg)
    pools = {"controls": {}, "test": {}}
    for row in lock["rows"]:
        pool = pools["test" if row["split"] == "test" else "controls"]
        pool[row["sha256"]] = media(row, locations).stat().st_size
    sizes = {n for pool in pools.values() for n in pool.values()}

    @lru_cache(None)
    def fingerprint(path):
        # Byte equality requires matching size. Avoid reading unrelated videos.
        if not path.is_file():
            return None
        return sha(path) if path.stat().st_size in sizes else ""

    result = {}
    for folder in ["v5/paired_17", "v5/free_17", "v5_1/flagship", "v5_2/flagship"]:
        manifest = Path("checkpoints", folder, "manifest.json")
        data = read(manifest)
        record = {"manifest": sha(manifest)}
        for split, methods in data.items():
            paths = {Path(v["file"]) for groups in methods.values() for g in groups for v in g["views"]}
            values = [fingerprint(p) for p in paths]
            record[split] = dict(files=len(paths), missing=values.count(None),
                                 **{name: len(set(values).intersection(pool)) for name, pool in pools.items()})
        result[folder] = record
    return result


if __name__ == "__main__":
    config = read("configs/benchmark_v1.json")
    suite = read("eval_results/global_v1/full.json")
    check(suite, config)
    counts = audit(suite, config)
    save("eval_results/global_v1/history/overlap.json", dict(suite=suite["digest"], counts=counts))
    print(counts)

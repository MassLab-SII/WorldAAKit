"""Episode-preserving shards and the official frame-weighted scene aggregate."""
from __future__ import annotations

import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from worldaakit.io import digest_file, read_json, stable_hash, write_json

from worldaakit.runtime import gpu_ids


def evaluate(benchmark, cases, predictions, context, official):
    episodes = defaultdict(list)
    for case, prediction in zip(cases, predictions, strict=True):
        episodes[(case.metadata["task"], case.metadata["episode"])].append((case, prediction))
    groups = list(episodes.values())
    allocation = benchmark.options.get("gpus")
    if allocation is None:
        allocation = str(benchmark.options.get("gpu", "0"))
    gpus = gpu_ids(allocation)
    shards = [(rank, gpu, [item for group in groups[rank::len(gpus)] for item in group])
              for rank, gpu in enumerate(gpus) if groups[rank::len(gpus)]]
    # Use the resolved role identity, including model version, endpoint and
    # parameters. Runtime-only GPU allocations do not change the scores.
    judge = (benchmark.evaluation_metadata()["scorers"]["caption_judge"]
             if "semantics" in benchmark._dimensions() else None)

    def run(job):
        rank, gpu, items = job
        identity = stable_hash({
            "benchmark": benchmark.id,
            "dimensions": benchmark._dimensions(),
            "caption_judge": judge,
            "checkpoints": {key: str(benchmark.path(key)) for key in benchmark.checkpoint_options},
            "inputs": [(case.id, digest_file(prediction.outputs["video"].uri))
                       for case, prediction in items],
            "references": [(str(path.relative_to(benchmark._root())), digest_file(path))
                           for task, episode in sorted({(case.metadata["task"], case.metadata["episode"])
                                                        for case, _ in items})
                           for path in sorted((benchmark._root() / task / episode / "video").iterdir())
                           if path.is_file()],
        })
        out = (context.state_dir(f"ewmbench/{identity}") if context.reuse_results
               else official / f"shard-{rank}")
        result = out / "output" / f"{benchmark.dataset_name}_results.json"
        completed = out / "completed.json"
        if context.reuse_results and completed.is_file() and result.is_file():
            evidence = read_json(completed)
            if evidence.get("sha256") == digest_file(result):
                return read_json(result), evidence["scene_weight"], result
        # An incomplete shard uses a fresh directory, leaving completed shards intact.
        out.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=out))
        shard_cases, shard_predictions = zip(*items, strict=True)
        benchmark._run_shard(tuple(shard_cases), tuple(shard_predictions), context, attempt, gpu, rank)
        raw_path = attempt / "output" / f"{benchmark.dataset_name}_results.json"
        raw = read_json(raw_path)
        benchmark._summarize(raw, benchmark._dimensions())
        weight = 0
        if "scene_consistency" in benchmark._dimensions():
            # Upstream single-process scoring divides by frame comparisons, not
            # the number of videos. Preserve that denominator across shards.
            for case, _ in items:
                folder = (attempt / f"{benchmark.dataset_name}_dataset" / str(case.metadata["task"])
                          / str(case.metadata["episode"]) / str(case.metadata["trial"]) / "video")
                count = len([path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}])
                if count < 2:
                    raise RuntimeError(f"EWMBench scene consistency needs two frames: {case.id}")
                weight += count - 1
        write_json(result, raw)
        write_json(completed, {"sha256": digest_file(result), "scene_weight": weight})
        return raw, weight, result

    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        parts = list(pool.map(run, shards))
    raw = merge([(value, weight) for value, weight, _ in parts])
    write_json(official / "shards.json", [str(path) for _, _, path in parts])
    return raw


def merge(parts):
    result = {}
    scene_sum, scene_weight, scene_rows = 0.0, 0, []
    for raw, weight in parts:
        for dimension, value in raw.items():
            if dimension == "scene_consistency":
                scene_sum += float(value[0]) * weight
                scene_weight += weight
                scene_rows.extend(value[1])
            elif dimension == "logics":
                result.setdefault(dimension, {}).update(value)
            else:
                target = result.setdefault(dimension, {})
                for task, episodes in value.items():
                    target.setdefault(task, {}).update(episodes)
    if scene_weight:
        result["scene_consistency"] = [scene_sum / scene_weight, scene_rows]
    return result

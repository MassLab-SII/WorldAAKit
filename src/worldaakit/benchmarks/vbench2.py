"""VBench 2.0: eighteen dimensions of text-to-video generation, scored with the official
evaluators (bundled in ``_backends/vbench2``) in the ``vbench2`` environment, one shard per GPU."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import zip_longest
import math
import os
from pathlib import Path
import random

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.contracts import EvaluationResult
from worldaakit.io import read_json, write_json
from worldaakit.options import Option
from worldaakit.protocols import TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime

from ._shared.official import file_artifact, stage_prediction
from ._backends.vbench2._vendor._assets import ASSET_OPTIONS, DIMENSION_ASSETS, asset_keys
from ._backends.vbench2.prompts import AUGMENTED, METADATA, RAW, REVISION as VBENCH_REVISION, generation_prompts

# These upstream scorers exclude videos whose prerequisite check fails (-1).
FILTERED_DIMENSIONS = {
    "Human_Clothes",
    "Mechanics",
    "Thermotics",
    "Material",
    "Human_Identity",
    "Multi-View_Consistency",
    "Motion_Order_Understanding",
}
ALL_DIMENSIONS = tuple(DIMENSION_ASSETS)
LEADERBOARD_REVISION = "e9dbab668a7adba693b8ff6964787ea2124fff3f"
# VBENCH2_DIM2CAT / get_final_score2 in the official leaderboard.
CATEGORY_DIMENSIONS = {
    "Human_Fidelity_Score": ("Human_Anatomy", "Human_Identity", "Human_Clothes"),
    "Creativity_Score": ("Diversity", "Composition"),
    "Controllability_Score": (
        "Dynamic_Spatial_Relationship",
        "Dynamic_Attribute",
        "Motion_Order_Understanding",
        "Human_Interaction",
        "Complex_Landscape",
        "Complex_Plot",
        "Camera_Motion",
    ),
    "Commonsense_Score": ("Motion_Rationality", "Instance_Preservation"),
    "Physics_Score": ("Mechanics", "Thermotics", "Material", "Multi-View_Consistency"),
}
AGGREGATE_METRICS = (*CATEGORY_DIMENSIONS, "Total_Score")


def judge_devices(options) -> list[str]:
    """The scorer's GPU option denotes device IDs, including a single integer ID."""
    value = options.get("gpu", "0")
    values = value if isinstance(value, (list, tuple)) else str(value).split(",")
    devices = [str(item).strip() for item in values]
    if not devices or not all(devices) or len(set(devices)) != len(devices):
        raise ValueError("judge gpu must contain distinct, non-empty GPU IDs")
    return devices


def score_shards(adapter, rows, context, *, root, make_job, name, cwd=None, environment=None):
    """Run one scorer replica per GPU and return indexed raw shard results."""
    from concurrent.futures import ThreadPoolExecutor

    if not rows:
        raise ValueError("scoring requires at least one sample")
    devices = judge_devices(adapter.options)[: len(rows)]
    jobs = []
    for index, device in enumerate(devices):
        indices = tuple(range(index, len(rows), len(devices)))
        shard = root if len(devices) == 1 else root / f"shard-{index:02d}"
        job = make_job(shard, [rows[i] for i in indices])
        jobs.append((indices, device, job))

    def run(job):
        indices, device, payload = job
        result = context.call(
            adapter.scorer, payload, runtime=adapter.runtime_id, name=f"{name}-shard-{indices[0]:02d}",
            cwd=cwd or root,
            environment={**OFFLINE, **(environment or {}), "CUDA_VISIBLE_DEVICES": device},
            timeout_seconds=adapter.options.get("timeout_seconds"),
        )
        return indices, result

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(run, jobs))


def aggregate_scores(metrics):
    """Official category means; report a complete total only with all 18 scores."""
    for dimension in ALL_DIMENSIONS:
        if dimension in metrics:
            value = metrics[dimension]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"VBench2 {dimension} score must be finite and numeric")
    categories = {
        category: sum(metrics[d] for d in dimensions) / len(dimensions)
        for category, dimensions in CATEGORY_DIMENSIONS.items()
        if all(d in metrics for d in dimensions)
    }
    if len(categories) == len(CATEGORY_DIMENSIONS):
        categories["Total_Score"] = sum(categories.values()) / len(CATEGORY_DIMENSIONS)
    return categories


def result_paths(rows, dimension):
    # Upstream Diversity emits one result per prompt, keyed by its first video.
    return [
        p
        for row in rows
        if row["dimension"] == [dimension]
        for p in (
            row["video_list"][:1] if dimension == "Diversity" else row["video_list"]
        )
    ]


def dimension_mean(dimension, rows):
    values = [r["video_results"] for r in rows]
    if dimension == "Motion_Order_Understanding" and values.count(-1) > 0.9 * len(
        values
    ):
        return (
            0.0  # Official threshold applies to the full dimension, not each GPU shard.
        )
    if dimension in FILTERED_DIMENSIONS:
        values = [v for v in values if v != -1]
    return sum(values) / len(values) if values else None


def vbench_metric(raw, expected_paths, *, allow_unscored=False):
    """Reject partial, duplicated and nonnumeric official evaluator results."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise RuntimeError("VBench2 result must be [score, per_video_results]")
    score, rows = raw
    if not (score is None and allow_unscored) and (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
    ):
        raise RuntimeError("VBench2 returned a non-finite score")
    actual = [str(Path(r["video_path"]).resolve()) for r in rows]
    expected = [str(Path(p).resolve()) for p in expected_paths]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise RuntimeError(
            "VBench2 per-video results do not cover the requested subset"
        )
    for row in rows:
        value = row.get("video_results")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise RuntimeError("VBench2 returned an invalid per-video score")
    if score is None:
        if any(row["video_results"] != -1 for row in rows):
            raise RuntimeError("VBench2 omitted a score for valid videos")
        return None
    return float(score)


class VBench2(BenchmarkAdapter):
    massworld_entry = "VBench-2.0 t2v"
    tags = ("T2",)
    scorer = f"{__name__}:score_job"
    id = "vbench2"
    name = "VBench2 all 18 dimensions"
    protocol = TEXT_TO_VIDEO
    options = {
        'data': Option(path=True, default='$WORLDAAKIT_DATA/vbench2'),
        'prompt_variant': Option(str, default='raw', description='generation prompts: raw (original prompt_en), vbench2_aug or wanx_aug'),
        'judge': Option(path=True, default='$WORLDAAKIT_MODELS/lmms-lab/LLaVA-Video-7B-Qwen2', scope='evaluate'),
        'vision_tower': Option(path=True, default='$WORLDAAKIT_MODELS/google/siglip-so400m-patch14-384', scope='evaluate'),
        'qwen': Option(path=True, default='$WORLDAAKIT_MODELS/Qwen/Qwen2.5-7B-Instruct', scope='evaluate'),
        'clip': Option(path=True, default='$WORLDAAKIT_MODELS/openai/clip-vit-base-patch32', scope='evaluate'),
        'cotracker_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/facebook/cotracker/cotracker2.pth', scope='evaluate'),
        'vgg19_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/VBench2/vgg19-dcbb9e9d.pth', scope='evaluate'),
        'arcface_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Identity/resnet18_110.pth', scope='evaluate'),
        'retinaface_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/VBench2/retinaface/retinaface_resnet50.pth', scope='evaluate'),
        'raft_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/VBench2/raft_model/models/raft-things.pth', scope='evaluate'),
        'anatomy_data_root': Option(path=True, default='$WORLDAAKIT_MODELS/VBench2/YOLO-World/data', scope='evaluate'),
        'yolo_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/YOLO-World/yolo_world_v2_xl_obj365v1_goldg_cc3mlite_pretrain-5daf1395.pth', scope='evaluate'),
        'anatomy_human_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/human.pth', scope='evaluate'),
        'anatomy_face_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/face.pth', scope='evaluate'),
        'anatomy_hand_checkpoint': Option(path=True, default='$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/hand.pth', scope='evaluate'),
        'instance_adapter': Option(path=True, default='$WORLDAAKIT_MODELS/VBench2/instance_anomaly_detector/model', scope='evaluate'),
        'instance_model_root': Option(path=True, default='$WORLDAAKIT_MODELS', scope='evaluate'),
        'instance_base': Option(path=True, scope='evaluate'),
        'test_mode': Option(bool, default=False),
        'test_diversity': Option(bool, default=True),
        'samples_per_prompt': Option(),
        'diversity_samples_per_prompt': Option(),
        'seed': Option(),
    }
    runtime = Runtime(environment="vbench2")

    def runtime_for_run(self):
        assets = self.assets()
        dimensions = self.scoring_dimensions
        paths = []
        for key in asset_keys(dimensions, assets):
            if not assets.get(key):
                raise ValueError(f"VBench2 requires {key}; configure its local asset path")
            paths.append(assets[key])
        return replace(self.runtime, assets=tuple(paths), checks=(
            "import torch, cv2, decord, scenedetect; assert torch.cuda.is_available(), 'CUDA unavailable'",
            f"from {__package__}._backends.vbench2._vendor._assets import check_assets; check_assets({dimensions!r}, {assets!r})"))
    dimensions = ALL_DIMENSIONS

    @classmethod
    def test_options(cls, options, *, sample_limit=8):
        del sample_limit
        return {**super().test_options(options, sample_limit=None), "test_mode": True}

    @property
    def scoring_dimensions(self):
        return tuple(
            d
            for d in self.dimensions
            if d != "Diversity"
            or not self.options.get("test_mode")
            or self.options.get("test_diversity", True)
        )

    def repeats(self, dimension):
        key = (
            "diversity_samples_per_prompt"
            if dimension == "Diversity"
            else "samples_per_prompt"
        )
        count = self.options.get(key, 20 if dimension == "Diversity" else 1)
        minimum = 2 if dimension == "Diversity" else 1
        if isinstance(count, bool) or not isinstance(count, int) or count < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        return count

    @classmethod
    def scoring_exclusions(cls, cases, unavailable):
        groups = {}
        for case in cases:
            if case.metadata["record"]["dimension"] == ["Diversity"]:
                groups.setdefault(case.metadata["official_index"], []).append(case.id)
        excluded = {}
        for index, ids in groups.items():
            missing = [case_id for case_id in ids if case_id in unavailable]
            if missing:
                reason = (
                    f"Diversity prompt {index}: group is incomplete after generation exclusions "
                    + ", ".join(missing)
                )
                excluded.update({case_id: reason for case_id in ids if case_id not in unavailable})
        return excluded

    def case_files(self):
        variant = self.option("prompt_variant")
        if variant != "raw" and variant not in AUGMENTED:
            raise ValueError("VBench2 prompt_variant must be raw, wanx_aug or vbench2_aug")
        files = [METADATA] if variant == "raw" else [METADATA, RAW, AUGMENTED[variant]]
        root = self.path("data")
        paths = {name: root / name for name in files}
        legacy_manifest = root / "vbench2" / METADATA
        if not paths[METADATA].exists() and legacy_manifest.is_file():
            paths[METADATA] = legacy_manifest
        return paths

    def cases(self, context):
        del context
        files = self.case_files()
        rows = read_json(files[METADATA])
        variant = self.option("prompt_variant")
        prompts = generation_prompts(files, rows, variant)
        groups = []
        for dimension in self.dimensions:
            group = [
                (i, row)
                for i, row in enumerate(rows)
                if row["dimension"] == [dimension]
            ]
            if not group:
                raise ValueError(f"VBench2 metadata lacks {dimension}")
            groups.append(group)
        # Round-robin dimensions; explicit limits retain the original order.
        selected = [
            item for batch in zip_longest(*groups) for item in batch if item is not None
        ]
        counts = {d: self.repeats(d) for d in self.dimensions}
        selected = [
            (i, row, sample)
            for sample in range(max(counts.values()))
            for i, row in selected
            if sample < counts[row["dimension"][0]]
        ]
        # Draw before selecting a subset so full and test runs share seeds.
        seed = int(self.options.get("seed", 42))
        seeds = random.Random(seed).sample(range(2**31), len(selected))
        selected = [
            (*item, drawn_seed)
            for item, drawn_seed in zip(selected, seeds, strict=True)
        ]
        if self.options.get("test_mode"):
            first_indices = {group[0][0] for group in groups}
            selected = [
                item
                for item in selected
                if item[0] in first_indices
                and item[1]["dimension"][0] in self.scoring_dimensions
                and (item[2] == 0 or item[1]["dimension"] == ["Diversity"])
            ]
        limit = self.options.get("limit")
        if self.options.get("test_mode") and limit is not None and limit < len(selected):
            raise ValueError(
                f"VBench2 test mode requires {len(selected)} videos to cover selected dimensions; "
                "remove or increase limit"
            )
        selected = self.apply_limit(selected)
        diversity_counts = Counter(
            i for i, row, _, _ in selected if row["dimension"] == ["Diversity"]
        )
        if any(n != counts["Diversity"] for n in diversity_counts.values()):
            raise ValueError(
                "limit cuts a Diversity prompt group; use full mode or a limit covering complete groups"
            )
        for i, row, sample, drawn_seed in selected:
            repeats = counts[row["dimension"][0]]
            case_id = f"vbench2-{i:04d}"
            if repeats > 1:
                case_id += f"-sample-{sample}"
            yield self.case(
                case_id,
                inputs={"prompt": prompts[row["prompt_en"]]},
                parameters={"seed": drawn_seed if repeats > 1 else seed},
                metadata={"official_index": i, "sample_index": sample, "record": row, "prompt_variant": variant},
            )

    def assets(self):
        assets = {}
        for key in ASSET_OPTIONS:
            try:
                path = self.path(key, required=False)
            except ValueError:  # default below an unset $WORLDAAKIT_MODELS
                continue
            if path is not None:
                assets[key] = str(path)
        return assets

    def evaluate(self, cases, predictions, context):
        root = context.run_dir / "official" / self.id
        grouped = {}
        destinations = set()
        for case, prediction in zip(cases, predictions, strict=True):
            if case.id != prediction.case_id:
                raise ValueError("VBench2 prediction/case mismatch")
            key = case.metadata["official_index"]
            row = grouped.setdefault(key, {**case.metadata["record"], "video_list": []})
            dimension, = row["dimension"]
            sample_index = case.metadata.get("sample_index")
            stem = case.id if sample_index is None else f"{row['prompt_en'][:180]}-{sample_index}"
            filename = f"{stem}.mp4"
            if dimension not in ALL_DIMENSIONS or Path(filename).name != filename:
                raise ValueError(f"Invalid VBench2 video path for {case.id}")
            video = root.absolute() / "videos" / dimension / filename
            if video in destinations:
                raise ValueError(f"Duplicate VBench2 video name: {video}")
            destinations.add(video)
            stage_prediction(prediction, "video", video)
            row["video_list"].append(str(video))
        rows = list(grouped.values())
        if not rows:
            raise ValueError("VBench2 has no videos")
        for row in rows:
            if row["dimension"] == ["Diversity"]:
                videos = row["video_list"]
                if len(videos) != self.repeats("Diversity") or len(set(videos)) != len(
                    videos
                ):
                    raise ValueError(
                        "Diversity requires complete prompt groups of distinct videos; increase limit or use full mode"
                    )
        write_json(root / "subset.json", rows)
        raw_results, metrics = {}, {}
        dimensions = sorted({r["dimension"][0] for r in rows})

        def make_job(shard, assigned):
            manifest = shard / "subset.json"
            write_json(manifest, assigned)
            return {
                "manifest": str(manifest),
                "dimensions": sorted({r["dimension"][0] for r in assigned}),
                **self.assets(),
                "output": str(shard / "scores.json"),
            }

        shards = score_shards(
            self, rows, context, root=root, make_job=make_job, name=self.id
        )
        combined = {dimension: [] for dimension in dimensions}
        for indices, raw in shards:
            assigned = [rows[i] for i in indices]
            expected_dimensions = {r["dimension"][0] for r in assigned}
            if set(raw) != expected_dimensions:
                raise RuntimeError("VBench2 shard returned unexpected dimensions")
            for dimension, result in raw.items():
                expected = result_paths(assigned, dimension)
                vbench_metric(
                    result, expected, allow_unscored=dimension in FILTERED_DIMENSIONS
                )
                combined[dimension].extend(result[1])
        for dimension in dimensions:
            expected = [str(Path(path).resolve()) for path in result_paths(rows, dimension)]
            by_path = {
                str(Path(r["video_path"]).resolve()): r for r in combined[dimension]
            }
            if len(by_path) != len(combined[dimension]) or set(by_path) != set(
                expected
            ):
                raise RuntimeError("VBench2 shards have duplicate or missing videos")
            ordered = [by_path[p] for p in expected]
            raw = [dimension_mean(dimension, ordered), ordered]
            value = vbench_metric(
                raw, expected, allow_unscored=dimension in FILTERED_DIMENSIONS
            )
            if value is not None:
                metrics[dimension] = value
            raw_results[dimension] = raw
            write_json(root / f"{dimension}.json", raw)
        raw_path = root / "raw.json"
        write_json(raw_path, raw_results)
        sample_counts = {
            d: sorted(
                {len(row["video_list"]) for row in rows if row["dimension"] == [d]}
            )
            for d in dimensions
        }
        result = EvaluationResult(
            metrics=metrics,
            artifacts={"raw": file_artifact("core.json", raw_path)},
            metadata={
                "protocol_complete": False,
                "prompt_variant": self.option("prompt_variant"),
                "test_mode": bool(self.options.get("test_mode"))
                or self.options.get("limit") == 8,
                "samples": len(cases),
                "generations_per_prompt": {
                    d: values[0] if len(values) == 1 else values
                    for d, values in sample_counts.items()
                },
                "configured_generations_per_prompt": {
                    d: self.repeats(d) for d in dimensions
                },
                "scoring_units": {d: len(combined[d]) for d in dimensions},
                "unscored_dimensions": {
                    d: "No videos passed the official prerequisite filter"
                    for d in dimensions
                    if d not in metrics
                },
                "evaluated_dimensions": dimensions,
                "official_revision": VBENCH_REVISION,
                "diversity_temporal_alignment": [
                    row["temporal_alignment"]
                    for row in raw_results.get("Diversity", [None, []])[1]
                    if "temporal_alignment" in row
                ],
                "note": "Dimension scores; sampling counts are recorded above. No official leaderboard claim or aggregate score.",
            },
        )
        result = self.finalize_result(result)
        write_json(root / "summary.json", result.metrics)
        return result


    def finalize_result(self, result):
        metrics = {k: v for k, v in result.metrics.items() if k not in AGGREGATE_METRICS}
        missing = [d for d in ALL_DIMENSIONS if d not in metrics]
        return replace(
            result,
            metrics={**metrics, **aggregate_scores(metrics)},
            metadata={
                **result.metadata,
                "aggregation": {
                    "method": "mean_of_five_category_means",
                    "scale": "0-1",
                    "complete": not missing,
                    "missing_dimensions": missing,
                    "scope": "test_subset"
                    if self.options.get("test_mode") or result.metadata.get("test_mode")
                    else "configured_samples",
                    "leaderboard_revision": LEADERBOARD_REVISION,
                    "missing_score_policy": "omit incomplete categories and total",
                },
                "note": "Category means and Total_Score use the official formula when all constituent scores are available. Sampling counts and protocol_complete still determine comparability.",
            },
        )


def score_job(job):
    # Each shard owns one visible GPU; it is not part of the parent torchrun job.
    for key in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        os.environ.pop(key, None)
    result = {
        dimension: score_dimension(job, dimension) for dimension in job["dimensions"]
    }
    write_json(job["output"], result)
    return result


def score_dimension(job, dimension):
    """Use the upstream compute functions; supply explicit local media paths."""
    import importlib
    import torch

    if dimension not in ALL_DIMENSIONS:
        raise ValueError(f"VBench2 dimension is not integrated: {dimension}")
    modules = {key: job.get(key) for key in ASSET_OPTIONS}
    modules["llava"] = job.get("judge")
    module_name = dimension.lower().replace("-", "_")
    scorer = importlib.import_module(f"._backends.vbench2._vendor.{module_name}", __package__)
    import decord
    import gc

    # Upstream scorers run in separate processes; reset their global decoder
    # mode when sharing one shard process across multiple dimensions.
    bridge = (
        "torch"
        if dimension in {"Camera_Motion", "Human_Identity", "Multi-View_Consistency"}
        else "native"
    )
    decord.bridge.set_bridge(bridge)
    try:
        score, rows = getattr(scorer, f"compute_{module_name}")(
            job["manifest"], torch.device("cuda"), modules
        )
    finally:
        decord.bridge.set_bridge("native")
        gc.collect()
        torch.cuda.empty_cache()

    def native(value):
        if isinstance(value, dict):
            return {k: native(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [native(v) for v in value]
        return value.item() if hasattr(value, "item") else value

    result = native([score, rows])
    expected = result_paths(read_json(job["manifest"]), dimension)
    vbench_metric(result, expected, allow_unscored=dimension in FILTERED_DIMENSIONS)
    return result

"""EWMBench embodied world model evaluation through the official evaluator.

The official pipeline scores frame folders, not MP4 files, and expects one
dataset tree per evaluated model plus a ground-truth tree that the gripper
tracker writes into. Both trees are materialized inside the run directory so
the official dataset stays read-only.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import yaml

from ._shared.scoring import ScoredBenchmark
from worldaakit.contracts import ArtifactBundle, Case, EvaluationResult
from worldaakit.io import read_json, slugify, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime

from ._backends.ewmbench import caption, shards
from ._shared.official import file_artifact, stage_prediction

SOURCE = {"id": "ewmbench-source", "url": "https://github.com/AgibotTech/EWMBench.git",
          "revision": "3a5531c0e6b6be51431251ed5617b9e48c852098"}

class EWMBench(ScoredBenchmark):
    id = "ewmbench"
    name = "EWMBench"
    protocol = IMAGE_TEXT_TO_VIDEO
    massworld_entry = "EWMBench"
    tags = ("T3", "video-generation", "embodied", "manipulation", "trajectory")
    metadata = {
        "caption_judge": "Qwen/Qwen2.5-VL-7B-Instruct",
        "official_episodes": 21,
        "official_trials": 3,
        "official_samples": 63,
        "dimensions": (
            "diversity",
            "scene_consistency",
            "trajectory_consistency",
            "semantics",
        ),
        "aggregation": "trial means; diversity averages episodes; scene consistency averages frame comparisons",
    }
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/ewmbench/gt_dataset"),
        "dinov2": Option(
            path=True,
            default="$WORLDAAKIT_MODELS/agibot-world/EWMBench-model/dinov2-EWMBench-v0.1.pth",
            scope="evaluate",
        ),
        "clip_vit_b32": Option(
            path=True,
            default="$WORLDAAKIT_MODELS/openai/ViT-B-32.pt",
            scope="evaluate",
        ),
        "clip_vit_b16": Option(
            path=True,
            default="$WORLDAAKIT_MODELS/openai/clip-vit-base-patch16",
            scope="evaluate",
        ),
        "yolo_world": Option(
            path=True,
            default="$WORLDAAKIT_MODELS/agibot-world/EWMBench-model/yoloworld-EWMBench-v0.1.pt",
            scope="evaluate",
        ),
        "dimensions": Option(scope="evaluate"),
        "trials": Option(int, default=3),
        "seed": Option(int, default=42),
        "expected_episodes": Option(int),
        "master_port": Option(int, default=29500, scope="runtime"),
    }
    runtime = Runtime(
        environment="worldaakit-ewmbench",
        binaries=("ffmpeg",),
        imports=("torch", "torchvision", "transformers", "cv2", "decord", "av",
                 "ultralytics", "omegaconf", "clip", "fastdtw", "torchmetrics", "json_repair"),
        sources=(SOURCE,),
        isolate=False,
    )
    scorers = caption.SCORERS
    dataset_name = "worldaakit"
    dimension_columns = {
        "scene_consistency": ("scene_consistency",),
        "trajectory_consistency": ("hsd", "dyn", "ndtw"),
        "semantics": ("BLEUScore", "CLIPScore", "logic_constraints"),
        "diversity": ("diversity",),
    }
    checkpoint_options = (
        "dinov2",
        "clip_vit_b32",
        "clip_vit_b16",
        "yolo_world",
    )

    def __init__(self, options=None):
        super().__init__(options)
        self.scorers = dict(type(self).scorers) if "semantics" in self._dimensions() else {}

    def _root(self) -> Path:
        return self.path("data")

    def _repo(self) -> Path:
        return self.source_path(SOURCE["id"])

    def runtime_for_run(self):
        names = {"scene_consistency": "dinov2", "diversity": "clip_vit_b32", "semantics": "clip_vit_b16"}
        assets = ["{data}"] + ["{" + names[dimension] + "}" for dimension in self._dimensions() if dimension in names]
        if "trajectory_consistency" in self._dimensions():
            assets.append("{yolo_world}")
        return replace(self.runtime, assets=tuple(assets))

    def _dimensions(self) -> tuple[str, ...]:
        value = self.options.get("dimensions", self.metadata["dimensions"])
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        selected = tuple(str(item) for item in value)
        unknown = sorted(set(selected) - set(self.dimension_columns))
        if not selected or unknown:
            raise ValueError(
                "EWMBench dimensions must be a non-empty subset of "
                f"{sorted(self.dimension_columns)}; got {list(selected)}"
            )
        return selected

    def _trials(self) -> int:
        trials = int(self.options.get("trials", self.metadata["official_trials"]))
        if trials < 1:
            raise ValueError("EWMBench trials must be a positive integer")
        if "diversity" in self._dimensions() and trials < 2:
            raise ValueError("EWMBench diversity needs at least two trials per episode")
        return trials

    @staticmethod
    def _prompt_file(directory: Path) -> Path:
        # The published dataset names the text introduction.txt. Local generation
        # scripts in the official repo also accept prompt.txt.
        for name in ("introduction.txt", "prompt.txt"):
            candidate = directory / "prompt" / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            "EWMBench prompt not found "
            f"(expected prompt/introduction.txt): {directory}"
        )

    def _episodes(self) -> list[tuple[str, str]]:
        root = self._root()
        if not root.is_dir():
            raise FileNotFoundError(f"EWMBench ground-truth data not found: {root}")
        episodes: list[tuple[str, str]] = []
        for task in sorted(path.name for path in root.iterdir() if path.is_dir()):
            for episode in sorted(
                path.name for path in (root / task).iterdir() if path.is_dir()
            ):
                directory = root / task / episode
                image = directory / "prompt" / "init_frame.png"
                frames = directory / "video"
                missing = [str(image)] if not image.is_file() else []
                try:
                    self._prompt_file(directory)
                except FileNotFoundError:
                    missing.append(str(directory / "prompt" / "introduction.txt"))
                if not frames.is_dir():
                    missing.append(str(frames))
                if missing:
                    raise FileNotFoundError(
                        f"EWMBench episode {task}/{episode} lacks: {sorted(missing)}"
                    )
                episodes.append((task, episode))
        expected = int(
            self.options.get("expected_episodes", self.metadata["official_episodes"])
        )
        if len(episodes) != expected:
            raise ValueError(
                f"expected {expected} EWMBench episodes, found {len(episodes)}"
            )
        return self.apply_limit(episodes)

    def cases(self, context):
        del context
        root = self._root()
        trials = self._trials()
        seed = int(self.options.get("seed", 42))
        for task, episode in self._episodes():
            directory = root / task / episode
            prompt = self._prompt_file(directory).read_text(encoding="utf-8").strip()
            if not prompt:
                raise ValueError(f"EWMBench prompt is empty: {task}/{episode}")
            for trial in range(1, trials + 1):
                yield self.case(
                    f"{task}-{episode}-t{trial}",
                    inputs={
                        "prompt": prompt,
                        "image": directory / "prompt" / "init_frame.png",
                    },
                    # The official preprocessing resizes every frame to 640x480,
                    # so generating at that size avoids a second resampling pass.
                    # Trials differ only by seed; EWMBench leaves the remaining
                    # generation settings to the evaluated model.
                    parameters={"width": 640, "height": 480, "seed": seed + trial - 1},
                    metadata={"task": task, "episode": episode, "trial": trial},
                )

    def _config(self, official: Path) -> Path:
        checkpoints = {name: self.path(name) for name in self.checkpoint_options}
        config = {
            "model_name": self.dataset_name,
            "data": {
                "gt_path": str(official / "gt_dataset"),
                "val_base": str(official / f"{self.dataset_name}_dataset"),
            },
            "save_path": str(official / "output"),
            "ckpt": {
                "scene_consistency": str(checkpoints["dinov2"]),
                "diversity": str(checkpoints["clip_vit_b32"]),
                "semantics": {
                    "caption": "role:caption_judge",
                    "CLIP": str(checkpoints["clip_vit_b16"]),
                },
                "yolo_world_ckpt": str(checkpoints["yolo_world"]),
            },
        }
        path = official / "config.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(config, sort_keys=True, allow_unicode=True),
            encoding="utf-8",
        )
        return path

    def _stage(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
        official: Path,
    ) -> None:
        root = self._root()
        dataset = official / f"{self.dataset_name}_dataset"
        for index, (case, prediction) in enumerate(
            zip(cases, predictions, strict=True), start=1
        ):
            task = str(case.metadata["task"])
            episode = str(case.metadata["episode"])
            trial = str(case.metadata["trial"])
            reference = official / "gt_dataset" / task / episode / "video"
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.unlink(missing_ok=True)
            reference.symlink_to((root / task / episode / "video").resolve(), target_is_directory=True)
            video = stage_prediction(
                prediction, "video", official / "predictions" / f"{case.id}.mp4"
            )
            frames = dataset / task / episode / trial / "video"
            frames.mkdir(parents=True, exist_ok=True)
            context.command(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(video),
                    "-qscale:v",
                    "2",
                    "-start_number",
                    "0",
                    str(frames / "frame_%05d.jpg"),
                ],
                runtime=self.runtime_id,
                name=f"ewmbench-frames-{slugify(case.id, 64)}",
                timeout_seconds=self.options.get("timeout_seconds"),
            )
            if not any(frames.iterdir()):
                raise RuntimeError(f"no frames extracted for case {case.id}")
            context.report_progress(
                index, len(cases), description="EWMBench frame extraction", unit="clips"
            )

    def _environment(self, gpu=None, rank=0) -> dict[str, str]:
        environment = {
            **OFFLINE,
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": str(int(self.options.get("master_port", 29500)) + rank),
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "1",
        }
        if gpu is not None:
            environment["CUDA_VISIBLE_DEVICES"] = gpu
        return environment

    def _summarize(self, raw: dict, dimensions: tuple[str, ...]) -> dict[str, float]:
        metrics: dict[str, float] = {}
        if "scene_consistency" in dimensions:
            value = raw.get("scene_consistency")
            if not isinstance(value, list) or not value:
                raise RuntimeError("official EWMBench scene_consistency is missing")
            metrics["scene_consistency"] = float(value[0])
        if "trajectory_consistency" in dimensions:
            trials = self._trial_records(raw, "trajectory_consistency")
            for key in ("hsd", "dyn", "ndtw"):
                metrics[f"trajectory.{key}"] = mean(
                    record[key] for record in trials if key in record
                )
        if "semantics" in dimensions:
            trials = self._trial_records(raw, "semantics")
            metrics["semantics.bleu"] = mean(
                record["BLEUScore"] for record in trials if "BLEUScore" in record
            )
            metrics["semantics.clip"] = mean(
                record["CLIPScore"] for record in trials if "CLIPScore" in record
            )
            # The official CSV merge keys logic constraints with a stale trial id,
            # so read the evaluator's raw per-sample verdicts instead.
            metrics["semantics.logic_constraints"] = self._logic_score(raw, len(trials))
        if "diversity" in dimensions:
            diversity = raw.get("diversity")
            if not isinstance(diversity, dict) or not diversity:
                raise RuntimeError("official EWMBench diversity output is missing")
            metrics["diversity"] = mean(
                value
                for episodes in diversity.values()
                for value in episodes.values()
            )
        return metrics

    @staticmethod
    def _logic_score(raw: dict, expected: int) -> float:
        # Upstream copies Overall_Constraints verbatim and skips missing verdicts.
        logics = raw.get("logics")
        if not isinstance(logics, dict) or not logics:
            raise RuntimeError("official EWMBench logics output is missing")
        if len(logics) != expected:
            raise RuntimeError(f"EWMBench expected {expected} logic verdicts, got {len(logics)}")
        passed = 0
        for sample_id, verdict in logics.items():
            if isinstance(verdict, str):
                verdict = verdict.strip().lower()
            if verdict in (True, "true", "1"):
                passed += 1
            elif verdict not in (False, "false", "0"):
                raise RuntimeError(f"EWMBench invalid logic verdict for {sample_id}: {verdict!r}")
        return passed / expected

    def finalize_result(self, result: EvaluationResult) -> EvaluationResult:
        """Recompute legacy cached scores that treated all nonempty strings as true."""
        key = "semantics.logic_constraints"
        raw = result.artifacts.get("raw")
        if key not in result.metrics or raw is None or raw.uri is None:
            return result
        scores = read_json(Path(raw.uri))
        expected = (
            round(result.metrics["coverage"] * self.metadata["official_samples"])
            if "coverage" in result.metrics
            else len(self._trial_records(scores, "semantics"))
        )
        return replace(result, metrics={**result.metrics, key: self._logic_score(scores, expected)})

    @staticmethod
    def _trial_records(raw: dict, dimension: str) -> list[dict]:
        value = raw.get(dimension)
        if not isinstance(value, dict) or not value:
            raise RuntimeError(f"official EWMBench {dimension} output is missing")
        return [
            record
            for episodes in value.values()
            for trials in episodes.values()
            for record in trials.values()
        ]

    def _run_shard(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
        official: Path,
        gpu,
        rank: int,
    ) -> None:
        repository = self.source_view(SOURCE["id"], official / "source")
        caption.adapt(self._repo() / "EWMBench/caption.py", repository / "EWMBench/caption.py")
        dimensions = self._dimensions()
        self._stage(cases, predictions, context, official)
        config = self._config(official)
        environment = self._environment(gpu, rank)
        scripts = ["video_resize.py"]
        if "trajectory_consistency" in dimensions:
            scripts.append("detection_tracking.py")
        for script in scripts:
            context.command(
                [
                    str(repository / "processing" / script),
                    "--config_path",
                    str(config),
                ],
                runtime=self.runtime_id,
                name=f"ewmbench-shard{rank}-{script.removesuffix('.py')}",
                cwd=repository,
                environment=environment,
                python=True,
                timeout_seconds=self.options.get("timeout_seconds"),
            )
        if "semantics" in dimensions:
            caption.evaluate(self, context, official, cases)
        context.command(
            [
                str(repository / "evaluate.py"),
                "--dimension",
                *dimensions,
                "--config_path",
                str(config),
                "--overwrite",
            ],
            runtime=self.runtime_id,
            name=f"ewmbench-shard{rank}-evaluator",
            cwd=repository,
            environment=environment,
            python=True,
            timeout_seconds=self.options.get("timeout_seconds"),
        )

    @classmethod
    def scoring_exclusions(cls, cases, unavailable):
        incomplete = {(case.metadata["task"], case.metadata["episode"])
                      for case in cases if case.id in unavailable}
        return {case.id: "EWMBench needs all trials of this episode"
                for case in cases if (case.metadata["task"], case.metadata["episode"]) in incomplete
                and case.id not in unavailable}

    def evaluate(self, cases, predictions, context) -> EvaluationResult:
        official = context.run_dir / "official" / self.id
        dimensions = self._dimensions()
        raw = shards.evaluate(self, cases, predictions, context, official)
        raw_path = official / "results.json"
        write_json(raw_path, raw)
        metrics = self._summarize(read_json(raw_path), dimensions)
        metrics["coverage"] = len(cases) / int(self.metadata["official_samples"])
        summary_path = official / "summary.json"
        write_json(summary_path, metrics)
        artifacts = {
            "raw": file_artifact("core.json", raw_path),
            "summary": file_artifact("core.json", summary_path),
        }
        return EvaluationResult(
            metrics=metrics,
            artifacts=artifacts,
            metadata={
                "dimensions": list(dimensions),
                "trials": self._trials(),
                "aggregation": self.metadata["aggregation"],
                "protocol_complete": len(cases)
                == int(self.metadata["official_samples"])
                and self._trials() == self.metadata["official_trials"]
                and set(dimensions) == set(self.metadata["dimensions"]),
            },
        )


def mean(values):
    values = [float(value) for value in values]
    if not values:
        raise RuntimeError("cannot average an empty metric list")
    return sum(values) / len(values)


__all__ = ["EWMBench"]

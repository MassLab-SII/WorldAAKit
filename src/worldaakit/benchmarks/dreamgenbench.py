"""DreamGen Bench (EVAL-175) scored by the official GR00T-Dreams judges.

Instruction Following and Physics Alignment I come from the official Qwen2.5-VL
scripts. Physics Alignment II uses the official VideoCon-Physics entailment
model, which pins an incompatible Transformers release and therefore runs in a
second environment. The reported Physics Alignment average only appears when
both halves ran.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from ._shared.scoring import ScoredBenchmark
from ._backends.dreamgenbench.qwen_judge import DreamGenQwenJudge
from ._backends.dreamgenbench.physics_judge import VideoConPhysics
from worldaakit.contracts import ArtifactBundle, Case, EvaluationResult
from worldaakit.io import write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import Runtime

from ._backends.dreamgenbench import judge as native_judge
from ._shared.official import file_artifact, stage_prediction

SOURCE = {"id": "dreamgenbench-source", "url": "https://github.com/NVIDIA/GR00T-Dreams.git",
          "revision": "ec3881d44545016871997f8e17dd15f1d792e91d"}

class DreamGenBench(ScoredBenchmark):
    id = "dreamgenbench"
    name = "DreamGen Bench"
    protocol = IMAGE_TEXT_TO_VIDEO
    massworld_entry = "DreamGen Bench"
    tags = ("T3", "video-generation", "embodied", "humanoid", "instruction-following")
    metadata = {
        "dataset": "nvidia/EVAL-175",
        "judge": "Qwen/Qwen2.5-VL-7B-Instruct",
        "physics_judge": "videophysics/videocon_physics",
        "embodiment": "Fourier GR1-T2",
        "official_split_samples": {
            "gr1_object": 50,
            "gr1_behavior": 47,
            "gr1_env": 29,
        },
        "official_samples": 126,
        "aggregation": "per-split mean of binary judgements, reported in percent",
    }
    options = {
        "data": Option(path=True, default="$WORLDAAKIT_DATA/eval-175"),
        "splits": Option(),
        "seed": Option(int, default=42),
        "expected_samples": Option(int),
        "zeroshot": Option(bool, default=False, scope="evaluate"),
        "judge_seed": Option(int, default=0, scope="evaluate"),
    }
    runtime = Runtime(
        environment="worldaakit-dreamgen", sources=(SOURCE,), isolate=False,
        imports=("cv2", "numpy", "decord", "PIL"),
    )
    scorers = {
        "judge": (
            (DreamGenQwenJudge, "default", ('text', 'sampling_state')),
        ),
        "physics_judge": (
            (VideoConPhysics, "default", ('probabilities', 'tables')),
        ),
    }
    official_splits = ("gr1_object", "gr1_behavior", "gr1_env")

    def _root(self) -> Path:
        return self.path("data")

    def _repo(self) -> Path:
        return self.source_path(SOURCE["id"])

    def runtime_for_run(self):
        return replace(self.runtime, assets=("{data}",))

    def _splits(self) -> tuple[str, ...]:
        value = self.options.get("splits", self.official_splits)
        if isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        selected = tuple(str(item) for item in value)
        unknown = sorted(set(selected) - set(self.official_splits))
        if not selected or unknown:
            raise ValueError(
                "DreamGen Bench splits must be a non-empty subset of "
                f"{list(self.official_splits)}; got {list(selected)}"
            )
        return tuple(item for item in self.official_splits if item in selected)

    def _prompts(self) -> list[tuple[str, str, Path, str]]:
        root = self._root()
        rows: list[tuple[str, str, Path, str]] = []
        for split in self._splits():
            directory = root / split
            if not directory.is_dir():
                raise FileNotFoundError(f"EVAL-175 split not found: {directory}")
            images = sorted(directory.glob("*.png"))
            if not images:
                raise FileNotFoundError(f"EVAL-175 split has no images: {directory}")
            for image in images:
                instruction = image.with_suffix(".txt")
                if not instruction.is_file():
                    raise FileNotFoundError(
                        f"EVAL-175 image lacks an instruction file: {instruction}"
                    )
                text = instruction.read_text(encoding="utf-8").strip()
                if not text:
                    raise ValueError(f"EVAL-175 instruction is empty: {instruction}")
                if "_" not in image.stem:
                    raise ValueError(
                        "EVAL-175 file names must follow '{index}_{instruction}': "
                        f"{image.name}"
                    )
                rows.append((split, image.stem, image.resolve(), text))
        default = sum(
            int(self.metadata["official_split_samples"][split])
            for split in self._splits()
        )
        expected = int(self.options.get("expected_samples", default))
        if len(rows) != expected:
            raise ValueError(
                f"expected {expected} DreamGen Bench prompts, found {len(rows)}"
            )
        limit = self.options.get("limit")
        return rows[: int(limit)] if limit is not None else rows

    def cases(self, context):
        del context
        seed = int(self.options.get("seed", 42))
        counters: dict[str, int] = {}
        for split, stem, image, instruction in self._prompts():
            index = counters.get(split, 0)
            counters[split] = index + 1
            yield self.case(
                f"{split}-{index:03d}",
                inputs={"prompt": instruction, "image": image},
                # The official zero-shot reference generation uses 49 frames at
                # 8 FPS with 50 steps and guidance 6.0.
                parameters={
                    "frames": 49,
                    "fps": 8,
                    "steps": 50,
                    "guidance": 6.0,
                    "seed": seed,
                },
                metadata={"split": split, "stem": stem, "instruction": instruction},
            )

    def _pa_two(self, context, videos: dict[str, str]) -> float:
        ordered = sorted(videos.items())
        result = self.judges["physics_judge"].invoke({
            "videos": [Path(video) for video, _ in ordered],
            "captions": [caption for _, caption in ordered],
        })
        values = result.outputs["probabilities"].data
        if (not isinstance(values, list) or len(values) != len(ordered)
                or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                       or not 0 <= value <= 1 for value in values)):
            raise RuntimeError("VideoCon-Physics did not score every video")
        return 100 * mean(values)

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ) -> EvaluationResult:
        official = context.run_dir / "official" / self.id
        staged: dict[str, dict[str, str]] = {}
        for case, prediction in zip(cases, predictions, strict=True):
            split = str(case.metadata["split"])
            video = official / "videos" / split / f"{case.metadata['stem']}.mp4"
            stage_prediction(prediction, "video", video)
            staged.setdefault(split, {})[str(video)] = str(case.metadata["instruction"])

        instruction, physics_one = native_judge.evaluate(self, context, official, staged)
        physics_two = {split: self._pa_two(context, videos) for split, videos in sorted(staged.items())}

        weights = {split: len(videos) for split, videos in staged.items()}
        metrics = {
            "instruction_following": self._micro(instruction, weights),
            "physics_alignment.pa_i": self._micro(physics_one, weights),
            "coverage": len(cases) / int(self.metadata["official_samples"]),
        }
        for split in sorted(staged):
            metrics[f"instruction_following.{split}"] = instruction[split]
            metrics[f"physics_alignment.pa_i.{split}"] = physics_one[split]
        if physics_two:
            metrics["physics_alignment.pa_ii"] = self._micro(physics_two, weights)
            for split in sorted(staged):
                metrics[f"physics_alignment.pa_ii.{split}"] = physics_two[split]
            metrics["physics_alignment"] = 0.5 * (
                metrics["physics_alignment.pa_i"] + metrics["physics_alignment.pa_ii"]
            )
        summary_path = official / "summary.json"
        write_json(summary_path, metrics)
        return EvaluationResult(
            metrics=metrics,
            artifacts={"summary": file_artifact("core.json", summary_path)},
            metadata={
                "physics_alignment_complete": bool(physics_two),
                "prompt_policy": "zeroshot"
                if bool(self.options.get("zeroshot", False))
                else "in-domain",
                "split_samples": weights,
                "aggregation": self.metadata["aggregation"],
                "protocol_complete": len(cases)
                == int(self.metadata["official_samples"]),
            },
        )

    @staticmethod
    def _micro(values: dict[str, float], weights: dict[str, int]) -> float:
        total = sum(weights[split] for split in values)
        if not total:
            raise RuntimeError("DreamGen Bench produced no scored videos")
        return sum(values[split] * weights[split] for split in values) / total


def mean(values):
    values = [float(value) for value in values]
    if not values:
        raise RuntimeError("cannot average an empty metric list")
    return sum(values) / len(values)


__all__ = ["DreamGenBench"]

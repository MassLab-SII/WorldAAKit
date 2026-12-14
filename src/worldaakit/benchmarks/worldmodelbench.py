from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from ._shared.scoring import ScoredBenchmark
from ._backends.worldmodelbench import judge
from worldaakit.contracts import ArtifactBundle, Case, EvaluationResult
from worldaakit.io import read_json, write_json
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_VIDEO
from worldaakit.runtime import Runtime

from ._shared.official import file_artifact, local_artifact


class _WorldModelBench(ScoredBenchmark):
    """The official eight questions per video, asked of the ``judge`` role using the pinned
    upstream ``evaluation.py`` prompt templates placed in ``data`` (``$WORLDAAKIT_DATA/worldmodelbench/evaluation.py``).
    The official judge is VILA-EWM Qwen2 1.5B (``vila-ewm-qwen2-1.5b``, the default)."""

    options = {
        'data': Option(path=True, default='$WORLDAAKIT_DATA/worldmodelbench'),
        'expected_samples': Option(),
    }
    scorers = judge.SCORERS
    runtime = Runtime(assets=("{data}/worldmodelbench.json",))
    massworld_entry = "WorldModelBench"
    tags = ("T2", "video-generation", "physics", "common-sense")
    metadata = {"official_samples": 350}
    mode = ""

    def _root(self) -> Path:
        return self.path("data")

    def _rows(self) -> list[dict]:
        path = self._root() / "worldmodelbench.json"
        if not path.is_file():
            raise FileNotFoundError(f"WorldModelBench data not found: {path}")
        rows = read_json(path)
        expected = int(self.options.get("expected_samples", 350))
        if not isinstance(rows, list) or len(rows) != expected:
            raise ValueError(
                f"expected {expected} WorldModelBench samples, found {len(rows)}"
            )
        required = {
            "domain",
            "subdomain",
            "text_first_frame",
            "text_instruction",
            "first_frame",
        }
        for index, row in enumerate(rows):
            missing = required - set(row)
            if missing:
                raise ValueError(f"sample {index} lacks fields: {sorted(missing)}")
            image = self._root() / row["first_frame"]
            if not image.is_file():
                raise FileNotFoundError(f"first frame not found: {image}")
        names = [Path(row["first_frame"]).stem for row in rows]
        if len(set(names)) != len(names):
            raise ValueError("WorldModelBench first-frame basenames must be unique")
        limit = self.options.get("limit")
        return rows[: int(limit)] if limit is not None else rows

    def cases(self, context):
        del context
        for index, row in enumerate(self._rows()):
            prompt = (
                " ".join((row["text_first_frame"], row["text_instruction"]))
                if self.mode == "t2v"
                else row["text_instruction"]
            )
            inputs = {"prompt": prompt}
            if self.mode == "i2v":
                inputs["image"] = self._root() / row["first_frame"]
            yield self.case(
                f"worldmodelbench-{index:03d}",
                inputs=inputs,
                parameters={
                    "seed": 42,
                    "width": 720,
                    "height": 480,
                    "frames": 49,
                    "fps": 8,
                    "steps": 50,
                    "guidance": 6.0,
                },
                metadata={
                    "official_index": index,
                    "video_name": Path(row["first_frame"]).stem,
                    "record": row,
                },
            )

    @staticmethod
    def _mean(values) -> float:
        if not values:
            raise RuntimeError("WorldModelBench metric list is empty")
        if any(not math.isfinite(float(value)) for value in values):
            raise RuntimeError("WorldModelBench returned non-finite scores")
        return sum(float(value) for value in values) / len(values)

    def _metrics(self, raw: dict, count: int) -> dict[str, float]:
        preds = raw.get("preds", {})
        accs = raw.get("accs", {})
        instruction = accs.get("instruction", [])
        common = accs.get("common_sense", [])
        physics = accs.get("physical_laws", [])
        if (
            len(preds) != count
            or len(instruction) != count
            or len(common) != 2 * count
            or len(physics) != 5 * count
        ):
            raise RuntimeError("official WorldModelBench result has invalid coverage")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0 <= value <= 3
            for value in instruction
        ) or any(
            not isinstance(value, (int, float)) or value not in (0, 1)
            for value in (*common, *physics)
        ):
            raise RuntimeError("WorldModelBench returned invalid scores")
        frame = self._mean(common[0::2])
        temporal = self._mean(common[1::2])
        names = ("newton", "deformation", "fluid", "penetration", "gravity")
        physical = {
            name: self._mean(physics[index::5]) for index, name in enumerate(names)
        }
        instruction_score = self._mean(instruction)
        common_total = frame + temporal
        physics_total = sum(physical.values())
        return {
            "instruction_following": instruction_score,
            "common_sense.frame": frame,
            "common_sense.temporal": temporal,
            "common_sense.total": common_total,
            **{f"physics_adherence.{key}": value for key, value in physical.items()},
            "physics_adherence.total": physics_total,
            "total": instruction_score + common_total + physics_total,
            "coverage": count / int(self.metadata["official_samples"]),
        }

    def finalize_result(self, result: EvaluationResult) -> EvaluationResult:
        raw = result.artifacts.get("raw")
        if raw is None or raw.uri is None:
            return result
        scores = read_json(Path(raw.uri))
        expected = (
            round(result.metrics["coverage"] * int(self.metadata["official_samples"]))
            if "coverage" in result.metrics
            else len(scores.get("preds", {}))
        )
        return replace(
            result,
            metrics=self._metrics(scores, expected),
            metadata={
                **result.metadata,
                "aggregation": {
                    "total": "instruction_following + common_sense.total + physics_adherence.total",
                    "scale": "0-10",
                    "missing_score_policy": "official parsing; reject incomplete or invalid accs",
                },
            },
        )

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context,
    ) -> EvaluationResult:
        official = context.run_dir / "official" / self.id
        rows = []
        for case, prediction in zip(cases, predictions, strict=True):
            if prediction.case_id != case.id:
                raise ValueError(f"WorldModelBench prediction does not match {case.id}")
            local_artifact(prediction, "video")
            rows.append(dict(case.metadata["record"]))
        raw = judge.evaluate(self.judges["judge"], rows, predictions, self._root() / "evaluation.py")
        raw["model_name"] = context.model_spec.id
        raw_path = official / "raw.json"
        write_json(raw_path, raw)
        raw = read_json(raw_path)
        metrics = self._metrics(raw, len(cases))
        write_json(official / "summary.json", metrics)
        return EvaluationResult(
            metrics=metrics,
            artifacts={"raw": file_artifact("core.json", raw_path)},
            metadata={
                "mode": self.mode,
                "protocol_complete": len(cases)
                == int(self.metadata["official_samples"]),
            },
        )


class WorldModelBenchT2V(_WorldModelBench):
    id = "worldmodelbench-t2v"
    name = "WorldModelBench T2V"
    protocol = TEXT_TO_VIDEO
    mode = "t2v"


class WorldModelBenchI2V(_WorldModelBench):
    id = "worldmodelbench-i2v"
    name = "WorldModelBench I2V"
    protocol = IMAGE_TEXT_TO_VIDEO
    mode = "i2v"


__all__ = ["WorldModelBenchI2V", "WorldModelBenchT2V"]

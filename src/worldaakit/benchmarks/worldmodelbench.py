from __future__ import annotations

import ast
import hashlib
import math
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ._shared.scoring import ScoredBenchmark
from ._backends.worldmodelbench.judge import VilaEWM
from ._shared.chat_judges import OpenAIChat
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
    scorers = {
        "judge": (
            (VilaEWM, "default", ('text',)),
            (OpenAIChat, "default", ('text',)),
        ),
    }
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
        templates, question_pool = load_upstream_prompts(self._root() / "evaluation.py")
        questions = judge_questions(rows, templates=templates, question_pool=question_pool)
        replies = self.judges["judge"].invoke_many(
            [{"prompt": prompt, "video": predictions[index].outputs["video"]} for index, _, prompt in questions])
        raw = score_responses(rows, questions, [reply.outputs["text"].data for reply in replies])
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


# Local implementation of the WorldModelBench evaluation runner and response parser.
# Official prompt templates and question pool are loaded at scoring time from the pinned
# upstream evaluation.py placed by the user in ``$WORLDAAKIT_DATA/worldmodelbench/evaluation.py``.
EVALUATION_PY_COMMIT = "00b7aa17a05f9fd1ab5c8f66bcf476d04c9c33bf"
EVALUATION_PY_SHA256 = "f77747cb500b5eab678387d500bf35cf32e4dff3e5a92f5921356581e55f6203"
EVALUATION_PY_URL = (
    f"https://raw.githubusercontent.com/WorldModelBench-Team/WorldModelBench/"
    f"{EVALUATION_PY_COMMIT}/evaluation.py"
)


class EvaluationType(Enum):
    INSTRUCTION = "instruction"
    PHYSICAL_LAWS = "physical_laws"
    COMMON_SENSE = "common_sense"


def _eval_prompt_ast(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [_eval_prompt_ast(item) for item in node.elts]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "strip"
        and not node.args
        and not node.keywords
    ):
        value = _eval_prompt_ast(node.func.value)
        if not isinstance(value, str):
            raise ValueError("expected string literal before .strip() in WorldModelBench evaluation.py")
        return value.strip()
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "value"
        and isinstance(node.value, ast.Attribute)
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "EvaluationType"
    ):
        return EvaluationType[node.value.attr].value
    if isinstance(node, ast.Dict):
        return {
            _eval_prompt_ast(k): _eval_prompt_ast(v)
            for k, v in zip(node.keys, node.values, strict=True)
        }
    raise ValueError(f"unsupported expression in WorldModelBench evaluation.py: {ast.dump(node)}")


def load_upstream_prompts(
    path: Path | str,
    *,
    verify_sha256: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Optional[List[str]]]]:
    """Load prompt templates and question pool via AST from the pinned upstream ``evaluation.py``."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(
            f"WorldModelBench upstream evaluation.py not found: {target}\n"
            f"Download the pinned file with:\n"
            f"  curl -fsSL {EVALUATION_PY_URL} -o {target}"
        )
    raw = target.read_bytes()
    if verify_sha256:
        actual = hashlib.sha256(raw).hexdigest()
        if actual != EVALUATION_PY_SHA256:
            raise ValueError(
                f"WorldModelBench evaluation.py SHA-256 mismatch: expected {EVALUATION_PY_SHA256}, "
                f"got {actual} ({target}). Download pinned commit {EVALUATION_PY_COMMIT}: {EVALUATION_PY_URL}"
            )
    tree = ast.parse(raw.decode("utf-8"), filename=str(target))
    extracted: dict[str, dict] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "get_default_prompt_templates",
            "get_default_question_pool",
        ):
            ret = next((stmt for stmt in node.body if isinstance(stmt, ast.Return)), None)
            if ret is None or ret.value is None:
                raise ValueError(f"{node.name} has no return value in {target}")
            extracted[node.name] = _eval_prompt_ast(ret.value)
    if (
        "get_default_prompt_templates" not in extracted
        or "get_default_question_pool" not in extracted
    ):
        raise ValueError(
            f"WorldModelBench evaluation.py missing prompt factory functions: {target}"
        )
    return extracted["get_default_prompt_templates"], extracted["get_default_question_pool"]


def judge_questions(
    rows,
    *,
    cot: bool = False,
    evaluation_file: Path | str | None = None,
    templates: Dict[str, str] | None = None,
    question_pool: Dict[str, Optional[List[str]]] | None = None,
):
    """The official eight prompts per video: ``(row index, evaluation type, prompt)`` in order."""
    if templates is None or question_pool is None:
        if evaluation_file is None:
            raise ValueError(
                "WorldModelBench judge_questions requires evaluation_file or (templates, question_pool)"
            )
        templates, question_pool = load_upstream_prompts(evaluation_file)
    result = []
    for index, row in enumerate(rows):
        for kind in EvaluationType:
            key = kind.value
            for question in question_pool[key] or [None]:
                prompt = templates[key].format(
                    **(
                        {key: question.lower()}
                        if question
                        else {"instruction": row["text_instruction"]}
                    )
                )
                if not cot:
                    prompt = prompt.replace(
                        "Let's think step-by-step and conclude with", "Answer with"
                    ).replace(
                        "Let's analyze step-by-step and conclude with", "Answer with"
                    )
                result.append((index, key, prompt))
    return result


def score_responses(rows, questions, responses):
    """The official response parsing: ``preds`` per video and ``accs`` per evaluation type."""
    from collections import defaultdict

    if len(questions) != len(responses):
        raise ValueError("WorldModelBench judge responses do not cover the questions")
    preds, accs = {}, defaultdict(list)
    for (index, key, _), response in zip(questions, responses, strict=True):
        name = Path(rows[index]["first_frame"]).stem
        preds.setdefault(name, {}).setdefault(key, []).append(response)
        if key != EvaluationType.INSTRUCTION.value:
            score = "no" in response.lower()
        else:
            try:
                score = float(response.split(":")[-1].strip(" ."))
            except ValueError:
                score = 0  # Official evaluator's parse-failure convention.
        accs[key].append(score)
    return {"preds": preds, "accs": dict(accs)}


def score_videos(
    rows,
    videos,
    predict,
    *,
    cot: bool = False,
    evaluation_file: Path | str | None = None,
    templates: Dict[str, str] | None = None,
    question_pool: Dict[str, Optional[List[str]]] | None = None,
):
    """The official protocol against a ``predict(video, prompt)`` callable, question by question."""
    questions = judge_questions(
        rows,
        cot=cot,
        evaluation_file=evaluation_file,
        templates=templates,
        question_pool=question_pool,
    )
    responses = []
    for index, _, prompt in questions:
        video = Path(videos) / f"{Path(rows[index]['first_frame']).stem}.mp4"
        if not video.is_file() or not video.stat().st_size:
            raise FileNotFoundError(video)
        responses.append(predict(str(video), prompt))
    return score_responses(rows, questions, responses)

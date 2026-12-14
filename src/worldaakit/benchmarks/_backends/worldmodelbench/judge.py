"""VILA-EWM (Qwen2 1.5B), a video judge fine-tuned to answer instruction-following,
common-sense and physics questions about a generated video, through the VILA package (its own
environment).

Answers text only (no candidate scores). A system message is prepended to the prompt text,
since ``generate_content`` takes one sequence of media and text.
"""
from __future__ import annotations

import ast
import hashlib
from enum import Enum
from pathlib import Path

from worldaakit.api.chat import Reply
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime
from ..._shared.chat_judges import ChatJudge, OpenAIChat


class VilaEWM(ChatJudge):
    id = "vila-ewm-qwen2-1.5b"
    name = "VILA-EWM Qwen2 1.5B"
    outputs = {"text": "core.text"}
    options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b")}
    runtime = Runtime(environment="worldaakit-worldmodelbench", shard=True, variables=OFFLINE,
                      assets=("{checkpoint}", "{checkpoint}/llm/config.json", "{checkpoint}/vision_tower/config.json",
                              "{checkpoint}/mm_projector/config.json"),
                      checks=("import cv2, decord, llava; from llava.model.builder import load_pretrained_model",))
    tags = ("vision-language", "judge")

    def start(self, context):
        super().start(context)
        self._judge = None

    def complete(self, messages, parameters, request):
        import llava

        if self._judge is None:
            self._judge = llava.load(str(self.path("checkpoint")))
        system = [part["text"] for message in messages if message["role"] == "system" for part in message["content"]]
        content = []
        for message in messages:
            if message["role"] != "user":
                continue
            for part in message["content"]:
                if part["type"] == "image":
                    content.append(llava.Image(str(part["path"])))
                elif part["type"] == "video":
                    content.append(llava.Video(str(part["path"])))
                else:
                    content.append("\n".join([*system, part["text"]]) if system else part["text"])
        generation = None
        if parameters.get("max_tokens") is not None or parameters.get("temperature") is not None:
            from transformers import GenerationConfig

            temperature = float(parameters.get("temperature", 0))
            generation = GenerationConfig(max_new_tokens=parameters.get("max_tokens"), do_sample=temperature > 0,
                                          **({"temperature": temperature} if temperature > 0 else {}))
        response = self._judge.generate_content(content, generation_config=generation)
        return Reply(str(response))

    def close(self):
        self._judge = None
        super().close()


SCORERS = {
    "judge": (
        (VilaEWM, "default", ('text',)),
        (OpenAIChat, "default", ('text',)),
    ),
}


def evaluate(session, rows, predictions, evaluation_file):
    questions = judge_questions(rows, evaluation_file=evaluation_file)
    replies = session.invoke_many([
        {"prompt": prompt, "video": predictions[index].outputs["video"]}
        for index, _, prompt in questions
    ])
    return score_responses(rows, questions, [reply.outputs["text"].data for reply in replies])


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
) -> tuple[dict[str, str], dict[str, list[str] | None]]:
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
    templates: dict[str, str] | None = None,
    question_pool: dict[str, list[str] | None] | None = None,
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
    templates: dict[str, str] | None = None,
    question_pool: dict[str, list[str] | None] | None = None,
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

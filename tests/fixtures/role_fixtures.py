"""Role fixtures importable by worker processes: a VISION_CHAT judge and an echo pair."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

from worldaakit import (
    Artifact, ArtifactBundle, EvaluationResult, ModelAdapter, Option,
    Runtime,
)
from worldaakit.benchmarks._shared.judge_formats import VISION_CHAT
from worldaakit.benchmarks._shared.scoring import ScoredBenchmark


def _log(options, **row):
    log = options.get("log")
    if log:
        with Path(log).open("a") as stream:
            stream.write(json.dumps({"pid": os.getpid(), **row}) + "\n")


class FixtureJudge(ModelAdapter):
    """Answers with the prompt's last word; scores candidates by their length."""

    id = "fixture-judge"
    version = "1"
    protocol = VISION_CHAT
    options = {"log": Option(scope="runtime"), "bias": Option()}
    calls = 0
    closes = 0

    def start(self, context):
        super().start(context)
        _log(self.options, event="start")

    def predict(self, request):
        type(self).calls += 1
        _log(self.options, event="predict", prompt=request.inputs["prompt"].data,
             parameters=dict(request.parameters), outputs=list(request.outputs),
             images=[Path(item.uri).name for item in request.inputs.get("images", ())])
        text = str(request.inputs["prompt"].data).split()[-1]
        outputs = {"text": text}
        candidates = request.parameters.get("candidates")
        if "scores" in request.outputs and candidates:
            bias = float(self.options.get("bias", 0))
            outputs["scores"] = {item: math.log(1 / (len(item) + bias)) for item in candidates}
        return outputs

    def close(self):
        type(self).closes += 1
        super().close()


class IsolatedJudge(FixtureJudge):
    id = "isolated-judge"
    runtime = Runtime(environment=sys.executable)


class TextOnlyJudge(ModelAdapter):
    """Speaks the protocol but offers no scores."""

    id = "text-judge"
    version = "1"
    protocol = VISION_CHAT
    outputs = {"text": "core.text"}

    def predict(self, request):
        return {"text": "yes"}


class EchoModel(ModelAdapter):
    id = "role-echo"
    version = "1"
    protocol = "roles.echo"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}

    def predict(self, request):
        return {"answer": request.inputs["prompt"].data}


class JudgedEcho(ScoredBenchmark):
    """Scores each answer by a judge's first-token scores over the candidates."""

    id = "judged-echo"
    version = "1"
    protocol = "roles.echo"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}
    scorers = {"judge": ((FixtureJudge, "default", ("text", "scores")), (IsolatedJudge, "default", ("text", "scores")))}
    options = {"scale": Option(scope="evaluate"), "image": Option(path=True, scope="evaluate")}

    def cases(self, context):
        del context
        for word in ("alpha", "beta"):
            yield self.case(word, inputs={"prompt": word})

    def evaluate(self, cases, predictions, context):
        judge = self.judges["judge"]
        images = [self.path("image", required=False)] if self.options.get("image") else []
        verdicts = judge.invoke_many(
            [{"prompt": f"rate the answer {p.outputs['answer'].data}", "images": images} for p in predictions],
            parameters=[{"temperature": 0, "candidates": [p.outputs["answer"].data, "x"]} for p in predictions])
        scale = float(self.options.get("scale", 1))
        scores = [sum(math.exp(value) for value in v.outputs["scores"].data.values()) * scale for v in verdicts]
        return EvaluationResult(metrics={"score": sum(scores) / len(scores)},
                               samples=tuple({"case_id": c.id, "verdict": v.outputs["text"].data, "score": s}
                                             for c, v, s in zip(cases, verdicts, scores, strict=True)))


class ImageArtifact:
    @staticmethod
    def write(path: Path) -> Artifact:
        path.write_bytes(b"\x89PNG fixture")
        return Artifact.file("core.image", path)


class FakeRole:
    """A ``Model`` handle for benchmark tests: ``answer(inputs, parameters)`` returns the reply text,
    or ``(text, scores)``; every request is recorded in ``calls``."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []
        self.endpoint = None

    def invoke(self, inputs, *, turn=None, parameters=None):
        return self.invoke_many([inputs], parameters=parameters)[0]

    def invoke_many(self, batch, *, parameters=None):
        from worldaakit.interaction import each_parameters

        bundles = []
        for inputs, overrides in zip(batch, each_parameters(parameters, len(batch)), strict=True):
            self.calls.append((dict(inputs), dict(overrides or {})))
            reply = self.answer(inputs, dict(overrides or {}))
            text, scores = reply if isinstance(reply, tuple) else (reply, None)
            outputs = {"text": Artifact.value("core.text", text)}
            if scores is not None:
                outputs["scores"] = Artifact.value("core.scores", scores)
            bundles.append(ArtifactBundle("judge", outputs=outputs, usage={"completion_tokens": 1}))
        return tuple(bundles)


class RoleContext:
    """A run context for ``evaluate`` tests: a run directory and the benchmark's roles."""

    def __init__(self, run_dir, **roles):
        from types import SimpleNamespace

        self.run_dir = Path(run_dir)
        self.model_spec = SimpleNamespace(id="fixture-model")
        self.roles = roles
        self.progress = []

    def role(self, name):
        return self.roles[name]

    def report_progress(self, completed, total=None, **kwargs):
        self.progress.append((completed, total, kwargs))

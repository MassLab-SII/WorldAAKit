from __future__ import annotations
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import write_json
from worldaakit.runner import LocalContext

from worldaakit.benchmarks._backends.dreamgenbench.qwen_judge import DreamGenQwenJudge
from worldaakit.benchmarks._backends.ewmbench.qwen_judge import EWMCaptionJudge


def touch(path: Path, content: bytes = b"fixture") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path

def prediction(case_id: str, **outputs) -> ArtifactBundle:
    return ArtifactBundle(case_id=case_id, outputs=dict(outputs))

def video(path: Path) -> Artifact:
    touch(path)
    return Artifact.file("core.video", path)

class FakeContext(LocalContext):

    def __init__(self, root: Path, callback):
        super().__init__(root, history_root=root.parent)
        self.model_spec = SimpleNamespace(id="fixture-model")
        self.callback = callback
        self.commands: list[tuple[list[str], dict]] = []
        self.services: list[tuple[list[str], dict]] = []
        self.role_calls = []
        self.calls = []

    def role(self, name):
        def invoke(inputs, **kwargs):
            self.role_calls.append((name, inputs))
            if name in {"judge", "caption_judge"}:
                text = '{"Overall_Constraints": true}' if name == "caption_judge" else (
                    "0" if inputs.get("videos") else "1")
                return ArtifactBundle(case_id=name, outputs={
                    "text": Artifact.value("core.text", text),
                    "sampling_state": Artifact.value("core.json", {"step": inputs.get("sampling_state", {}).get("step", 0) + 1}),
                })
            if name == "physics_judge":
                return ArtifactBundle(case_id=name, outputs={"probabilities": Artifact.value(
                    "core.json", [0.8] * len(inputs["videos"]))})
            return ArtifactBundle(case_id=name, outputs={"scores": Artifact.value(
                "core.scores", {"score": 0.5, "raw_score": 2.5})})
        endpoint = (EWMCaptionJudge.spec().endpoint("frames") if name == "caption_judge"
                    else DreamGenQwenJudge.spec().endpoint("default"))
        return SimpleNamespace(endpoint=endpoint, invoke=invoke, invoke_many=lambda batch, **kwargs: tuple(invoke(item, **kwargs) for item in batch),
                               identity={"model": "fixture", "version": "1"})


    def report_progress(self, completed, total=None, **kwargs):
        del completed, total, kwargs

    def command(self, arguments, **kwargs):
        arguments = [str(item) for item in arguments]
        self.commands.append((arguments, kwargs))
        return self.callback(arguments, kwargs)

    def call(self, target, payload, **kwargs):
        self.calls.append((target, payload, kwargs))
        if target.__module__.endswith("dreamgenbench.judge"):
            return [str(touch(Path(payload["output"]) / "000.png"))]
        if target.__module__.endswith("ewmbench.caption"):
            path = Path(payload["save_path"]) / f'{payload["model_name"]}_caption_responses.json'
            write_json(path, payload["responses"])
            return str(path)
        raise AssertionError(target)

    def start_process(self, arguments, **kwargs):
        self.services.append(([str(item) for item in arguments], kwargs))
        raise AssertionError("fixtures must reuse service URLs instead of starting them")

    @staticmethod
    def flag(arguments: list[str], name: str) -> str:
        return arguments[arguments.index(name) + 1]

def start_patch(test: unittest.TestCase, patcher):
    mock = patcher.start()
    test.addCleanup(patcher.stop)
    return mock


class NativeFixtureTest(unittest.TestCase):
    def setUp(self):
        self.source = start_patch(self, patch.object(
            BenchmarkAdapter, "source_path",
            lambda adapter, name: Path(adapter.options["cache_dir"]) / "repo"))
        start_patch(self, patch.object(
            BenchmarkAdapter, "source_view",
            lambda adapter, name, destination, **kwargs: Path(shutil.copytree(
                adapter.source_path(name), destination, ignore=shutil.ignore_patterns("data"),
                dirs_exist_ok=True))))

class JudgeRoleTest(unittest.TestCase):
    def roles(self, root, benchmark_type, name, calls):
        from worldaakit.protocols import CHAT

        class FixtureJudge(ModelAdapter):
            id = "fixture-world-judge"
            version = "1"
            endpoints = {**EWMCaptionJudge.endpoints, **DreamGenQwenJudge.endpoints, "chat": CHAT.endpoint(inputs={"messages": CHAT.inputs["messages"]})}

            def predict(self, request):
                calls.append(request)
                if request.endpoint == "chat":
                    return {"message": {"role": "assistant", "content": "native reply"}, "usage": {}}
                if request.endpoint == "frames":
                    return {"text": '{"Overall_Constraints": true}'}
                state = request.inputs["sampling_state"].data
                return {"text": "1", "sampling_state": {"step": state.get("step", 0) + 1}}

        _, operation, outputs = benchmark_type.scorers[name][0]
        if operation == "default" and "message" in outputs:
            operation = "chat"
        class FixtureBenchmark(benchmark_type):
            scorers = {name: ((FixtureJudge, operation, outputs),)}

        benchmark = FixtureBenchmark()
        context = FakeContext(root / "run", None)
        session = benchmark.evaluation_session(context)
        session.__enter__()
        self.addCleanup(session.__exit__, None, None, None)
        context.role = benchmark.judges.__getitem__
        return benchmark, context

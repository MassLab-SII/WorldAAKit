from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation_fixtures import prediction, touch, video
from registry_fixture import builtin_registry
from repo_paths import EXAMPLES

from worldaakit._engine.planner import bind
from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit.benchmarks.wbench import WBench
from worldaakit.io import read_json
from worldaakit.models.openai_chat import OpenAIChat
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner, LocalContext

from .data import fixture


class IntegrationTest(unittest.TestCase):
    def test_rollout_video_io_runs_in_benchmark_runtime_without_core_opencv(self):
        import builtins
        import os
        import sys
        from textwrap import dedent

        from worldaakit._engine.runtime import RuntimeExecutor
        from worldaakit.contracts import RuntimeSpec

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench(fixture(root))
            # Model a dependency installed only in the benchmark worker environment.
            worker_deps = root / "worker-deps"
            touch(worker_deps / "cv2.py", b"")
            touch(root / "repo/src/models/base.py", dedent('''\
                import os
                from pathlib import Path
                class BaseVideoModel:
                    def _build_turn_prompt(self, record, interaction):
                        return interaction["action"]
                    @staticmethod
                    def _extract_last_frame(video):
                        import cv2
                        frame = Path(video).with_suffix(".jpg")
                        frame.write_text(str(os.getpid()))
                        return str(frame)
                    @staticmethod
                    def _concat_segments(clips, output):
                        import cv2
                        assert all(Path(clip).is_file() for clip in clips)
                        Path(output).write_text(str(os.getpid()))
                        return True
                ''').encode())
            context = LocalContext(root / "run", history_root=root / "history")
            context._active_executors = {benchmark.runtime_id: RuntimeExecutor(RuntimeSpec(
                id=benchmark.runtime_id, kind="core", options={
                    "python": sys.executable, "environment": {"PYTHONPATH": str(worker_deps)},
                }))}
            original_import = builtins.__import__

            def without_core_opencv(name, *args, **kwargs):
                if name == "cv2":
                    raise ModuleNotFoundError("OpenCV is not installed in the core environment")
                return original_import(name, *args, **kwargs)

            case = next(iter(benchmark.cases(None)))
            with (patch.object(benchmark, "_repo", return_value=root / "repo"),
                  patch("builtins.__import__", side_effect=without_core_opencv),
                  patch.object(context, "command", wraps=context.command) as command):
                turns = benchmark.turns(case, context)
                self.assertEqual(next(turns)["prompt"], "W")
                following = turns.send(prediction(case.id, video=video(root / "first.mp4")))
                self.assertEqual(following["prompt"], "right")
                self.assertNotEqual(int(Path(following["image"].uri).read_text()), os.getpid())
                with self.assertRaises(StopIteration) as completed:
                    turns.send(prediction(case.id, video=video(root / "second.mp4")))
            outputs = completed.exception.value
            self.assertEqual(len(outputs["clips"]), 2)
            self.assertNotEqual(int(Path(outputs["video"].uri).read_text()), os.getpid())
            self.assertEqual(command.call_count, 3)
            self.assertTrue(all(call.kwargs["runtime"] == benchmark.runtime_id
                                for call in command.call_args_list))

    def test_multiturn_i2v_replays_successful_turns_after_failure(self):
        from worldaakit.benchmarks._backends.wbench import media
        from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
        calls = []
        failure = [True]

        class Generator(ModelAdapter):
            id = "fixture-i2v"
            version = "1"
            protocol = IMAGE_TEXT_TO_VIDEO

            def predict(self, request):
                calls.append((request.turn, request.inputs))
                if request.turn == 1 and failure[0]:
                    failure[0] = False
                    raise ValueError("interrupted second turn")
                path = touch(Path(self.context.work_dir) / f"turn-{request.turn}.mp4",
                             f"clip-{request.turn}".encode())
                return {"video": path}

        class Episode(WBench):
            id = "fixture-wbench"
            runtime = None
            runtime_for_run = BenchmarkAdapter.runtime_for_run
            scorers = {}

            def _repo(self):
                return Path(self.options["cache_dir"]) / "repo"

            def evaluate(self, cases, predictions, context):
                self.validate_prediction(predictions[0])
                return {"turns": len(predictions[0].outputs["clips"])}

        class NativeHelpers:
            def _build_turn_prompt(self, record, interaction):
                return "Camera moves: " + interaction["action"]

            @staticmethod
            def _extract_last_frame(path):
                return str(touch(Path(path).with_suffix(".jpg"), Path(path).read_bytes()))

            @staticmethod
            def _concat_segments(paths, output):
                touch(Path(output), b"".join(Path(path).read_bytes() for path in paths))
                return True

        def media_call(context, target, payload, **kwargs):
            if target is media.extract_last_frame:
                return NativeHelpers._extract_last_frame(payload["video"])
            if target is media.concat_segments:
                return NativeHelpers._concat_segments(payload["clips"], payload["output"])
            raise AssertionError(target)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = {**fixture(root), "limit": 1}
            registry = Registry()
            registry.register_model(Generator, source="test")
            registry.register_benchmark(Episode, source="test")
            runner = EvaluationRunner(model=Generator.id, benchmark=Episode.id, registry=registry,
                                      benchmark_options=options, output_dir=root / "runs")
            with (patch("worldaakit.benchmarks.wbench.runpy.run_path", return_value={"BaseVideoModel": NativeHelpers}),
                  patch.object(LocalContext, "call", media_call)):
                self.assertFalse(runner.run()["success"])
                result = runner.run()
            self.assertTrue(result["success"], result["stages"])
            self.assertEqual(result["metrics"]["turns"], 2)
            self.assertEqual([turn for turn, _ in calls], [0, 1, 1])
            self.assertTrue(all(set(inputs) == {"image", "prompt"} for _, inputs in calls))
            self.assertEqual(calls[0][1]["prompt"].data, "Camera moves: W")
            self.assertEqual(calls[1][1]["prompt"].data, "Camera moves: right")
            self.assertEqual(Path(calls[1][1]["image"].uri).read_bytes(), b"clip-0")
            completed, = (runner.run_dir / "rollouts").glob("*/completed/*.json")
            bundle = read_json(completed)
            self.assertEqual(bundle["provenance"]["replayed"], 1)
            self.assertEqual(len(bundle["outputs"]["clips"]), 2)

    def test_discovery_and_suite_contract(self):
        import os

        from worldaakit.runner import EvaluationRunner
        from worldaakit.suite import load_suite
        registry = builtin_registry()
        self.assertIn("wbench", registry.benchmark_ids())
        selection = {"VLM_MODEL_NAME": "kimi-k2.6", "VLM_API_URL": "https://judge.example/v1"}
        with patch.dict(os.environ, selection):
            config = load_suite(EXAMPLES / "wbench/wan2.2-5b.yaml")
        self.assertEqual(len(config.runs), 1)
        run = config.runs[0]
        self.assertEqual(run.benchmark.id, "wbench")
        bind(registry.model(run.model.id).spec(), WBench.spec(), endpoint=run.model.endpoint)
        EvaluationRunner._reject_secrets(run.model.options, run.model.parameters, run.benchmark.options)
        backend, operation, _, _ = WBench(run.benchmark.options).scoring_backends["vlm_judge"]
        self.assertEqual(backend.id, OpenAIChat.id)
        self.assertEqual(operation, "chat")
        self.assertEqual(backend.options["model"], "kimi-k2.6")
        self.assertEqual(backend.options["api_key_env"], "VLM_API_KEY")

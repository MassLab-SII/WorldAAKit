from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation_fixtures import FakeContext, start_patch, touch
from registry_fixture import builtin_registry

from worldaakit.adapter import ModelAdapter
from worldaakit.benchmarks._backends.wbench.visual_judge import PAVRM
from worldaakit.benchmarks.wbench import WBench
from worldaakit.models.openai_chat import OpenAIChat
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner

from .data import fixture


class RuntimeTest(unittest.TestCase):
    def test_roles_declare_secondary_environments_and_pinned_sources(self):
        builtin_registry()
        for benchmark, role, model, environment in (
            (WBench, "visual_judge", PAVRM, "worldaakit-wbench-vp"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                env_file = touch(Path(directory) / "environment.yaml", b"name: fixture\n")
                adapter = benchmark({"metrics": "visual_plausibility", role: {"model": model.id,
                                           "options": {"environment_file": str(env_file),
                                                       "cache_dir": directory, "checkpoint": directory}}})
                backend = adapter.scoring_backends[role][0]
                requirements = backend.requirements_for_run()
                serialized = str(requirements)
                self.assertIn(environment, serialized)
                self.assertIn(str(env_file), serialized)
                self.assertIn(model.runtime.sources[0]["revision"], serialized)
                self.assertIn(backend.runtime_id, requirements)

    def test_complete_plan_contains_both_declared_runtimes(self):
        registry = builtin_registry()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = fixture(root)
            options["vlm_judge"] = {"model": "openai-chat", "endpoint": "chat", "options": {
                "model": "kimi-k2.6", "base_url": "https://judge.example/v1"}}
            options["visual_judge"] = {"model": "pavrm-qwen3vl-a3b", "options": {
                "checkpoint": str(root / "pavrm"), "cache_dir": str(root / "judge-cache")}}
            runner = EvaluationRunner(
                model="wan2.2-ti2v-5b", endpoint="i2v", benchmark="wbench", registry=registry,
                model_options={"checkpoint": str(root / "wan")},
                benchmark_options=options, output_dir=root / "runs")
            plan = runner.plan(write=False, inspect_readiness=False)
            self.assertIsNotNone(plan.plan, plan.reasons)
            self.assertIn("runtime-wbench", plan.plan.requirements)
            self.assertIn("runtime-pavrm-qwen3vl-a3b", plan.plan.requirements)


class WBenchVLMTest(unittest.TestCase):
    def test_role_caches_native_video_and_frame_requests(self):
        import base64

        from PIL import Image

        from worldaakit.benchmarks._backends.wbench import judge
        calls = []

        def reply(http, method, path, body):
            self.assertEqual((method, path), ("POST", "/chat/completions"))
            calls.append(body)
            return {"choices": [{"message": {"role": "assistant", "content": "yes"}}]}

        start_patch(self, patch("worldaakit.api.http.HttpClient.json", autospec=True, side_effect=reply))

        class FixtureBenchmark(WBench):
            scorers = {"vlm_judge": WBench.scorers["vlm_judge"]}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = Registry()
            registry.register_model(OpenAIChat, source="test")
            benchmark = FixtureBenchmark({"vlm_judge": {
                "model": "openai-chat", "endpoint": "chat", "options": {
                    "model": "kimi-k2.6", "base_url": "http://127.0.0.1:9999/v1",
                    "api_key_env": None, "extra_body": {"chat_template_kwargs": {"thinking": False}},
                }}})
            session = benchmark.evaluation_session(FakeContext(root / "run", None))
            session.__enter__()
            self.addCleanup(session.__exit__, None, None, None)
            client = judge.Judge(benchmark.judges["vlm_judge"])
            clip = touch(root / "clip.mp4", b"official clip")
            frame = root / "frame.png"
            Image.new("RGB", (4, 3), (10, 20, 30)).save(frame)
            for _ in range(2):
                self.assertEqual(client.ask("native question", max_tokens=10,
                                            system_prompt="rubric", video_url=clip), "yes")
                self.assertEqual(client.ask("frame question", images=[frame]), "yes")
            self.assertEqual(len(calls), 2)
            clip_url = calls[0]["messages"][-1]["content"][0]["video_url"]["url"]
            frame_url = calls[1]["messages"][-1]["content"][0]["image_url"]["url"]
            self.assertEqual(base64.b64decode(clip_url.split(",", 1)[1]), b"official clip")
            self.assertEqual(base64.b64decode(frame_url.split(",", 1)[1]), frame.read_bytes())
            self.assertEqual(calls[0]["messages"][0], {"role": "system", "content": "rubric"})
            self.assertEqual(calls[0]["messages"][-1]["content"][-1], {"type": "text", "text": "native question"})
            self.assertEqual(calls[0]["max_tokens"], 10)
            self.assertEqual(calls[1]["max_tokens"], 300)
            self.assertEqual(calls[0]["temperature"], 0.1)
            self.assertEqual(calls[0]["model"], "kimi-k2.6")
            self.assertEqual(calls[0]["chat_template_kwargs"], {"thinking": False})

    def test_deployment_changes_invalidate_evaluate_only(self):
        from worldaakit._engine.cache import stage_contexts
        builtin_registry()

        def contexts(options):
            benchmark = WBench({"vlm_judge": {"model": "openai-chat", "endpoint": "chat", "options": options}})
            runner = SimpleNamespace(benchmark=benchmark, model_type=ModelAdapter)
            return stage_contexts(runner, {
                "model": {"id": "fixture-generator"},
                "benchmark": {"id": WBench.id},
                "model_options": {}, "benchmark_options": benchmark.options, "parameters": {},
                "plan": {"metadata": benchmark.evaluation_metadata()},
            })

        initial = contexts({"model": "kimi-k2.6", "base_url": "https://judge-a.example/v1"})
        for options in ({"model": "kimi-k2.6-revision-b", "base_url": "https://judge-a.example/v1"},
                        {"model": "kimi-k2.6", "base_url": "https://judge-b.example/v1"}):
            changed = contexts(options)
            self.assertEqual(initial["cases"], changed["cases"])
            self.assertEqual(initial["predict"], changed["predict"])
            self.assertNotEqual(initial["evaluate"], changed["evaluate"])
        runtime = contexts({"model": "kimi-k2.6", "base_url": "https://judge-a.example/v1",
                            "api_key_env": "ANOTHER_API_KEY", "request_timeout_seconds": 600})
        self.assertEqual(initial, runtime)


class MediaContractTest(unittest.TestCase):
    def test_missing_chat_ports_fail_during_planning(self):
        from worldaakit.protocols import CHAT

        for direction, missing in (("inputs", "messages"), ("outputs", "message")):
            with self.subTest(missing=missing):
                endpoint = CHAT.endpoint()
                endpoint[direction].pop(missing)
                fixture = type("MissingMedia", (ModelAdapter,), {
                    "id": "missing-media", "version": "1", "endpoints": {"default": endpoint},
                })
                registry = Registry.discover(strict=True)
                from worldaakit.registry import RegistryConflictError
                with self.assertRaisesRegex(RegistryConflictError, missing):
                    registry.register_model(fixture, source="test")

    def test_vlm_service_must_be_configured_explicitly(self):
        with self.assertRaisesRegex(ValueError, "vlm_judge"):
            WBench({"metrics": "scene_adherence"}).evaluation_resources()

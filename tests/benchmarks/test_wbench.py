from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from worldaakit._engine.planner import bind
from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit.io import read_json, write_json
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner, LocalContext

from evaluation_fixtures import FakeContext, NativeFixtureTest, prediction, start_patch, touch, video
from worldaakit.benchmarks.wbench import WBench
from worldaakit.models.openai_chat import OpenAIChat
from worldaakit.benchmarks._backends.wbench.visual_judge import PAVRM

class WBenchTest(NativeFixtureTest):
    def setUp(self):
        super().setUp()
        self.vlm = start_patch(self, patch("worldaakit.benchmarks._backends.wbench.judge.evaluate"))

    @staticmethod
    def _record(identifier: str, interactions: list[dict]) -> dict:
        return {
            "id": identifier,
            "settings": {"initial_image": f"images/case_{identifier}.jpg"},
            "interactions": interactions,
        }

    @classmethod
    def _fixture(cls, root: Path) -> dict:
        repo = root / "repo"
        touch(repo / "main.py")
        touch(repo / "src" / "metrics" / "__init__.py")
        touch(repo / "tools" / "run_visual_plausibility.py")
        touch(repo / "src/metrics/vlm/vlm_evaluator.py", b"class VLMClient:\n"
              b"    def __init__(self): pass\n"
              b"    def _encode_image(self, image): pass\n"
              b"    def _call_ark(self, *args): pass\n"
              b"    def _call_openai(self, *args): pass\n")
        write_json(
            repo / "data" / "cases" / "case_1.json",
            cls._record(
                "1",
                [
                    {"turn": 1, "type": "navigation", "action": "W"},
                    {"turn": 2, "type": "navigation", "action": "right"},
                ],
            ),
        )
        write_json(
            repo / "data" / "cases" / "case_2.json",
            cls._record("2", [{"turn": 1, "type": "event_edit", "action": "a truck"}]),
        )
        touch(repo / "data" / "images" / "case_1.jpg")
        touch(repo / "data" / "images" / "case_2.jpg")
        return {
            "cache_dir": str(root),
            "data": str(repo / "data"),
            "weights": str(touch(root / "weights" / "clip").parent),
            "expected_samples": 2,
        }

    @staticmethod
    def _evaluate_navi(benchmark, root, *, clips=()):
        def evaluator(arguments, kwargs):
            if FakeContext.flag(arguments, "--phase") == "report":
                work_dir = Path(FakeContext.flag(arguments, "--work_dir"))
                section = {name: {"mean": 0.5, "n": 1} for name in benchmark._selected_metrics()}
                write_json(
                    work_dir / "worldaakit" / "evaluation" / "report.json",
                    {"model": "worldaakit", "n_cases": 1, "n_navi": 1, "full": section, "navi": section},
                )

        context = FakeContext(root / "run", evaluator)
        benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
        case, = benchmark.cases(None)
        outputs = {"video": video(root / "combined.mp4")}
        if clips:
            outputs["clips"] = clips
        return benchmark.evaluate((case,), (prediction(case.id, **outputs),), context), context

    def test_navi_split_keeps_only_navigation_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = self._fixture(root)
            self.assertEqual(
                [case.id for case in WBench(options).cases(None)], ["1", "2"]
            )
            navi = WBench({**options, "split": "navi"})
            cases = tuple(navi.cases(None))
            self.assertEqual([case.id for case in cases], ["1"])
            self.assertEqual(cases[0].metadata["turns"], 2)
            self.assertEqual(set(cases[0].inputs), {"image"})
            self.assertEqual(cases[0].metadata["generation"]["id"], "1")

    def test_official_phases_clips_and_leaderboard_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench({**self._fixture(root), "split": "navi"})
            clips = tuple(video(root / f"turn_{index}.mp4") for index in range(2))
            result, context = self._evaluate_navi(benchmark, root, clips=clips)
            phases = [
                FakeContext.flag(arguments, "--phase")
                for arguments, _ in context.commands
                if "--phase" in arguments
            ]
            self.assertEqual(phases, ["precompute", "gpu", "report"])
            self.assertEqual(context.role_calls[0][0], "visual_judge")
            self.assertEqual(result.metrics["full.aesthetic_quality"], 50.0)
            self.assertEqual(result.metrics["full.dimension.quality"], 50.0)
            self.assertEqual(result.metrics["full.overall"], 50.0)
            self.assertEqual(result.metrics["navi.dimension.interaction"], 50.0)
            self.assertEqual(result.metrics["coverage"], 1 / 158)
            self.assertFalse(result.metadata["protocol_complete"])
            staged = (
                context.run_dir
                / "official"
                / "wbench"
                / "work_dirs"
                / "worldaakit"
            )
            self.assertTrue((staged / "videos" / "case_1_combined.mp4").is_file())
            for index in range(2):
                self.assertTrue(
                    (staged / "clips" / "case_1" / f"turn_{index}.mp4").is_file()
                )

    def test_protocol_completeness_depends_on_effective_metrics(self):
        for options, complete in (
            ({}, True),
            ({"metrics": "all"}, True),
            ({"metrics": list(WBench.dimensions)}, True),
            ({"metrics": ",".join(sorted(WBench.all_metrics))}, True),
            ({"metrics": "physical"}, False),
            ({"metrics": "all", "skip_visual_plausibility": True}, False),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                benchmark = WBench({**self._fixture(root), "split": "navi", **options})
                with patch.dict(benchmark.metadata["official_samples"], navi=1):
                    result, _ = self._evaluate_navi(benchmark, root)
                self.assertEqual(result.metrics["coverage"], 1.0)
                self.assertIs(result.metadata["protocol_complete"], complete)

    def test_clip_count_must_match_turn_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench({**self._fixture(root), "split": "navi"})
            cases = tuple(benchmark.cases(None))
            predictions = (
                prediction(
                    cases[0].id,
                    video=video(root / "combined.mp4"),
                    clips=(video(root / "turn_0.mp4"),),
                ),
            )
            with self.assertRaisesRegex(ValueError, "1 clips for 2 turns"):
                benchmark._stage(cases, predictions, root / "work")

    def test_visual_plausibility_shards_and_parallel_vlm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WBench(
                {
                    **self._fixture(root),
                    "split": "navi",
                    "gpus": [2, 3],
                    "parallel_vlm": True,
                }
            )
            result, context = self._evaluate_navi(benchmark, root)
            for arguments, _ in context.commands:
                self.assertEqual(FakeContext.flag(arguments, "--gpus"), "2,3")
            self.assertEqual(context.role_calls[0][0], "visual_judge")
            phases = [
                FakeContext.flag(arguments, "--phase")
                for arguments, _ in context.commands
                if "--phase" in arguments
            ]
            self.assertEqual(sorted(phases), ["gpu", "precompute", "report"])
            self.assertEqual(phases[-1], "report")
            self.assertEqual(result.metrics["full.overall"], 50.0)


class OfficialSemanticsTest(unittest.TestCase):
    def test_wbench_private_annotations_do_not_reach_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = WBenchTest._fixture(root)
            path = Path(options["data"]) / "cases/case_1.json"
            record = read_json(path)
            record.update({"metric_list": ["scene_adherence"], "scene_adherence": {"visible_count": 2}})
            record["settings"].update({"subject_mask": "mask.png", "tracking_object": {"point": [3, 5]}})
            write_json(path, record)
            case = tuple(WBench(options).cases(None))[0]
            self.assertEqual(case.targets["annotations"].data, record)
            public = case.metadata["generation"]
            self.assertNotIn("metric_list", public)
            self.assertNotIn("scene_adherence", public)
            self.assertNotIn("subject_mask", public["settings"])
            self.assertNotIn("tracking_object", public["settings"])
            self.assertEqual(public["interactions"], record["interactions"])


class RuntimeTest(unittest.TestCase):
    def test_roles_declare_secondary_environments_and_pinned_sources(self):
        Registry.discover(strict=True)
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
        registry = Registry.discover(strict=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options = WBenchTest._fixture(root)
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
        Registry.discover(strict=True)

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


class MetricSelectionTest(unittest.TestCase):
    def test_equivalent_metrics_share_the_evaluation_identity(self):
        from worldaakit._engine.cache import stage_contexts

        def contexts(metrics):
            options = {"metrics": metrics}
            runner = SimpleNamespace(benchmark=WBench(options), model_type=ModelAdapter)
            return stage_contexts(runner, {
                "model": {"id": "fixture"}, "benchmark": {"id": WBench.id}, "plan": {},
                "model_options": {}, "benchmark_options": options, "parameters": {},
            })

        listed = contexts(["quality", "scene_adherence"])
        self.assertEqual(listed, contexts("quality, scene_adherence"))
        partial = contexts("quality")
        self.assertEqual(listed["predict"], partial["predict"])
        self.assertNotEqual(listed["evaluate"], partial["evaluate"])

    def test_invalid_metrics_never_expand_to_all_or_drop_unknown_items(self):
        for value in ("qualty", "quality,causal_fidelty", "all,typo", "", "quality,", [], ["quality", 1]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "metrics"):
                WBench({"metrics": value})
        with self.assertRaisesRegex(ValueError, "no metrics"):
            WBench({"metrics": "visual_plausibility", "skip_visual_plausibility": True})

    def test_metric_list_and_csv_use_the_same_selection_and_official_argument(self):
        for raw in (["quality", "scene_adherence"], "quality, scene_adherence"):
            bench = WBench({"metrics": raw})
            self.assertEqual(bench._selected_metrics(), set(bench.dimensions["quality"]) | {"scene_adherence"})
            self.assertEqual(set(bench.scorers), {"vlm_judge"})
            self.assertEqual(bench.options["metrics"], "quality,scene_adherence")
        self.assertEqual(len(WBench()._selected_metrics()), 22)
        self.assertEqual(WBench()._selected_metrics(), WBench({"metrics": "all"})._selected_metrics())

    def test_skipped_metrics_do_not_require_unused_roles_or_weights(self):
        self.assertNotIn("visual_judge", WBench({"skip_visual_plausibility": True}).scorers)
        benchmark = WBench({"metrics": "scene_adherence"})
        self.assertEqual(set(benchmark.scorers), {"vlm_judge"})
        self.assertNotIn("{weights}", benchmark.runtime_for_run().assets)
        self.assertEqual(set(WBench({"metrics": "quality"}).scorers), set())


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
            benchmark = WBench(WBenchTest._fixture(root))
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
        from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
        from worldaakit.benchmarks._backends.wbench import media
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
            options = {**WBenchTest._fixture(root), "limit": 1}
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
        from worldaakit.suite import load_suite
        from worldaakit.runner import EvaluationRunner
        registry = Registry.discover(strict=True)
        self.assertIn("wbench", registry.benchmark_ids())
        selection = {"VLM_MODEL_NAME": "kimi-k2.6", "VLM_API_URL": "https://judge.example/v1"}
        with patch.dict(os.environ, selection):
            config = load_suite(Path(__file__).resolve().parents[2] / "examples/wbench/wan2.2-5b.yaml")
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

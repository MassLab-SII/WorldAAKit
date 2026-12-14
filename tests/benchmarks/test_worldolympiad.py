from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from worldaakit._engine.planner import bind
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact
from worldaakit.io import read_json, read_jsonl, write_json
from worldaakit.registry import Registry

from evaluation_fixtures import FakeContext, JudgeRoleTest, NativeFixtureTest, prediction, touch, video
from worldaakit.benchmarks.worldolympiad import WorldOlympiad

class WorldOlympiadTest(NativeFixtureTest):
    @staticmethod
    def _fixture(root: Path) -> dict:
        dataset = root / "data" / "general" / "general_data" / "huggingface"
        write_json(
            dataset / "test_caption" / "captions_c1.json",
            [{"interval": "[00:00, 00:15)", "action": "turn left", "caption": "drive"}],
        )
        touch(dataset / "test" / "c1.mp4")
        repo = root / "repo"
        touch(repo / "scripts" / "score_video_physical_3d.py")
        for name in ("batch_scheduler.py", "summarize_scores.py"):
            touch(repo / "batch_test" / name)
        return {
            "data": str(root / "data"),
            "cache_dir": str(root),
            "judge": "qwen3-vl-8b-native",
            "sam3": str(touch(root / "sam3.pt")),
            "da3": str(touch(root / "da3" / "config.json").parent),
            "domains": ["general"],
            "expected_domain_samples": {"general": 1},
            "expected_samples": 1,
            "sam3_server_urls": "http://127.0.0.1:8090",
            "reward_3d_server_urls": "http://127.0.0.1:8092",
        }

    def test_reference_video_stays_private_ground_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = tuple(WorldOlympiad(self._fixture(root)).cases(None))
            self.assertEqual([case.id for case in cases], ["general-c1"])
            self.assertEqual(set(cases[0].inputs), {"chunks"})
            self.assertEqual(set(cases[0].targets), {"reference"})
            self.assertEqual(cases[0].metadata["chunk_count"], 1)
            self.assertEqual(
                cases[0].inputs["chunks"].data["chunks"][0]["action"], "turn left"
            )

    def test_official_batch_pipeline_and_track_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WorldOlympiad(self._fixture(root))
            cases = tuple(benchmark.cases(None))
            timestamps = touch(root / "c1_chunks.json", b'{"chunks":[{"chunk_index":0,"generated_start_sec":0,"generated_end_sec":12}]}')
            predictions = (
                prediction(
                    cases[0].id,
                    video=video(root / "c1.mp4"),
                    timestamps=Artifact.file("core.json", timestamps),
                ),
            )

            def evaluator(arguments, kwargs):
                del kwargs
                name = Path(arguments[0]).name
                if name == "batch_scheduler.py":
                    manifest = read_jsonl(
                        Path(FakeContext.flag(arguments, "--manifest"))
                    )
                    rows = []
                    for item in manifest:
                        write_json(
                            Path(item["output"]),
                            {
                                "physical": {"score": 0.9},
                                "interaction": {"score": 0.4},
                                "three_d": {"final_score_normalized": 0.2},
                                "combined_score": 0.5,
                            },
                        )
                        rows.append(
                            {
                                "id": item["id"],
                                "status": "ok",
                                "output": item["output"],
                            }
                        )
                    summary = Path(FakeContext.flag(arguments, "--summary"))
                    summary.parent.mkdir(parents=True, exist_ok=True)
                    summary.write_text(
                        "".join(
                            f'{{"id": "{row["id"]}", "status": "ok", '
                            f'"output": "{row["output"]}"}}\n'
                            for row in rows
                        ),
                        encoding="utf-8",
                    )
                    return
                if name != "summarize_scores.py":
                    return
                write_json(
                    Path(FakeContext.flag(arguments, "--output-json")),
                    {
                        "status_counts": {"ok": 1},
                        "physical_questions": {
                            "overall": {
                                "total": 14,
                                "correct": 9,
                                "incorrect": 1,
                                "irrelevant": 4,
                                "unknown": 0,
                            }
                        },
                        "scores": {
                            "combined": {"count": 1, "mean": 0.5},
                            "three_d": {"count": 1, "mean": 0.2},
                            "interaction": {"count": 1, "mean": 0.4},
                            "clip_interaction": {"count": 0, "mean": 0.0},
                        },
                    },
                )
                touch(Path(FakeContext.flag(arguments, "--output-csv")))

            context = FakeContext(root / "run", evaluator)
            benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
            result = benchmark.evaluate(cases, predictions, context)
            self.assertEqual(
                [Path(arguments[0]).name for arguments, _ in context.commands],
                ["batch_scheduler.py", "summarize_scores.py"],
            )
            self.assertEqual(result.metrics["combined_score"], 0.5)
            self.assertEqual(result.metrics["physical"], 0.9)
            self.assertEqual(result.metrics["physical.general"], 0.9)
            self.assertEqual(result.metrics["interaction"], 0.4)
            self.assertEqual(result.metrics["three_d"], 0.2)
            self.assertNotIn("clip_interaction", result.metrics)
            self.assertEqual(result.metrics["physical.question_accuracy"], 0.9)
            self.assertEqual(result.metrics["coverage"], 1 / 1000)
            staged = (
                context.run_dir
                / "official"
                / "worldolympiad"
                / "cases"
                / "general"
                / "c1"
            )
            self.assertTrue((staged / "prompt.json").is_symlink())
            self.assertTrue((staged / "ref_c1.mp4").is_symlink())
            self.assertTrue((staged / "worldaakit_gen_c1.mp4").is_file())
            self.assertTrue(
                (staged / "worldaakit_gen_c1_chunk_timestamps.json").is_file()
            )
            manifest = read_jsonl(
                context.run_dir / "official" / "worldolympiad" / "manifest.jsonl"
            )
            self.assertEqual(manifest[0]["id"], "general-c1")

    def test_unscored_cases_fail_loudly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WorldOlympiad(self._fixture(root))
            cases = tuple(benchmark.cases(None))
            predictions = (
                prediction(
                    cases[0].id,
                    video=video(root / "c1.mp4"),
                    timestamps=Artifact.file(
                        "core.json", touch(root / "c1_chunks.json", b'{"chunks":[{"chunk_index":0,"generated_start_sec":0,"generated_end_sec":12}]}')
                    ),
                ),
            )

            def evaluator(arguments, kwargs):
                del kwargs
                if Path(arguments[0]).name != "batch_scheduler.py":
                    return
                summary = Path(FakeContext.flag(arguments, "--summary"))
                summary.parent.mkdir(parents=True, exist_ok=True)
                summary.write_text("", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "skipped 1 cases"):
                context = FakeContext(root / "run", evaluator)
                benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
                benchmark.evaluate(cases, predictions, context)


class OfficialSemanticsTest(unittest.TestCase):
    def test_worldolympiad_port_cardinality_fails_before_starting_services(self):
        good = {"sam3_gpus": "1,2", "sam3_ports": "8089,8090",
                "reward_3d_gpus": "3,4", "reward_3d_ports": "8092,8093"}
        WorldOlympiad(good)._validate_services()
        with self.assertRaisesRegex(ValueError, "one port per"):
            WorldOlympiad({**good, "sam3_ports": "8090"})._validate_services()
        with self.assertRaisesRegex(ValueError, "distinct ports"):
            WorldOlympiad({**good, "sam3_ports": "8092,8090"})._validate_services()


class JudgeBoundaryTest(JudgeRoleTest):
    def test_worldolympiad_http_uses_role_cache_and_keeps_messages(self):
        import json
        from urllib.request import ProxyHandler, Request as HttpRequest, build_opener
        from worldaakit.benchmarks._backends.worldolympiad.judge import serve
        with tempfile.TemporaryDirectory() as directory:
            root, calls = Path(directory), []
            _, context = self.roles(root, WorldOlympiad, "judge", calls)
            messages = [{"role": "system", "content": "native rubric"}, {"role": "user", "content": "native question"}]
            with serve(context.role("judge")) as url:
                for _ in range(2):
                    request = HttpRequest(url + "/v1/chat/completions",
                                          data=json.dumps({"messages": messages, "model": "ignored path"}).encode(),
                                          headers={"Content-Type": "application/json"})
                    with build_opener(ProxyHandler({})).open(request) as response:
                        self.assertEqual(json.load(response)["choices"][0]["message"]["content"], "native reply")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].inputs["messages"].data, messages)


class JudgeContractTest(unittest.TestCase):
    def test_private_scorer_prepares_its_environment_and_output(self):
        benchmark = WorldOlympiad()
        model, operation, outputs, _ = benchmark.scoring_backends["judge"]
        self.assertIn("usage", outputs)
        self.assertIn("usage", model.spec().endpoint(operation).outputs)
        model.options["checkpoint"] = "/fixture/checkpoint"
        self.assertIn(model.runtime_id, model.requirements_for_run())



class ServiceSelectionTest(unittest.TestCase):
    def test_worldolympiad_only_prepares_services_for_enabled_tracks(self):
        benchmark = WorldOlympiad({"skip_3d": True, "sam3_server_urls": ["http://sam3:8090"]})
        benchmark._validate_services()
        self.assertEqual(benchmark._active_services(), ("sam3",))
        self.assertEqual(benchmark.runtime_for_run().assets, ("{data}",))
        benchmark = WorldOlympiad({"skip_3d": True, "skip_physical": True})
        benchmark._validate_services()
        self.assertEqual(benchmark._active_services(), ())
        # 3D still needs SAM3 for the official dynamic-object mask.
        self.assertEqual(WorldOlympiad({"skip_physical": True})._active_services(),
                         ("sam3", "reward_3d"))
        with self.assertRaisesRegex(ValueError, "at least one"):
            WorldOlympiad({"skip_physical": True, "skip_interaction": True, "skip_3d": True})


class CoverageTest(unittest.TestCase):
    def test_partial_dimensions_are_not_reported_as_complete(self):
        from contextlib import nullcontext
        from worldaakit.io import write_jsonl
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            context = FakeContext(root / "run", None)
            benchmark = WorldOlympiad({"skip_3d": True})
            summary = root / "summary.jsonl"
            write_jsonl(summary, [{"id": "case1"}])
            with patch.object(benchmark, "_validate_services"), patch.object(
                benchmark, "_stage", return_value=[{"id": "case1"}]
            ), patch("worldaakit.benchmarks._backends.worldolympiad.judge.serve", return_value=nullcontext("http://fixture")), patch.object(
                benchmark, "_start_service", return_value=("http://fixture",)
            ), patch.object(benchmark, "_score", return_value=summary), patch.object(
                benchmark, "_aggregate", return_value=({}, summary, summary)
            ), patch.object(benchmark, "_summarize", return_value=({"combined_score": 0.5}, {})):
                benchmark.judges = {name: context.role(name) for name in benchmark.scorers}
                result = benchmark.evaluate((None,) * 1000, (), context)
            self.assertFalse(result.metadata["protocol_complete"])
            self.assertNotIn("judge", result.metadata)


class IntegrationTest(unittest.TestCase):
    def test_schedule_normalizes_prompt_aliases_and_seconds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            write_json(path, {"prompts": [
                {"chunk_index": 2, "description": "turn", "actions": ["left"], "interval": "[00:01:02, 00:01:05.5)"},
                "continue",
            ]})
            chunks = WorldOlympiad._chunks(path)
            self.assertEqual(chunks, [
                {"chunk_index": 2, "prompt": "turn", "action": ["left"], "start_sec": 62, "end_sec": 65.5},
                {"chunk_index": 1, "prompt": "continue", "action": None, "start_sec": None, "end_sec": None},
            ])
            write_json(path, {"text": "move", "source_interval": "2-4"})
            self.assertEqual(WorldOlympiad._chunks(path)[0]["end_sec"], 4)

    def test_timestamps_accept_json_or_file_and_require_complete_generated_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = WorldOlympiad(WorldOlympiadTest._fixture(root))
            cases = tuple(benchmark.cases(None))
            timeline = {"chunks": [{"chunk_index": 0, "generated_start_sec": 0, "generated_end_sec": 12}]}
            path = root / "times.json"
            write_json(path, timeline)
            for artifact in (Artifact.value("core.json", timeline), Artifact.file("core.json", path)):
                predictions = (prediction(cases[0].id, video=video(root / "video.mp4"), timestamps=artifact),)
                manifest = benchmark._stage(cases, predictions, root / "official")
                self.assertEqual(read_json(Path(manifest[0]["chunk_json"])), timeline)
                self.assertEqual(cases[0].inputs["chunks"].data["chunks"][0]["end_sec"], 15)
            for invalid, message in (
                ({"chunks": [{"chunk_index": 1, "generated_start_sec": 0, "generated_end_sec": 12}]}, "every prompt chunk"),
                ({"chunks": [{"chunk_index": 0, "generated_start_sec": 12, "generated_end_sec": 5}]}, "positive duration"),
                ({"chunks": [{"chunk_index": 0, "frame_start": 0, "frame_end": 12}]}, "required property"),
            ):
                predictions = (prediction(cases[0].id, video=video(root / "video.mp4"),
                                          timestamps=Artifact.value("core.json", invalid)),)
                with self.assertRaisesRegex(ValueError, message):
                    benchmark._stage(cases, predictions, root / "official")

    def test_discovery_and_suite_contract(self):
        import os
        from worldaakit.suite import load_suite
        from worldaakit.runner import EvaluationRunner
        registry = Registry.discover(strict=True)
        self.assertIn("worldolympiad", registry.benchmark_ids())
        class FixtureGenerator(ModelAdapter):
            id = "fixture-chunked-generator"
            protocol = WorldOlympiad.protocol
            inputs = WorldOlympiad.inputs
            outputs = WorldOlympiad.outputs
        registry.register_model(FixtureGenerator, source="test")
        selection = {"WORLDOLYMPIAD_MODEL": FixtureGenerator.id, "WORLDOLYMPIAD_ENDPOINT": "default"}
        with patch.dict(os.environ, selection):
            config = load_suite(Path(__file__).resolve().parents[2] / "examples/worldolympiad/template.yaml")
        self.assertEqual(len(config.runs), 1)
        run = config.runs[0]
        self.assertEqual(run.benchmark.id, "worldolympiad")
        bind(registry.model(run.model.id).spec(), WorldOlympiad.spec(), endpoint=run.model.endpoint)
        EvaluationRunner._reject_secrets(run.model.options, run.model.parameters, run.benchmark.options)

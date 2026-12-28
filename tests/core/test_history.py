from __future__ import annotations

import json
import io
from contextlib import redirect_stderr
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from worldaakit import Artifact, BenchmarkAdapter, EvaluationResult, ModelAdapter, Option
from worldaakit._engine.cache import dated_directory
from worldaakit.io import read_json
from worldaakit.models.mock import MockModel
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import (
    SuiteBenchmark,
    SuiteConfig,
    SuiteModel,
    SuiteRun,
    SuiteRunner,
)


class MediaModel(ModelAdapter):
    id = "history-model"
    version = "1"
    protocol = "history"
    inputs = {"prompt": "core.text"}
    outputs = {"media": "core.binary"}
    options = {"checkpoint": Option(path=True)}
    starts = 0
    calls = 0

    def start(self, context):
        type(self).starts += 1
        super().start(context)

    def predict(self, request):
        type(self).calls += 1
        path = self.context.run_dir / "generated.bin"
        path.write_bytes(
            (request.inputs["prompt"].data + str(request.parameters)).encode()
        )
        return {"media": Artifact("core.binary", uri=str(path))}


class MediaBenchmark(BenchmarkAdapter):
    id = "history-bench"
    version = "1"
    protocol = "history"
    inputs = {"prompt": "core.text"}
    outputs = {"media": "core.binary"}
    options = {"data": Option(path=True), "judge": Option(path=True, scope="evaluate")}
    calls = 0
    fail = False

    def cases(self, context):
        yield self.case(
            "one", inputs={"prompt": Path(self.options["data"]).read_text()}
        )

    def evaluate(self, cases, predictions, context):
        type(self).calls += 1
        if type(self).fail:
            raise RuntimeError("judge unavailable")
        assert Path(predictions[0].outputs["media"].uri).read_bytes()
        raw = context.run_dir / "raw.json"
        raw.write_text(
            json.dumps({"media": predictions[0].outputs["media"].uri, "score": 1.0})
        )
        return EvaluationResult(
            metrics={"score": 1.0},
            artifacts={"raw": Artifact("core.json", uri=str(raw))},
        )


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data.txt"
        self.data.write_text("prompt")
        self.checkpoint = self.root / "weights.bin"
        self.checkpoint.write_bytes(b"weights")
        self.judge = self.root / "judge.bin"
        self.judge.write_bytes(b"judge")
        self.registry = Registry()
        self.registry.register_model(MediaModel, source="test")
        self.registry.register_benchmark(MediaBenchmark, source="test")
        MediaModel.starts = MediaModel.calls = MediaBenchmark.calls = 0
        MediaBenchmark.fail = False

    def test_cached_evaluation_gets_updated_report_without_rerunning_model_or_judge(self):
        first = self.runner()
        first.run()
        before = (first.run_dir / "result.json").read_bytes()

        def finalize(benchmark, result):
            return replace(
                result,
                metrics={**result.metrics, "derived_total": result.metrics["score"] / 2},
                metadata={**result.metadata, "aggregation": "new formula"},
            )

        second = self.runner()
        with (
            patch.object(MediaBenchmark, "finalize_result", finalize),
            patch.object(MediaBenchmark, "evaluate", side_effect=AssertionError("judge must stay cached")),
            patch.object(MediaModel, "predict", side_effect=AssertionError("generation must stay cached")),
            patch("worldaakit.runner.SetupManager.inspect", side_effect=AssertionError("no setup for cached results")),
        ):
            result = second.run()
        self.assertEqual({s["status"] for s in result["stages"].values()}, {"cached"})
        self.assertEqual(result["metrics"], {"score": 1.0, "derived_total": 0.5})
        report = read_json(second.run_dir / "result.json")
        self.assertEqual(report["metrics"], result["metrics"])
        self.assertEqual(report["metadata"]["aggregation"], "new formula")
        self.assertEqual((first.run_dir / "result.json").read_bytes(), before)
        self.assertEqual(MediaModel.calls, 1)
        self.assertEqual(MediaBenchmark.calls, 1)

    def test_live_progress_for_execution_and_cache(self):
        output = io.StringIO()
        with redirect_stderr(output):
            self.runner().run()
        log = output.getvalue()
        self.assertLess(log.index("matching config"), log.index("checking cache"))
        self.assertLess(log.index("[predict] started"), log.index("[predict] completed"))
        self.assertIn("[evaluate] completed", log)
        output = io.StringIO()
        with redirect_stderr(output):
            self.runner().run()
        log = output.getvalue()
        for stage in ("cases", "predict", "evaluate"):
            self.assertIn(f"[{stage}] cache hit", log)
        self.assertNotIn("started; logs:", log)
        self.assertNotIn("'candidates':", log)

    def runner(self, *, model=None, benchmark=None, parameters=None, reuse=True):
        return EvaluationRunner(
            model=MediaModel.id,
            benchmark=MediaBenchmark.id,
            model_options={"checkpoint": str(self.checkpoint), **(model or {})},
            benchmark_options={
                "data": str(self.data),
                "judge": str(self.judge),
                **(benchmark or {}),
            },
            parameters=parameters,
            output_dir=self.root / "outputs",
            registry=self.registry,
            reuse_results=reuse,
        )

    def test_new_record_reuses_all_stages_without_start_or_setup(self):
        first = self.runner()
        first.run()
        second = self.runner()
        with patch(
            "worldaakit.runner.SetupManager.inspect",
            side_effect=AssertionError("must not inspect cached stages"),
        ):
            result = second.run()
        self.assertNotEqual(first.run_dir, second.run_dir)
        self.assertRegex(
            second.run_dir.name, r"history-model--history-bench-\d{8}-\d{6}"
        )
        self.assertEqual({s["status"] for s in result["stages"].values()}, {"cached"})
        self.assertEqual(
            (MediaModel.calls, MediaModel.starts, MediaBenchmark.calls), (1, 1, 1)
        )
        # Removing the source record must not break the new record's media.
        media = result["stages"]["predict"]["outputs"]["predictions"]["data"][0][
            "outputs"
        ]["media"]["uri"]
        shutil.rmtree(first.run_dir)
        self.assertTrue(Path(media).is_file())
        raw = result["stages"]["evaluate"]["outputs"]["result"]["data"]["artifacts"][
            "raw"
        ]["uri"]
        self.assertTrue(Path(json.loads(Path(raw).read_text())["media"]).is_file())

    def test_judge_failure_and_environment_change_reuse_generation(self):
        MediaBenchmark.fail = True
        self.assertFalse(self.runner().run()["success"])
        MediaBenchmark.fail = False
        result = self.runner(benchmark={"environment": "fixed-judge"}).run()
        self.assertTrue(result["success"])
        self.assertEqual(result["stages"]["predict"]["status"], "cached")
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (1, 2))

    def test_environment_changes_reuse_all_successful_stages(self):
        self.runner(model={"environment": "old-model"}, benchmark={"environment": "old-judge"}).run()
        with patch(
            "worldaakit.runner.SetupManager.inspect",
            side_effect=AssertionError("should reuse"),
        ):
            result = self.runner(
                model={"environment": "new-model"},
                benchmark={"environment": "new-judge"},
            ).run()
        self.assertTrue(all(s["status"] == "cached" for s in result["stages"].values()))
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (1, 1))

    def test_resume_keeps_existing_ids_and_a_new_output_uses_the_changed_prompts(self):
        data = self.root / "questions.json"
        new_experiment = self.root / "outputs"
        experiment = new_experiment / "first"

        def run(directory):
            runner = EvaluationRunner(model="mock", benchmark="mock", output_dir=directory,
                                      benchmark_options={"dataset": str(data)})
            with patch.object(MockModel, "predict", autospec=True, side_effect=MockModel.predict) as predict:
                result = runner.run()
            self.assertTrue(result["success"], result)
            rows = result["stages"]["predict"]["outputs"]["predictions"]["data"]
            return predict.call_count, {row["case_id"]: row["outputs"]["answer"]["data"] for row in rows}

        first = {"id": "one", "prompt": "original", "answer": "original"}
        data.write_text(json.dumps([first]))
        self.assertEqual(run(experiment), (1, {"one": "original"}))
        data.write_text(json.dumps([{**first, "prompt": "edited"},
                                    {"id": "two", "prompt": "new", "answer": "new"}]))
        self.assertEqual(run(experiment), (1, {"one": "original", "two": "new"}))
        self.assertEqual(run(new_experiment), (2, {"one": "edited", "two": "new"}))

    def test_mutable_dataset_rebuilds_cases_and_replay_uses_only_the_selected_archive(self):
        data = self.root / "samples.json"
        output = self.root / "mock"

        def run(**options):
            runner = EvaluationRunner(model="mock", benchmark="mock", output_dir=output,
                                      benchmark_options={"dataset": str(data)}, **options)
            return runner.run(), runner.run_dir

        def answer(text):
            data.write_text(json.dumps([{"id": "one", "prompt": "hello", "answer": text}]))

        answer("hello")
        first, archive = run()
        self.assertEqual(first["metrics"]["exact_match"], 1.0)
        same, _ = run()
        self.assertEqual(same["stages"]["cases"]["status"], "cached")
        answer("world")
        changed, _ = run()
        self.assertEqual(changed["metrics"]["exact_match"], 0.0)
        self.assertEqual(changed["stages"]["cases"]["status"], "completed")
        data.unlink()
        replay, _ = run(predictions_from=archive)
        self.assertEqual(replay["metrics"]["exact_match"], 1.0)
        self.assertEqual(Path(replay["stages"]["predict"]["cache"]["source_run"]), archive)
        rescored, _ = run(predictions_from=archive, reuse_results=False)
        self.assertEqual(rescored["metrics"], {"exact_match": 1.0})
        self.assertEqual([s["status"] for s in rescored["stages"].values()], ["cached", "cached", "completed"])
        empty = self.root / "empty"
        empty.mkdir()
        self.assertFalse(run(predictions_from=empty)[0]["success"])
        self.assertFalse(run()[0]["success"])

    def test_replay_parent_selects_cases_and_predictions_from_one_compatible_run(self):
        dataset = self.root / "samples.json"
        archives = self.root / "archives"

        def run(output, **settings):
            runner = EvaluationRunner(model="mock", benchmark="mock", output_dir=output,
                                      benchmark_options={"dataset": str(dataset)}, **settings)
            result = runner.run()
            self.assertTrue(result["success"], result["stages"])
            return runner.run_dir, result

        def infer(text, **options):
            dataset.write_text(json.dumps([{"id": "one", "prompt": text, "answer": "a"}]))
            path, _ = run(archives, stop_after="predict", **options)
            return path

        original = infer("a")
        damaged = infer("b")  # same model, newer dataset, invalid prediction record
        infer("c", model_options={"prefix": "other-model-settings:"})
        record = damaged / "evidence/stages/predict.json"
        data = json.loads(record.read_text())
        data["outputs"] = {}
        record.write_text(json.dumps(data))
        dataset.unlink()

        _, result = run(self.root / "scoring", predictions_from=archives, reuse_results=False)
        self.assertEqual(result["metrics"], {"exact_match": 1.0})
        for stage in ("cases", "predict"):
            self.assertEqual(result["stages"][stage]["cache"]["source_run"], str(original))

        # A named run selects only that run, even when someone stored another experiment below it.
        dataset.write_text(json.dumps([{"id": "one", "prompt": "nested", "answer": "a"}]))
        run(original / "another-experiment", stop_after="predict")
        dataset.unlink()
        _, exact = run(self.root / "scoring", predictions_from=original, reuse_results=False)
        self.assertEqual(exact["metrics"], {"exact_match": 1.0})
        self.assertEqual(exact["stages"]["predict"]["cache"]["source_run"], str(original))

    def test_version_bumps_reuse_existing_results(self):
        self.runner().run()
        with patch.object(MediaBenchmark, "version", "2"):
            result = self.runner().run()
        self.assertTrue(all(stage["status"] == "cached" for stage in result["stages"].values()))
        with patch.object(MediaModel, "version", "2"):
            result = self.runner().run()
        self.assertEqual(result["stages"]["cases"]["status"], "cached")
        self.assertEqual(result["stages"]["predict"]["status"], "cached")
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (1, 1))

    def test_moving_the_data_root_keeps_results(self):
        old_root, new_root = self.root / "data-a", self.root / "data-b"
        for root in (old_root, new_root):
            root.mkdir()
            (root / "data.txt").write_text("prompt")
        with patch.dict(os.environ, {"WORLDAAKIT_DATA": str(old_root)}):
            self.runner(benchmark={"data": str(old_root / "data.txt")}).run()
        with patch.dict(os.environ, {"WORLDAAKIT_DATA": str(new_root)}):
            result = self.runner(benchmark={"data": str(new_root / "data.txt")}).run()
        self.assertTrue(all(s["status"] == "cached" for s in result["stages"].values()))
        self.assertEqual(MediaModel.calls, 1)

    def test_sample_results_survive_parameter_and_checkpoint_changes(self):
        self.runner().run()
        self.runner(parameters={"seed": 2}).run()
        self.assertEqual(MediaModel.calls, 1)
        self.data.write_text("new prompt")
        self.checkpoint.write_bytes(b"new weights")
        result = self.runner(parameters={"seed": 2}).run()
        self.assertTrue(all(s["status"] == "cached" for s in result["stages"].values()))
        other = self.root / "other-data.txt"
        other.write_text("different prompt")
        self.runner(parameters={"seed": 2}, benchmark={"data": str(other)}).run()
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (1, 2))

    def test_gpu_changes_do_not_invalidate_but_no_cache_does(self):
        self.runner(model={"gpus": "0"}, benchmark={"gpu": "0"}).run()
        result = self.runner(model={"gpus": "1,2"}, benchmark={"gpu": "3"}).run()
        self.assertEqual(result["stages"]["evaluate"]["status"], "cached")
        self.runner(reuse=False).run()
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (2, 2))

    def test_nested_media_corruption_prevents_reuse(self):
        first = self.runner()
        result = first.run()
        media = result["stages"]["predict"]["outputs"]["predictions"]["data"][0][
            "outputs"
        ]["media"]["uri"]
        Path(media).write_bytes(b"corrupt")
        (first.run_dir / "generated.bin").write_bytes(b"corrupt")
        second = self.runner().run()
        self.assertEqual(second["stages"]["predict"]["status"], "completed")
        self.assertEqual(MediaModel.calls, 2)

    def test_existing_score_is_reused_when_judge_changes(self):
        self.runner().run()
        result = self.runner(benchmark={"judge": str(self.root / "missing")}).run()
        self.assertEqual(result["stages"]["predict"]["status"], "cached")
        self.assertEqual(result["stages"]["evaluate"]["status"], "cached")

    def test_atomic_date_allocation(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(
                pool.map(
                    lambda _: dated_directory(self.root / "dates", "run"), range(20)
                )
            )
        self.assertEqual(len(set(paths)), 20)

    def test_cache_miss_records_specific_candidate_before_execution(self):
        first = self.runner()
        first.run()
        (first.run_dir / "raw.json").unlink()
        second = self.runner()
        result = second.run()
        candidates = result["stages"]["evaluate"]["cache"]["candidates"]
        self.assertTrue(any("raw.json" in item["reason"] for item in candidates))
        events = [
            json.loads(line)
            for line in (second.run_dir / "evidence/events.jsonl")
            .read_text()
            .splitlines()
        ]
        missed = next(
            i
            for i, x in enumerate(events)
            if x["event"] == "cache_miss" and x["stage_id"] == "evaluate"
        )
        started = next(
            i
            for i, x in enumerate(events)
            if x["event"] == "stage_started" and x["stage_id"] == "evaluate"
        )
        self.assertLess(missed, started)

    def test_raw_result_corruption_only_repeats_evaluation(self):
        first = self.runner()
        first.run()
        (first.run_dir / "raw.json").write_text('{"score": 0}')
        result = self.runner().run()
        self.assertEqual(result["stages"]["predict"]["status"], "cached")
        self.assertEqual(result["stages"]["evaluate"]["status"], "completed")
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (1, 2))

    def test_logs_only_record_cannot_supply_media(self):
        first = self.runner()
        first.run()
        shutil.rmtree(first.run_dir / "artifacts")
        (first.run_dir / "generated.bin").unlink()
        result = self.runner().run()
        self.assertEqual(result["stages"]["predict"]["status"], "completed")
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (2, 2))

    def test_maintenance_commands_do_not_create_dated_records(self):
        runner = self.runner()
        runner.plan()
        runner.setup()
        runner.doctor()
        self.assertEqual([p.name for p in runner.output_dir.iterdir()], [".setup"])
        self.assertTrue(runner.run()["success"])

    def test_concurrent_shared_setup_lock_writes_are_atomic(self):
        from worldaakit.io import write_json

        path = self.root / "shared.json"
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: write_json(path, {"writer": i}), range(30)))
        self.assertIn(json.loads(path.read_text())["writer"], range(30))

    def test_different_suite_cell_label_requires_explicit_replay(self):
        output = self.root.resolve() / "outputs"
        archive = output / "archive"
        record = archive / "cells" / "former-model--former-bench"
        previous = EvaluationRunner(model="mock", benchmark="mock", output_dir=output, record_dir=record)
        self.assertTrue(previous.run()["success"])
        old = {"model": {"id": "former-model"}, "benchmark": {"id": "former-bench"}}
        (archive / "config.json").write_text(json.dumps({"config": {"runs": [old]}}))

        pair = SuiteRun(SuiteModel("mock"), SuiteBenchmark("mock"))
        config = SuiteConfig("current", (pair,), output)
        fresh = SuiteRunner(config).run()["cells"][0]
        self.assertEqual(fresh["stages"]["predict"]["status"], "completed")
        resumed = SuiteRunner(config).run()["cells"][0]
        self.assertEqual(resumed["stages"]["predict"]["status"], "cached")
        self.assertEqual(resumed["stages"]["predict"]["cache"]["source_run"], fresh["run_dir"])

        replay = SuiteRunner(config, predictions_from=record, reuse_results=False).run()["cells"][0]
        for stage in ("cases", "predict"):
            self.assertEqual(replay["stages"][stage]["status"], "cached")
            self.assertEqual(Path(replay["stages"][stage]["cache"]["source_run"]), record)
        self.assertEqual(replay["stages"]["evaluate"]["status"], "completed")
        self.assertEqual(replay["metrics"], fresh["metrics"])

    def test_suite_reorder_and_addition_preserve_other_results(self):
        def entry(seed):
            return SuiteRun(
                SuiteModel(
                    MediaModel.id, {"checkpoint": str(self.checkpoint)}, {"seed": seed}
                ),
                SuiteBenchmark(
                    MediaBenchmark.id,
                    {"data": str(self.data), "judge": str(self.judge)},
                ),
            )

        SuiteRunner(
            SuiteConfig("suite", (entry(1), entry(2)), self.root / "outputs"),
            self.registry,
        ).run()
        result = SuiteRunner(
            SuiteConfig(
                "renamed-suite", (entry(2), entry(1), entry(3)), self.root / "outputs"
            ),
            self.registry,
        ).run()
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (3, 3))
        self.assertEqual(result["cells"][0]["stages"]["predict"]["status"], "cached")
        self.assertEqual(result["cells"][1]["stages"]["predict"]["status"], "cached")
        isolated = SuiteRunner(
            SuiteConfig("suite", (entry(1),), self.root / "isolated-output"),
            self.registry,
        ).run()
        self.assertEqual(
            isolated["cells"][0]["stages"]["predict"]["status"], "completed"
        )
        self.assertEqual((MediaModel.calls, MediaBenchmark.calls), (4, 4))


if __name__ == "__main__":
    unittest.main()

"""Split evaluation: ``--skip-score`` on one machine, ``--score-from`` on another."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from split_runs import SplitRunMixin

from worldaakit.adapter import AsyncModelAdapter, BenchmarkAdapter, ModelAdapter
from worldaakit.api.driver import GenerationRejected
from worldaakit.cli import main
from worldaakit.contracts import Artifact, ArtifactBundle, Operation
from worldaakit.io import read_json
from worldaakit.options import Option
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.runtime import Runtime


class TextBatchModel(ModelAdapter):
    id = "text-batch"
    version = "1"
    endpoints = {
        "generate": {
            "protocol": "fixture.text-assets",
            "inputs": {
                "instruction": {"type_id": "core.text", "semantic": "prompt"},
                "images": "core.image[]?",
            },
            "outputs": {
                "completion": {"type_id": "core.text", "semantic": "answer"},
                "features": {"type_id": "core.binary", "semantic": "embeddings", "many": True},
            },
            "parameters": {
                "type": "object",
                "properties": {"factor": {"type": "integer"}},
                "additionalProperties": False,
            },
        }
    }
    batches = []
    runtime = Runtime(binaries=("python",))

    def predict_many(self, requests):
        self.batches.append((self.id, [request.case_id for request in requests]))
        output = self.context.run_dir / "features.bin"
        self.context.command(
            ["-c", "from pathlib import Path; import sys; Path(sys.argv[1]).write_bytes(b'features')",
             str(output)],
            runtime="core", name="fixture-batch", python=True,
        )
        return [
            {"completion": str(request.parameters["factor"]),
             "features": [Artifact.file("core.binary", output)]}
            for request in requests
        ]


class OtherTextModel(TextBatchModel):
    id = "other-text"


class TextBenchmark(BenchmarkAdapter):
    id = "text-benchmark"
    version = "1"
    protocol = "fixture.text-assets"
    inputs = {"prompt": "core.text", "images": "core.image[]?"}
    outputs = {"answer": "core.text", "embeddings": "core.binary[]"}
    targets = {"expected": "core.text"}
    options = {"count": Option()}
    runtime = Runtime(binaries=("python",))

    def cases(self, context):
        for index in range(self.options.get("count", 2)):
            yield self.case(
                str(index), inputs={"prompt": "hello"},
                targets={"expected": str(index + 1)}, parameters={"factor": index + 1},
            )

    def evaluate(self, cases, predictions, context):
        for case, prediction in zip(cases, predictions, strict=True):
            assert prediction.outputs["answer"].data == case.targets["expected"].data
            assert prediction.provenance["parameters"]["factor"] == case.parameters["factor"]
            assert Path(prediction.outputs["embeddings"][0].uri).read_bytes() == b"features"
        return {"coverage": len(predictions) / len(cases)}


class OtherBenchmark(TextBenchmark):
    id = "other-benchmark"

    def cases(self, context):
        for case in super().cases(context):
            yield replace(case, id=f"other-{case.id}")


class AsyncTextModel(AsyncModelAdapter):
    id = "async-text"
    version = "1"
    endpoints = TextBatchModel.endpoints
    submits = 0
    fail_poll = False
    fail_submit = False
    reject_cases = set()

    def submit(self, request):
        type(self).submits += 1
        if request.case_id in self.reject_cases:
            raise GenerationRejected("Explicit input rejection", code="fixture-rejected")
        if self.fail_submit:
            raise OSError("Connection lost after acceptance")
        return Operation(f"job-{self.submits}", metadata={"request": request.to_dict()})

    def poll(self, operation):
        if self.fail_poll:
            raise OSError("Temporary polling outage")
        return replace(operation, state="succeeded")

    def collect(self, operation):
        request = operation.metadata["request"]
        output = self.context.run_dir / f"{operation.id}.bin"
        output.write_bytes(b"features")
        return ArtifactBundle(
            case_id=request["case_id"], request_id=request["id"],
            outputs={"completion": Artifact.value("core.text", str(request["parameters"]["factor"])),
                     "features": (Artifact.file("core.binary", output),)},
        )


class GenericSplitTest(SplitRunMixin, unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.registry = Registry()
        for model in (TextBatchModel, OtherTextModel, AsyncTextModel):
            self.registry.register_model(model, source="fixture")
        for benchmark in (TextBenchmark, OtherBenchmark):
            self.registry.register_benchmark(benchmark, source="fixture")
        TextBatchModel.batches = []
        AsyncTextModel.submits, AsyncTextModel.fail_poll, AsyncTextModel.fail_submit = 0, False, False
        AsyncTextModel.reject_cases = set()

    def suite(self, name, models, count=2, benchmarks=(TextBenchmark,), **options):
        config = self.write_suite(
            name,
            [{"id": model, "options": {"submit_interval_seconds": 0}} if isinstance(model, str) else model
             for model in models],
            [{"id": benchmark.id, "options": {"count": count}} for benchmark in benchmarks],
        )
        return self.run_suite(config, **options)

    def test_stage_requirements_follow_the_split(self):
        def requirements(**options):
            runner = EvaluationRunner(model=TextBatchModel.id, benchmark=TextBenchmark.id,
                                      registry=self.registry, output_dir=self.root, **options)
            return set(runner.plan().plan.requirements)

        self.assertEqual(requirements(), {f"assets-{TextBatchModel.id}", f"assets-{TextBenchmark.id}"})
        self.assertEqual(requirements(stop_after="predict"), {f"assets-{TextBatchModel.id}"})
        self.root.joinpath("predictions").mkdir()
        self.assertEqual(requirements(predictions_from=self.root / "predictions"), {f"assets-{TextBenchmark.id}"})
        with self.assertRaisesRegex(ValueError, "no stage 'scoring'"):
            requirements(stop_after="scoring")

    def test_batch_models_split_and_a_moved_run_scores_without_the_model(self):
        inferred = self.suite("infer", [TextBatchModel.id, OtherTextModel.id], stop_after="predict")
        self.assertTrue(inferred["success"], inferred)
        self.assertEqual(TextBatchModel.batches,
                         [(TextBatchModel.id, ["0", "1"]), (OtherTextModel.id, ["0", "1"])])
        for cell in inferred["cells"]:
            self.assertEqual(set(cell["stages"]), {"cases", "predict"})
            self.assertEqual(cell["metrics"], {})
        moved = self.root / "other-server" / "infer"
        moved.parent.mkdir()
        shutil.move(str(self.root / "infer"), moved)
        with (
            patch.object(TextBatchModel, "__init__",
                         side_effect=AssertionError("scoring cannot instantiate the model")),
            patch.object(TextBatchModel, "requirements_for_run",
                         side_effect=AssertionError("scoring cannot check the generation runtime")),
        ):
            report = self.suite("judge", [TextBatchModel.id, OtherTextModel.id], predictions_from=moved)
        self.assertTrue(report["success"], report)
        self.assertEqual([cell["metrics"] for cell in report["cells"]], [{"coverage": 1.0}] * 2)
        self.assertEqual(len(TextBatchModel.batches), 2)

    def test_scoring_never_generates_predictions_that_were_not_recorded(self):
        self.assertTrue(self.suite("infer", [TextBatchModel.id], stop_after="predict")["success"])
        changed = {"id": TextBatchModel.id, "parameters": {"factor": 99}}
        report = self.suite("judge", [changed], predictions_from=self.root / "infer")
        self.assertFalse(report["success"])
        stages = report["cells"][0]["stages"]
        self.assertEqual(stages["predict"]["status"], "failed")
        self.assertEqual(stages["evaluate"]["status"], "blocked")
        scorecard = read_json(self.cell_runs(report)[0] / "scorecard.json")
        self.assertIn("never executed here", scorecard["stages"]["predict"]["error"])
        self.assertEqual(len(TextBatchModel.batches), 1)

    def test_scorer_change_reuses_saved_cases_and_predictions(self):
        class ScoredBenchmark(TextBenchmark):
            options = {**TextBenchmark.options, "judge_mode": Option(str, default="v1", scope="evaluate")}

        self.registry = Registry()
        self.registry.register_model(TextBatchModel, source="fixture")
        self.registry.register_benchmark(ScoredBenchmark, source="fixture")
        self.assertTrue(self.suite("infer", [TextBatchModel.id], benchmarks=(ScoredBenchmark,),
                                   stop_after="predict")["success"])
        config = self.write_suite(
            "judge",
            [{"id": TextBatchModel.id, "options": {"submit_interval_seconds": 0}}],
            [{"id": ScoredBenchmark.id, "options": {"count": 2, "judge_mode": "v2"}}],
        )
        report = self.run_suite(config, predictions_from=self.root / "infer")
        self.assertTrue(report["success"], report)
        stages = report["cells"][0]["stages"]
        self.assertEqual([stages[name]["status"] for name in ("cases", "predict", "evaluate")],
                         ["cached", "cached", "completed"])
        self.assertEqual(len(TextBatchModel.batches), 1)

        # --no-cache (reuse_results=False) re-runs scoring without re-running the model when scoring from archive.
        rerun = self.run_suite(config, predictions_from=self.root / "infer", reuse_results=False)
        self.assertTrue(rerun["success"], rerun)
        self.assertEqual(rerun["cells"][0]["stages"]["evaluate"]["status"], "completed")
        self.assertEqual(len(TextBatchModel.batches), 1)

    def test_async_receipt_recovers_without_new_submission_then_scores(self):
        AsyncTextModel.fail_poll = True
        self.assertFalse(self.suite("infer", [AsyncTextModel.id], count=1, stop_after="predict")["success"])
        AsyncTextModel.fail_poll = False
        model = {"id": AsyncTextModel.id, "options": {"submit_interval_seconds": 0, "max_new_tasks": 0}}
        self.assertTrue(self.suite("infer", [model], count=1, stop_after="predict")["success"])
        self.assertEqual(AsyncTextModel.submits, 1)
        report = self.suite("judge", [AsyncTextModel.id], count=1, predictions_from=self.root / "infer")
        self.assertTrue(report["success"], report)

    def test_ambiguous_submission_is_never_repeated(self):
        AsyncTextModel.fail_submit = True
        self.assertFalse(self.suite("infer", [AsyncTextModel.id], stop_after="predict")["success"])
        AsyncTextModel.fail_submit = False
        report = self.suite("infer", [AsyncTextModel.id], stop_after="predict")
        self.assertFalse(report["success"])
        self.assertEqual(AsyncTextModel.submits, 1)
        errors = read_json(self.cell_runs(report)[0] / "evidence" / "inference-errors.json")
        self.assertIn("Submission outcome unknown", json.dumps(errors))

    def test_rejection_does_not_stop_the_next_benchmark_or_resubmit(self):
        AsyncTextModel.reject_cases = {"0"}
        benchmarks = (TextBenchmark, OtherBenchmark)
        report = self.suite("infer", [AsyncTextModel.id], count=1, benchmarks=benchmarks,
                            stop_after="predict")
        self.assertEqual([cell["success"] for cell in report["cells"]], [False, True])
        self.assertEqual(AsyncTextModel.submits, 2)
        model = {"id": AsyncTextModel.id, "options": {"submit_interval_seconds": 0, "max_new_tasks": 0}}
        resumed = self.suite("infer", [model], count=1, benchmarks=benchmarks, stop_after="predict")
        self.assertEqual([cell["success"] for cell in resumed["cells"]], [False, True])
        self.assertEqual(AsyncTextModel.submits, 2)
        # An unrecognized refusal never shrinks the scoring denominator.
        judged = self.suite("judge", [AsyncTextModel.id], count=1, benchmarks=benchmarks,
                            predictions_from=self.root / "infer")
        self.assertEqual([cell["success"] for cell in judged["cells"]], [False, True])

    def test_cli_splits_a_suite_and_returns_exit_codes(self):
        config = self.write_suite("cli", [{"id": TextBatchModel.id}],
                                  [{"id": TextBenchmark.id, "options": {"count": 2}}])
        with patch("worldaakit.suite.default_registry", return_value=self.registry):
            for arguments, code in (
                (["suite", "doctor", "--config", str(config), "--skip-score"], 0),
                (["suite", "run", "--config", str(config), "--skip-score"], 0),
                (["suite", "doctor", "--config", str(config), "--score-from", str(self.root / "cli")], 0),
                (["suite", "run", "--config", str(config), "--score-from", str(self.root / "cli")], 0),
                (["suite", "run", "--config", str(config), "--score-from", str(self.root / "missing")], 2),
            ):
                stdout, stderr = io.StringIO(), io.StringIO()
                with self.subTest(arguments=arguments), patch("sys.stdout", stdout), patch("sys.stderr", stderr):
                    self.assertEqual(main(arguments), code)
                if arguments[:2] == ["suite", "run"] and "--skip-score" in arguments:
                    payload = json.loads(stdout.getvalue())
                    self.assertTrue(payload["success"])
                    self.assertIn("--score-from", stderr.getvalue())
        self.assertEqual(len(TextBatchModel.batches), 1)

    def test_cli_single_run_skip_score_and_score_from(self):
        out_infer = self.root / "single-infer"
        out_score = self.root / "single-score"
        with patch("worldaakit.runner.default_registry", return_value=self.registry):
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch("sys.stdout", stdout), patch("sys.stderr", stderr):
                code = main([
                    "run", "--model", TextBatchModel.id, "--benchmark", TextBenchmark.id,
                    "--benchmark-option", "count=2", "--output-dir", str(out_infer), "--skip-score",
                ])
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["success"])
            run_dir = payload["run_dir"]
            self.assertIn(f"--score-from {run_dir}", stderr.getvalue())

            stdout, stderr = io.StringIO(), io.StringIO()
            with patch("sys.stdout", stdout), patch("sys.stderr", stderr):
                code = main([
                    "run", "--model", TextBatchModel.id, "--benchmark", TextBenchmark.id,
                    "--benchmark-option", "count=2", "--output-dir", str(out_score), "--score-from", run_dir,
                ])
            self.assertEqual(code, 0)
            scored = json.loads(stdout.getvalue())
            self.assertTrue(scored["success"])
            self.assertEqual(scored["metrics"]["coverage"], 1.0)
        self.assertEqual(len(TextBatchModel.batches), 1)

    def test_cli_rejects_conflicting_or_removed_split_flags(self):
        for arguments in (
            ["run", "--model", "m", "--benchmark", "b", "--skip-score", "--score-from", "/tmp/run"],
            ["suite", "run", "--config", "suite.yaml", "--skip-score", "--score-from", "/tmp/run"],
            ["run", "--model", "m", "--benchmark", "b", "--stop-after", "predict"],
            ["run", "--model", "m", "--benchmark", "b", "--predictions-from", "/tmp/run"],
            ["suite", "run", "--config", "suite.yaml", "--stop-after", "predict"],
            ["suite", "run", "--config", "suite.yaml", "--predictions-from", "/tmp/run"],
        ):
            with self.subTest(arguments=arguments), patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as exited:
                    main(arguments)
                self.assertEqual(exited.exception.code, 2)

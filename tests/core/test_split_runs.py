"""Split evaluation: ``--skip-score`` on one machine, ``--score-from`` on another."""

from __future__ import annotations

from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from worldaakit.adapter import AsyncModelAdapter, BenchmarkAdapter, ModelAdapter
from worldaakit.options import Option
from worldaakit.api.driver import GenerationRejected
from worldaakit.cli import load_env, main
from worldaakit.contracts import Artifact, ArtifactBundle, Operation
from worldaakit.io import read_json, write_json
from worldaakit.models.seedance2p5 import Seedance2p5
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import SuiteRunner, load_suite
from worldaakit.runtime import Runtime


class SplitRunMixin:
    """A suite run that stops after prediction, and one that scores recorded predictions."""

    def write_suite(self, name, models, benchmarks):
        config = self.root / f"{name}.json"
        write_json(config, {"name": name, "output_dir": str(self.root / name),
                            "models": models, "benchmarks": benchmarks})
        return config

    def run_suite(self, config, **options):
        return SuiteRunner(load_suite(config, registry=self.registry), self.registry, **options).run()

    def cell_runs(self, report):
        return [Path(cell["run_dir"]) for cell in report["cells"]]

    def result(self, report, index=0):
        return read_json(self.cell_runs(report)[index] / "result.json")

    def coverage(self, report, index=0):
        return self.result(report, index)["metadata"]["generation_coverage"]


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


class SplitFixture(BenchmarkAdapter):
    id = "split-fixture"
    protocol = "generation.image_text_to_video"
    inputs = {"prompt": "core.text", "image": "core.image"}
    outputs = {"video": "core.video"}
    options = {"data": Option(path=True)}
    scored = []

    def cases(self, context):
        data = Path(self.options["data"])
        rows = read_json(data / "rows.json")[: self.options.get("limit")]
        for index in rows:
            yield self.case(
                f"case-{index}",
                inputs={"prompt": f"prompt-{index}", "image": data / "image.png"},
                metadata={"record": {"index": index}},
            )

    def evaluate(self, cases, predictions, context):
        self.scored.append([case.id for case in cases])
        for case, prediction in zip(cases, predictions, strict=True):
            assert case.id == prediction.case_id
            assert Path(case.inputs["image"].uri).is_file()
            assert Path(prediction.outputs["video"].uri).is_file()
        return {"mean_index": sum(case.metadata["record"]["index"] for case in cases) / len(cases)}


class SeedanceSplitTest(SplitRunMixin, unittest.TestCase):
    """Paid-API safety across split runs: no duplicate POST, explicit exclusions, no key to score."""

    def setUp(self):
        import av
        from PIL import Image

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = self.root / ".env"
        self.env.write_text("SEEDANCE_API_KEY=fixture-secret\n")
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        load_env(self.env)
        self.data = self.root / "cpu-data"
        self.data.mkdir()
        Image.new("RGB", (640, 360), "red").save(self.data / "image.png")
        self.video = self.root / "video.mp4"
        with av.open(str(self.video), "w") as container:
            stream = container.add_stream("mpeg4", rate=24)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for _ in range(2):
                frame = av.VideoFrame(64, 48, "yuv420p")
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        self.registry = Registry()
        self.registry.register_benchmark(SplitFixture, source="fixture")
        SplitFixture.scored = []
        self.posts, self.gets, self.tasks = [], [], {}
        self.network_lock = threading.Lock()
        self.ambiguous_post = False
        self.fail_get = False
        self.timeout_prompts, self.rejected_prompts, self.failed_prompts = set(), set(), {}
        self.rejection_code = "InputImageSensitiveContentDetected.PrivacyInformation"
        self.post_failure = None
        owner = self

        class Transport:
            def open(self, request, timeout=None):
                if request.get_method() == "POST":
                    with owner.network_lock:
                        payload = json.loads(request.data)
                        owner.posts.append(payload)
                        if payload["prompt"] in owner.rejected_prompts:
                            body = {"code": "fail_to_fetch_task", "message": json.dumps({"error": {
                                "code": owner.rejection_code,
                                "message": "Input image may contain real person"}})}
                            raise HTTPError(request.full_url, 400, "input rejected", {},
                                            io.BytesIO(json.dumps(body).encode()))
                        if owner.post_failure:
                            raise HTTPError(request.full_url, owner.post_failure, "failed", {},
                                            io.BytesIO(b'{"code":"invalid_api_key"}'))
                        task_id = f"task-{len(owner.posts)}"
                        owner.tasks[task_id] = payload
                    if owner.ambiguous_post:
                        raise OSError("Connection lost after submission")
                    if payload["prompt"] in owner.timeout_prompts:
                        raise TimeoutError("The read operation timed out")
                    return io.BytesIO(json.dumps({"task_id": task_id, "status": "QUEUED"}).encode())
                if "video/generations/" in request.full_url:
                    task_id = request.full_url.rsplit("/", 1)[-1]
                    owner.gets.append(task_id)
                    if owner.fail_get:
                        raise OSError("Temporary polling outage")
                    prompt = owner.tasks[task_id]["prompt"]
                    task = {"task_id": task_id}
                    if prompt in owner.failed_prompts:
                        task.update(status="FAILED", fail_reason=owner.failed_prompts[prompt])
                    else:
                        task.update(status="SUCCESS", result_url="https://media.example/video.mp4")
                    return io.BytesIO(json.dumps(task).encode())
                return io.BytesIO(owner.video.read_bytes())

        class FakeSeedance(Seedance2p5):
            def start(self, context):
                super().start(context)
                self._http.opener = Transport()

        self.registry.register_model(FakeSeedance, source="fixture")
        self.count = 1
        self.model_options = {}

    def config(self, name, benchmark=SplitFixture, **runtime):
        write_json(self.data / "rows.json", list(range(self.count)))
        options = {
            # Transport fakes the gateway protocol, not the official Ark default.
            "base_url": "https://gateway.example/v1",
            "cache_dir": str(self.root / "api-cache"),
            "max_retries": 0, "poll_interval_seconds": 0.001, "submit_interval_seconds": 0,
            **self.model_options, **runtime,
        }
        return self.write_suite(name, [{"id": Seedance2p5.id, "options": options}],
                                [{"id": benchmark.id, "options": {"data": str(self.data)}}])

    def infer(self, **runtime):
        return self.run_suite(self.config("infer", **runtime), stop_after="predict")

    def judge(self, source=None, benchmark=SplitFixture):
        return self.run_suite(self.config("judge", benchmark), predictions_from=source or self.root / "infer")

    def remove_inference_machine(self):
        """Keep only the inference outputs, moved to another path."""
        moved = self.root / "gpu-server" / "infer"
        moved.parent.mkdir()
        shutil.move(str(self.root / "infer"), moved)
        shutil.rmtree(self.data)
        shutil.rmtree(self.root / "api-cache")
        self.env.unlink()
        os.environ.pop("SEEDANCE_API_KEY")
        return moved

    def enable(self, **policy):
        self.model_options.update(policy)

    def test_moved_predictions_score_without_key_dataset_receipts_or_api(self):
        self.assertTrue(self.infer()["success"])
        self.assertEqual(len(self.posts), 1)
        for path in (self.root / "infer").rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl"}:
                self.assertNotIn("fixture-secret", path.read_text(), path)
        moved = self.remove_inference_machine()
        with (
            patch.object(Seedance2p5, "__init__", side_effect=AssertionError("no API adapter")),
            patch.object(Seedance2p5, "start", side_effect=AssertionError("no API start")),
        ):
            first = self.judge(moved)
            again = self.judge(moved)
        self.assertTrue(first["success"], first)
        self.assertTrue(again["success"], again)
        self.assertEqual(first["cells"][0]["metrics"], {"mean_index": 0})
        self.assertEqual(again["cells"][0]["stages"]["evaluate"]["status"], "cached")
        self.assertEqual(SplitFixture.scored, [["case-0"]])
        self.assertEqual(len(self.posts), 1)

    def test_shared_budget_resumes_and_completed_videos_are_never_resubmitted(self):
        self.count = 5
        self.assertFalse(self.infer(concurrency=4, max_new_tasks=2)["success"])
        self.assertEqual(len(self.posts), 2)
        self.assertFalse(self.judge()["success"])
        self.assertTrue(self.infer(concurrency=3, max_new_tasks=3)["success"])
        self.assertEqual(len(self.posts), 5)
        repeated = self.infer(max_new_tasks=0)
        self.assertTrue(repeated["success"])
        self.assertEqual(repeated["cells"][0]["stages"]["predict"]["status"], "cached")
        self.assertEqual(len(self.posts), 5)

    def test_polling_failure_resumes_the_same_paid_task(self):
        self.fail_get = True
        self.assertFalse(self.infer()["success"])
        self.fail_get = False
        self.assertTrue(self.infer(max_new_tasks=0)["success"])
        self.assertEqual(len(self.posts), 1)
        self.assertEqual(self.gets, ["task-1", "task-1"])

    def test_ambiguous_submission_stops_new_paid_tasks(self):
        self.count = 3
        self.ambiguous_post = True
        self.assertFalse(self.infer()["success"])
        self.assertEqual(len(self.posts), 1)
        self.ambiguous_post = False
        again = self.infer()
        self.assertFalse(again["success"])
        self.assertEqual(len(self.posts), 1)
        errors = read_json(self.cell_runs(again)[0] / "evidence" / "inference-errors.json")
        self.assertIn("Submission outcome unknown", json.dumps(errors))

    def test_enabled_unknown_retry_resubmits_once_and_scores(self):
        self.count = 3
        self.ambiguous_post = True
        self.assertFalse(self.infer()["success"])
        self.ambiguous_post = False
        self.enable(retry_unknown_submissions=True)
        self.assertTrue(self.infer(concurrency=3)["success"])
        self.assertEqual(len(self.posts), 4)
        self.assertEqual(len(list((self.root / "api-cache").glob("*/operation.unknown-*.json"))), 1)
        self.assertTrue(self.infer(max_new_tasks=0)["success"])
        self.assertEqual(len(self.posts), 4)
        self.assertTrue(self.judge()["success"])
        self.assertEqual(SplitFixture.scored, [["case-0", "case-1", "case-2"]])

    def test_sample_failures_continue_and_only_failed_samples_are_retried(self):
        self.count = 4
        self.enable(retry_failed_samples=True, retry_unknown_submissions=True)
        self.failed_prompts["prompt-0"] = "The service encountered an unexpected internal error."
        self.timeout_prompts.add("prompt-1")
        self.rejected_prompts.add("prompt-2")
        self.assertFalse(self.infer(concurrency=2)["success"])
        self.assertEqual(len(self.posts), 4)
        self.failed_prompts.clear()
        self.timeout_prompts.clear()
        self.assertTrue(self.infer()["success"])
        self.assertEqual(sorted(post["prompt"] for post in self.posts[4:]), ["prompt-0", "prompt-1"])
        self.assertEqual(len(list((self.root / "api-cache").rglob("operation.failed-*.json"))), 1)
        self.assertEqual(len(list((self.root / "api-cache").rglob("operation.unknown-*.json"))), 1)
        gets = list(self.gets)
        self.assertTrue(self.infer()["success"])
        self.assertEqual((len(self.posts), self.gets), (6, gets))
        scored = self.judge()
        self.assertTrue(scored["success"], scored)
        self.assertEqual(self.coverage(scored)["rejected_cases"], 1)
        self.assertEqual(SplitFixture.scored, [["case-0", "case-1", "case-3"]])

    def test_timeout_exclusions_score_the_rest_without_calling_the_api(self):
        self.count = 6
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.update({"prompt-0", "prompt-2"})
        self.rejected_prompts.add("prompt-1")
        report = self.infer(concurrency=3)
        self.assertTrue(report["success"], report)
        self.assertEqual(len(self.posts), 6)
        receipts = {path: path.read_bytes() for path in (self.root / "api-cache").rglob("operation.json")}
        self.timeout_prompts.clear()
        self.assertTrue(self.infer()["success"])
        self.assertEqual(len(self.posts), 6)
        self.assertTrue(all(path.read_bytes() == data for path, data in receipts.items()))
        moved = self.remove_inference_machine()
        with patch.object(Seedance2p5, "__init__", side_effect=AssertionError("no API adapter")):
            scored = self.judge(moved)
        self.assertTrue(scored["success"], scored)
        self.assertEqual(SplitFixture.scored, [["case-3", "case-4", "case-5"]])
        coverage = self.coverage(scored)
        self.assertEqual((coverage["scored_cases"], coverage["skipped_cases"], coverage["rejected_cases"]),
                         (3, 2, 1))
        self.assertEqual(coverage["generation_coverage"], 0.5)
        self.assertIn("generation timed out", coverage["note"])
        self.assertIn("Moderation rejected", coverage["note"])
        self.assertEqual({item["case_id"] for item in coverage["excluded_samples"]
                          if item["category"] == "timeout"}, {"case-0", "case-2"})

    def test_retry_policy_reopens_timeout_exclusions(self):
        self.count = 4
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.update({"prompt-0", "prompt-1"})
        self.rejected_prompts.add("prompt-2")
        self.assertTrue(self.infer()["success"])
        # A new policy is a new prediction identity: old exclusions are not scored under it.
        self.enable(retry_failed_samples=True)
        self.assertFalse(self.judge()["success"])
        self.timeout_prompts.clear()
        self.assertTrue(self.infer()["success"])
        self.assertEqual(sorted(post["prompt"] for post in self.posts[4:]), ["prompt-0", "prompt-1"])
        scored = self.judge()
        self.assertTrue(scored["success"], scored)
        self.assertEqual(SplitFixture.scored, [["case-0", "case-1", "case-3"]])

    def test_all_excluded_samples_cannot_produce_a_score(self):
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.add("prompt-0")
        self.assertTrue(self.infer()["success"])
        report = self.judge()
        self.assertFalse(report["success"])
        scorecard = read_json(self.cell_runs(report)[0] / "scorecard.json")
        self.assertIn("no scoreable samples", scorecard["stages"]["evaluate"]["error"])

    def test_privacy_rejection_continues_other_cases_and_is_not_resubmitted(self):
        self.count = 3
        self.rejected_prompts.add("prompt-0")
        self.assertTrue(self.infer(max_new_tasks=3)["success"])
        self.assertEqual(len(self.posts), 3)
        scored = self.judge()
        self.assertTrue(scored["success"], scored)
        self.assertEqual(scored["cells"][0]["metrics"], {"mean_index": 1.5})
        coverage = self.coverage(scored)
        self.assertEqual((coverage["scored_cases"], coverage["rejected_cases"]), (2, 1))
        self.assertEqual(coverage["excluded_samples"][0]["error_code"], self.rejection_code)
        self.assertTrue(self.infer(max_new_tasks=0)["success"])
        self.assertEqual(len(self.posts), 3)

    def test_authentication_failure_stops_all_new_submissions(self):
        self.count = 3
        self.post_failure = 401
        report = self.infer()
        self.assertFalse(report["success"])
        self.assertEqual(len(self.posts), 1)
        errors = read_json(self.cell_runs(report)[0] / "evidence" / "inference-errors.json")
        self.assertIn("HTTP 401", json.dumps(errors))

    def test_scoring_group_exclusions_keep_outputs_and_report_coverage(self):
        class GroupFixture(SplitFixture):
            id = "group-fixture"

            @classmethod
            def scoring_exclusions(cls, cases, unavailable):
                return {"case-1": "Partner case-0 is unavailable"} if "case-0" in unavailable else {}

        self.registry.register_benchmark(GroupFixture, source="fixture")
        self.count = 3
        self.enable(retry_unknown_submissions=True, continue_on_submission_timeout=True,
                    skip_timeouts=True)
        self.timeout_prompts.add("prompt-0")
        self.assertTrue(self.run_suite(self.config("infer", GroupFixture), stop_after="predict")["success"])
        result = self.judge(benchmark=GroupFixture)
        self.assertTrue(result["success"], result)
        self.assertEqual(SplitFixture.scored, [["case-2"]])
        coverage = self.coverage(result)
        self.assertEqual((coverage["selected_cases"], coverage["scored_cases"], coverage["unscored_cases"]),
                         (3, 1, 1))
        self.assertEqual(coverage["excluded_samples"][1]["category"], "incomplete_group")
        self.assertIn("incomplete scoring groups", coverage["note"])
        self.assertEqual(len(self.posts), 3)


if __name__ == "__main__":
    unittest.main()

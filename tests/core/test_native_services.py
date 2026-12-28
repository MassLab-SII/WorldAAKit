"""The harness lifecycle on a fixture harness whose tasks run as audited worker calls: GPU lanes,
per-task isolation, stage reuse and resumption, with the lane's model reached through the
channel; and an external endpoint (``openai-chat``), which the harness calls itself."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pytest

from native_service_fixtures import task

from repo_paths import SRC
from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import EvaluationResult, RuntimeSpec
from worldaakit.harness.benchmark import HarnessBenchmark
from worldaakit.models.openai_chat import OpenAIChat
from worldaakit.options import Option
from worldaakit.protocols import OPENAI_ENDPOINT
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner

# The policy answers a number times its scale.
PORTS = {"inputs": {"value": "core.json"}, "outputs": {"value": "core.json"}}
TASKS = {"task-a": {"episodes": 1, "seeds": [11]}, "task-b": {"episodes": 1, "seeds": [12]}}


class Policy(ModelAdapter):
    id = "native-target-fixture"
    options = {"scale": Option()}
    endpoints = {"policy": {"protocol": "control.policy", **PORTS}}

    def predict(self, request):
        return {"value": request.inputs["value"].data * self.options.get("scale", 2)}


class Benchmark(HarnessBenchmark):
    id = "native-pool-fixture"
    protocol = "control.policy"
    inputs = PORTS["inputs"]
    outputs = PORTS["outputs"]
    options = {"failure_file": Option()}
    calls = []

    def task_definitions(self):
        return TASKS

    def materialize(self, context):
        return context.work_dir

    def execute_task(
        self, case, service, workspace, attempt_dir, context, timeout_seconds
    ):
        type(self).calls.append(case.id)
        if (
            self.options.get("failure_file")
            and Path(self.options["failure_file"]).exists()
            and case.id == "task-b"
        ):
            raise RuntimeError("fixture task failed")
        return context.call(
            task,
            {
                "task": case.id,
                "seeds": case.metadata["seeds"],
                "policy": service.get("url"),
                "output": str(attempt_dir / "result.json"),
            },
            with_context=True,
            timeout_seconds=timeout_seconds,
            environment={"CUDA_VISIBLE_DEVICES": self.model_gpu()},
            native_record=attempt_dir / "simulator_imports.json",
            name="native-" + case.id,
        )

    def validate_result(self, path, case):
        value = json.loads(Path(path).read_text())
        if value.get("task") != case.id or [
            row.get("seed") for row in value.get("episodes", ())
        ] != case.metadata["seeds"]:
            raise ValueError("fixture result does not belong to its task")
        return [{"task": case.id, **row} for row in value["episodes"]]

    def evaluate(self, cases, predictions, context):
        indexed = {bundle.case_id: bundle for bundle in predictions}
        rows = [row for case in cases
                for row in self.validate_result(indexed[case.id].outputs["episodes"].uri, case)]
        return EvaluationResult(
            metrics={"success_rate": sum(row["success"] for row in rows) / len(rows)},
            samples=tuple(rows),
        )


class EndpointBenchmark(Benchmark):
    """The same harness, calling an external OpenAI-compatible endpoint by URL."""

    id = "native-endpoint-fixture"
    protocol = OPENAI_ENDPOINT
    inputs = HarnessBenchmark.inputs
    outputs = {}
    services = []

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        type(self).services.append({key: value for key, value in service.items()
                                    if not key.startswith("_")})
        return super().execute_task(case, service, workspace, attempt_dir, context, timeout_seconds)


@pytest.mark.slow
class NativeServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = Registry()
        self.registry.register_model(Policy, source="fixture")
        self.registry.register_model(OpenAIChat, source="fixture")
        self.registry.register_benchmark(Benchmark, source="fixture")
        self.registry.register_benchmark(EndpointBenchmark, source="fixture")
        Benchmark.calls = []
        EndpointBenchmark.services = []

    def tearDown(self):
        self.temp.cleanup()

    def runner(self, *, external=False, model_options=None, **options):
        return EvaluationRunner(
            model=OpenAIChat.id if external else Policy.id,
            benchmark=EndpointBenchmark.id if external else Benchmark.id,
            registry=self.registry,
            output_dir=self.root / "runs",
            model_options={
                "base_url": "https://example.test/v1",
                "model": "fixture",
            }
            if external
            else model_options or {},
            benchmark_options={
                "gpus": [0, 1],
                "task_timeout_seconds": 20,
                **options,
            },
        )

    def test_lanes_pin_their_device_and_keep_tasks_isolated(self):
        run = self.runner()
        self.assertTrue(run.run()["success"])
        files = list(run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/result.json"))
        self.assertEqual(
            {json.loads(path.read_text())["device"] for path in files}, {"0", "1"}
        )
        for path in files:
            # Each lane works in its own directory; worker calls still belong to the run.
            self.assertEqual(json.loads(path.read_text())["run_dir"], str(run.run_dir))
        self.assertEqual(len(list(run.run_dir.glob("rollouts/*/lane-*/logs/*stdout.log"))), 2)
        for path in run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/service.json"):
            self.assertEqual(json.loads(path.read_text()), {"ownership": "framework_channel"})
        for path in run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/manifest.json"):
            service = json.loads(path.read_text())["service"]
            self.assertTrue(service["url"].startswith("http://127.0.0.1:"))
            self.assertEqual(service["model"]["id"], Policy.id)

    def test_legacy_full_task_cache_cannot_bypass_limit(self):
        # Simulate a record produced when limit was accepted but the harness ignored it.
        with patch.object(Benchmark, "selected_tasks", return_value=TASKS):
            old = self.runner(limit=1).run()
        self.assertTrue(old["success"])
        self.assertEqual(old["stages"]["cases"]["data"]["case_count"], 2)
        limited = self.runner(limit=1).run()
        self.assertTrue(limited["success"])
        self.assertEqual(limited["stages"]["cases"]["data"]["case_count"], 1)
        self.assertEqual(limited["stages"]["cases"]["status"], "completed")
        self.assertEqual(self.runner(limit=1).run()["stages"]["cases"]["status"], "cached")

    def test_a_finished_harness_stage_is_reused(self):
        # The audited worker call's import record names its job file; the job file must not name
        # the record back, or the stage could never be materialized from the cache.
        first = self.runner().run()
        self.assertTrue(first["success"])
        calls = len(Benchmark.calls)
        second = self.runner().run()
        self.assertTrue(second["success"])
        self.assertEqual(second["stages"]["predict"]["status"], "cached", second["stages"]["predict"])
        self.assertEqual(len(Benchmark.calls), calls)

    def test_single_explicit_slot_keeps_its_device(self):
        run = self.runner(gpus=[7])
        self.assertTrue(run.run()["success"])
        files = list(run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/result.json"))
        self.assertEqual(len(files), 2)
        self.assertEqual({json.loads(path.read_text())["device"] for path in files}, {"7"})

    def test_no_cache_recomputes_after_changing_model_binding(self):
        fault = self.root / "fault"
        fault.touch()
        run = self.runner(failure_file=str(fault))
        run.record_dir = self.root / "record"
        self.assertFalse(run.run()["success"])
        calls = len(Benchmark.calls)
        fault.unlink()
        other = self.runner(model_options={"scale": 3}, failure_file=str(fault))
        other.reuse_results = False
        other.record_dir = run.record_dir
        result = other.run()
        self.assertTrue(result["success"])
        self.assertEqual(len(Benchmark.calls), calls + 2)
        self.assertEqual(result["metrics"]["success_rate"], 0)

    def test_external_endpoint_never_creates_policy_process(self):
        run = self.runner(external=True)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-fixture-credential"}):
            self.assertTrue(run.run()["success"])
        records = [
            json.loads(path.read_text())
            for path in run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/service.json")
        ]
        self.assertEqual(len(records), 2)
        self.assertEqual(records, [{"ownership": "external", "endpoint": "https://example.test/v1",
                                    "served_model": "fixture", "remote_weights_verified": False}] * 2)
        # The harness is handed the endpoint, the served model and the credential's variable.
        self.assertEqual(
            [{key: spec[key] for key in ("endpoint", "served_model", "api_key_env")}
             for spec in EndpointBenchmark.services],
            [{"endpoint": "https://example.test/v1", "served_model": "fixture",
              "api_key_env": "OPENAI_API_KEY"}] * 2,
        )
        self.assertFalse(list(run.run_dir.glob("rollouts/*/lane-*/tasks/*/*/policy_imports.json")))
        for path in run.run_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"sk-fixture-credential", path.read_bytes(), path)

    def test_pool_preserves_completed_task_and_rejects_corrupt_artifact(self):
        fault = self.root / "fault"
        fault.touch()
        run = self.runner(failure_file=str(fault))
        self.assertFalse(run.run()["success"])
        first = Benchmark.calls.count("task-a")
        fault.unlink()
        self.assertTrue(run.run()["success"])
        self.assertEqual(Benchmark.calls.count("task-a"), first)
        artifact = next(run.run_dir.glob("rollouts/*/completed/*.json"))
        row = json.loads(artifact.read_text())
        Path(row["outputs"]["episodes"]["uri"]).write_text("corrupt")
        # The finished predict stage would be reused whole; without its record, the per-task
        # completion records are the only thing to resume from, and the corrupt one is rejected.
        for record in (self.root / "runs").glob("*/evidence/stages/predict.json"):
            record.unlink()
        self.assertTrue(run.run()["success"])
        self.assertGreater(
            Benchmark.calls.count("task-a") + Benchmark.calls.count("task-b"),
            3,
        )


class AuditedEntryTest(unittest.TestCase):
    def test_failed_native_hook_still_commits_import_evidence(self):
        from worldaakit.harness.audit import audited_entry
        from worldaakit._engine.runtime import RuntimeExecutor, CommandFailed
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "unused.py"
            script.write_text("raise AssertionError('must not execute')")
            record = root / "imports.json"
            with self.assertRaises(CommandFailed):
                RuntimeExecutor(RuntimeSpec()).run(
                    ["python", *audited_entry([str(script)], record, hooks=("missing_native_hook:install",))],
                    cwd=root, log_dir=root, name="bad-hook", timeout_seconds=5,
                    environment={"PYTHONPATH": str(SRC)})
            self.assertEqual(json.loads(record.read_text())["capture_phase"], "python_finally")

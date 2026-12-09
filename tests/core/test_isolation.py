from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch

from isolation_fixture import ProcessContext

from worldaakit import Request
from worldaakit.contracts import RuntimeSpec
from worldaakit._engine.invocation import InvocationError, call, invoke_model
from worldaakit.io import read_json, write_json
from worldaakit.registry import Registry
from worldaakit.runner import EvaluationRunner
from worldaakit.suite import SuiteRunner, load_suite
from worldaakit._engine.runtime import RuntimeExecutor


ADAPTER_SOURCE = """
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

from worldaakit import (
    Artifact, ArtifactBundle, BenchmarkAdapter, EvaluationResult,
    ModelAdapter, Option, Runtime,
)


def record(options, event, **details):
    with Path(options["events"]).open("a") as stream:
        stream.write(json.dumps({"event": event, "pid": os.getpid(), **details}) + "\\n")


class IsolatedModel(ModelAdapter):
    id = "isolated-model"
    options = {"events": Option(), "fail_case": Option(), "fail_close": Option(), "fail_once": Option(),
               "fail_predict": Option(), "fail_start": Option(), "missing_artifact": Option(), "parent_pid": Option()}
    version = "1"
    protocol = "test.isolation"
    inputs = {"question": "core.text"}
    outputs = {"answer": "core.text", "features": "core.binary"}
    runtime = Runtime(environment=sys.executable)

    def start(self, context):
        assert os.getpid() != self.options["parent_pid"], "model loaded in parent"
        assert "worldaakit.models.mock" not in sys.modules, "worker scanned registry"
        from . import delayed_dependency
        assert delayed_dependency.VALUE == 42
        super().start(context)
        record(self.options, "start", devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
        if self.options.get("fail_start"):
            raise RuntimeError("deliberate initialization failure")

    def predict(self, request):
        assert set(request.inputs) == {"question"}, "private targets leaked"
        record(self.options, "predict", case_id=request.case_id)
        if self.options.get("fail_predict") or self.options.get("fail_case") == request.case_id:
            raise ValueError("deliberate prediction failure")
        if request.case_id == "1" and self.options.get("fail_once"):
            marker = Path(self.options["fail_once"])
            if not marker.exists():
                marker.write_text("failed once")
                raise ValueError("temporary fixture failure")
        path = self.context.output_path(request, "features.bin")
        path.write_bytes(request.inputs["question"].data.encode())
        artifact = Artifact.file("core.binary", path)
        if self.options.get("missing_artifact"):
            path.unlink()
        self.context.report_progress(1, 1, description="fixture completed")
        return ArtifactBundle(
            case_id=request.case_id,
            request_id=request.id,
            outputs={
                "answer": Artifact.value("core.text", request.inputs["question"].data.upper()),
                "features": artifact,
            },
            provenance={"fixture_pid": os.getpid()},
        )

    def close(self):
        record(self.options, "close")
        super().close()
        if self.options.get("fail_close"):
            raise RuntimeError("deliberate cleanup failure")


class LocalModel(IsolatedModel):
    id = "local-model"
    options = {"events": Option(), "fail_once": Option(), "parent_pid": Option()}
    runtime = None

    def start(self, context):
        ModelAdapter.start(self, context)
        record(self.options, "start")


class ShardedModel(IsolatedModel):
    id = "sharded-model"
    options = {"events": Option(), "parent_pid": Option()}
    runtime = Runtime(environment=sys.executable, gpus=("3", "7"), shard=True)


class DefaultCoreModel(IsolatedModel):
    id = "default-core-model"
    options = {"events": Option(), "parent_pid": Option()}
    runtime = Runtime(environment=sys.executable)


class ConfiguredCoreModel(IsolatedModel):
    id = "configured-core-model"
    options = {"dependency_root": Option(), "events": Option(), "parent_pid": Option()}

    def runtime_for_run(self):
        return Runtime(environment=sys.executable, python_paths=(self.options["dependency_root"],))

    def start(self, context):
        import worker_review_dependency
        assert worker_review_dependency.VALUE == 73
        super().start(context)


class BatchModel(IsolatedModel):
    id = "batch-model"
    options = {"events": Option(), "fail_close": Option(), "parent_pid": Option()}

    def predict_many(self, requests):
        return super().predict_many(requests)


class InvalidResponseModel(BatchModel):
    id = "invalid-response-model"
    options = {"events": Option(), "parent_pid": Option(), "response_mode": Option()}

    def invoke_many(self, requests):
        bundles = super().invoke_many(requests)
        mode = self.options["response_mode"]
        if mode == "missing":
            return bundles[:-1]
        if mode == "duplicate":
            return (*bundles, bundles[0])
        return (replace(bundles[0], request_id="unexpected-request"), *bundles[1:])


class IsolatedBenchmark(BenchmarkAdapter):
    id = "isolated-benchmark"
    options = {"data": Option(), "events": Option(), "parent_pid": Option()}
    version = "1"
    protocol = IsolatedModel.protocol
    inputs = IsolatedModel.inputs
    outputs = IsolatedModel.outputs
    targets = {"expected": "core.text"}
    devices = None

    def cases(self, context):
        if self.options.get("data"):
            assert Path(self.options["data"]).is_file(), "source data no longer exists"
        for index in range(3):
            yield self.case(
                str(index), inputs={"question": f"question-{index}"},
                targets={"expected": f"QUESTION-{index}"},
            )

    def evaluate(self, cases, predictions, context):
        environment = {"CUDA_VISIBLE_DEVICES": self.devices} if self.devices else None
        return EvaluationResult.from_value(context.call(
            f"{__name__}:score",
            {"options": self.options, "cases": [case.to_dict() for case in cases],
             "predictions": [item.to_dict() for item in predictions]},
            with_context=True, environment=environment, name="score",
        ))


def score(payload, context):
    from worldaakit import ArtifactBundle, Case

    options = payload["options"]
    assert os.getpid() != options["parent_pid"], "judge loaded in parent"
    from . import delayed_dependency
    assert delayed_dependency.VALUE == 42
    cases = [Case.from_dict(row) for row in payload["cases"]]
    predictions = [ArtifactBundle.from_dict(row) for row in payload["predictions"]]
    assert [p.case_id for p in predictions] == [case.id for case in cases]
    assert context.run_dir.is_dir() and context.work_dir.is_dir()
    for case, prediction in zip(cases, predictions, strict=True):
        assert prediction.outputs["answer"].data == case.targets["expected"].data
        assert Path(prediction.outputs["features"].uri).read_bytes() == case.inputs["question"].data.encode()
    record(options, "evaluate", devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return {"metrics": {"accuracy": 1.0}, "metadata": {"judge_pid": os.getpid()}}


class DeviceBenchmark(IsolatedBenchmark):
    id = "device-benchmark"
    options = {"events": Option(), "parent_pid": Option()}
    devices = "3"


def echo(payload):
    assert "worldaakit.models.mock" not in sys.modules, "worker scanned registry"
    return {"pid": os.getpid(), "payload": payload}


def runtime_environment(payload, context):
    import worker_review_dependency
    return {"dependency": worker_review_dependency.VALUE, "rank": context.rank,
            "environment_rank": os.environ.get("RANK"),
            "flag": os.environ.get("WORKER_REVIEW_FLAG")}


def fail(payload):
    raise ValueError("deliberate function failure")


def unsupported_result(payload, context):
    return {"live": context if payload["kind"] == "context" else object()}


def no_response(payload):
    os._exit(0)


def deferred_shutdown(payload, context):
    def shutdown():
        if payload["mode"] == "fail":
            raise RuntimeError("deliberate shutdown failure")
        os._exit(0)
    context.after_commit(shutdown)
    return {"saved": True}


def blocking_with_service(payload, context):
    import time
    child = context.start_process(
        ["-c", "import time; time.sleep(60)"], python=True, name="fixture-service"
    )
    Path(payload["pids"]).write_text(json.dumps({"worker": os.getpid(), "service": child.pid}))
    time.sleep(60)


def blocking_threaded_command(payload, context):
    from concurrent.futures import ThreadPoolExecutor
    script = (
        "import json, os, sys, time; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({'worker': os.getppid(), 'service': os.getpid()})); "
        "time.sleep(60)"
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(
            context.command, ["-c", script, payload["pids"]],
            python=True, name="threaded-command",
        ).result()


def blocking_threaded_call(payload, context):
    from concurrent.futures import ThreadPoolExecutor
    Path(payload["outer_pid"]).write_text(str(os.getpid()))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(
            context.call, f"{__name__}:blocking_with_service", payload,
            with_context=True, name="threaded-call",
        ).result()


def corrupt_response(payload):
    job = json.loads(Path(sys.argv[sys.argv.index("--job") + 1]).read_text())
    if payload["mode"] == "malformed":
        Path(job["result"]).write_text("{broken-json")
    elif payload["mode"] == "non-object":
        Path(job["result"]).write_text("[]")
    else:
        Path(job["result"]).write_text(json.dumps({
            "protocol": job["protocol"], "call_id": "previous-invocation",
            "status": "completed", "value": "stale success",
        }))
    os._exit(0)
"""


class IsolationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.package_name = "isolation_fixture_" + self.root.name.replace("-", "_")
        package = self.root / self.package_name
        package.mkdir()
        (package / "__init__.py").write_text(
            "def package_echo(payload):\n    return payload\n"
        )
        (package / "adapter.py").write_text(textwrap.dedent(ADAPTER_SOURCE))
        (package / "delayed_dependency.py").write_text("VALUE = 42\n")
        sys.path.insert(0, str(self.root))
        self.addCleanup(self.remove_package)
        self.module = importlib.import_module(f"{self.package_name}.adapter")
        self.events = self.root / "events.jsonl"
        self.options = {"events": str(self.events), "parent_pid": os.getpid()}
        self.registry = Registry()
        for cls in (
            self.module.IsolatedModel,
            self.module.LocalModel,
            self.module.ShardedModel,
            self.module.DefaultCoreModel,
            self.module.ConfiguredCoreModel,
            self.module.BatchModel,
            self.module.InvalidResponseModel,
        ):
            self.registry.register_model(cls, source="temporary fixture")
        for cls in (
            self.module.IsolatedBenchmark,
            self.module.DeviceBenchmark,
        ):
            self.registry.register_benchmark(cls, source="temporary fixture")
        self.context = ProcessContext(self.root)

    def remove_package(self):
        sys.path.remove(str(self.root))
        for name in tuple(sys.modules):
            if name == self.package_name or name.startswith(self.package_name + "."):
                del sys.modules[name]

    def records(self):
        return [json.loads(line) for line in self.events.read_text().splitlines()]

    def runner(
        self, *, model="isolated-model", benchmark="isolated-benchmark", output_dir=None, **options
    ):
        return EvaluationRunner(
            model=model,
            benchmark=benchmark,
            output_dir=output_dir or self.root / "outputs",
            model_options={**self.options, **options},
            benchmark_options=self.options,
            registry=self.registry,
            reuse_results=False,
        )

    def test_one_file_adapters_run_in_isolated_processes(self):
        runner = self.runner()
        self.assertEqual(runner.plan().status, "runnable")
        self.assertNotIn(f"{self.package_name}.delayed_dependency", sys.modules)
        report = runner.run()
        self.assertTrue(report["success"], report)
        self.assertEqual(report["metrics"], {"accuracy": 1.0})
        self.assertNotIn(f"{self.package_name}.delayed_dependency", sys.modules)
        records = self.records()
        self.assertEqual(
            [row["event"] for row in records],
            ["start", "predict", "predict", "predict", "close", "evaluate"],
        )
        self.assertEqual(len({row["pid"] for row in records[:-1]}), 1)
        self.assertNotEqual(records[0]["pid"], records[-1]["pid"])
        self.assertTrue(all(row["pid"] != os.getpid() for row in records))
        predictions = [
            json.loads(line)
            for line in (runner.run_dir / "artifacts" / "predictions.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertEqual([row["case_id"] for row in predictions], ["0", "1", "2"])
        self.assertTrue(
            all(set(row["outputs"]) == {"answer", "features"} for row in predictions)
        )
        records = [read_json(path) for path in (runner.run_dir / ".calls").glob("*/result.json")]
        name = f"{self.package_name}.delayed_dependency"
        origin, = {record["import_origins"][name] for record in records if name in record["import_origins"]}
        self.assertEqual(Path(origin).name, "delayed_dependency.py")

    def test_replica_shards_keep_request_order_and_lifecycle(self):
        report = self.runner(model="sharded-model").run()
        self.assertTrue(report["success"], report)
        records = self.records()
        starts = [row for row in records if row["event"] == "start"]
        self.assertEqual({row["devices"] for row in starts}, {"3", "7"})
        for start in starts:
            rows = [row for row in records if row["pid"] == start["pid"]]
            self.assertEqual(rows[0]["event"], "start")
            self.assertEqual(rows[-1]["event"], "close")
            self.assertEqual(sum(row["event"] == "close" for row in rows), 1)
        self.assertEqual(
            sorted(row["case_id"] for row in records if row["event"] == "predict"),
            ["0", "1", "2"],
        )

    def test_full_run_recovers_complete_samples_for_local_and_isolated_models(self):
        for model, corrupt in (("local-model", False), ("isolated-model", False), ("isolated-model", True)):
            with self.subTest(model=model, corrupt=corrupt):
                runner = self.runner(model=model, output_dir=self.root / f"{model}-{corrupt}",
                                     fail_once=str(self.root / f"{model}-{corrupt}-once"))
                runner.reuse_results = True
                self.assertFalse(runner.run()["success"])
                records = [read_json(path) for path in (runner.run_dir / "model" / model / "completed").glob("*.json")]
                self.assertEqual(len(records), 2)
                if corrupt:
                    record = next(row for row in records if row["bundle"]["case_id"] == "0")
                    Path(record["bundle"]["outputs"]["features"]["uri"]).write_bytes(b"corrupted")
                offset = len(self.records())
                self.assertTrue(runner.run()["success"])
                rows = [row["case_id"] for row in self.records()[offset:] if row["event"] == "predict"]
                self.assertEqual(rows, ["0", "1"] if corrupt else ["1"])

    def test_function_call_returns_json_from_target_process(self):
        value = call(
            self.context, f"{self.module.__name__}:echo", {"values": [1, "two", None]}
        )
        self.assertNotEqual(value["pid"], os.getpid())
        self.assertEqual(value["payload"], {"values": [1, "two", None]})

    def dependency_root(self):
        root = self.root / "runtime-dependencies"
        root.mkdir(exist_ok=True)
        (root / "worker_review_dependency.py").write_text("VALUE = 73\n")
        return root

    def test_runtime_pythonpath_and_call_environment_are_preserved(self):
        self.context._active_executors["core"] = RuntimeExecutor(RuntimeSpec(options={
            "environment": {"PYTHONPATH": str(self.dependency_root()),
                            "WORKER_REVIEW_FLAG": "runtime"},
        }))
        result = call(self.context, f"{self.module.__name__}:runtime_environment", {},
                      environment={"WORKER_REVIEW_FLAG": "call"}, with_context=True)
        self.assertEqual(result["dependency"], 73)
        self.assertEqual(result["flag"], "call")

    def test_configured_core_runtime_can_isolate_an_adapter(self):
        dependency_root = str(self.dependency_root())
        for model in ("configured-core-model",):
            with self.subTest(model=model):
                result = self.runner(model=model, dependency_root=dependency_root).run()
                self.assertTrue(result["success"], result)

    def test_plain_worker_does_not_inherit_an_outer_torchrun_rank(self):
        with patch.dict(os.environ, {"RANK": "7", "LOCAL_RANK": "7", "WORLD_SIZE": "8",
                                    "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}):
            result = call(self.context, f"{self.module.__name__}:runtime_environment", {},
                          environment={"PYTHONPATH": str(self.dependency_root())},
                          with_context=True)
        self.assertEqual(result["rank"], 0)
        self.assertIsNone(result["environment_rank"])

    def test_function_target_defined_in_package_init(self):
        self.assertEqual(
            call(self.context, f"{self.package_name}:package_echo", {"package": True}),
            {"package": True},
        )

    def test_transport_accepts_paths_and_rejects_live_payload_objects_before_launch(
        self,
    ):
        payload = {"paths": [self.root / "artifact.bin"], "value": None}
        value = call(self.context, f"{self.module.__name__}:echo", payload)
        self.assertEqual(
            value["payload"], {"paths": [str(payload["paths"][0])], "value": None}
        )
        for live in (object(), self.context, self.runner(), {1, 2}):
            with (
                self.subTest(value=type(live).__name__),
                patch.object(self.context, "command") as command,
                self.assertRaisesRegex(TypeError, "worker transport cannot encode"),
            ):
                call(self.context, f"{self.module.__name__}:echo", {"nested": [live]})
            command.assert_not_called()

    def test_transport_rejects_live_result_objects(self):
        for kind in ("object", "context"):
            with (
                self.subTest(kind=kind),
                self.assertRaisesRegex(
                    InvocationError, "worker transport cannot encode"
                ),
            ):
                call(
                    self.context,
                    f"{self.module.__name__}:unsupported_result",
                    {"kind": kind},
                    with_context=True,
                )

    def test_inline_default_core_runtime_can_isolate_both_adapters(self):
        report = self.runner(model="default-core-model").run()
        self.assertTrue(report["success"], report)
        self.assertEqual(report["metrics"], {"accuracy": 1.0})

    def test_benchmark_devices_reach_its_isolated_process(self):
        report = self.runner(benchmark="device-benchmark").run()
        self.assertTrue(report["success"], report)
        (evaluation,) = [row for row in self.records() if row["event"] == "evaluate"]
        self.assertEqual(evaluation["devices"], "3")

    def test_missing_duplicate_and_unknown_request_ids_are_rejected(self):
        for mode in ("missing", "duplicate", "unknown"):
            with self.subTest(mode=mode):
                report = self.runner(
                    model="invalid-response-model", response_mode=mode
                ).run()
                self.assertFalse(report["success"])
                self.assertEqual(report["stages"]["predict"]["status"], "failed")
                self.assertEqual(report["stages"]["evaluate"]["status"], "blocked")
                message = "coverage mismatch" if mode == "missing" else "request ID"
                self.assertIn(message, report["stages"]["predict"]["error"])

    def test_function_failure_and_missing_response_are_rejected(self):
        for function, message in (
            ("fail", "deliberate function failure"),
            ("no_response", "did not commit a response"),
        ):
            with (
                self.subTest(function=function),
                self.assertRaisesRegex(InvocationError, message),
            ):
                call(self.context, f"{self.module.__name__}:{function}", {})

    def test_stale_or_malformed_response_cannot_be_success(self):
        for mode in ("wrong-id", "malformed", "non-object"):
            with self.subTest(mode=mode), self.assertRaises(InvocationError):
                call(
                    self.context,
                    f"{self.module.__name__}:corrupt_response",
                    {"mode": mode},
                )

    def test_native_shutdown_runs_after_response_commit(self):
        target = f"{self.module.__name__}:deferred_shutdown"
        value = call(self.context, target, {"mode": "exit"}, with_context=True)
        self.assertEqual(value, {"saved": True})
        with self.assertRaisesRegex(InvocationError, "deliberate shutdown failure"):
            call(self.context, target, {"mode": "fail"}, with_context=True)

    def test_partial_predictions_remain_recorded_after_item_failure(self):
        runner = self.runner(fail_case="1")
        report = runner.run()
        self.assertFalse(report["success"])
        (partial_path,) = runner.run_dir.glob(".calls/**/partial.json")
        partial = read_json(partial_path)
        self.assertEqual([row["case_id"] for row in partial["predictions"]], ["0", "2"])
        self.assertEqual([row["case_id"] for row in partial["errors"]], ["1"])
        self.assertEqual([row["event"] for row in self.records()].count("close"), 1)

    def test_batch_cleanup_failure_preserves_completed_predictions(self):
        runner = self.runner(model="batch-model", fail_close=True)
        cases = tuple(runner.benchmark.cases(runner))
        requests = tuple(Request(
            case_id=case.id, endpoint="default", inputs=case.inputs,
            outputs=tuple(runner.model.outputs),
        ) for case in cases)
        self.context._active_executors[runner.model.runtime_id] = RuntimeExecutor(
            RuntimeSpec(id=runner.model.runtime_id, options={"python": sys.executable}))
        with self.assertRaisesRegex(InvocationError, "cleanup failure") as failure:
            invoke_model(self.context, runner.model, requests)
        self.assertEqual([bundle.case_id for bundle in failure.exception.predictions], ["0", "1", "2"])

    def test_model_failure_still_closes_and_cleanup_failure_fails_stage(self):
        for option, message in (
            ("fail_start", "deliberate initialization failure"),
            ("fail_predict", "deliberate prediction failure"),
            ("fail_close", "deliberate cleanup failure"),
        ):
            with self.subTest(option=option):
                if self.events.exists():
                    self.events.unlink()
                report = self.runner(**{option: True}).run()
                self.assertFalse(report["success"])
                self.assertIn(message, json.dumps(report))
                events = [row["event"] for row in self.records()]
                self.assertEqual(events.count("start"), 1)
                self.assertEqual(events.count("close"), 1)
                self.assertNotIn("evaluate", events)

    def test_missing_output_file_fails_prediction_before_scoring(self):
        report = self.runner(missing_artifact=True).run()
        self.assertFalse(report["success"])
        self.assertEqual(report["stages"]["predict"]["status"], "failed")
        self.assertEqual(report["stages"]["evaluate"]["status"], "blocked")
        self.assertNotIn("evaluate", [row["event"] for row in self.records()])

    def test_timeout_and_cancellation_reap_worker_and_its_service(self):
        for function in (
            "blocking_with_service",
            "blocking_threaded_command",
            "blocking_threaded_call",
        ):
            for mode in ("timeout", "cancel"):
                with self.subTest(function=function, mode=mode):
                    self.check_cancelled_call(function, mode)

    def check_cancelled_call(self, function, mode):
        context = ProcessContext(self.root)
        pids_path = self.root / f"{function}-{mode}-pids.json"
        outer_pid_path = self.root / f"{function}-{mode}-outer.pid"
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                call,
                context,
                f"{self.module.__name__}:{function}",
                {"pids": str(pids_path), "outer_pid": str(outer_pid_path)},
                with_context=True,
                timeout_seconds=2 if mode == "timeout" else 10,
            )
            deadline = time.monotonic() + 5
            while not pids_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(pids_path.exists(), "worker never started its service")
            if mode == "cancel":
                context._active_executors["core"].cancel()
            with self.assertRaises((InvocationError, RuntimeError, TimeoutError)):
                future.result(timeout=10)
        pids = list(read_json(pids_path).values())
        if outer_pid_path.exists():
            pids.append(int(outer_pid_path.read_text()))
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def suite(self, name, model_options=None, **runner_options):
        config = self.root / f"{name}.json"
        dataset = self.root / "source-data.json"
        if "predictions_from" not in runner_options:
            dataset.touch()
        write_json(config, {
            "name": name, "output_dir": str(self.root / name),
            "models": [{"id": "isolated-model", "options": {**self.options, **(model_options or {})}}],
            "benchmarks": [{"id": "isolated-benchmark",
                            "options": {**self.options, "data": str(dataset)}}],
        })
        return SuiteRunner(load_suite(config), self.registry, **runner_options).run()

    def test_moved_prediction_run_is_scored_without_model_or_source_data(self):
        inferred = self.suite("infer", stop_after="predict")
        self.assertTrue(inferred["success"], inferred)
        self.assertEqual(set(inferred["cells"][0]["stages"]), {"cases", "predict"})
        self.assertFalse(list((self.root / "infer").glob("*/cells/*/result.json")))
        moved = self.root / "other-machine" / "infer"
        moved.parent.mkdir()
        shutil.move(str(self.root / "infer"), moved)
        (self.root / "source-data.json").unlink()
        before = len([row for row in self.records() if row["event"] == "start"])
        with patch.object(
            self.module.IsolatedModel,
            "__init__",
            side_effect=AssertionError("scoring must not instantiate the generation model"),
        ):
            report = self.suite("judge", predictions_from=moved)
            cached = self.suite("judge", predictions_from=moved)
        for result in (report, cached):
            self.assertTrue(result["success"], result)
            self.assertEqual(result["cells"][0]["metrics"], {"accuracy": 1.0})
            self.assertEqual(result["cells"][0]["stages"]["predict"]["status"], "cached")
        source = report["cells"][0]["stages"]["predict"]["cache"]["source_run"]
        self.assertTrue(Path(source).is_relative_to(moved.resolve()), source)
        self.assertEqual(cached["cells"][0]["stages"]["evaluate"]["status"], "cached")
        coverages = [read_json(path)["metadata"]["generation_coverage"]
                     for path in (self.root / "judge").glob("*/cells/*/result.json")]
        self.assertEqual(len(coverages), 2)
        self.assertTrue(all(item["generation_coverage"] == 1.0 for item in coverages))
        self.assertEqual(
            len([row for row in self.records() if row["event"] == "start"]), before
        )

    def test_predictions_from_never_generates_missing_predictions(self):
        self.assertTrue(self.suite("infer", stop_after="predict")["success"])
        with patch.object(
            self.module.IsolatedModel,
            "__init__",
            side_effect=AssertionError("scoring must not instantiate the generation model"),
        ):
            report = self.suite("judge", model_options={"temperature": 1},
                                predictions_from=self.root / "infer")
        self.assertFalse(report["success"])
        stages = report["cells"][0]["stages"]
        self.assertEqual(stages["predict"]["status"], "failed")
        self.assertEqual(stages["evaluate"]["status"], "blocked")
        self.assertEqual(len([row for row in self.records() if row["event"] == "predict"]), 3)

    def test_split_run_resume_retries_only_failed_items(self):
        fail_once = {"fail_once": str(self.root / "failed-once")}
        first = self.suite("infer", fail_once, stop_after="predict")
        self.assertFalse(first["success"], first)
        resumed = self.suite("infer", fail_once, stop_after="predict")
        self.assertTrue(resumed["success"], resumed)
        predicted = [
            row["case_id"] for row in self.records() if row["event"] == "predict"
        ]
        self.assertEqual(predicted, ["0", "1", "2", "1"])
        scored = self.suite("judge", fail_once, predictions_from=self.root / "infer")
        self.assertTrue(scored["success"], scored)


if __name__ == "__main__":
    unittest.main()

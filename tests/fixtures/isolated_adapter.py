import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from worldaakit import (
    Artifact,
    ArtifactBundle,
    BenchmarkAdapter,
    EvaluationResult,
    ModelAdapter,
    Option,
    Runtime,
)


def record(options, event, **details):
    with Path(options["events"]).open("a") as stream:
        stream.write(json.dumps({"event": event, "pid": os.getpid(), **details}) + "\n")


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

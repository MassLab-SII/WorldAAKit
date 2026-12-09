"""One process entry point for adapter methods, callables and audited native code."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from .progress_events import report_progress
from ..context import state_dir
from ..contracts import Request, RuntimeSpec
from ..io import prediction_path, read_json, write_json
from .invocation import PROTOCOL_VERSION, transport_value, worker_environment
from .runtime import RuntimeCancelled


def resolve_target(target):
    module, separator, qualname = target.partition(":")
    if (
        not separator
        or not module
        or not qualname
        or not all(part.isidentifier() for part in qualname.split("."))
    ):
        raise ValueError("target must be module:qualname")
    value = importlib.import_module(module)
    for part in qualname.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise ValueError(f"target is not callable: {target}")
    return value


class WorkerContext:
    """Local paths and lifecycle helpers; never a serialized Runner or service graph."""

    def __init__(self, data):
        self.run_dir = Path(data["run_dir"])
        # Set by the import audit this call runs under (``context.call(native_record=...)``); the
        # job file never names the record, which names the job file.
        record = getattr(sys, "_worldaakit_record_path", None)
        self.native_record = Path(record) if record else None
        self.work_dir = Path(data["work_dir"])
        self.history_root = Path(data.get("history_root", self.run_dir))
        self.reuse_results = data.get("reuse_results", True)
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.resources = {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "world_size": self.world_size,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._after_commit = []
        self.partial_predictions = []
        self.call_id = data.get("call_id")
        self.record_path = Path(data["record_path"]) if data.get("record_path") else None
        self.parameters = dict(data.get("parameters", {}))
        self.endpoint = None
        self.components = []
        from .runtime import RuntimeExecutor

        self._active_executors = {
            name: RuntimeExecutor(RuntimeSpec.from_value(RuntimeSpec(**value), id=name))
            for name, value in data.get("runtimes", {}).items()
        }
        self._active_executors.setdefault("core", RuntimeExecutor(RuntimeSpec()))
        self._services = []

    def load_target(self, target):
        value = resolve_target(target)
        module = sys.modules[target.partition(":")[0]]
        source = getattr(module, "__file__", None)
        evidence = {"target": target}
        if source and Path(source).is_file():
            path = Path(source).resolve()
            evidence.update(
                source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
        self.components.append(evidence)
        return value

    def import_origins(self):
        """Record actual framework and adapter imports, including lazy backends."""
        roots = {"worldaakit", *(row["target"].split(".")[0].split(":")[0]
                                   for row in self.components)}
        return {name: str(Path(module.__file__).resolve())
                for name, module in tuple(sys.modules.items())
                if name.split(".")[0] in roots and getattr(module, "__file__", None)}

    def output_path(self, request, filename):
        return prediction_path(self.work_dir, request, filename)

    def child(self, work_dir):
        child = copy.copy(self)
        child.work_dir = Path(work_dir)
        child.work_dir.mkdir(parents=True, exist_ok=True)
        return child

    def state_dir(self, name: str) -> Path:
        return state_dir(self.history_root / ".state", name)

    def log(self, message: str) -> None:
        from .progress import progress

        progress(f"worker:{self.rank}", message)

    def report_progress(self, completed, total=None, *, description="", unit="items", **_):
        if self.rank == 0:
            report_progress(completed, total, description=description, unit=unit)

    def after_commit(self, callback):
        """Defer native shutdown that can terminate Python before finally executes."""
        self._after_commit.append(callback)

    def finish(self):
        while self._after_commit:
            try:
                self._after_commit.pop()()
            except SystemExit as error:
                if error.code not in (None, 0):
                    raise

    def command(
        self,
        arguments,
        *,
        runtime="core",
        name="adapter",
        cwd=None,
        environment=None,
        python=False,
        timeout_seconds=None,
        inactivity_timeout_seconds=None,
        progress_startup_timeout_seconds=None,
    ):
        command = ["python", *arguments] if python else list(arguments)
        if "worldaakit._engine.worker" in arguments:
            environment = worker_environment(
                self, runtime, "worldaakit._engine.worker:main", environment
            )
        return self._active_executors[runtime].run(
            command,
            cwd=cwd,
            log_dir=self.run_dir / "logs",
            name=name,
            environment=environment,
            timeout_seconds=timeout_seconds,
            inactivity_timeout_seconds=inactivity_timeout_seconds,
            progress_startup_timeout_seconds=progress_startup_timeout_seconds,
            on_progress=lambda event: self.report_progress(**event),
        )

    def start_process(
        self,
        arguments,
        *,
        runtime="core",
        name="service",
        cwd=None,
        environment=None,
        python=False,
    ):
        command = ["python", *arguments] if python else list(arguments)
        if "worldaakit._engine.worker" in arguments:
            environment = worker_environment(
                self, runtime, "worldaakit._engine.worker:main", environment
            )
        service = self._active_executors[runtime].start(
            command,
            cwd=cwd,
            log_dir=self.run_dir / "logs",
            name=name,
            environment=environment,
        )
        self._services.append(service)
        return service

    def record_prediction(self, request, result):
        from .predictions import record_prediction

        return record_prediction(self, request, result)

    def call(self, target, payload, **kwargs):
        from .invocation import call

        return call(self, target, payload, **kwargs)

    def close(self):
        for executor in self._active_executors.values():
            executor.cancel()
        errors = []
        while self._services:
            try:
                self._services.pop().close()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise errors[0]


def invoke_adapter(payload, context):
    """Run the unwrapped implementation; isolation is selected only by the parent."""
    adapter = context.load_target(payload["adapter"])(payload["options"])
    adapter.bound_protocol = context.protocol = payload.get("bound_protocol")
    operation = payload["operation"]
    inputs = payload["inputs"]
    if operation == "predict":
        from .predictions import predict_batch

        requests = tuple(Request.from_dict(row) for row in inputs)
        failed = False
        try:
            adapter.start(context)
            bundles = predict_batch(
                context, adapter, requests,
                fail_fast=payload.get("fail_fast", False) or context.world_size > 1,
                path=context.record_path if context.rank == 0 else None,
                call_id=context.call_id,
            )
            return [bundle.to_dict() for bundle in bundles]
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if not (failed and context.world_size > 1):
                    adapter.close()
            except BaseException:
                if not failed:
                    raise
                traceback.print_exc()
    if operation == "rollout":
        from .rollout import isolated_rollout

        return isolated_rollout(adapter, inputs, context)
    raise ValueError(f"unsupported adapter operation: {operation}")


def execute(job):
    if job.get("protocol") != PROTOCOL_VERSION or not job.get("call_id"):
        raise ValueError("unsupported worker job protocol or missing call ID")
    context = WorkerContext(job["context"])
    record = {
        "protocol": PROTOCOL_VERSION,
        "call_id": job["call_id"],
        "runtime": {"python": sys.executable, "version": sys.version},
        "components": context.components,
        "resources": context.resources,
    }
    previous = {
        number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)
    }

    def terminate(signum, _frame):
        for executor in context._active_executors.values():
            executor.cancel()
        raise KeyboardInterrupt(f"worker terminated by signal {signum}")

    for number in previous:
        signal.signal(number, terminate)
    started = time.monotonic()
    try:
        function = context.load_target(job["target"])
        value = (
            function(job["payload"], context)
            if job.get("with_context")
            else function(job["payload"])
        )
        context.close()
        record.update(
            status="completed",
            value=transport_value(value),
            import_origins=context.import_origins(),
            duration_seconds=time.monotonic() - started,
        )
        if context.rank == 0:
            write_json(job["result"], record)
        context.finish()
    except BaseException as error:
        record.pop("value", None)
        record.update(
            status="cancelled" if isinstance(error, (RuntimeCancelled, KeyboardInterrupt, SystemExit)) else "failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
            partial=context.partial_predictions,
            import_origins=context.import_origins(),
            duration_seconds=time.monotonic() - started,
        )
        if context.rank == 0:
            write_json(job["result"], record)
        raise
    finally:
        try:
            context.close()
        finally:
            try:
                context.finish()
            finally:
                for number, handler in previous.items():
                    signal.signal(number, handler)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--native"]:
        from ..harness.audit import main as native_main

        return native_main(argv[1:])
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args(argv)
    job = read_json(args.job)
    if not isinstance(job, dict):
        parser.error("--job must contain a JSON object")
    if job.get("launcher") == "python":
        # A nested plain process must not inherit its caller's distributed rank.
        for key in tuple(os.environ):
            if key in {
                "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
                "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
                "MASTER_ADDR", "MASTER_PORT",
            } or key.startswith("TORCHELASTIC_"):
                del os.environ[key]
    if job.get("session"):
        from .sessions import serve

        return serve(job)
    return execute(job)


if __name__ == "__main__":
    main()

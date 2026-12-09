"""Lane-owned worker sessions using the same worker and versioned JSON contracts.

A rollout lane keeps one long-lived process per isolated adapter: the model (reset and
called turn by turn) and, when the benchmark declares a runtime, the benchmark (its
``turns``/``rollout`` run there against the lane's model session). The private mailbox is
local to a run. Each rank consumes the same ordered calls; all ranks must acknowledge
before the caller advances. No adapter handles IPC.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import time
import sys
from uuid import uuid4

from ..contracts import ArtifactBundle, ExecutionSpec, Request
from .cache import check_artifacts
from .invocation import (InvocationError, PROTOCOL_VERSION, adapter_target,
                         execution_spec, gpu_ids, transport_value, worker_environment)
from ..io import read_json, write_json
from .runtime import RuntimeCancelled


def _wait(path, deadline):
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"model session timed out waiting for {path.name}")
        time.sleep(0.01)
    return read_json(path)


class WorkerSession:
    """One adapter living in one worker process for a lane's lifetime."""

    role = ""
    default_timeout = 600

    def __init__(self, adapter, context, *, spec):
        self.adapter, self.context, self.spec = adapter, context, spec
        self.process = None
        self.started = False
        self.descriptor = None
        # Where the worker imported its code from, as reported when it became ready.
        self.import_origins = None

    def start(self):
        if self.started:
            return
        self.started = True
        try:
            spec = self.spec
            directory = Path(self.context.run_dir) / ".sessions" / uuid4().hex
            call_id = directory.name
            ranks = ((len(gpu_ids(spec.gpus)) if spec.gpus is not None else spec.gpus_per_replica)
                     if spec.launcher == "torchrun" else 1)
            descriptor = {"directory": str(directory), "call_id": call_id,
                          "ranks": ranks, "timeout_seconds": spec.timeout_seconds or self.default_timeout}
            executors = getattr(self.context, "_active_executors", None) or {}
            job = {"protocol": PROTOCOL_VERSION, "call_id": call_id,
                   "launcher": spec.launcher, "session": True, "role": self.role,
                   "adapter": adapter_target(self.adapter), "options": self.adapter.options,
                   "bound_protocol": self.adapter.bound_protocol,
                   "context": {"run_dir": str(self.context.run_dir),
                               "work_dir": str(directory), "call_id": call_id,
                               "history_root": str(getattr(self.context, "history_root", self.context.run_dir)),
                               "reuse_results": getattr(self.context, "reuse_results", True),
                               "runtimes": {key: value.runtime.to_dict() for key, value in executors.items()}},
                   **descriptor}
            path = directory / "session.json"
            write_json(path, transport_value(job))
            command = ["-m", "worldaakit._engine.worker", "--job", str(path)]
            if spec.launcher == "torchrun":
                command = ["-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                           "--local-addr=127.0.0.1", f"--nproc_per_node={ranks}",
                           "--max_restarts=0", *command]
            env = worker_environment(self.context, spec.runtime_id, job["adapter"], spec.environment)
            if spec.gpus is not None:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids(spec.gpus))
            self.descriptor = descriptor
            self.process = self.context.start_process(command, runtime=spec.runtime_id,
                name=f"{self.adapter.id}-session-{call_id[:8]}", cwd=spec.cwd,
                environment=env, python=True)
            self._receive("ready")
        except BaseException:
            self.close(abort=True)
            raise

    def _receive(self, sequence):
        descriptor = self.descriptor
        directory = Path(descriptor["directory"])
        deadline = time.monotonic() + descriptor["timeout_seconds"]
        pending = set(range(descriptor["ranks"]))
        responses = {}
        executors = getattr(self.context, "_active_executors", None) or {}
        while pending:
            if any(executor._cancelled.is_set() for executor in executors.values()):
                raise RuntimeCancelled("model session runtime cancelled")
            # Inspect every rank: a failed peer must not wait behind a leader
            # blocked inside a collective or native shutdown.
            for rank in tuple(pending):
                path = directory / f"{sequence}.{rank}.json"
                if not path.is_file():
                    continue
                row = read_json(path)
                if (row.get("protocol") != PROTOCOL_VERSION or row.get("call_id") != descriptor["call_id"]
                        or row.get("sequence") != sequence or row.get("rank") != rank):
                    raise InvocationError("model session response identity mismatch")
                if row.get("status") == "cancelled":
                    raise RuntimeCancelled(row.get("error", "model session cancelled"))
                if row.get("status") != "completed":
                    raise InvocationError(row.get("error", "model session failed"))
                responses[rank] = row
                pending.remove(rank)
            if not pending:
                if sequence == "ready":
                    self.import_origins = {"python": responses[0]["runtime"]["python"],
                                           "origins": responses[0]["import_origins"]}
                return responses[0].get("value")
            if self.process is not None and self.process.process.poll() is not None:
                detail = self.process.stderr_path.read_text(errors="replace")[-2000:]
                raise InvocationError(f"model session exited {self.process.process.returncode}: {detail}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"model session timed out waiting for call {sequence}, ranks {sorted(pending)}")
            time.sleep(0.01)

    def _send(self, operation, **values):
        directory = Path(self.descriptor["directory"])
        # The sequence is persisted so a rollout worker can use an existing lane.
        counter = directory / "sequence.json"
        sequence = int(read_json(counter)) + 1 if counter.is_file() else 0
        write_json(counter, sequence)
        write_json(directory / f"command-{sequence}.json", transport_value({
            "protocol": PROTOCOL_VERSION, "call_id": self.descriptor["call_id"],
            "sequence": sequence, "operation": operation, **values}))
        try:
            return self._receive(sequence)
        except BaseException:
            if self.process is not None:
                self.process.close()
            raise

    def close(self, *, abort=False):
        if not self.started:
            return
        self.started = False
        try:
            if self.process is not None:
                if not abort and self.process.process.poll() is None:
                    self._send("close")
                    # Native finalizers can run after the acknowledgement. Give
                    # them the session's timeout while preserving cancellation.
                    deadline = time.monotonic() + self.descriptor["timeout_seconds"]
                    while self.process.process.poll() is None:
                        self.process.check_cancelled()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("model session timed out during shutdown")
                        try:
                            self.process.process.wait(timeout=min(0.1, remaining))
                        except subprocess.TimeoutExpired:
                            pass
                    if self.process.process.returncode:
                        raise InvocationError(f"model session exited {self.process.process.returncode}")
        finally:
            if self.process is not None:
                self.process.close()


class ModelSession(WorkerSession):
    """One lane's model instance, reset between episodes and closed with the lane."""

    role = "model"

    def __init__(self, model, context, *, endpoint, binding, benchmark=None, force_process=False):
        spec = execution_spec(model, "predict") if model is not None else None
        if spec is None and force_process:
            spec = ExecutionSpec()
        super().__init__(model, context, spec=spec)
        self.model = model
        self.endpoint, self.binding, self.benchmark = endpoint, binding, benchmark
        self.session_id = None

    @classmethod
    def connect(cls, descriptor, *, endpoint, binding, context, benchmark):
        value = cls(None, context, endpoint=endpoint, binding=binding, benchmark=benchmark)
        value.descriptor = descriptor
        value.started = True
        return value

    def start(self):
        if self.started:
            return
        if self.spec is None:
            self.started = True
            try:
                self.model.start(self.context)
            except BaseException:
                self.close(abort=True)
                raise
            return
        super().start()

    def reset(self, session_id):
        self.start()
        self.session_id = session_id
        if self.descriptor is not None:
            self._send("reset", session_id=session_id)
        else:
            self.model.reset(session_id)

    def sampling_state(self, restore=None):
        self.start()
        if self.descriptor is not None:
            return self._send("sampling_state", restore=restore)
        return self.model.sampling_state(restore)

    def identity(self):
        """The started model's identity (``cache.model_identity``), from its own process."""
        self.start()
        if self.descriptor is not None:
            return self._send("identity")
        from .cache import model_identity

        return model_identity(self.model)

    def invoke(self, request):
        self.start()
        self.endpoint.validate_request(request)
        if self.descriptor is not None:
            bundle = ArtifactBundle.from_dict(self._send("predict", request=request.to_dict()))
        else:
            bundle = self.model.invoke(request)
        self.endpoint.validate_bundle(request, bundle)
        check_artifacts(bundle.to_dict(), allow_remote=True)
        if bundle.status not in {"completed", "cached"}:
            raise InvocationError(f"model session prediction {bundle.status}: {bundle.error}")
        if self.benchmark is not None:
            from ..contracts import validate_artifacts
            validate_artifacts({key: bundle.outputs[value] for key, value in self.binding.outputs.items()
                                if value in bundle.outputs}, self.benchmark.run_spec().outputs,
                               owner="rollout.model.outputs")
        return bundle

    predict = invoke

    def predict_many(self, requests):
        """One batch: the adapter's own ``predict_many`` runs in its process."""
        requests = tuple(requests)
        if not requests:
            return ()
        self.start()
        for request in requests:
            self.endpoint.validate_request(request)
        if self.descriptor is not None:
            rows = self._send("predict_many", requests=[request.to_dict() for request in requests])
            bundles = tuple(ArtifactBundle.from_dict(row) for row in rows)
        else:
            bundles = tuple(self.model.invoke_many(requests))
        if len(bundles) != len(requests):
            raise InvocationError(f"model session returned {len(bundles)} results for {len(requests)} requests")
        for request, bundle in zip(requests, bundles, strict=True):
            self.endpoint.validate_bundle(request, bundle)
            check_artifacts(bundle.to_dict(), allow_remote=True)
            if bundle.status not in {"completed", "cached"}:
                raise InvocationError(f"model session prediction {bundle.status}: {bundle.error}")
        return bundles

    invoke_many = predict_many

    def close(self, *, abort=False):
        if not self.started:
            return
        if self.process is None and self.descriptor is None:
            self.started = False
            self.model.close()
            return
        super().close(abort=abort)


class BenchmarkSession(WorkerSession):
    """One lane's isolated benchmark process; episodes run there against the lane's model."""

    role = "benchmark"
    default_timeout = 3600

    def rollout(self, inputs):
        self.start()
        return self._send("rollout", inputs=inputs)


def serve(job):
    """Worker-side lane loop. Failure exits the whole torchrun group."""
    from .worker import WorkerContext
    import signal
    import traceback

    if job.get("protocol") != PROTOCOL_VERSION or not job.get("call_id"):
        raise ValueError("invalid model session protocol")
    context = WorkerContext(job["context"])
    directory = Path(job["directory"])
    role = job.get("role", "model")
    adapter = None
    sequence = "ready"
    closed = False
    failed = False

    def respond(status, **data):
        if sequence == "ready":
            data.update(runtime={"python": sys.executable, "version": sys.version}, resources=context.resources)
        if sequence == "ready" or closed or status != "completed":
            data["import_origins"] = context.import_origins()
        write_json(directory / f"{sequence}.{context.rank}.json", {
            "protocol": PROTOCOL_VERSION, "call_id": job["call_id"],
            "sequence": sequence, "rank": context.rank, "status": status,
            "components": context.components, **transport_value(data)})

    def terminate(signum, _frame):
        raise KeyboardInterrupt(f"model session terminated by signal {signum}")

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, terminate)
    try:
        adapter = context.load_target(job["adapter"])(job["options"])
        adapter.bound_protocol = context.protocol = job.get("bound_protocol")
        if role == "model":
            adapter.start(context)
        respond("completed")
        sequence = 0
        while True:
            item = _wait(directory / f"command-{sequence}.json",
                         time.monotonic() + job["timeout_seconds"])
            if (item.get("protocol") != PROTOCOL_VERSION or item.get("call_id") != job["call_id"]
                    or item.get("sequence") != sequence):
                raise ValueError("model session command identity mismatch")
            operation = item["operation"]
            result = None
            if operation == "reset" and role == "model":
                adapter.reset(item["session_id"])
            elif operation == "sampling_state" and role == "model":
                result = adapter.sampling_state(item["restore"])
            elif operation == "identity" and role == "model":
                from .cache import model_identity

                result = model_identity(adapter)
            elif operation == "predict" and role == "model":
                result = adapter.invoke(Request.from_dict(item["request"])).to_dict()
                check_artifacts(result, allow_remote=True)
            elif operation == "predict_many" and role == "model":
                requests = tuple(Request.from_dict(row) for row in item["requests"])
                result = [bundle.to_dict() for bundle in adapter.invoke_many(requests)]
                check_artifacts(result, allow_remote=True)
            elif operation == "rollout" and role == "benchmark":
                from .rollout import isolated_rollout

                inputs = item["inputs"]
                result = isolated_rollout(adapter, inputs, context.child(inputs["work_dir"]))
            elif operation == "close":
                if role == "model":
                    adapter.close()
                closed = True
                context.close()
            else:
                raise ValueError(f"unsupported {role} session operation: {operation}")
            respond("completed", value=result)
            if closed:
                context.finish()
                return
            sequence += 1
    except BaseException as error:
        failed = True
        status = "cancelled" if isinstance(error, (RuntimeCancelled, KeyboardInterrupt, SystemExit)) else "failed"
        respond(status, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            if role == "model" and adapter is not None and not closed and not (failed and context.world_size > 1):
                adapter.close()
        except BaseException:
            traceback.print_exc()
        context.close()

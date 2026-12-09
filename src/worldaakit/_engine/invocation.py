"""Adapter-neutral process calls and model replica scheduling."""

from __future__ import annotations

import inspect

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

from ..contracts import ArtifactBundle, ExecutionSpec, RuntimeSpec
from ..io import read_json, slugify, write_json
from ..runtime import gpu_ids


PROTOCOL_VERSION = 1


class InvocationError(RuntimeError):
    """A process failed or did not commit a valid response for this invocation."""

    def __init__(self, message, *, partial=(), predictions=()):
        super().__init__(message)
        self.partial = partial
        self.predictions = predictions


def transport_value(value):
    """Allow JSON contracts and file paths, never stringify live Python objects."""

    def encode(item):
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"worker transport cannot encode {type(item).__name__}")

    return json.loads(json.dumps(value, default=encode, allow_nan=False))


def execution_spec(adapter, operation: str) -> ExecutionSpec | None:
    value = adapter.execution.get(operation)
    return None if value is None else ExecutionSpec.from_value(value)


def execution_requirements(adapter) -> dict:
    requirements = {}
    for value in adapter.execution.values():
        spec = ExecutionSpec.from_value(value)
        if isinstance(spec.runtime, RuntimeSpec) and spec.runtime.requirement is None:
            runtime = spec.runtime
            requirement = {"kind": runtime.kind, **dict(runtime.options)}
            if runtime.id in requirements and requirements[runtime.id] != requirement:
                raise ValueError(f"execution runtime {runtime.id!r} is defined twice")
            requirements[runtime.id] = requirement
    return requirements


def execution_runtimes(adapter) -> dict[str, RuntimeSpec]:
    """Keep explicit runtime aliases bound to their existing setup requirement."""
    runtimes = {}
    for value in adapter.execution.values():
        runtime = ExecutionSpec.from_value(value).runtime
        if isinstance(runtime, RuntimeSpec) and runtime.requirement is not None:
            if runtime.id in runtimes and runtimes[runtime.id] != runtime:
                raise ValueError(f"execution runtime {runtime.id!r} is defined twice")
            runtimes[runtime.id] = runtime
    return runtimes


def adapter_target(adapter) -> str:
    cls = type(adapter)
    if "<locals>" in cls.__qualname__:
        raise ValueError("isolated adapters must be importable module-level classes")
    return f"{cls.__module__}:{cls.__qualname__}"


def _python_path(target: str, environment: dict) -> str:
    roots = [str(Path(__file__).resolve().parents[2])]
    module_name = target.partition(":")[0]
    module = sys.modules.get(module_name)
    source = getattr(module, "__file__", None)
    if source:
        path = Path(source).resolve()
        depth = len(module_name.split(".")) + (path.name == "__init__.py")
        roots.append(str(path.parents[depth - 1]))
    roots.extend(
        str(Path(value).resolve())
        for value in environment.get(
            "PYTHONPATH", os.environ.get("PYTHONPATH", "")
        ).split(os.pathsep)
        if value
    )
    return os.pathsep.join(dict.fromkeys(roots))


def worker_environment(context, runtime, target, environment=None):
    """Preserve runtime environment overrides while making the target importable."""
    executor = (getattr(context, "_active_executors", None) or {}).get(runtime)
    env = dict(executor.runtime.options.get("environment", {})) if executor else {}
    env.update(environment or {})
    env["PYTHONPATH"] = _python_path(target, env)
    return env


def target_name(target) -> str:
    """``module:qualname`` of a module-level callable; strings pass through unchanged."""
    if isinstance(target, str):
        return target
    if inspect.ismethod(target) and not inspect.isclass(target.__self__):
        raise ValueError(f"target must be a module-level function, not the bound method {target!r}")
    module, qualname = getattr(target, "__module__", None), getattr(target, "__qualname__", "")
    if not module or not qualname or "<" in qualname or module == "__main__":
        raise ValueError(f"target must be a module-level callable, not {target!r}")
    return f"{module}:{qualname}"


def call(
    context,
    target: str,
    payload: Any,
    *,
    runtime="core",
    name="call",
    cwd=None,
    environment=None,
    timeout_seconds=None,
    launcher="python",
    nproc_per_node=1,
    with_context=False,
    work_dir=None,
    native_record=None,
):
    """Execute one importable callable without exposing transport files to adapters."""
    target = target_name(target)
    if launcher not in {"python", "torchrun"}:
        raise ValueError("launcher must be python or torchrun")
    if type(nproc_per_node) is not int or nproc_per_node < 1:
        raise ValueError("nproc_per_node must be positive")
    if native_record is not None and launcher != "python":
        raise ValueError("native audit expects a single process; rank audits must be separate")
    name = slugify(name, 80)
    call_id = uuid4().hex
    run_dir = Path(context.run_dir).resolve()
    directory = run_dir / ".calls" / f"{slugify(name, 80)}-{call_id}"
    result_path = directory / "result.json"
    job_path = directory / "job.json"
    executors = getattr(context, "_active_executors", None) or {}
    runtimes = {key: executor.runtime.to_dict() for key, executor in executors.items()}
    job = {
        "protocol": PROTOCOL_VERSION,
        "call_id": call_id,
        "target": target,
        "launcher": launcher,
        "payload": payload,
        "with_context": with_context,
        "result": str(result_path),
        "context": {
            "run_dir": str(run_dir),
            "call_id": call_id,
            "record_path": str(directory / "partial.json"),
            "work_dir": str(Path(work_dir or directory).resolve()),
            "history_root": str(
                Path(getattr(context, "history_root", run_dir)).resolve()
            ),
            "reuse_results": bool(getattr(context, "reuse_results", True)),
            "runtimes": runtimes,
        },
    }
    write_json(job_path, transport_value(job))
    env = worker_environment(context, runtime, target, environment)
    command = ["-m", "worldaakit._engine.worker", "--job", str(job_path)]
    if launcher == "torchrun":
        command = [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--local-addr=127.0.0.1",
            f"--nproc_per_node={nproc_per_node}",
            "--max_restarts=0",
            *command,
        ]
    if native_record is not None:
        from ..harness.audit import audited_entry
        command = audited_entry(command, native_record)
    command_error = None
    try:
        context.command(
            command,
            runtime=runtime,
            name=name,
            cwd=cwd,
            environment=env,
            python=True,
            timeout_seconds=timeout_seconds,
        )
    except Exception as error:
        command_error = error
    from .runtime import RuntimeCancelled

    if isinstance(command_error, RuntimeCancelled):
        raise command_error
    if not result_path.is_file():
        partial_path = directory / "partial.json"
        partial = read_json(partial_path) if partial_path.is_file() else {}
        if partial and (partial.get("protocol") != PROTOCOL_VERSION
                        or partial.get("call_id") != call_id):
            raise InvocationError(f"{name}: partial response identity mismatch")
        raise InvocationError(
            f"{name}: {command_error or 'worker did not commit a response'}",
            partial=partial.get("predictions", ()),
        ) from command_error
    try:
        result = read_json(result_path)
    except (OSError, ValueError) as error:
        raise InvocationError(f"{name}: invalid worker response: {error}") from error
    if not isinstance(result, dict):
        raise InvocationError(f"{name}: worker response must be a JSON object")
    if result.get("protocol") != PROTOCOL_VERSION or result.get("call_id") != call_id:
        raise InvocationError(f"{name}: worker response identity mismatch")
    if result.get("status") == "cancelled":
        raise RuntimeCancelled(f"{name}: {result.get('error', 'worker cancelled')}")
    if result.get("status") != "completed":
        raise InvocationError(
            f"{name}: {result.get('error', 'worker failed')}",
            partial=result.get("partial", ()),
        ) from command_error
    if command_error is not None:
        raise command_error
    return result.get("value")


def _adapter_call(context, adapter, operation, payload, spec, *, name, work_dir):
    target = adapter_target(adapter)
    env = worker_environment(context, spec.runtime_id, target, spec.environment)
    if spec.gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids(spec.gpus))
    return call(
        context,
        "worldaakit._engine.worker:invoke_adapter",
        {
            "adapter": target,
            "options": dict(adapter.options),
            "bound_protocol": adapter.bound_protocol,
            "operation": operation,
            "fail_fast": spec.fail_fast,
            "inputs": payload,
        },
        runtime=spec.runtime_id,
        name=name,
        cwd=spec.cwd,
        environment=env,
        timeout_seconds=spec.timeout_seconds,
        launcher=spec.launcher,
        nproc_per_node=len(gpu_ids(spec.gpus))
        if spec.gpus is not None
        else spec.gpus_per_replica,
        with_context=True,
        work_dir=work_dir,
    )


def invoke_model(context, model, requests):
    spec = execution_spec(model, "predict")
    requests = tuple(requests)
    for request in requests:
        model.validate_generation_request(request)
    if spec is None:
        from .predictions import predict_batch

        return predict_batch(context, model, requests)
    if not requests:
        return ()
    keys = [(request.case_id, request.id) for request in requests]
    if len(keys) != len(set(keys)):
        raise ValueError("prediction requests must have unique case/request IDs")
    devices = gpu_ids(spec.gpus)
    if spec.shard:
        size = spec.gpus_per_replica
        if size > 1 and (None in devices or len(devices) % size):
            raise ValueError(
                "gpus must form complete groups of gpus_per_worker devices"
            )
        groups = tuple(
            devices[index : index + size] for index in range(0, len(devices), size)
        )
    else:
        groups = (devices,)
    root = Path(context.run_dir) / "model" / model.id
    jobs = []
    for index, group in enumerate(groups):
        assigned = requests[index :: len(groups)]
        if not assigned:
            continue
        env = dict(spec.environment)
        visible = None if group == (None,) else ",".join(group)
        if visible is not None:
            env["CUDA_VISIBLE_DEVICES"] = visible
        local_spec = replace(spec, gpus=visible, environment=env)
        directory = root / f"shard-{index:02d}" if spec.shard else root
        jobs.append((index, assigned, local_spec, directory))

    def run(job):
        from .runtime import RuntimeCancelled

        index, assigned, local_spec, directory = job
        try:
            rows = _adapter_call(
                context,
                model,
                "predict",
                [r.to_dict() for r in assigned],
                local_spec,
                name=f"{model.id}-shard-{index:02d}",
                work_dir=directory,
            )
            error = None
        except RuntimeCancelled:
            raise
        except InvocationError as failure:
            rows, error = failure.partial, failure
        except Exception as failure:
            rows, error = (), failure
        return tuple(ArtifactBundle.from_dict(row) for row in rows), error

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        groups_result = tuple(pool.map(run, jobs))
    bundles = {}
    failures = []
    for group, error in groups_result:
        if error is not None:
            failures.append(error)
        for bundle in group:
            key = (bundle.case_id, bundle.request_id)
            if key not in keys or key in bundles:
                raise InvocationError(
                    "worker returned an unexpected or duplicate request ID"
                )
            bundles[key] = bundle
    if not failures and set(bundles) != set(keys):
        raise InvocationError("worker response coverage mismatch")
    from .cache import check_artifacts

    for request in requests:
        bundle = bundles.get((request.case_id, request.id))
        if bundle is None:
            continue
        model.spec().endpoint(request.endpoint).validate_bundle(request, bundle)
        check_artifacts(bundle.to_dict(), allow_remote=True)
    results = tuple(bundles[key] for key in keys if key in bundles)
    if failures:
        raise InvocationError(
            "; ".join(str(error) for error in failures), predictions=results
        ) from failures[0]
    return results

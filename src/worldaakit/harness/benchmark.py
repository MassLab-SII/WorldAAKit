"""Official-harness benchmarks: one native task per case, with strict accounting.

A ``HarnessBenchmark`` runs an official evaluation harness against a policy. It pairs with the
policy's endpoint by protocol. Each case is one official task batch: ``rollout`` materializes
the harness, serves the lane's model to it for the task, runs the harness's own client,
validates the native result and returns it as the ``episodes`` artifact. Lanes pin tasks to
GPU slots (``gpus`` x ``per_gpu``); completed tasks are resumed by the rollout driver.

The harness process calls the model through ``api.channel`` (the handle's ports and endpoint
constraints); a service endpoint is an external service the harness calls itself, and the
harness is handed only where it is (``Model.service``).
"""
from __future__ import annotations

from abc import abstractmethod
from contextlib import contextmanager
import json
import math
from pathlib import Path
import threading
import time
import uuid

from worldaakit.adapter import BenchmarkAdapter
from worldaakit.options import Option
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import stable_hash, write_json, slugify
from worldaakit.runtime import gpu_ids as parse_gpus
from worldaakit._engine.runtime import CommandFailed, RuntimeCancelled


def positive_int(value, name):
    if isinstance(value, bool) or int(value) != float(value) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def gpu_ids(value):
    """Explicit device IDs only (a bare integer is a count elsewhere, and ambiguous here)."""
    if isinstance(value, int) or value is None:
        raise ValueError("GPU IDs must be listed explicitly, e.g. '0,1' or [0, 1]")
    result = list(parse_gpus(value.replace(" ", ",") if isinstance(value, str) else value))
    if any(not x.isdigit() for x in result):
        raise ValueError("GPU IDs must be unique non-negative device IDs")
    return result


def success_value(value):
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    raise ValueError(f"invalid success flag: {value!r}")


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"invalid {name}: {value!r}")
    return float(value)


# When this process last started a native task (``start_stagger_seconds``).
_START = threading.Lock()
_LAST_START = [0.0]


def stagger_start(seconds):
    """Wait until ``seconds`` have passed since this process last started a native task. Lanes
    released together (after one shared model load, say) would otherwise start their simulators
    in the same instant, which has crashed every simulator of a node at once. Timing only."""
    seconds = finite_number(seconds, "start_stagger_seconds")
    if seconds < 0:
        raise ValueError("start_stagger_seconds must not be negative")
    if not seconds:
        return
    with _START:
        wait = _LAST_START[0] + seconds - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST_START[0] = time.monotonic()


class HarnessBenchmark(BenchmarkAdapter):
    # The harness runs in the controller process and launches its simulator itself; its runtime
    # only hosts the commands it starts.
    in_controller = True
    # False when the official harness cannot run several tasks at once on separate GPUs.
    parallel_slots = True
    inputs = {"scenario": "robot.scenario"}
    rollout_outputs = {"episodes": "robot.episode_records"}
    tags = ("control", "closed-loop", "framework-managed")
    options = {
        "tasks": Option(description="task ids to run; default: every official task"),
        "attempts": Option(scope="runtime", description="attempts per native task"),
        "start_stagger_seconds": Option(scope="runtime", description=(
            "seconds between two native task starts of this process, across its lanes (default 0)")),
    }

    def __init__(self, options=None):
        super().__init__(options)
        if "lanes" in self.options:
            if "gpus" in self.options or "per_gpu" in self.options:
                raise ValueError(f"{self.id}: give either lanes or gpus/per_gpu")
            return
        slots = self.slots()
        if "gpus" in self.options and len(slots) == 1 and self.model_gpu() != slots[0]:
            raise ValueError("native GPU slot conflicts with the benchmark's device mapping")
        if len(slots) > 1:
            if not self.parallel_slots:
                raise ValueError(f"{self.id} runs one native task at a time; remove per_gpu/extra gpus")
            if self.required_gpus() != 1 or type(self).model_gpu is not HarnessBenchmark.model_gpu:
                raise ValueError("parallel native slots require a single explicitly mapped GPU per task")
        # The lane's policy runs on the lane's device, in its model session.
        self.options["lanes"] = [{"gpu": device, "model": {"gpus": device}} for device in slots]

    def slots(self):
        """Task slots: each listed GPU, ``per_gpu`` times."""
        devices = self.options.get("gpus")
        count = positive_int(self.options.get("per_gpu", 1), "per_gpu")
        devices = gpu_ids(devices) if devices is not None else (self.model_gpu(),)
        return tuple(device for device in devices for _ in range(count))

    def selected_tasks(self):
        definitions = self.task_definitions()
        selected = self.options.get("tasks", list(definitions))
        if isinstance(selected, str):
            selected = selected.replace(",", " ").split()
        if not selected or len(selected) != len(set(selected)):
            raise ValueError("tasks must be nonempty and unique")
        if set(selected) - set(definitions):
            raise ValueError(f"unknown tasks: {sorted(set(selected) - set(definitions))}")
        return {name: definitions[name] for name in self.apply_limit(selected)}

    def _case(self, name, info):
        inputs = {"scenario": {"task": name, **info}} if "scenario" in self._case_inputs() else {}
        return self.case(name, inputs=inputs, metadata=info)

    def cases(self, context):
        for name, info in self.selected_tasks().items():
            yield self._case(name, info)

    def validate_case_ids(self, ids):
        # Earlier runs could store every task even with a limit in their cache key.
        if self.options.get("limit") is not None and list(ids) != list(self.selected_tasks()):
            raise ValueError(f"{self.id}: case ids do not match the requested task selection and limit")

    def validate_prediction(self, bundle):
        super().validate_prediction(bundle)
        definitions = self.selected_tasks()
        if bundle.case_id not in definitions:
            raise ValueError("native rollout does not belong to a requested task")
        case = self._case(bundle.case_id, definitions[bundle.case_id])
        self.validate_result(bundle.outputs["episodes"].uri, case)

    def rollout(self, case, model, context):
        if context.parameters:
            raise ValueError("native tasks take model/benchmark options, not generation parameters")
        protocol = self.shared_protocol
        if protocol is not None and protocol.kind == "service" and protocol.constraints:
            import jsonschema

            try:
                jsonschema.validate(dict(model.endpoint.constraints), protocol.constraints)
            except jsonschema.ValidationError as error:
                raise ValueError(f"{model.endpoint.id}: endpoint constraints do not satisfy "
                                 f"{protocol.name}: {error.message}") from None
        attempts = positive_int(self.options.get("attempts", 1), "attempts")
        for attempt in range(attempts):
            try:
                return self._attempt(case, model, context)
            except RuntimeCancelled:
                raise
            except Exception:
                if attempt + 1 == attempts:
                    raise
                time.sleep(min(1 + attempt, 5))

    @contextmanager
    def policy(self, case, model, context, attempt_dir):
        """What ``execute_task`` receives as ``service`` while the task runs. A call endpoint is
        the lane's model served to the harness process: ``{"url", "model"}`` (``model`` names the
        model that answers), opened there with ``worldaakit.api.channel.connect``. A service
        endpoint is the external service the harness calls itself (``Model.service``)."""
        if model.endpoint.kind == "service":
            spec = model.service()
            write_json(attempt_dir / "service.json", {"ownership": "external", "endpoint": spec["endpoint"],
                                                      "served_model": spec.get("served_model"),
                                                      "remote_weights_verified": False})
            yield spec
            return
        model.reset(case.id)  # every attempt starts from a fresh policy, like a newly launched one
        with model.serve() as url:
            write_json(attempt_dir / "service.json", {"ownership": "framework_channel"})
            yield {"url": url, "model": model.identity}
        if model.imports is not None:
            write_json(attempt_dir / "policy_imports.json", model.imports)

    def _attempt(self, case, model, context):
        workspace = self.materialize(context)
        attempt_id = uuid.uuid4().hex[:12]
        attempt_dir = Path(context.work_dir) / "tasks" / slugify(case.id) / attempt_id
        attempt_dir.mkdir(parents=True)
        timeout = positive_int(self.options.get("task_timeout_seconds", 21600), "task_timeout_seconds")
        stagger_start(self.options.get("start_stagger_seconds", 0))  # waiting is not the task's time
        started = time.monotonic()
        accounted = False
        with self.policy(case, model, context, attempt_dir) as spec:
            write_json(attempt_dir / "manifest.json", {
                "run_id": Path(context.run_dir).name, "attempt_id": attempt_id,
                "case": case.to_dict(), "service": spec, "workspace": str(workspace),
                "resources": {"policy_gpu": self.model_gpu()}})
            remaining = max(0, timeout - (time.monotonic() - started))
            if remaining <= 0:
                raise TimeoutError("task deadline exhausted before the harness started")
            try:
                raw = self.execute_task(case, spec, workspace, attempt_dir, context, remaining)
            except (CommandFailed, TimeoutError) as error:
                raw = self.account_execution_failure(error, case, spec, attempt_dir, context)
                if raw is None:
                    raise
                accounted = True
            self.validate_result(raw, case)
            value = json.loads(Path(raw).read_text())
            policy = value.get("accounting_policy") if isinstance(value, dict) else None
            if accounted and not policy:
                raise ValueError("accounted execution failure requires a validated policy record")
        proofs = [attempt_dir / "manifest.json", attempt_dir / "service.json"]
        # A model session with a process of its own records its imports; an in-process model
        # or an external service has none.
        if (attempt_dir / "policy_imports.json").is_file():
            proofs.append(attempt_dir / "policy_imports.json")
        # A crashed simulator may not run its exit hook. The failure artifact retains hashed
        # fatal logs and any validated prefix proofs instead; do not invent an import audit or
        # relax successful-rollout checks.
        simulator = attempt_dir / "simulator_imports.json"
        if simulator.is_file():
            proofs.append(simulator)
        elif not accounted:
            raise RuntimeError(f"native process did not persist import provenance: {simulator}")
        return ArtifactBundle(
            request_id=stable_hash([Path(context.run_dir).name, case.id, attempt_id])[:24], case_id=case.id,
            outputs={"episodes": Artifact.file("robot.episode_records", Path(raw)),
                     "proofs": tuple(Artifact.file("core.json", path) for path in proofs)},
            provenance={"attempt": str(attempt_dir), "native_source": str(raw),
                        **({"accounting_policy": policy} if accounted else {})})

    @abstractmethod
    def task_definitions(self):
        raise NotImplementedError

    @abstractmethod
    def materialize(self, context):
        raise NotImplementedError

    @abstractmethod
    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        """Run the official client for one task against ``service`` (what ``policy`` yields:
        the model's channel ``{"url": ...}``, or a wire-protocol policy's host, port, identity
        and declared fields) and return the path of the native result."""
        raise NotImplementedError

    @abstractmethod
    def validate_result(self, path, case):
        raise NotImplementedError

    def required_gpus(self):
        return 1

    def account_execution_failure(self, error, case, service, attempt_dir, context):
        """Adapters opt in only when their validated native prefix is available."""
        return None

    def model_gpu(self):
        default = gpu_ids(self.options["gpus"])[0] if "gpus" in self.options else "0"
        return gpu_ids([self.options.get("gpu", default)])[0]

    def result_metadata(self, cases, episodes, official_total):
        complete = set(c.id for c in cases) == set(self.task_definitions()) and episodes == official_total
        return {"protocol_complete": complete, "execution_mode": "framework_native_tasks",
                "controller": "worldaakit-rollout-lanes", "claim_level": "reproduction" if complete else "diagnostic",
                "official_comparable": False, "task_batches": len(cases), "episode_count": episodes,
                "claim_limitations": ["single evaluation seed", "step-level replay is not recorded"]}


def save_episode_results(context, rows, summary):
    root = context.run_dir / "native"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "episode_results.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(root / "summary.json", summary)
    return {"episodes": Artifact.file("robot.episode_records", path),
            "summary": Artifact.file("core.json", root / "summary.json")}

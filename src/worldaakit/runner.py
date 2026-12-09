from __future__ import annotations

import copy
from dataclasses import replace
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import signal
import threading
from typing import Any, Mapping

from .adapter import BenchmarkAdapter, ModelAdapter
from .contracts import ArtifactBundle, Case, EvaluationResult, Plan, RuntimeSpec
from .context import state_dir
from ._engine.execution import ExecutionContext, ExecutionEngine
from ._engine.handlers import builtin_handlers
from ._engine.cache import StageHistory, case_file_digests, dated_directory, stage_contexts
from .io import prediction_path, slugify, stable_hash, write_json
from ._engine.invocation import (
    call,
    execution_requirements,
    execution_runtimes,
    execution_spec,
    worker_environment,
)
from ._engine.planner import PlanDecision, Planner
from ._engine.progress import progress
from .registry import Registry, default_registry
from ._engine.runtime import CommandResult, RuntimeExecutor, managed_runtimes
from .setup import Requirement, SetupManager
from ._engine.scoring import ScoringSession
from ._engine.stores import ArtifactStore, EvidenceStore

_SECRET_KEYS = {"api_key", "access_token", "token", "password", "secret"}


@contextmanager
def _termination_guard(run_dir):
    previous = None
    installed = threading.current_thread() is threading.main_thread()
    if installed:
        previous = signal.getsignal(signal.SIGTERM)
        def terminate(signum, _frame):
            raise KeyboardInterrupt(f"evaluation cancelled by signal {signum}")
        signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    except KeyboardInterrupt:
        write_json(Path(run_dir) / "cancelled.json", {"status": "cancelled"})
        raise
    finally:
        if installed:
            signal.signal(signal.SIGTERM, previous)


def _until(plan: Plan, stage_id: str) -> Plan:
    """The stages needed to produce ``stage_id``; later stages are left for another run."""
    stages = {stage.id: stage for stage in plan.stages}
    if stage_id not in stages:
        raise ValueError(
            f"stop_after: plan {plan.id} has no stage {stage_id!r}; stages: " + ", ".join(stages)
        )
    keep, pending = set(), [stage_id]
    while pending:
        current = pending.pop()
        if current not in keep:
            keep.add(current)
            pending.extend(stages[current].dependencies)
    return replace(plan, stages=tuple(stage for stage in plan.stages if stage.id in keep))


class LocalContext:
    """The in-process RunContext: a run directory, prepared runtimes and progress.

    ``EvaluationRunner`` and ``worldaakit serve`` both execute adapters through it.
    """

    rank = 0
    world_size = 1

    def __init__(self, run_dir: str | Path, *, history_root: str | Path, reuse_results: bool = True):
        self.run_dir = Path(run_dir)
        self.history_root = Path(history_root).resolve()
        self.reuse_results = reuse_results
        self._active_executors: dict[str, RuntimeExecutor] | None = None
        self._progress_reporter = None
        self._work_dir: Path | None = None

    def call(self, target, payload, **kwargs):
        return call(self, target, payload, **kwargs)

    def log(self, message):
        progress(getattr(self, "run_id", "run"), message)

    @property
    def work_dir(self):
        return self._work_dir or self.run_dir

    def child(self, work_dir):
        """The same run (runtimes, progress, state) with a private work directory."""
        child = copy.copy(self)
        child._work_dir = Path(work_dir)
        child._work_dir.mkdir(parents=True, exist_ok=True)
        return child

    def state_dir(self, name):
        """Durable state shared by every run below the output root, e.g. API receipts."""
        return state_dir(self.history_root / ".state", name)

    def output_path(self, request, filename):
        return prediction_path(self.work_dir, request, filename)

    def record_prediction(self, request, result):
        from ._engine.predictions import record_prediction

        return record_prediction(self, request, result)

    def report_progress(
        self,
        completed: int,
        total: int | None = None,
        *,
        description: str = "",
        source: str = "default",
        unit: str = "items",
    ) -> None:
        """Report absolute stage counts. Sources partition one workload (e.g. shards)."""
        if self._progress_reporter is not None:
            self._progress_reporter.update(
                completed, total, description=description, source=source, unit=unit
            )

    def command(
        self,
        arguments: list[str] | tuple[str, ...],
        *,
        runtime: str = "core",
        name: str = "adapter",
        cwd: str | Path | None = None,
        environment: Mapping[str, str] | None = None,
        python: bool = False,
        timeout_seconds: float | None = None,
        inactivity_timeout_seconds: float | None = None,
        progress_startup_timeout_seconds: float | None = None,
    ) -> CommandResult:
        """Run an official CLI in a prepared runtime from an Adapter method."""

        if self._active_executors is None:
            raise RuntimeError("commands may only run during an evaluation")
        try:
            executor = self._active_executors[runtime]
        except KeyError as error:
            raise KeyError(
                f"unknown runtime {runtime!r}; available: "
                + ", ".join(sorted(self._active_executors))
            ) from error
        command = ["python", *arguments] if python else list(arguments)
        if "worldaakit._engine.worker" in arguments:
            environment = worker_environment(
                self, runtime, "worldaakit._engine.worker:main", environment
            )
        return executor.run(
            command,
            cwd=cwd,
            log_dir=self.work_dir / "logs",
            name=name,
            environment=environment,
            timeout_seconds=timeout_seconds,
            inactivity_timeout_seconds=inactivity_timeout_seconds,
            progress_startup_timeout_seconds=progress_startup_timeout_seconds,
            on_progress=lambda event: self.report_progress(**event, source=name),
        )

    def start_process(self, arguments, *, runtime="core", name="service", cwd=None, environment=None, python=False):
        """Start a service in a prepared runtime; use the returned context manager."""
        if self._active_executors is None:
            raise RuntimeError("services may only start during an evaluation")
        if runtime not in self._active_executors:
            raise KeyError(f"unknown prepared runtime: {runtime}")
        command = ["python", *arguments] if python else list(arguments)
        if "worldaakit._engine.worker" in arguments:
            environment = worker_environment(
                self, runtime, "worldaakit._engine.worker:main", environment
            )
        return self._active_executors[runtime].start(command, cwd=cwd,
            log_dir=self.work_dir / "logs", name=name, environment=environment)

    def prepare(self, plan: Plan, requirements, *, lock: Path) -> dict[str, RuntimeExecutor]:
        """Check and prepare ``requirements``, record the setup report, and return executors."""
        manager = SetupManager(requirements)
        report = manager.inspect(replace(
            plan, requirements=tuple(requirements),
            runtimes={key: replace(value, requirement=None) for key, value in plan.runtimes.items()},
        ), prepare=True)
        manager.write_lock(report, lock)
        manager.write_lock(report, self.history_root / ".setup" / stable_hash(requirements) / "setup.lock.json")
        if not report.ready:
            raise RuntimeError(
                "; ".join(f"{', '.join(item.requirement_ids)}: {item.message}"
                          for item in report.actions if item.status != "ready")
                + f"; setup report: {lock}"
            )
        return runtime_executors(plan, requirements)


def runtime_executors(plan: Plan, requirements) -> dict[str, RuntimeExecutor]:
    executors = {
        name: RuntimeExecutor(runtime) for name, runtime in plan.runtimes.items()
    }
    for item_id, value in requirements.items():
        requirement = Requirement.from_value(item_id, value)
        if requirement.kind not in {"core", "conda", "venv"}:
            continue
        runtime = RuntimeSpec(
            id=item_id,
            kind=requirement.kind,
            options=requirement.options,
            requirement=item_id,
        )
        if item_id in executors:
            existing = executors[item_id].runtime
            if existing != RuntimeSpec():
                if (existing.kind, existing.options) != (runtime.kind, runtime.options):
                    raise ValueError(f"runtime {item_id!r} is defined twice")
                continue
        executors[item_id] = RuntimeExecutor(runtime)
    return executors


class EvaluationRunner(LocalContext):
    """Resolve two adapter classes and execute one model × benchmark evaluation.

    ``stop_after`` ends the plan at a stage (``"predict"`` for generation benchmarks);
    the run directory then holds self-contained cases and predictions. ``predictions_from``
    adds a directory of earlier runs as a cache root and reuses, never executes, every
    stage that calls the model, so scoring needs neither the model nor its environment.
    """

    def __init__(
        self,
        *,
        model: str,
        benchmark: str,
        output_dir: str | Path = "outputs",
        endpoint: str | None = None,
        protocol: str | None = None,
        display_name: str | None = None,
        model_options: Mapping[str, Any] | None = None,
        benchmark_options: Mapping[str, Any] | None = None,
        parameters: Mapping[str, Any] | None = None,
        registry: Registry | None = None,
        reuse_results: bool = True,
        history_root: str | Path | None = None,
        record_dir: str | Path | None = None,
        submission_policy: Any | None = None,
        stop_after: str | None = None,
        predictions_from: str | Path | None = None,
    ):
        self.registry = registry or default_registry()
        self.model_type = self.registry.model(model)
        benchmark_type = self.registry.benchmark(benchmark)
        model_key, bench_key = model.strip().lower(), benchmark.strip().lower()
        self.model_options = {**self.model_type.alias_options.get(model_key, {}), **(model_options or {})}
        self.benchmark_options = {**benchmark_type.alias_options.get(bench_key, {}), **(benchmark_options or {})}
        self.parameters = dict(parameters or {})
        self._reject_secrets(self.model_options, self.parameters, self.benchmark_options)
        self.model_spec = self.model_type.spec()
        self.benchmark_spec = benchmark_type.spec_for_options(self.benchmark_options)
        self.display_name = display_name
        endpoint = getattr(self.model_type, "endpoint_aliases", {}).get(endpoint, endpoint)
        self.endpoint_id = endpoint
        aliases = {value for value in (self.model_type.aliases.get(model_key), benchmark_type.aliases.get(bench_key),
                                       protocol) if value}
        if len(aliases) > 1:
            raise ValueError(f"conflicting protocol selections: {sorted(aliases)}")
        self.protocol = next(iter(aliases), None)
        self.match = Planner().plan(self.model_spec, self.benchmark_spec, protocol=self.protocol,
                                    endpoint=endpoint, parameters=self.parameters)
        if self.match.binding:
            self.protocol = self.match.binding.protocol
            self.model_type = self.model_type.implementation_for(self.protocol)
            benchmark_type = benchmark_type.implementation_for(self.protocol)
            self.benchmark_spec = self.benchmark_spec.for_protocol(self.protocol)
        self.predictions_from = (
            Path(predictions_from).expanduser().resolve() if predictions_from is not None else None
        )
        if self.predictions_from is not None and not self.predictions_from.is_dir():
            raise FileNotFoundError(f"predictions_from is not a directory: {self.predictions_from}")
        # A model served by `worldaakit serve` keeps its contract and cache identity.
        implementation = self.model_type
        if self.model_options.get("endpoint_url"):
            from .api.remote import RemoteModel

            implementation = RemoteModel.of(self.model_type)
        # Scoring recorded predictions never constructs, prepares or starts the model.
        self.model: ModelAdapter | None = (
            None if self.predictions_from else implementation(self.model_options)
        )
        self.benchmark: BenchmarkAdapter = benchmark_type(self.benchmark_options)
        self.benchmark.bound_protocol = self.protocol
        if self.model:
            self.model.bound_protocol = self.protocol
        self.stop_after = stop_after
        identity = {
            "model": self.model_spec.to_dict(),
            "benchmark": self.benchmark_spec.to_dict(),
            "model_options": self.model_options,
            "benchmark_options": self.benchmark_options,
            "parameters": self.parameters,
            "endpoint": endpoint,
            "protocol": self.protocol,
            "display_name": self.display_name,
        }
        self.run_id = (
            slugify(f"{self.model_spec.id}--{self.benchmark_spec.id}", 96)
            + "-"
            + stable_hash(identity)[:10]
        )
        self.output_dir = Path(output_dir).expanduser().resolve()
        history_root = Path(history_root or self.output_dir).resolve()
        LocalContext.__init__(self, history_root / ".setup" / self.run_id,
                              history_root=history_root, reuse_results=reuse_results)
        self.record_dir = Path(record_dir) if record_dir else None
        self.submission_policy = submission_policy
        self.config_fingerprint = stable_hash(identity)
        self.setup_lock = self.run_dir / "setup.lock.json"
        self.maintenance_dir = self.run_dir

    @staticmethod
    def _reject_secrets(*values: Any) -> None:
        found: set[str] = set()

        def walk(item: Any) -> None:
            if isinstance(item, Mapping):
                for key, value in item.items():
                    normalized = str(key).strip().lower()
                    if normalized in _SECRET_KEYS:
                        found.add(normalized)
                    walk(value)
            elif isinstance(item, (list, tuple)):
                for element in item:
                    walk(element)

        for value in values:
            walk(value)
        if found:
            raise ValueError(
                "pass secrets through environment variables, not run options: "
                + ", ".join(sorted(found))
            )

    def _handlers(self) -> dict[str, Any]:
        return builtin_handlers()

    def _reuse_only(self, plan: Plan) -> frozenset[str]:
        """Stages that call the model; with ``predictions_from`` they are only ever reused."""
        if self.predictions_from is None:
            return frozenset()
        handlers = self._handlers()
        stages = [stage for stage in plan.stages
                  if getattr(handlers.get(stage.uses), "uses_model", False)]
        if not stages:
            raise ValueError(f"{self.benchmark_spec.id}: plan {plan.id} has no prediction stage to reuse")
        for stage in stages:
            if not stage.cache.enabled:
                raise ValueError(f"stage {stage.id} disables caching, so its results cannot be reused")
        return frozenset(stage.id for stage in stages)

    def _requirements(self, stages, reuse_only=frozenset()) -> dict[str, Requirement | Mapping[str, Any]]:
        """What the executed stages need: cases check their own data, prediction needs the
        model, scoring needs the benchmark, and any other stage needs both."""
        result: dict[str, Requirement | Mapping[str, Any]] = {}
        owners = []
        for stage in stages:
            if stage.id in reuse_only:
                continue
            if stage.uses == "benchmark.cases":
                if self.predictions_from is None:
                    try:
                        checks = self.benchmark.case_requirements()
                    except (KeyError, OSError, ValueError) as error:
                        checks = {"blocked_reason": f"{self.benchmark.id}: cannot resolve case inputs: {error}"}
                    if checks:
                        result[f"cases-{self.benchmark.id}"] = {"kind": "core", **checks}
                continue
            if stage.uses == "model.predict":
                selected = (self.model,)
            elif stage.uses == "benchmark.evaluate":
                selected = (self.benchmark, *self.benchmark.evaluation_resources())
            else:
                selected = (self.model, self.benchmark)
            owners.extend(owner for owner in selected if owner is not None and owner not in owners)
        for owner in owners:
            for values in (owner.requirements_for_run(), execution_requirements(owner)):
                for item_id, value in values.items():
                    if item_id in result and stable_hash(result[item_id]) != stable_hash(value):
                        raise ValueError(
                            f"requirement {item_id!r} differs between adapters; "
                            f"conflict found while loading {owner.id}"
                        )
                    result[item_id] = value
        return result

    def plan(
        self, *, write: bool = True, inspect_readiness: bool = True
    ) -> PlanDecision:
        decision = self.match
        if decision.binding and decision.plan:
            plan = decision.plan
            if self.benchmark.interactive():
                plan = replace(plan, stages=tuple(
                    replace(stage, uses="benchmark.rollout") if stage.uses == "model.predict"
                    else stage for stage in plan.stages
                ))
            if self.stop_after is not None:
                plan = _until(plan, self.stop_after)
            reuse_only = self._reuse_only(plan)
            runtimes = dict(plan.runtimes)
            evaluates = any(s.uses == "benchmark.evaluate" for s in plan.stages)
            try:
                scoring = self.benchmark.evaluation_resources() if evaluates else ()
            except (TypeError, ValueError) as error:
                decision = PlanDecision("blocked", (str(error),), binding=decision.binding)
                if write:
                    write_json(self.run_dir / "plan.json", decision.to_dict())
                return decision
            for adapter in (self.model, self.benchmark, *scoring):
                if adapter is None:
                    continue
                for name, runtime in execution_runtimes(adapter).items():
                    if name in runtimes and runtimes[name] not in (RuntimeSpec(), runtime):
                        raise ValueError(f"runtime {name!r} is defined twice")
                    runtimes[name] = runtime
            run_requirements = self._requirements(plan.stages, reuse_only)
            plan = replace(
                plan,
                runtimes=runtimes,
                requirements=tuple(run_requirements),
                metadata={
                    **dict(plan.metadata),
                    "model": self.model_spec.id,
                    "benchmark": self.benchmark_spec.id,
                    "binding": decision.binding.to_dict(),
                    **(self.benchmark.evaluation_metadata() if evaluates else {}),
                },
            )
            readiness = (
                SetupManager(run_requirements).inspect(plan)
                if inspect_readiness
                else None
            )
            blocked = [
                action.message
                for action in (readiness.actions if readiness else ())
                if action.status == "blocked"
            ]
            missing = [
                action.message
                for action in (readiness.actions if readiness else ())
                if action.status == "needs_setup"
            ]
            status = "blocked" if blocked else "needs_setup" if missing else "runnable"
            decision = replace(
                decision,
                status=status,
                reasons=tuple(blocked or missing),
                plan=plan,
            )
        if write:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.run_dir / "plan.json", decision.to_dict())
        return decision

    def _planned_requirements(self, plan: Plan):
        return self._requirements(plan.stages, self._reuse_only(plan))

    def setup(self) -> Mapping[str, Any]:
        self.run_dir = self.maintenance_dir
        decision = self.plan()
        if decision.status in {"not_applicable", "blocked"} or not decision.plan:
            return {"ready": False, "planning": decision.to_dict()}
        manager = SetupManager(self._planned_requirements(decision.plan))
        report = manager.inspect(decision.plan, prepare=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.run_dir / "setup.json", report.to_dict())
        if report.ready:
            manager.write_lock(report, self.setup_lock)
        return {
            "ready": report.ready,
            "planning": decision.to_dict(),
            "setup": report.to_dict(),
        }

    def doctor(self) -> Mapping[str, Any]:
        self.run_dir = self.maintenance_dir
        decision = self.plan()
        if not decision.plan:
            value = {"ok": False, "planning": decision.to_dict()}
        else:
            manager = SetupManager(self._planned_requirements(decision.plan))
            report = manager.inspect(decision.plan)
            lock = "missing"
            try:
                manager.validate_lock(decision.plan, self.setup_lock)
                lock = "valid"
            except (FileNotFoundError, RuntimeError):
                pass
            value = {
                "ok": decision.status not in {"not_applicable", "blocked"}
                and report.ready,
                "planning": decision.to_dict(),
                "setup": report.to_dict(),
                "lock": lock,
            }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.run_dir / "doctor.json", value)
        return value

    @staticmethod
    def _rows(results: Mapping[str, Any], type_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for result in results.values():
            for value in result.outputs.values():
                artifacts = value if isinstance(value, tuple) else (value,)
                for artifact in artifacts:
                    if artifact.type_id == type_id and isinstance(artifact.data, list):
                        rows.extend(dict(item) for item in artifact.data)
        return rows

    @staticmethod
    def _evaluation_result(results: Mapping[str, Any]) -> EvaluationResult | None:
        for result in reversed(tuple(results.values())):
            for value in result.outputs.values():
                artifacts = value if isinstance(value, tuple) else (value,)
                for artifact in artifacts:
                    if artifact.type_id == "core.metrics" and isinstance(
                        artifact.data, Mapping
                    ):
                        return EvaluationResult.from_value(artifact.data)
        return None

    @staticmethod
    def _metrics(results: Mapping[str, Any]) -> dict[str, float]:
        result = EvaluationRunner._evaluation_result(results)
        return dict(result.metrics) if result is not None else {}

    def run(self) -> Mapping[str, Any]:
        self.run_dir = self.record_dir or dated_directory(
            self.output_dir, f"{self.display_name or self.model_spec.id}--{self.benchmark_spec.id}"
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = self.run_dir.name
        progress(self.run_id, "preparing run and matching config...")
        decision = self.plan(inspect_readiness=False)
        if (
            decision.status in {"not_applicable", "blocked"}
            or not decision.plan
            or not decision.binding
        ):
            raise RuntimeError(
                f"evaluation is {decision.status}: " + "; ".join(decision.reasons)
            )
        reuse_only = self._reuse_only(decision.plan)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        artifact_store = ArtifactStore(self.run_dir / "artifacts")
        evidence = EvidenceStore(self.run_dir / "evidence", self.run_id)
        endpoint = self.model_spec.endpoint(decision.binding.endpoint)
        executors = runtime_executors(
            decision.plan, self._requirements(decision.plan.stages, reuse_only)
        )
        provenance = {
            "run_id": self.run_id,
            "created_at": datetime.now().astimezone().isoformat(),
            "config_fingerprint": self.config_fingerprint,
            "display_name": self.display_name or self.model_spec.id,
            "protocol": self.protocol,
            "cache_policy": "experiment-results-v2",
            "model": self.model_spec.to_dict(),
            "benchmark": self.benchmark_spec.to_dict(),
            "model_options": self.model_options,
            "benchmark_options": self.benchmark_options,
            "parameters": self.parameters,
            "plan": decision.plan.to_dict(),
            "sources": {
                "model": self.registry.source("model", self.model_spec.id),
                "benchmark": self.registry.source("benchmark", self.benchmark_spec.id),
            },
            **({"stop_after": self.stop_after} if self.stop_after else {}),
            **({"predictions_from": str(self.predictions_from)} if self.predictions_from else {}),
        }
        scopes = stage_contexts(self, provenance)
        provenance["cache_contexts"] = scopes
        write_json(self.run_dir / "evidence" / "provenance.json", provenance)
        services = {
            "run": self,
            "model": self.model,
            "model_type": self.model_type,
            "model_options": self.model_options,
            "benchmark": self.benchmark,
            "endpoint": endpoint,
            "binding": decision.binding,
            "parameters": self.parameters,
            "artifact_store": artifact_store,
            "runtime_executors": executors,
        }
        progress(self.run_id, "scanning historical stage records...")
        replay_sources = ({name: self.predictions_from for name in {"cases", *reuse_only}}
                          if self.predictions_from else {})
        context = ExecutionContext(
            plan=decision.plan,
            run_dir=self.run_dir,
            handlers=self._handlers(),
            services=services,
            evidence=evidence,
            fingerprint=stable_hash(provenance),
            stage_fingerprints=scopes,
            history=StageHistory(self.history_root, self.run_dir, provenance=provenance, case_files=lambda: case_file_digests(self.benchmark),
                                 replay_sources=replay_sources),
            resume=self.reuse_results,
            reuse_only=reuse_only,
        )
        self._active_executors = executors
        started = False
        prepared = set()

        def start_model():
            nonlocal started
            if started or self.model is None:
                return
            if execution_spec(self.model, "predict") is not None:
                return
            progress("predict", "starting model runtime...")
            try:
                self.model.start(self)
            except Exception:
                self.model.close()
                raise
            started = True

        services["start_model"] = start_model
        has_prediction = any(
            stage.uses in {"model.predict", "benchmark.rollout"} for stage in decision.plan.stages
        )

        def before_stage(stage):
            # Prepare only what this stage uses, so scoring never needs the model.
            todo = {
                key: value
                for key, value in self._requirements((stage,), reuse_only).items()
                if key not in prepared
            }
            if todo:
                progress(stage.id, "checking and preparing runtime environment...")
                self.prepare(decision.plan, todo, lock=self.run_dir / "evidence" / "setup" / f"{stage.id}.json")
                prepared.update(todo)
            if not has_prediction:
                start_model()

        context.before_stage = before_stage
        with _termination_guard(self.run_dir), managed_runtimes(executors.values()):
            try:
                results = ExecutionEngine(context).run()
            finally:
                try:
                    if started:
                        self.model.close()
                finally:
                    self._active_executors = None
        cases = tuple(
            Case.from_dict(item) for item in self._rows(results, "core.cases")
        )
        predictions = tuple(
            ArtifactBundle.from_dict(item)
            for item in self._rows(results, "core.bundles")
        )
        if cases:
            artifact_store.write_cases(cases)
        if predictions:
            artifact_store.write_predictions(predictions)
        evaluation = self._evaluation_result(results)
        if evaluation is not None:
            evaluation = self.benchmark.finalize_result(evaluation)
            write_json(self.run_dir / "result.json", evaluation.to_dict())
        scorecard = {
            "run_id": self.run_id,
            "success": bool(results)
            and all(item.successful for item in results.values()),
            "model": self.model_spec.id,
            "display_name": self.display_name or self.model_spec.id,
            "protocol": self.protocol,
            "benchmark": self.benchmark_spec.id,
            "endpoint": endpoint.id,
            **({"stopped_after": self.stop_after} if self.stop_after else {}),
            "cases": len(cases),
            "predictions": len(predictions),
            "metrics": dict(evaluation.metrics) if evaluation is not None else {},
            "stages": {name: result.to_dict() for name, result in results.items()},
        }
        write_json(self.run_dir / "scorecard.json", scorecard)
        write_json(
            self.run_dir / "evidence" / "cache-index.json",
            {
                name: {
                    "fingerprint": result.fingerprint,
                    "path": str(evidence.stage_path(name)),
                }
                for name, result in results.items()
                if result.status in {"completed", "cached"}
            },
        )
        progress(
            self.run_id,
            f"run {'completed' if scorecard['success'] else 'failed'}; "
            f"cache hits {sum(r.status == 'cached' for r in results.values())}/{len(results)} stages",
        )
        if scorecard["success"] and scorecard["metrics"]:
            progress(
                self.run_id,
                "score: "
                + " | ".join(
                    f"{name}={value:.6g}"
                    for name, value in scorecard["metrics"].items()
                ),
            )
        return scorecard


__all__ = ["EvaluationRunner", "ScoringSession"]

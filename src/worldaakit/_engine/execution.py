from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

from ..contracts import (
    ArtifactBundle,
    ArtifactValue,
    Plan,
    Stage,
    artifact_value_from_dict,
    artifact_value_to_dict,
    validate_artifacts,
)
from .progress import progress, stage_progress
from ..io import stable_hash
from .stores import EvidenceEvent, EvidenceStore
from .runtime import RuntimeCancelled

SUCCESSFUL_STATUSES = {"completed", "cached", "skipped"}


@dataclass(frozen=True)
class StagePayload:
    outputs: Mapping[str, ArtifactValue] = field(default_factory=dict)
    data: Mapping[str, Any] = field(default_factory=dict)
    files: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageResult:
    stage_id: str
    uses: str
    runtime: str
    status: str
    fingerprint: str
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    outputs: Mapping[str, ArtifactValue] = field(default_factory=dict)
    data: Mapping[str, Any] = field(default_factory=dict)
    files: tuple[str, ...] = ()
    error: str | None = None
    attempts: int = 0
    cache: Mapping[str, Any] = field(default_factory=dict)

    @property
    def successful(self) -> bool:
        return self.status in SUCCESSFUL_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "uses": self.uses,
            "runtime": self.runtime,
            "status": self.status,
            "fingerprint": self.fingerprint,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "outputs": {
                name: artifact_value_to_dict(value)
                for name, value in self.outputs.items()
            },
            "data": dict(self.data),
            "files": list(self.files),
            "error": self.error,
            "attempts": self.attempts,
            "cache": dict(self.cache),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageResult":
        return cls(
            stage_id=str(value["stage_id"]),
            uses=str(value["uses"]),
            runtime=str(value.get("runtime", "core")),
            status=str(value["status"]),
            fingerprint=str(value["fingerprint"]),
            started_at=value.get("started_at"),
            finished_at=value.get("finished_at"),
            duration_seconds=value.get("duration_seconds"),
            outputs={
                str(name): artifact_value_from_dict(item)
                for name, item in dict(value.get("outputs", {})).items()
            },
            data=dict(value.get("data", {})),
            files=tuple(str(item) for item in value.get("files", ())),
            error=value.get("error"),
            attempts=int(value.get("attempts", 0)),
            cache=dict(value.get("cache", {})),
        )


@dataclass
class ExecutionContext:
    plan: Plan
    run_dir: Path
    handlers: Mapping[str, Any]
    validators: Mapping[str, Any] = field(default_factory=dict)
    services: Mapping[str, Any] = field(default_factory=dict)
    evidence: EvidenceStore | None = None
    fingerprint: str = ""
    resume: bool = True
    fail_fast: bool = False
    stage_fingerprints: Mapping[str, Any] = field(default_factory=dict)
    history: Any = None
    before_stage: Any = None
    after_stage: Any = None  # called with the stage after it ran, whatever the outcome
    # Stages that may only be reused from history, never executed in this run.
    reuse_only: frozenset[str] = frozenset()
    # Computed fingerprint of each stage of this run, for resuming its samples.
    fingerprints: dict[str, str] = field(default_factory=dict)
    # Set on a rollout lane: the run's parameters and the model endpoint bound to it.
    parameters: Mapping[str, Any] = field(default_factory=dict)
    endpoint: Any = None

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir).expanduser().resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)


class ExecutionEngine:
    """Run every evaluation shape through the same typed stage DAG."""

    def __init__(self, context: ExecutionContext):
        self.context = context

    def _fingerprint(
        self, stage: Stage, dependencies: Mapping[str, StageResult]
    ) -> str:
        """The stage definition, its declared identity and the content of its inputs.

        Upstream stages count by what they produced, not how: a scorer-only version bump
        that leaves the cases unchanged does not regenerate predictions."""
        return stable_hash(
            {
                "stage": stage.to_dict(),
                "context": self.context.stage_fingerprints.get(
                    stage.id,
                    self.context.stage_fingerprints.get(
                        "default", self.context.fingerprint
                    ),
                ),
                "dependency_outputs": self._dependency_outputs(dependencies),
            }
        )

    @staticmethod
    def _dependency_outputs(dependencies):
        from .cache import semantic_outputs

        return {
            name: semantic_outputs(
                {
                    key: artifact_value_to_dict(value)
                    for key, value in result.outputs.items()
                }
            )
            for name, result in dependencies.items()
            if result.successful
        }

    @staticmethod
    def _uri_exists(uri: str) -> bool:
        parsed = urlparse(uri)
        if parsed.scheme in {"http", "https", "s3", "gs"}:
            return True
        if parsed.scheme == "file":
            return Path(unquote(parsed.path)).exists()
        if parsed.scheme and len(parsed.scheme) > 1:
            return True
        return Path(uri).exists()

    @classmethod
    def _artifacts_exist(cls, result: StageResult) -> bool:
        if not all(Path(path).exists() for path in result.files):
            return False
        for value in result.outputs.values():
            artifacts = value if isinstance(value, tuple) else (value,)
            if any(item.uri and not cls._uri_exists(item.uri) for item in artifacts):
                return False
        return True

    def _cached(
        self, stage: Stage, fingerprint: str, dependencies=None
    ) -> StageResult | None:
        if not self.context.evidence:
            return None
        if stage.id not in self.context.reuse_only and (
            not self.context.resume or not stage.cache.enabled
        ):
            return None
        if self.context.history:
            if stage.id in self.context.history.replay_records and stage.id not in self.context.reuse_only:
                # No complete archive matched. Rebuild cases (e.g. a new scorer version)
                # before looking for an archived prediction with identical inputs.
                return None
            return self._from_history(stage, fingerprint, dependencies or {})
        snapshot = self.context.evidence.read_stage(stage.id)
        if not snapshot:
            return None
        try:
            previous = StageResult.from_dict(snapshot)
        except (KeyError, TypeError, ValueError):
            return None
        if (
            previous.fingerprint != fingerprint
            or not previous.successful
            or not self._artifacts_exist(previous)
        ):
            return None
        return StageResult(
            stage_id=previous.stage_id,
            uses=previous.uses,
            runtime=previous.runtime,
            status="cached",
            fingerprint=previous.fingerprint,
            started_at=previous.started_at,
            finished_at=datetime.now(timezone.utc).isoformat(),
            duration_seconds=0.0,
            outputs=previous.outputs,
            data=previous.data,
            files=previous.files,
            attempts=previous.attempts,
        )

    def _from_history(self, stage, fingerprint, dependencies, *, source_run=None):
        def validate(outputs):
            validate_artifacts(outputs, stage.outputs, owner=f"cached stage[{stage.id}]")
            self._validate_outputs(outputs)

        return self.context.history.find(stage, fingerprint, validate, dependencies, source_run=source_run)

    def _archived_stages(self, stages):
        """Replay a complete cases/prediction chain from one run, even when rescoring without cache."""
        history = self.context.history
        if not self.context.reuse_only or history is None or not history.replay_records:
            return {}
        archived = [stage for stage in stages if stage.id in history.replay_records]
        prediction = archived[-1]
        for source in history.replay_runs(prediction, self.context.stage_fingerprints.get(prediction.id)):
            matched = {}
            for stage in archived:
                if not all(name in matched for name in stage.dependencies):
                    break
                parents = {name: matched[name] for name in stage.dependencies}
                result = self._from_history(stage, self._fingerprint(stage, parents), parents, source_run=source)
                if result is None:
                    break
                matched[stage.id] = result
            else:
                return matched
        return {}

    def _resolve_inputs(
        self, stage: Stage, results: Mapping[str, StageResult]
    ) -> dict[str, ArtifactValue]:
        resolved: dict[str, ArtifactValue] = {}
        for name, binding in stage.inputs.items():
            value = results[binding.source].outputs.get(str(binding.output))
            if value is None:
                if binding.optional:
                    continue
                raise ValueError(
                    f"stage {stage.id} is missing input {name} from {binding.source}"
                )
            if binding.port:
                binding.port.validate(value, name=f"stage[{stage.id}].inputs.{name}")
            resolved[name] = value
        return resolved

    def _invoke(
        self,
        stage: Stage,
        inputs: Mapping[str, ArtifactValue],
        dependencies: Mapping[str, StageResult],
    ) -> StagePayload:
        if self.context.before_stage:
            self.context.before_stage(stage)
        try:
            handler = self.context.handlers[stage.uses]
        except KeyError as error:
            raise KeyError(f"unknown stage handler {stage.uses!r}") from error
        if isinstance(handler, type):
            handler = handler()
        try:
            value = (
                handler.run(stage, inputs, dependencies, self.context)
                if hasattr(handler, "run")
                else handler(stage, inputs, dependencies, self.context)
            )
        finally:
            if self.context.after_stage:
                self.context.after_stage(stage)
        if isinstance(value, StagePayload):
            return value
        if isinstance(value, Mapping):
            return StagePayload(outputs=dict(value))
        raise TypeError("stage handlers must return StagePayload or an output mapping")

    def _validate_outputs(self, outputs: Mapping[str, ArtifactValue]) -> None:
        for value in outputs.values():
            artifacts = value if isinstance(value, tuple) else (value,)
            for artifact in artifacts:
                if artifact.type_id == "core.bundles" and artifact.data is not None:
                    for row in artifact.data:
                        self._validate_outputs(ArtifactBundle.from_dict(row).outputs)
                elif artifact.type_id == "robot.rollout_bundle" and artifact.data is not None:
                    self._validate_outputs(ArtifactBundle.from_dict(artifact.data).outputs)
                elif artifact.type_id == "core.episode_trace" and artifact.data is not None:
                    for turn in artifact.data:  # inputs are recorded by digest only
                        self._validate_outputs({name: artifact_value_from_dict(value)
                                                for name, value in turn.get("outputs", {}).items()})
                validator = self.context.validators.get(artifact.type_id)
                if validator is None:
                    continue
                if isinstance(validator, type):
                    validator = validator()
                result = (
                    validator.validate(artifact, self.context)
                    if hasattr(validator, "validate")
                    else validator(artifact, self.context)
                )
                if result is False:
                    raise ValueError(f"artifact validator rejected {artifact.type_id}")

    def _report(self, result: StageResult) -> None:
        if result.status == "cached":
            message = (
                f"cache hit, reused from: {result.cache.get('source_run', 'current run')}"
            )
        elif result.status == "completed":
            message = f"completed in {result.duration_seconds:.1f}s"
        else:
            message = f"{result.status}: {(result.error or '')[:200]}"
        progress(result.stage_id, message)

    def _persist(self, result: StageResult) -> None:
        if not self.context.evidence:
            self._report(result)
            return
        from .cache import seal_artifacts

        # The run directory lets a moved copy of this run be reused (history.relocate).
        snapshot = {**result.to_dict(), "run_dir": str(self.context.run_dir)}
        if result.status in {"completed", "cached"}:
            seal_artifacts(snapshot["outputs"])
        self.context.evidence.write_stage(result.stage_id, snapshot)
        self.context.evidence.append(
            EvidenceEvent(
                event="stage_finished",
                run_id=self.context.evidence.run_id,
                stage_id=result.stage_id,
                status=result.status,
                data={
                    "uses": result.uses,
                    "duration_seconds": result.duration_seconds,
                    "attempts": result.attempts,
                    "error": result.error,
                    "cache": dict(result.cache),
                },
            )
        )

        self._report(result)

    def run(self) -> dict[str, StageResult]:
        results: dict[str, StageResult] = {}
        stages = self.context.plan.ordered_stages()
        archive = self._archived_stages(stages)
        for stage in stages:
            dependencies = {name: results[name] for name in stage.dependencies}
            fingerprint = self._fingerprint(stage, dependencies)
            self.context.fingerprints[stage.id] = fingerprint
            failed = [
                name for name, result in dependencies.items() if not result.successful
            ]
            if failed:
                result = StageResult(
                    stage_id=stage.id,
                    uses=stage.uses,
                    runtime=stage.runtime,
                    status="blocked",
                    fingerprint=fingerprint,
                    finished_at=datetime.now(timezone.utc).isoformat(),
                    error="blocked by: " + ", ".join(failed),
                )
                self._persist(result)
                results[stage.id] = result
                continue
            if self.context.resume and stage.cache.enabled:
                progress(stage.id, "checking cache and verifying artifacts...")
            cached = archive.pop(stage.id, None) or self._cached(stage, fingerprint, dependencies)
            if cached:
                self._persist(cached)
                results[stage.id] = cached
                continue

            if stage.id in self.context.reuse_only:
                reason = self.context.history.reason if self.context.history else "no history"
                result = StageResult(
                    stage_id=stage.id,
                    uses=stage.uses,
                    runtime=stage.runtime,
                    status="failed",
                    fingerprint=fingerprint,
                    finished_at=datetime.now(timezone.utc).isoformat(),
                    error=f"no recorded result matches this stage ({reason}); it is reused, never executed here",
                    cache={"candidates": self.context.history.rejections[:20]
                           if self.context.history else []},
                )
                self._persist(result)
                results[stage.id] = result
                continue

            if self.context.history:
                detail = {
                    "reason": self.context.history.reason,
                    "candidates": self.context.history.rejections[:20],
                }
                progress(
                    stage.id,
                    f"cache miss: {detail['reason']}"
                    if self.context.resume
                    else "cache disabled",
                )
                if self.context.evidence:
                    self.context.evidence.append(
                        EvidenceEvent(
                            event="cache_miss",
                            run_id=self.context.evidence.run_id,
                            stage_id=stage.id,
                            status="pending",
                            data=detail,
                        )
                    )

            progress(stage.id, f"started; logs: {self.context.run_dir / 'logs'}")
            started_at = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            if self.context.evidence:
                self.context.evidence.append(
                    EvidenceEvent(
                        event="stage_started",
                        run_id=self.context.evidence.run_id,
                        stage_id=stage.id,
                        status="running",
                        data={"uses": stage.uses, "fingerprint": fingerprint},
                    )
                )
            payload = StagePayload()
            error: str | None = None
            attempts = 0
            cancelled = False
            for attempt in range(1, stage.retry.attempts + 1):
                attempts = attempt
                try:
                    inputs = self._resolve_inputs(stage, results)
                    with stage_progress(stage, self.context):
                        payload = self._invoke(stage, inputs, dependencies)
                    store = self.context.services.get("artifact_store")
                    if store and payload.outputs:
                        bundle = store.ingest_bundle(
                            ArtifactBundle(stage.id, outputs=payload.outputs)
                        )
                        payload = StagePayload(
                            bundle.outputs, payload.data, payload.files
                        )
                    validate_artifacts(
                        payload.outputs,
                        stage.outputs,
                        owner=f"stage[{stage.id}].outputs",
                    )
                    self._validate_outputs(payload.outputs)
                    error = None
                    break
                except (KeyboardInterrupt, SystemExit) as exception:
                    self._persist(StageResult(stage.id, stage.uses, stage.runtime, "cancelled", fingerprint,
                        started_at=started_at, finished_at=datetime.now(timezone.utc).isoformat(),
                        duration_seconds=time.monotonic() - started, attempts=attempts,
                        error=f"{type(exception).__name__}: {exception}"))
                    raise
                except RuntimeCancelled as exception:
                    error = f"{type(exception).__name__}: {exception}"
                    cancelled = True
                    break
                except Exception as exception:
                    error = f"{type(exception).__name__}: {exception}"
                    retryable = (
                        not stage.retry.on or type(exception).__name__ in stage.retry.on
                    )
                    if attempt >= stage.retry.attempts or not retryable:
                        break
                    if stage.retry.backoff_seconds:
                        time.sleep(stage.retry.backoff_seconds * attempt)
            status = (
                "cancelled"
                if cancelled
                else "completed"
                if error is None
                else "skipped"
                if stage.optional
                else "failed"
            )
            result = StageResult(
                stage_id=stage.id,
                uses=stage.uses,
                runtime=stage.runtime,
                status=status,
                fingerprint=fingerprint,
                started_at=started_at,
                finished_at=datetime.now(timezone.utc).isoformat(),
                duration_seconds=time.monotonic() - started,
                outputs=payload.outputs,
                data=payload.data,
                files=payload.files,
                error=error,
                attempts=attempts,
                cache={
                    "reason": self.context.history.reason
                    if self.context.history and self.context.resume
                    else "cache disabled",
                    "candidates": self.context.history.rejections[:20]
                    if self.context.history
                    else [],
                },
            )
            self._persist(result)
            results[stage.id] = result
            if status == "failed" and self.context.fail_fast:
                break
        return results


__all__ = ["ExecutionContext", "ExecutionEngine", "StagePayload", "StageResult"]

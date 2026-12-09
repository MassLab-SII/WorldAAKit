from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

from .artifacts import Port, parse_ports


@dataclass(frozen=True)
class Retry:
    attempts: int = 1
    backoff_seconds: float = 0.0
    on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.attempts < 1 or self.backoff_seconds < 0:
            raise ValueError("retry attempts must be positive and backoff non-negative")

    @classmethod
    def from_value(cls, value: "Retry | Mapping[str, Any] | None") -> "Retry":
        if isinstance(value, cls):
            return value
        data = dict(value or {})
        if "max_attempts" in data:
            data["attempts"] = data.pop("max_attempts")
        if "retryable_errors" in data:
            data["on"] = data.pop("retryable_errors")
        data["on"] = tuple(str(item) for item in data.get("on", ()))
        return cls(**data)


@dataclass(frozen=True)
class Cache:
    enabled: bool = True
    namespace: str = "default"

    @classmethod
    def from_value(cls, value: "Cache | Mapping[str, Any] | bool | None") -> "Cache":
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            return cls(enabled=value)
        return cls(**dict(value or {}))


@dataclass(frozen=True)
class Resources:
    cpus: float | None = None
    gpus: int = 0
    memory_gb: float | None = None
    timeout_seconds: int | None = None

    def __post_init__(self) -> None:
        if self.cpus is not None and self.cpus <= 0:
            raise ValueError("resources.cpus must be positive")
        if self.gpus < 0:
            raise ValueError("resources.gpus cannot be negative")
        if self.memory_gb is not None and self.memory_gb <= 0:
            raise ValueError("resources.memory_gb must be positive")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("resources.timeout_seconds must be positive")


@dataclass(frozen=True)
class RuntimeSpec:
    id: str = "core"
    kind: str = "core"
    options: Mapping[str, Any] = field(default_factory=dict)
    requirement: str | None = None

    def __post_init__(self) -> None:
        if not self.id.strip() or self.kind not in {
            "core",
            "conda",
            "venv",
        }:
            raise ValueError(f"invalid runtime: {self.id}/{self.kind}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "options": dict(self.options),
            "requirement": self.requirement,
        }

    @classmethod
    def from_value(cls, value: "RuntimeSpec | Mapping[str, Any]", *, id: str) -> "RuntimeSpec":
        if isinstance(value, cls):
            if value.id != id:
                raise ValueError(f"runtime key {id!r} does not match {value.id!r}")
            return value
        return cls(id=id, **dict(value))


@dataclass(frozen=True)
class ExecutionSpec:
    """Optional process execution for an adapter operation.

    Device grouping and the launcher are independent: a replica may use several
    GPUs from one Python process or from a torchrun process group.
    """

    runtime: RuntimeSpec | str = "core"
    launcher: str = "python"
    gpus: Any = None
    gpus_per_replica: int = 1
    shard: bool = False
    environment: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    timeout_seconds: float | None = None
    fail_fast: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, (RuntimeSpec, str)) or not self.runtime:
            raise ValueError("execution runtime must be a RuntimeSpec or requirement ID")
        if self.launcher not in {"python", "torchrun"}:
            raise ValueError("execution launcher must be python or torchrun")
        if type(self.gpus_per_replica) is not int or self.gpus_per_replica < 1:
            raise ValueError("gpus_per_replica must be a positive integer")
        if self.timeout_seconds is not None and (isinstance(self.timeout_seconds, bool)
                or not isinstance(self.timeout_seconds, (int, float))
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError("execution timeout must be positive and finite")

    @property
    def runtime_id(self) -> str:
        return self.runtime.id if isinstance(self.runtime, RuntimeSpec) else self.runtime

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, (RuntimeSpec, str)):
            return cls(runtime=value)
        return cls(**dict(value))


@dataclass(frozen=True)
class Input:
    source: str
    output: str | None = None
    optional: bool = False
    port: Port | None = None

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("Input.source is required")
        if not self.output:
            raise ValueError("stage inputs require a producer output")

    @classmethod
    def from_value(cls, value: "Input | str | Mapping[str, Any]") -> "Input":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            source, separator, output = value.partition(".")
            if not separator:
                raise ValueError("stage inputs use 'stage.output'")
            return cls(source=source, output=output)
        data = dict(value)
        if data.get("port") is not None and not isinstance(data["port"], Port):
            data["port"] = Port.from_dict(data["port"])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output": self.output,
            "optional": self.optional,
            "port": self.port.to_dict() if self.port else None,
        }


@dataclass(frozen=True)
class Stage:
    id: str
    uses: str
    inputs: Mapping[str, Input] = field(default_factory=dict)
    outputs: Mapping[str, Port] = field(default_factory=dict)
    needs: tuple[str, ...] = ()
    runtime: str = "core"
    resources: Resources = field(default_factory=Resources)
    retry: Retry = field(default_factory=Retry)
    cache: Cache = field(default_factory=Cache)
    params: Mapping[str, Any] = field(default_factory=dict)
    optional: bool = False

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.uses.strip():
            raise ValueError("Stage.id and uses are required")
        if self.id in self.needs:
            raise ValueError(f"stage {self.id} cannot depend on itself")
        object.__setattr__(
            self,
            "inputs",
            {str(name): Input.from_value(value) for name, value in self.inputs.items()},
        )
        object.__setattr__(self, "outputs", parse_ports(self.outputs))

    @property
    def dependencies(self) -> tuple[str, ...]:
        bound = {item.source for item in self.inputs.values()}
        return tuple(sorted(set(self.needs) | bound))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "uses": self.uses,
            "inputs": {name: value.to_dict() for name, value in self.inputs.items()},
            "outputs": {name: value.to_dict() for name, value in self.outputs.items()},
            "needs": list(self.needs),
            "runtime": self.runtime,
            "resources": asdict(self.resources),
            "retry": asdict(self.retry),
            "cache": asdict(self.cache),
            "params": dict(self.params),
            "optional": self.optional,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Stage":
        data = dict(value)
        optional = bool(data.pop("optional", False))
        return cls(
            id=str(data.pop("id")),
            uses=str(data.pop("uses")),
            inputs=dict(data.pop("inputs", {})),
            outputs=parse_ports(data.pop("outputs", {})),
            needs=tuple(str(item) for item in data.pop("needs", ())),
            runtime=str(data.pop("runtime", "core")),
            resources=Resources(**dict(data.pop("resources", {}))),
            retry=Retry.from_value(data.pop("retry", None)),
            cache=Cache.from_value(data.pop("cache", None)),
            params={**dict(data.pop("params", {})), **data},
            optional=optional,
        )


@dataclass(frozen=True)
class Plan:
    id: str
    stages: tuple[Stage, ...]
    runtimes: Mapping[str, RuntimeSpec] = field(default_factory=lambda: {"core": RuntimeSpec()})
    requirements: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.stages:
            raise ValueError("Plan.id and stages are required")
        stage_ids = [stage.id for stage in self.stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise ValueError(f"plan {self.id} contains duplicate stage ids")
        object.__setattr__(
            self,
            "runtimes",
            {
                str(name): RuntimeSpec.from_value(value, id=str(name))
                for name, value in self.runtimes.items()
            },
        )
        self._validate()

    def _validate(self) -> None:
        stages = {stage.id: stage for stage in self.stages}
        for stage in self.stages:
            if stage.runtime not in self.runtimes:
                raise ValueError(
                    f"stage {stage.id} references unknown runtime {stage.runtime}"
                )
            missing = sorted(set(stage.dependencies) - set(stages))
            if missing:
                raise ValueError(
                    f"stage {stage.id} has missing dependencies: {missing}"
                )
            for name, binding in stage.inputs.items():
                provider = stages[binding.source].outputs.get(str(binding.output))
                if provider is None:
                    raise ValueError(
                        f"stage {stage.id} input {name} references unknown output "
                        f"{binding.source}.{binding.output}"
                    )
                if binding.port is not None:
                    if (
                        provider.semantic != binding.port.semantic
                        or provider.type_id != binding.port.type_id
                        or provider.many != binding.port.many
                    ):
                        raise ValueError(
                            f"stage {stage.id} input {name} is incompatible with its source"
                        )
        self.ordered_stages()

    def ordered_stages(self) -> tuple[Stage, ...]:
        stages = {stage.id: stage for stage in self.stages}
        pending = set(stages)
        completed: set[str] = set()
        ordered: list[Stage] = []
        while pending:
            ready = sorted(
                stage_id
                for stage_id in pending
                if set(stages[stage_id].dependencies) <= completed
            )
            if not ready:
                raise ValueError(f"plan {self.id} contains a dependency cycle")
            for stage_id in ready:
                pending.remove(stage_id)
                completed.add(stage_id)
                ordered.append(stages[stage_id])
        return tuple(ordered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "stages": [stage.to_dict() for stage in self.stages],
            "runtimes": {
                name: runtime.to_dict() for name, runtime in self.runtimes.items()
            },
            "requirements": list(self.requirements),
            "metadata": dict(self.metadata),
        }


__all__ = [
    "Cache",
    "ExecutionSpec",
    "Input",
    "Plan",
    "Resources",
    "Retry",
    "RuntimeSpec",
    "Stage",
]

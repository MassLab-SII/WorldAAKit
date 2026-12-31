from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from .artifacts import (
    Artifact,
    ArtifactValue,
    artifact_value_from_dict,
    artifact_value_to_dict,
)


def _check_artifacts(values: Mapping[str, ArtifactValue], owner: str) -> None:
    for name, value in values.items():
        if not str(name).strip():
            raise ValueError(f"{owner} artifact names cannot be empty")
        artifacts = value if isinstance(value, tuple) else (value,)
        if not all(isinstance(item, Artifact) for item in artifacts):
            raise TypeError(f"{owner}.{name} must contain Artifact values")


def _artifacts_to_dict(values: Mapping[str, ArtifactValue]) -> dict[str, Any]:
    return {
        str(name): artifact_value_to_dict(value)
        for name, value in sorted(values.items())
    }


def _artifacts_from_dict(values: Mapping[str, Any] | None) -> dict[str, ArtifactValue]:
    return {
        str(name): artifact_value_from_dict(value)
        for name, value in dict(values or {}).items()
    }


@dataclass(frozen=True)
class Case:
    """One evaluation example. Targets never cross the model boundary; ``parameters``
    are the benchmark's suggested generation parameters, overridden by model defaults
    and user values."""

    id: str
    inputs: Mapping[str, ArtifactValue]
    targets: Mapping[str, ArtifactValue] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Case.id is required")
        overlap = sorted(set(self.inputs) & set(self.targets))
        if overlap:
            raise ValueError(
                "case inputs and private targets must use distinct names: "
                + ", ".join(overlap)
            )
        _check_artifacts(self.inputs, f"case[{self.id}].inputs")
        _check_artifacts(self.targets, f"case[{self.id}].targets")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "inputs": _artifacts_to_dict(self.inputs),
            "targets": _artifacts_to_dict(self.targets),
            "parameters": dict(self.parameters),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Case":
        return cls(
            id=str(value["id"]),
            inputs=_artifacts_from_dict(value.get("inputs")),
            targets=_artifacts_from_dict(value.get("targets")),
            parameters=dict(value.get("parameters", {})),
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True)
class Request:
    """One model call. ``turn`` counts the calls of a multi-turn episode from 0; a single
    call has ``turn=None``."""

    case_id: str
    endpoint: str
    inputs: Mapping[str, ArtifactValue]
    outputs: tuple[str, ...]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    id: str | None = None
    turn: int | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip() or not self.endpoint.strip():
            raise ValueError("Request.case_id and endpoint are required")
        if not self.outputs or len(self.outputs) != len(set(self.outputs)):
            raise ValueError("Request.outputs must be non-empty and unique")
        if self.turn is not None and (type(self.turn) is not int or self.turn < 0):
            raise ValueError("Request.turn must be None or a non-negative integer")
        _check_artifacts(self.inputs, f"request[{self.case_id}].inputs")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "case_id": self.case_id,
            "endpoint": self.endpoint,
            "inputs": _artifacts_to_dict(self.inputs),
            "outputs": list(self.outputs),
            "parameters": dict(self.parameters),
            "turn": self.turn,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Request":
        return cls(
            id=value.get("id"),
            case_id=str(value["case_id"]),
            endpoint=str(value["endpoint"]),
            inputs=_artifacts_from_dict(value.get("inputs")),
            outputs=tuple(str(item) for item in value.get("outputs", ())),
            parameters=dict(value.get("parameters", {})),
            turn=value.get("turn"),
        )


@dataclass(frozen=True)
class EvaluationError:
    code: str
    message: str
    retryable: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code.strip() or not self.message.strip():
            raise ValueError("EvaluationError.code and message are required")


@dataclass(frozen=True)
class ArtifactBundle:
    case_id: str
    outputs: Mapping[str, ArtifactValue] = field(default_factory=dict)
    status: str = "completed"
    error: EvaluationError | None = None
    timings: Mapping[str, float] = field(default_factory=dict)
    usage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("ArtifactBundle.case_id is required")
        allowed = {"completed", "cached", "partial", "failed", "cancelled"}
        if self.status not in allowed:
            raise ValueError(f"invalid ArtifactBundle status: {self.status}")
        successful = self.status in {"completed", "cached"}
        if successful and self.error is not None:
            raise ValueError("successful bundles cannot contain an error")
        if not successful and self.error is None:
            raise ValueError(f"{self.status} bundles require an error")
        if any(value < 0 for value in self.timings.values()):
            raise ValueError("bundle timings cannot be negative")
        _check_artifacts(self.outputs, f"bundle[{self.case_id}].outputs")

    @property
    def successful(self) -> bool:
        return self.status in {"completed", "cached"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "case_id": self.case_id,
            "outputs": _artifacts_to_dict(self.outputs),
            "status": self.status,
            "error": asdict(self.error) if self.error else None,
            "timings": dict(self.timings),
            "usage": dict(self.usage),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ArtifactBundle":
        error = value.get("error")
        return cls(
            request_id=value.get("request_id"),
            case_id=str(value["case_id"]),
            outputs=_artifacts_from_dict(value.get("outputs")),
            status=str(value.get("status", "completed")),
            error=EvaluationError(**dict(error)) if error else None,
            timings={
                str(key): float(item)
                for key, item in dict(value.get("timings", {})).items()
            },
            usage=dict(value.get("usage", {})),
            provenance=dict(value.get("provenance", {})),
        )


@dataclass(frozen=True)
class EvaluationResult:
    metrics: Mapping[str, float]
    samples: tuple[Mapping[str, Any], ...] = ()
    artifacts: Mapping[str, ArtifactValue] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in self.metrics.items():
            if not str(name).strip() or isinstance(value, bool):
                raise ValueError("metric names must be non-empty and values numeric")
            if not isinstance(value, (int, float)):
                raise TypeError(f"metric {name!r} must be numeric")
        _check_artifacts(self.artifacts, "evaluation.artifacts")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": {name: float(value) for name, value in self.metrics.items()},
            "samples": [dict(item) for item in self.samples],
            "artifacts": _artifacts_to_dict(self.artifacts),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_value(
        cls, value: "EvaluationResult | Mapping[str, Any]"
    ) -> "EvaluationResult":
        if isinstance(value, cls):
            return value
        data = dict(value)
        if "metrics" not in data:
            return cls(
                metrics={
                    str(name): item if isinstance(item, bool) else float(item)
                    for name, item in data.items()
                }
            )
        return cls(
            metrics={
                str(name): item if isinstance(item, bool) else float(item)
                for name, item in dict(data.get("metrics", {})).items()
            },
            samples=tuple(dict(item) for item in data.get("samples", ())),
            artifacts=_artifacts_from_dict(data.get("artifacts")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class Operation:
    id: str
    state: str = "submitted"
    submitted_at: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Operation.id is required")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Operation":
        return cls(**dict(value))


__all__ = [
    "ArtifactBundle",
    "Case",
    "EvaluationError",
    "EvaluationResult",
    "Operation",
    "Request",
]

from __future__ import annotations

import base64
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import jsonschema


_TYPE_ID = re.compile(r"^[a-z][a-z0-9_-]*(?:\.[a-z0-9][a-z0-9_.-]*)+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def validate_type_id(value: str) -> str:
    value = str(value).strip().lower()
    if not _TYPE_ID.fullmatch(value):
        raise ValueError(
            "artifact types must be open namespaced identifiers such as "
            f"'core.video', got {value!r}"
        )
    return value


def is_sha256(value: Any) -> bool:
    """True for a SHA-256 hex digest: exactly 64 lowercase hex digits."""
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {
            "$encoding": "base64",
            "data": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _restore_json_value(value: Any) -> Any:
    if (
        isinstance(value, Mapping)
        and value.get("$encoding") == "base64"
        and set(value) == {"$encoding", "data"}
    ):
        return base64.b64decode(str(value["data"]))
    if isinstance(value, Mapping):
        return {str(key): _restore_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class Artifact:
    """One typed value or immutable resource reference."""

    type_id: str
    uri: str | None = None
    data: Any | None = None
    mime_type: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    schema: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_id", validate_type_id(self.type_id))
        if (self.uri is None) == (self.data is None):
            raise ValueError("Artifact requires exactly one of uri or data")
        if self.uri is not None:
            uri = str(self.uri).strip()
            if not uri:
                raise ValueError("Artifact.uri cannot be empty")
            object.__setattr__(self, "uri", uri)
        if self.sha256 is not None:
            digest = str(self.sha256).lower()
            if not is_sha256(digest):
                raise ValueError("Artifact.sha256 must be 64 lowercase hex digits")
            object.__setattr__(self, "sha256", digest)
        if self.size_bytes is not None and self.size_bytes < 0:
            raise ValueError("Artifact.size_bytes cannot be negative")

    @classmethod
    def file(cls, type_id: str, path: str | Path, **metadata: Any) -> "Artifact":
        return cls(type_id=type_id, uri=str(Path(path).expanduser()), metadata=metadata)

    @classmethod
    def value(cls, type_id: str, data: Any, **metadata: Any) -> "Artifact":
        return cls(type_id=type_id, data=data, metadata=metadata)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.data is not None:
            value["data"] = _json_value(self.data)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Artifact":
        data = dict(value)
        if "data" in data:
            data["data"] = _restore_json_value(data["data"])
        return cls(**data)


ArtifactValue = Artifact | tuple[Artifact, ...]


@dataclass(frozen=True)
class Port:
    """A named-port contract. Strings are accepted through :func:`parse_ports`.

    ``schema`` bounds the value; ``constraints`` describes what it means, as flat JSON keys.
    A ``core.state`` or ``core.action`` port states only what applies of: ``space`` (what is
    measured or commanded: ``eef_pose``, ``joint_position``, ``camera_pose``, ``latent``...)
    and ``entity``; ``components`` (ordered ``{name: size}``); ``units``, ``frame``,
    ``rotation`` and ``gripper`` conventions; ``reference`` (``absolute``, ``delta`` from the
    previous step, ``chunk_start``); ``rate_hz`` and ``chunk`` (steps per prediction); and the
    encoding identity (``controller``, ``normalization``, ``codebook``). A model binds to a
    benchmark port only when it declares every key the benchmark declares with the same value,
    so equal dimensions alone never make two action spaces compatible. Predicted actions,
    motion derived from observations and executed commands are different ports.
    """

    type_id: str
    semantic: str = ""
    many: bool = False
    required: bool = True
    schema: Mapping[str, Any] = field(default_factory=dict)
    constraints: Mapping[str, Any] = field(default_factory=dict)
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_id", validate_type_id(self.type_id))
        object.__setattr__(self, "semantic", str(self.semantic).strip())
        try:
            validator = jsonschema.validators.validator_for(self.schema)
            validator.check_schema(self.schema)
        except jsonschema.SchemaError as error:
            raise ValueError(f"invalid JSON Schema: {error.message}") from error

    @property
    def cardinality(self) -> str:
        return "many" if self.many else "one"

    def validate(self, value: ArtifactValue, *, name: str) -> None:
        if self.many and not isinstance(value, tuple):
            raise ValueError(f"{name} requires multiple artifacts")
        if not self.many and isinstance(value, tuple):
            raise ValueError(f"{name} requires one artifact")
        artifacts = value if isinstance(value, tuple) else (value,)
        if self.required and not artifacts:
            raise ValueError(f"{name} cannot be empty")
        for artifact in artifacts:
            if artifact.type_id != self.type_id:
                raise TypeError(
                    f"{name} requires {self.type_id}, got {artifact.type_id}"
                )
            if self.schema and artifact.data is not None:
                import math

                def finite(value):
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError(f"{name}: non-finite numeric value")
                    if isinstance(value, Mapping):
                        for item in value.values():
                            finite(item)
                    elif isinstance(value, (list, tuple)):
                        for item in value:
                            finite(item)

                finite(artifact.data)
                try:
                    jsonschema.validate(artifact.data, self.schema)
                except jsonschema.ValidationError as error:
                    raise ValueError(f"{name}: {error.message}") from error
            for key, expected in self.constraints.items():
                if key not in artifact.metadata:
                    if key == "formats":  # an undeclared format cannot be checked against the port
                        raise ValueError(f"{name}: artifact declares no format (metadata 'formats'); "
                                         f"the port accepts {expected!r}")
                    continue
                actual = artifact.metadata[key]
                if key in {"enum", "choices", "formats"}:
                    allowed = expected if isinstance(expected, (list, tuple)) else (expected,)
                    values = actual if isinstance(actual, (list, tuple)) else (actual,)
                    matches = all(value in allowed for value in values)
                elif key.startswith(("max_", "min_")) and isinstance(expected, (int, float)):
                    matches = isinstance(actual, (int, float)) and (
                        actual <= expected if key.startswith("max_") else actual >= expected)
                else:
                    matches = actual == expected
                if not matches:
                    raise ValueError(f"{name}: artifact constraint {key} does not match {expected!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Port":
        data = dict(value)
        if "cardinality" in data:
            data["many"] = data.pop("cardinality") == "many"
        if "type" in data:
            data["type_id"] = data.pop("type")
        return cls(**data)


PortLike = str | Port | Mapping[str, Any]


def parse_port(name: str, value: PortLike) -> Port:
    """Parse concise declarations such as ``core.image[]`` or ``core.text?``."""

    name = str(name).strip()
    if not name:
        raise ValueError("port names cannot be empty")
    if isinstance(value, Port):
        return value if value.semantic else replace(value, semantic=name)
    if isinstance(value, str):
        declaration = value.strip()
        required = not declaration.endswith("?")
        if not required:
            declaration = declaration[:-1]
        many = declaration.endswith("[]")
        if many:
            declaration = declaration[:-2]
        return Port(
            type_id=declaration,
            semantic=name,
            many=many,
            required=required,
        )
    data = dict(value)
    data.setdefault("semantic", name)
    return Port.from_dict(data)


def parse_ports(values: Mapping[str, PortLike] | None) -> dict[str, Port]:
    return {
        str(name): parse_port(str(name), value)
        for name, value in dict(values or {}).items()
    }


def coerce_artifact(value: Any, port: Port, *, name: str) -> ArtifactValue:
    def one(item: Any) -> Artifact:
        if isinstance(item, Artifact):
            return item
        if isinstance(item, Path):
            return Artifact(port.type_id, uri=str(item.expanduser()))
        if isinstance(item, Mapping) and "type_id" in item:
            return Artifact.from_dict(item)
        return Artifact(port.type_id, data=item)

    if port.many:
        if not isinstance(value, (tuple, list)):
            raise TypeError(f"{name} requires a list or tuple")
        result: ArtifactValue = tuple(one(item) for item in value)
    else:
        result = one(value)
    port.validate(result, name=name)
    return result


def artifact_value_to_dict(value: ArtifactValue) -> Any:
    if isinstance(value, Artifact):
        return value.to_dict()
    return [item.to_dict() for item in value]


def artifact_value_from_dict(value: Any) -> ArtifactValue:
    if isinstance(value, list):
        return tuple(Artifact.from_dict(item) for item in value)
    if isinstance(value, Mapping):
        return Artifact.from_dict(value)
    raise TypeError("artifact values must be objects or lists of objects")


def validate_artifacts(
    values: Mapping[str, ArtifactValue],
    ports: Mapping[str, Port],
    *,
    owner: str,
    allow_extra: bool = False,
) -> None:
    missing = sorted(
        name for name, port in ports.items() if port.required and name not in values
    )
    if missing:
        raise ValueError(f"{owner} is missing required ports: {', '.join(missing)}")
    if not allow_extra:
        extra = sorted(set(values) - set(ports))
        if extra:
            raise ValueError(f"{owner} has undeclared ports: {', '.join(extra)}")
    for name, value in values.items():
        if name in ports:
            ports[name].validate(value, name=f"{owner}.{name}")


def normalize_artifacts(
    values: Mapping[str, Any], ports: Mapping[str, Port], *, owner: str
) -> dict[str, ArtifactValue]:
    unknown = sorted(set(values) - set(ports))
    if unknown:
        raise ValueError(f"{owner} has undeclared ports: {', '.join(unknown)}")
    result = {
        name: coerce_artifact(value, ports[name], name=f"{owner}.{name}")
        for name, value in values.items()
    }
    validate_artifacts(result, ports, owner=owner)
    return result


__all__ = [
    "Artifact",
    "ArtifactValue",
    "Port",
    "PortLike",
    "artifact_value_from_dict",
    "artifact_value_to_dict",
    "coerce_artifact",
    "normalize_artifacts",
    "parse_port",
    "parse_ports",
    "validate_artifacts",
    "validate_type_id",
]

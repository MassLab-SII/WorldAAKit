from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import jsonschema

from .artifacts import Port, PortLike, parse_ports, validate_artifacts
from .cases import ArtifactBundle, Request


@dataclass(frozen=True)
class Endpoint:
    """A model endpoint. ``kind="call"`` answers requests over its ports; ``kind="service"``
    is an external service an official harness calls itself (``protocol`` names its API), so it
    declares no ports."""

    protocol: str
    inputs: Mapping[str, Port]
    outputs: Mapping[str, Port]
    id: str = "default"
    parameters: Mapping[str, Any] = field(default_factory=dict)
    constraints: Mapping[str, Any] = field(default_factory=dict)
    stateful: bool = False
    description: str | None = None
    kind: str = "call"
    definition: Any = field(default=None, compare=False, repr=False)
    flags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "flags", frozenset(self.flags))
        if not self.id.strip() or not self.protocol.strip():
            raise ValueError("Endpoint.id and protocol are required")
        if self.kind not in {"call", "service"}:
            raise ValueError(f"endpoint {self.id}: kind must be 'call' or 'service'")
        if self.kind == "service":
            if self.inputs or self.outputs:
                raise ValueError(f"service endpoint {self.id} declares no ports")
        elif not self.outputs:
            raise ValueError(f"endpoint {self.id} requires at least one output")
        object.__setattr__(self, "inputs", parse_ports(self.inputs))
        object.__setattr__(self, "outputs", parse_ports(self.outputs))
        try:
            validator = jsonschema.validators.validator_for(self.parameters)
            validator.check_schema(self.parameters)
        except jsonschema.SchemaError as error:
            raise ValueError(
                f"endpoint {self.id} has invalid parameter schema: {error.message}"
            ) from error

    def validate_request(self, request: Request) -> None:
        if request.endpoint != self.id:
            raise ValueError(
                f"request endpoint {request.endpoint!r} does not match {self.id!r}"
            )
        validate_artifacts(
            request.inputs, self.inputs, owner=f"request[{request.case_id}].inputs"
        )
        unknown = sorted(set(request.outputs) - set(self.outputs))
        if unknown:
            raise ValueError(f"request asks for unknown outputs: {', '.join(unknown)}")
        self.validate_parameters(request.parameters)
        if self.definition is not None:
            self.definition.validate_call(request)

    def validate_parameters(
        self, parameters: Mapping[str, Any], *, partial: bool = False
    ) -> None:
        schema = self.parameters
        if partial:
            # Cross-field/required constraints need the complete per-case request.
            schema = {
                key: value
                for key, value in schema.items()
                if key in {
                    "$schema", "$id", "$defs", "definitions", "type", "properties",
                    "patternProperties", "additionalProperties", "propertyNames",
                }
            }
        validator = jsonschema.validators.validator_for(schema)(schema)
        for error in validator.iter_errors(dict(parameters)):
            path = ".".join(str(item) for item in error.absolute_path)
            raise ValueError(
                f"endpoint {self.id}: invalid parameter {path or '(parameters)'}: {error.message}"
            ) from error

    def resolve_parameters(
        self,
        suggestions: Mapping[str, Any] | None = None,
        overrides: Mapping[str, Any] | None = None,
        *,
        partial: bool = False,
    ) -> dict[str, Any]:
        """User overrides > model defaults > benchmark recommendations.

        Only a closed parameter schema opts into filtering benchmark suggestions;
        explicit overrides are always validated, never filtered or coerced.
        """
        properties = self.parameters.get("properties", {})
        values = dict(suggestions or {})
        if self.parameters.get("additionalProperties") is False:
            patterns = self.parameters.get("patternProperties", {})
            values = {
                key: value
                for key, value in values.items()
                if key in properties
                or any(re.search(pattern, key) for pattern in patterns)
            }
        values.update(
            {
                key: deepcopy(schema["default"])
                for key, schema in properties.items()
                if isinstance(schema, Mapping) and "default" in schema
            }
        )
        values.update(overrides or {})
        self.validate_parameters(values, partial=partial)
        return values

    def validate_bundle(self, request: Request, bundle: ArtifactBundle) -> None:
        if bundle.request_id is not None and bundle.request_id != request.id:
            raise ValueError(f"response request mismatch: {bundle.request_id} != {request.id}")
        if bundle.case_id != request.case_id:
            raise ValueError(
                f"response case mismatch: {bundle.case_id} != {request.case_id}"
            )
        if bundle.status in {"failed", "cancelled"}:
            return
        expected = {name: self.outputs[name] for name in request.outputs}
        validate_artifacts(
            bundle.outputs,
            expected,
            owner=f"response[{bundle.case_id}].outputs",
        )

        if self.definition is not None:
            self.definition.validate_reply(request, bundle)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "protocol": self.protocol,
            "inputs": {name: port.to_dict() for name, port in self.inputs.items()},
            "outputs": {name: port.to_dict() for name, port in self.outputs.items()},
            "parameters": dict(self.parameters),
            "constraints": dict(self.constraints),
            "stateful": self.stateful,
            "description": self.description,
            "kind": self.kind,
            "flags": sorted(self.flags),
        }

    @classmethod
    def from_value(
        cls, value: "Endpoint | Mapping[str, Any]", *, id: str
    ) -> "Endpoint":
        if isinstance(value, cls):
            if value.id != id:
                raise ValueError(f"endpoint key {id!r} does not match {value.id!r}")
            return value
        if not isinstance(value, Mapping):  # a shared protocols.Protocol
            value = value.endpoint()
        data = dict(value)
        return cls(
            id=id,
            definition=getattr(value, "definition", None),
            protocol=str(data.pop("protocol")),
            inputs=parse_ports(data.pop("inputs", {})),
            outputs=parse_ports(data.pop("outputs", {})),
            parameters=dict(data.pop("parameters", {})),
            constraints=dict(data.pop("constraints", {})),
            stateful=bool(data.pop("stateful", False)),
            description=data.pop("description", None),
            kind=str(data.pop("kind", "call")),
            flags=frozenset(data.pop("flags", ())),
        )


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    endpoints: Mapping[str, Endpoint]
    tags: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("ModelSpec id and name are required")
        if not self.endpoints:
            raise ValueError(f"model {self.id} requires at least one endpoint")
        normalized = {
            str(name): Endpoint.from_value(value, id=str(name))
            for name, value in self.endpoints.items()
        }
        object.__setattr__(self, "endpoints", normalized)

    def endpoint(self, endpoint_id: str) -> Endpoint:
        try:
            return self.endpoints[endpoint_id]
        except KeyError as error:
            raise KeyError(
                f"model {self.id}: unknown endpoint {endpoint_id!r}; "
                f"available: {', '.join(sorted(self.endpoints))}"
            ) from error

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "protocols": {e.protocol: sorted(e.flags) for e in self.endpoints.values()},
            "endpoints": {
                name: endpoint.to_dict() for name, endpoint in self.endpoints.items()
            },
            "tags": list(self.tags),
            "requirements": list(self.requirements),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BenchmarkSpec:
    id: str
    name: str
    protocol: str
    inputs: Mapping[str, Port]
    outputs: Mapping[str, Port]
    targets: Mapping[str, Port] = field(default_factory=dict)
    endpoint: str | None = None
    tags: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    blocked_reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    named: bool = False
    routes: Mapping[str, Endpoint] = field(default_factory=dict)
    flags: frozenset[str] = frozenset()
    definition: Any = field(default=None, compare=False, repr=False)

    def for_protocol(self, name: str) -> BenchmarkSpec:
        if not self.routes:
            if name != self.protocol:
                raise ValueError(f"{self.id} does not accept {name}")
            return self
        route = self.routes[name]
        return replace(self, protocol=name, inputs=route.inputs, outputs=route.outputs,
                       flags=route.flags, definition=route.definition, routes={})

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("BenchmarkSpec id and name are required")
        if not self.protocol.strip():
            raise ValueError("BenchmarkSpec.protocol is required")
        object.__setattr__(self, "inputs", parse_ports(self.inputs))
        object.__setattr__(self, "outputs", parse_ports(self.outputs))
        object.__setattr__(self, "targets", parse_ports(self.targets))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "protocol": self.protocol,
            "protocols": {n: sorted(r.flags) for n, r in self.routes.items()} or {self.protocol: sorted(self.flags)},
            "inputs": {name: port.to_dict() for name, port in self.inputs.items()},
            "outputs": {name: port.to_dict() for name, port in self.outputs.items()},
            "targets": {name: port.to_dict() for name, port in self.targets.items()},
            "endpoint": self.endpoint,
            "tags": list(self.tags),
            "requirements": list(self.requirements),
            "blocked_reason": self.blocked_reason,
            "metadata": dict(self.metadata),
        }


__all__ = ["BenchmarkSpec", "Endpoint", "ModelSpec", "PortLike"]

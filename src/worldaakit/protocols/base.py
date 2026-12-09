from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from ..contracts import PortLike


class Declaration(dict):
    """Endpoint options together with their shared definition (not part of the wire format)."""

    def __init__(self, definition, values):
        super().__init__(values)
        self.definition = definition


@dataclass(frozen=True)
class Protocol:
    """A protocol a model endpoint and a benchmark agree on.

    ``kind="call"``: the benchmark sends ``inputs`` and receives ``outputs`` (``parameters`` is
    the JSON schema of the generation parameters). ``kind="service"``: an external service the
    official harness calls itself, so there are no ports; ``constraints`` is the JSON schema of
    the static values a model declares on its endpoint.
    """

    name: str
    inputs: Mapping[str, PortLike] = field(default_factory=dict)
    outputs: Mapping[str, PortLike] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    stateful: bool = False
    description: str | None = None
    kind: str = "call"
    constraints: Mapping[str, Any] = field(default_factory=dict)

    available_flags: tuple[str, ...] = ()
    features: frozenset[str] = frozenset()

    def flags(self, *names: str) -> Protocol:
        unknown = set(names).difference(self.available_flags)
        if unknown:
            raise ValueError(f"{self.name}: unknown flags {sorted(unknown)}")
        return replace(self, features=frozenset(names))

    def __post_init__(self) -> None:
        if not self.name.strip() or self.features.difference(self.available_flags):
            raise ValueError(f"invalid protocol name or flags: {self.name} {self.features}")
        if self.kind not in ("call", "service"):
            raise ValueError(f"protocol {self.name}: kind must be 'call' or 'service'")
        if self.kind == "service" and (self.inputs or self.outputs or self.parameters):
            raise ValueError(f"service protocol {self.name} declares no ports or parameters")
        if self.kind == "call" and self.constraints:
            raise ValueError(f"call protocol {self.name}: constraints are for services")

    def validate_call(self, request):
        """Check relationships between ports that individual Port schemas cannot express."""

    def validate_reply(self, request, bundle):
        """Validate guarantees that depend on the request."""

    def binding_error(self, endpoint, benchmark) -> str | None:
        """Explain incompatible declared capabilities before running a case."""
        return None

    def endpoint(self, **fields: Any) -> dict[str, Any]:
        """A model endpoint for this protocol; ``fields`` adds or overrides ``parameters``,
        ``constraints``, ``description`` or ``stateful``. A service endpoint's ``constraints``
        must satisfy the protocol's ``constraints`` schema."""
        if self.kind == "service":
            constraints = dict(fields.pop("constraints", {}))
            if self.constraints:
                import jsonschema

                try:
                    jsonschema.validate(constraints, self.constraints)
                except jsonschema.ValidationError as error:
                    raise ValueError(f"{self.name} endpoint constraints: {error.message}") from error
            unknown = set(fields) - {"description"}
            if unknown:
                raise ValueError(f"service endpoint {self.name}: unexpected {sorted(unknown)}")
            return Declaration(
                self, {"protocol": self.name, "kind": "service", "constraints": constraints, **fields}
            )
        value = {"protocol": self.name, "inputs": dict(self.inputs), "outputs": dict(self.outputs)}
        if self.parameters:
            value["parameters"] = dict(self.parameters)
        if self.stateful:
            value["stateful"] = True
        if self.description:
            value["description"] = self.description
        return Declaration(self, {**value, "flags": sorted(self.features), **fields})

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..contracts import (
    BenchmarkSpec,
    Endpoint,
    ModelSpec,
    Plan,
    Port,
    Stage,
)


@dataclass(frozen=True)
class Binding:
    endpoint: str
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]
    protocol: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "protocol": self.protocol,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
        }


@dataclass(frozen=True)
class PlanDecision:
    status: str
    reasons: tuple[str, ...]
    binding: Binding | None = None
    plan: Plan | None = None

    @property
    def runnable(self) -> bool:
        return self.status == "runnable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "binding": self.binding.to_dict() if self.binding else None,
            "plan": self.plan.to_dict() if self.plan else None,
        }


def _constraints_match(declared: Mapping[str, Any], required: Mapping[str, Any]) -> str | None:
    """Why the facts a producer ``declared`` about a value do not meet what its consumer
    ``required``: each required key must be declared, with the same value or with one of the
    values a required list allows."""
    for key, expected in required.items():
        if key not in declared:
            return f"constraint {key} is not declared"
        actual = declared[key]
        if actual != expected and not (isinstance(expected, (list, tuple)) and actual in expected):
            return f"constraint {key}={actual!r} does not match {expected!r}"
    return None


def _schemas_overlap(left, right):
    """Reject provably disjoint schemas, without claiming full schema subsumption."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return left is not False and right is not False
    def types(schema):
        value = schema.get("type", [])
        result = set(value if isinstance(value, list) else (value,))
        if "number" in result:
            result.add("integer")
        return result
    a, b = types(left), types(right)
    if a and b and not a.intersection(b):
        return False
    common = a.intersection(b) if a and b else a or b
    for kind, lower, upper in (({"array"}, "minItems", "maxItems"),
                               ({"number", "integer"}, "minimum", "maximum")):
        if common and common <= kind and max(left.get(lower, float("-inf")), right.get(lower, float("-inf"))) > min(
                left.get(upper, float("inf")), right.get(upper, float("inf"))):
            return False
    for key in ("const", "enum"):
        if key in left and key in right:
            if key == "const" and left[key] != right[key]:
                return False
            if key == "enum" and not any(item in right[key] for item in left[key]):
                return False
    if (common == {"array"} and max(left.get("minItems", 0), right.get("minItems", 0)) > 0
            and "items" in left and "items" in right and not _schemas_overlap(left["items"], right["items"])):
        return False
    if common == {"object"}:
        for name in set(left.get("required", ())) | set(right.get("required", ())):
            if not _schemas_overlap(left.get("properties", {}).get(name, {}),
                                    right.get("properties", {}).get(name, {})):
                return False
    return True


def _port_mismatch(model: Port, benchmark: Port, direction: str) -> str | None:
    """Why the model's port cannot stand for the benchmark's. Equal shapes are not enough: the
    consumer of the value (the model for an input, the benchmark for an output) states what it
    means to rely on (an action's space, reference, frame...) and the producer must state the same."""
    if model.type_id != benchmark.type_id:
        return f"type {model.type_id} is not {benchmark.type_id}"
    if model.many != benchmark.many:
        return f"{model.cardinality} artifact(s) where {benchmark.cardinality} is required"
    producer, consumer = (benchmark, model) if direction == "input" else (model, benchmark)
    reason = _constraints_match(producer.constraints, consumer.constraints)
    if reason:
        return reason
    if not _schemas_overlap(model.schema, benchmark.schema):
        return "value schemas are disjoint"
    return None


def _bind_ports(
    offered: Mapping[str, Port],
    required: Mapping[str, Port],
    explicit: Mapping[str, str],
    *,
    direction: str,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Bind each of the benchmark's ``required`` ports to one of the model's ``offered`` ports."""
    def matches(model, benchmark):
        return model.semantic == benchmark.semantic and _port_mismatch(model, benchmark, direction) is None

    result: dict[str, str] = {}
    errors: list[str] = []
    for required_name, required_port in required.items():
        candidates = (
            [explicit[required_name]]
            if required_name in explicit
            else [
                name
                for name, offered_port in offered.items()
                if matches(offered_port, required_port)
            ]
        )
        if not candidates:
            if required_port.required:
                namesake = next((port for port in offered.values()
                                 if port.semantic == required_port.semantic), None)
                reason = namesake and _port_mismatch(namesake, required_port, direction)
                errors.append(f"{direction} {required_name} has no compatible port"
                              + (f" ({reason})" if reason else ""))
            continue
        if len(candidates) > 1:
            errors.append(
                f"{direction} {required_name} is ambiguous: {', '.join(candidates)}"
            )
            continue
        selected = candidates[0]
        if selected not in offered or not matches(offered[selected], required_port):
            errors.append(
                f"explicit {direction} mapping {required_name}->{selected} is incompatible"
            )
            continue
        result[required_name] = selected
    return result, tuple(errors)


def _bind_route(
    model: ModelSpec,
    benchmark: BenchmarkSpec,
    *,
    endpoint: str | None = None,
    input_mapping: Mapping[str, str] | None = None,
    output_mapping: Mapping[str, str] | None = None,
) -> Binding:
    selected = endpoint or benchmark.endpoint
    endpoints: Iterable[Endpoint] = (
        (model.endpoint(selected),) if selected else model.endpoints.values()
    )
    matches: list[Binding] = []
    failures: list[str] = []
    for candidate in endpoints:
        if candidate.protocol != benchmark.protocol:
            failures.append(
                f"{candidate.id}: protocol {candidate.protocol} != {benchmark.protocol}"
            )
            continue
        missing_flags = benchmark.flags - candidate.flags
        if missing_flags:
            failures.append(f"{candidate.protocol}: missing flags {', '.join(sorted(missing_flags))}")
            continue
        definition = benchmark.definition or candidate.definition
        if definition is not None:
            reason = definition.binding_error(candidate, benchmark)
            if reason:
                failures.append(f"{candidate.id}: {reason}")
                continue
        if candidate.kind == "service":  # an external service the harness calls itself; no ports
            matches.append(Binding(candidate.id, {}, {}, candidate.protocol))
            continue
        if benchmark.named and candidate.definition is not None and not (input_mapping or output_mapping):
            inputs = {k: k for k in benchmark.inputs if k in candidate.inputs}
            outputs = {k: k for k in benchmark.outputs if k in candidate.outputs}
            matches.append(Binding(candidate.id, inputs, outputs, candidate.protocol))
            continue
        inputs, input_errors = _bind_ports(
            candidate.inputs,
            benchmark.inputs,
            dict(input_mapping or {}),
            direction="input",
        )
        outputs, output_errors = _bind_ports(
            candidate.outputs,
            benchmark.outputs,
            dict(output_mapping or {}),
            direction="output",
        )
        supplied = set(inputs.values())
        missing = []
        for name, port in candidate.inputs.items():
            if port.required and name not in supplied:
                offered = benchmark.inputs.get(name)
                reason = offered and _port_mismatch(port, offered, "input")
                missing.append(name + (f" ({reason})" if reason else ""))
        errors = [*input_errors, *output_errors]
        if missing:
            errors.append("required endpoint inputs are unbound: " + ", ".join(missing))
        if errors:
            failures.append(f"{candidate.id}: " + "; ".join(errors))
            continue
        matches.append(Binding(candidate.id, inputs, outputs, candidate.protocol))
    if not matches:
        raise ValueError("; ".join(failures) or "model has no compatible endpoint")
    if len(matches) > 1:
        raise ValueError(
            "multiple endpoints match: "
            + ", ".join(item.endpoint for item in matches)
            + "; select one explicitly"
        )
    return matches[0]


def bind(model: ModelSpec, benchmark: BenchmarkSpec, *, protocol: str | None = None,
         endpoint: str | None = None, input_mapping=None, output_mapping=None) -> Binding:
    names = tuple(benchmark.routes) or (benchmark.protocol,)
    implemented = {e.protocol for e in model.endpoints.values()}
    if not set(names) & implemented:
        raise ValueError(f"{benchmark.id} accepts {', '.join(names)}; {model.id} provides {', '.join(sorted(implemented))}")
    if protocol and protocol not in names:
        raise ValueError(f"{benchmark.id} accepts {', '.join(names)}, not {protocol}")
    matches, reasons = [], []
    for name in (protocol,) if protocol else names:
        try:
            matches.append(_bind_route(model, benchmark.for_protocol(name), endpoint=endpoint,
                                       input_mapping=input_mapping, output_mapping=output_mapping))
        except ValueError as error:
            reasons.append(str(error))
    if not matches:
        raise ValueError(f"{model.id} × {benchmark.id}: " + "; ".join(reasons))
    if len(matches) > 1:
        raise ValueError("multiple protocols match: " + ", ".join(m.protocol for m in matches)
                         + "; select one with --protocol")
    return matches[0]


def default_plan(model: ModelSpec, benchmark: BenchmarkSpec) -> Plan:
    requirements = tuple(dict.fromkeys((*model.requirements, *benchmark.requirements)))
    return Plan(
        id=f"{model.id}--{benchmark.id}",
        stages=(
            Stage(
                id="cases",
                uses="benchmark.cases",
                outputs={"cases": "core.cases"},
            ),
            Stage(
                id="predict",
                uses="model.predict",
                inputs={"cases": "cases.cases"},
                outputs={"predictions": "core.bundles"},
            ),
            Stage(
                id="evaluate",
                uses="benchmark.evaluate",
                inputs={
                    "cases": "cases.cases",
                    "predictions": "predict.predictions",
                },
                outputs={"result": "core.metrics"},
            ),
        ),
        requirements=requirements,
        metadata={"model": model.id, "benchmark": benchmark.id},
    )


class Planner:
    def plan(
        self,
        model: ModelSpec,
        benchmark: BenchmarkSpec,
        *,
        available_requirements: Iterable[str] = (),
        protocol: str | None = None,
        endpoint: str | None = None,
        input_mapping: Mapping[str, str] | None = None,
        output_mapping: Mapping[str, str] | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> PlanDecision:
        try:
            binding = bind(
                model,
                benchmark,
                protocol=protocol, endpoint=endpoint,
                input_mapping=input_mapping,
                output_mapping=output_mapping,
            )
        except (KeyError, ValueError) as error:
            return PlanDecision("not_applicable", (str(error),))
        try:
            model.endpoint(binding.endpoint).resolve_parameters(
                overrides=parameters, partial=True
            )
        except ValueError as error:
            return PlanDecision("blocked", (str(error),), binding=binding)
        if benchmark.blocked_reason:
            return PlanDecision("blocked", (benchmark.blocked_reason,), binding=binding)
        plan = default_plan(model, benchmark)
        available = set(available_requirements)
        missing = tuple(item for item in plan.requirements if item not in available)
        if missing:
            return PlanDecision(
                "needs_setup",
                tuple(f"requirement is not ready: {item}" for item in missing),
                binding,
                plan,
            )
        return PlanDecision("runnable", (), binding, plan)


__all__ = ["Binding", "PlanDecision", "Planner", "bind", "default_plan"]

"""Benchmark-driven multi-turn interaction.

A multi-turn protocol is a conversation: the benchmark speaks first and last. ``turns()``
is a generator that yields this turn's inputs, receives the model's answer and returns the
episode outputs. ``InteractionRunner`` drives it, records the trace and replays turns that
an interrupted run already completed.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from .contracts import Artifact, ArtifactBundle, Case, Request, normalize_artifacts, parse_ports
from .contracts.artifacts import artifact_value_to_dict
from .io import read_json, stable_hash, write_json

# What a service endpoint's spec holds: the URL the harness calls, the model it requests there
# and the variable naming its credential.
SERVICE_KEYS = frozenset({"endpoint", "served_model", "api_key_env"})


class BoundModel:
    """A model session addressed by the benchmark's port names (the public ``Model`` handle)."""

    def __init__(self, session, *, endpoint, binding, benchmark_spec, case: Case,
                 parameters: Mapping[str, Any]):
        self.session, self.endpoint, self.binding = session, endpoint, binding
        self.case, self.parameters = case, dict(parameters)
        self.inputs = {name: replace(port, required=False) for name, port in benchmark_spec.inputs.items()}
        self._outputs = tuple(dict.fromkeys(binding.outputs.values()))

    @property
    def ports(self) -> dict[str, Any]:
        """The model's bound ports by the benchmark's names: what it declared about each value,
        e.g. ``ports["actions"].constraints["chunk"]``."""
        return {**{name: self.endpoint.inputs[target] for name, target in self.binding.inputs.items()},
                **{name: self.endpoint.outputs[target] for name, target in self.binding.outputs.items()}}

    def reset(self, session_id: str) -> None:
        self.session.reset(session_id)

    def sampling_state(self, restore: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        """The model's sampling state, after restoring ``restore`` when given (``ModelAdapter.sampling_state``)."""
        return self.session.sampling_state(restore)

    def normalize(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Coerce one turn's inputs to the benchmark's input ports; what the benchmark offers
        but the model does not consume (an optional port left unbound) is dropped."""
        bound = set(self.binding.inputs)
        values = normalize_artifacts(inputs, self.inputs, owner=f"turn[{self.case.id}].inputs")
        return {name: value for name, value in values.items() if name in bound}

    def request(self, values: Mapping[str, Any], *, turn: int | None = None,
                parameters: Mapping[str, Any] | None = None) -> Request:
        """The model-side request for normalized benchmark inputs."""
        from ._engine.cache import request_identity

        merged = self.endpoint.resolve_parameters(self.case.parameters,
                                                  {**self.parameters, **dict(parameters or {})})
        request = Request(case_id=self.case.id, endpoint=self.endpoint.id, turn=turn,
                          inputs={target: values[name] for name, target in self.binding.inputs.items()
                                  if name in values},
                          outputs=self._outputs, parameters=merged)
        return replace(request, id=request_identity(request)[:24])

    def rebind(self, bundle: ArtifactBundle) -> ArtifactBundle:
        """The model's answer under the benchmark's output names."""
        return replace(bundle, outputs={name: bundle.outputs[target]
                                        for name, target in self.binding.outputs.items()
                                        if target in bundle.outputs})

    def invoke(self, inputs: Mapping[str, Any] | Request, *, turn: int | None = None,
               parameters: Mapping[str, Any] | None = None) -> ArtifactBundle:
        if isinstance(inputs, Request):  # a benchmark speaking the model's port names directly
            return self.session.invoke(inputs)
        return self.rebind(self.session.invoke(self.request(self.normalize(inputs), turn=turn,
                                                            parameters=parameters)))

    def invoke_many(self, batch: Sequence[Mapping[str, Any]], *,
                    parameters: Mapping[str, Any] | Sequence[Mapping[str, Any] | None] | None = None,
                    ) -> tuple[ArtifactBundle, ...]:
        return tuple(self.invoke(inputs, parameters=overrides)
                     for inputs, overrides in zip(batch, each_parameters(parameters, len(batch)), strict=True))

    def serve(self):
        """This handle on a loopback URL for an official harness's own process (``api.channel``)."""
        from .api.channel import serve

        return serve(self)

    @property
    def identity(self) -> dict[str, Any]:
        """Which model answers: its id, version, identity options and reported content
        (``ModelAdapter.content_identity``), from the model's own process."""
        return self.session.identity()

    @property
    def imports(self) -> dict[str, Any] | None:
        """Where the model's own process imported its code from (``None`` without one)."""
        return getattr(self.session, "import_origins", None)

    def service(self) -> dict[str, Any]:
        """Where the harness reaches this model's service endpoint: the external service the
        official harness calls itself (``ModelAdapter.service_spec``), checked."""
        if self.endpoint.kind != "service":
            raise ValueError(f"endpoint {self.endpoint.id} is not a service endpoint")
        model = self.session.model
        if model is None:
            raise RuntimeError("a service endpoint is resolved in the controller process")
        spec = dict(model.service_spec())
        unknown = sorted(set(spec) - SERVICE_KEYS)
        if unknown:
            raise ValueError(f"service spec has undeclared keys: {', '.join(unknown)}")
        url = urlsplit(str(spec.get("endpoint") or ""))
        if url.scheme not in {"http", "https", "ws", "wss"} or not url.hostname or url.username or url.password:
            raise ValueError("a service endpoint is a credential-free HTTP or WebSocket URL")
        return spec


def each_parameters(parameters, count: int) -> list[Mapping[str, Any] | None]:
    """``invoke_many`` parameters: one mapping shared by every call, or one per call."""
    if parameters is None or isinstance(parameters, Mapping):
        return [parameters] * count
    values = list(parameters)
    if len(values) != count or not all(item is None or isinstance(item, Mapping) for item in values):
        raise ValueError(f"invoke_many parameters must be one mapping or {count} mappings")
    return values


def _artifacts(values: Mapping[str, Any]) -> dict[str, Any]:
    return {name: artifact_value_to_dict(value) for name, value in sorted(values.items())}


def _digests(values: Mapping[str, Any]) -> dict[str, Any]:
    """Turn inputs by type and content digest: the benchmark can regenerate them, and a
    control loop's observations would dwarf the trace."""
    from ._engine.cache import digest, local_path

    def describe(artifact):
        if artifact.uri:
            try:
                return {"type_id": artifact.type_id, "sha256": digest(local_path(artifact.uri))}
            except (OSError, ValueError):
                return {"type_id": artifact.type_id, "uri": artifact.uri}
        return {"type_id": artifact.type_id, "sha256": stable_hash(artifact_value_to_dict(artifact))}

    return {name: ([describe(item) for item in value] if isinstance(value, tuple) else describe(value))
            for name, value in sorted(values.items())}


def _limit(value, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class InteractionRunner:
    """Drive ``benchmark.turns(case, context)`` against a bound model.

    Every completed turn of a stateless endpoint is recorded under ``records``; a later run
    replays matching turns (same case, turn, inputs, parameters and binding) without calling
    the model. A stateful endpoint keeps memory across turns, so only whole episodes are
    reused (by the caller).
    """

    def __init__(self, benchmark, model: BoundModel, context, *, records: Path | None = None,
                 previous: Sequence[Path] = (), configuration: str = ""):
        self.benchmark, self.model, self.context = benchmark, model, context
        self.records = Path(records) if records else None
        self.previous = tuple(Path(item) for item in previous)
        self.configuration = configuration
        self.max_turns = _limit(benchmark.options.get("max_turns"), f"{benchmark.id}.max_turns")

    def _replay(self, request: Request) -> ArtifactBundle | None:
        from ._engine.cache import check_artifacts

        if self.records is None or self.model.endpoint.stateful:
            return None
        if not getattr(self.context, "reuse_results", True):
            return None
        name = f"{self._key(request)}.json"
        for candidate in (self.records / name, *(root / name for root in self.previous)):
            try:
                row = read_json(candidate)
                check_artifacts(row)
                bundle = ArtifactBundle.from_dict(row)
                if bundle.request_id != request.id:
                    raise ValueError("turn record identity mismatch")
                self.model.endpoint.validate_bundle(request, bundle)
            except (OSError, TypeError, ValueError):
                continue
            if candidate != self.records / name:
                write_json(self.records / name, row)
            return bundle
        return None

    def _record(self, request: Request, bundle: ArtifactBundle) -> None:
        from ._engine.cache import check_artifacts, seal_artifacts

        if self.records is None or self.model.endpoint.stateful:
            return
        row = bundle.to_dict()
        check_artifacts(row, allow_remote=True)
        seal_artifacts(row)
        write_json(self.records / f"{self._key(request)}.json", row)

    def _key(self, request: Request) -> str:
        return stable_hash({"request": request.id, "binding": self.model.binding.to_dict(),
                            "configuration": self.configuration})

    def run(self, case: Case) -> ArtifactBundle:
        from ._engine.runtime import RuntimeCancelled

        limit = self.max_turns or _limit(case.parameters.get("horizon"), f"case[{case.id}].horizon")
        trace: list[dict[str, Any]] = []
        status, error, cleanup_error = "completed", None, None
        truncated, outputs, replayed = False, None, 0
        conversation = self.benchmark.turns(case, self.context)
        try:
            try:
                inputs = next(conversation)
            except StopIteration as stop:
                inputs, outputs = None, stop.value
            turn = 0
            while inputs is not None:
                if limit is not None and turn >= limit:
                    truncated = True
                    conversation.close()
                    break
                values = self.model.normalize(inputs)
                request = self.model.request(values, turn=turn)
                answer = self._replay(request)
                if answer is None:
                    answer = self.model.session.invoke(request)
                    self._record(request, answer)
                else:
                    replayed += 1
                bundle = self.model.rebind(answer)
                trace.append({"turn": turn, "inputs": _digests(values), "outputs": _artifacts(bundle.outputs)})
                turn += 1
                try:
                    inputs = conversation.send(bundle)
                except StopIteration as stop:
                    inputs, outputs = None, stop.value
        except BaseException as failure:
            status = "cancelled" if isinstance(failure, (RuntimeCancelled, KeyboardInterrupt, SystemExit)) else "failed"
            error = f"{type(failure).__name__}: {failure}"
            raise
        finally:
            try:
                conversation.close()  # releases simulators the benchmark holds in ``finally``
            except BaseException as failure:
                cleanup_error = f"{type(failure).__name__}: {failure}"
                if error is None:
                    status, error = "failed", f"cleanup: {cleanup_error}"
                    raise
            finally:
                write_json(Path(self.context.work_dir) / "episodes" / f"{stable_hash(case.id)[:24]}.json",
                           {"case_id": case.id, "status": status, "error": error,
                            "cleanup_error": cleanup_error, "turns": trace,
                            "truncated": truncated, "replayed": replayed})
        ports = parse_ports(self.benchmark.rollout_outputs or {})
        products = normalize_artifacts(dict(outputs or {}), ports,
                                       owner=f"benchmark[{self.benchmark.id}].episode[{case.id}]")
        products["episode_trace"] = Artifact(
            "core.episode_trace", data=trace,
            metadata={"turns": len(trace), "terminated": not truncated, "truncated": truncated})
        return ArtifactBundle(case_id=case.id, outputs=products,
                              provenance={"runner": "interaction", "max_turns": limit, "replayed": replayed})


__all__ = ["BoundModel", "InteractionRunner", "each_parameters"]

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Iterable, Mapping, Sequence, TypeVar

from .options import (
    BENCHMARK_SCOPES,
    COMMON_BENCHMARK_OPTIONS,
    COMMON_MODEL_OPTIONS,
    MODEL_SCOPES,
    Option,
    check_options,
    option_schema,
)
from .paths import active_roots, adapter_path
from .runtime import Runtime, compile_runtime
from .contracts import (
    ArtifactBundle,
    BenchmarkSpec,
    Case,
    Endpoint,
    EvaluationResult,
    ModelSpec,
    Operation,
    PortLike,
    Request,
    normalize_artifacts,
    parse_ports,
    validate_artifacts,
)

if TYPE_CHECKING:
    from .context import Model, RunContext
    from .protocols import Protocol


class AdapterDefinitionError(ValueError):
    pass


def _resolve_protocol(cls) -> None:
    """Let ``protocol`` be a shared ``protocols.Protocol``: its name, its ports unless declared
    (call protocols), and for a model its parameter schema, statefulness or service kind. The
    ``Protocol`` itself stays reachable as ``cls.shared_protocol``."""
    if "protocols" in cls.__dict__:
        values = cls.protocols
        if not values or len({p.name for p in values}) != len(values):
            raise AdapterDefinitionError(f"{cls.__name__}.protocols requires distinct named contracts")
        if "protocol" in cls.__dict__ or "endpoints" in cls.__dict__:
            raise AdapterDefinitionError("use one of protocol, protocols or endpoints")
        value = values[0]
    else:
        value = cls.__dict__.get("protocol")
        if value is not None:
            cls.protocols = ()
    if value is None:
        return
    if isinstance(value, str):
        cls._protocol_fields = {}
        cls.shared_protocol = None
        return
    cls.protocol = value.name
    cls.shared_protocol = value
    if value.kind == "service":
        # A policy declares its constraints on its own endpoint (``Protocol.endpoint(constraints=...)``).
        cls._protocol_fields = {"kind": "service"}
        return
    for name in ("inputs", "outputs"):
        if name not in cls.__dict__:
            setattr(cls, name, dict(getattr(value, name)))
    cls._protocol_fields = {key: item for key, item in value.endpoint().items()
                            if key in {"parameters", "stateful", "description", "flags"}}


@dataclass(frozen=True)
class Excluded:
    """A terminal sample exclusion, with an explicit remaining-cohort policy.

    Permanent provider refusals are never retried. Policy exclusions, such as
    configured timeout skips, may reopen when the policy changes. An unknown
    refusal must not silently authorize scoring a smaller denominator.
    """

    code: str
    message: str
    permanent: bool = True
    allow_scoring: bool = True

    def __post_init__(self):
        if not isinstance(self.code, str) or not self.code or not isinstance(self.message, str) or not self.message:
            raise ValueError("an exclusion requires a nonempty code and message")
        if type(self.permanent) is not bool or type(self.allow_scoring) is not bool:
            raise TypeError("exclusion policies must be booleans")


@dataclass(frozen=True)
class Deferred:
    """An unresolved sample retained for a later run, without same-run retry."""

    message: str
    code: str = "pending"
    stop: bool = False

    def __post_init__(self):
        if not isinstance(self.message, str) or not isinstance(self.code, str) or not self.code:
            raise ValueError("a deferred outcome requires a message and nonempty code")
        if type(self.stop) is not bool:
            raise TypeError("deferred stop must be a boolean")


_DERIVED = ("requirements", "execution", "requirements_for_run")


def _reject_derived_overrides(cls) -> None:
    """Requirements and isolated execution are derived from ``runtime``; adapters declare, never override."""
    for name in _DERIVED:
        if name in cls.__dict__:
            raise AdapterDefinitionError(
                f"{cls.__name__}.{name} is derived from `runtime`; declare `runtime = Runtime(...)` "
                "or adjust it in runtime_for_run()")


def _runtime_for_run(self) -> Runtime | None:
    """The runtime with option-dependent values filled in; override with ``dataclasses.replace``."""
    return self.runtime


def _runtime_id(self) -> str:
    """The requirement id of this adapter's environment, e.g. for ``context.call(runtime=...)``."""
    return f"runtime-{self.id}"


def _source_path(self, name: str) -> Path:
    """The verified checkout of the pinned source ``name`` declared in ``runtime.sources``."""
    runtime = self.runtime_for_run()
    for source in (runtime.sources if runtime else ()):
        if (source if isinstance(source, str) else source["id"]) == name:
            from . import runtime as runtime_module

            return runtime_module.source_requirement(source, self.options)[1]
    raise ValueError(f"{self.id}: runtime does not declare source {name!r}")


def _source_view(self, name: str, destination: str | Path, *, exclude: tuple[str, ...] = ()) -> Path:
    """A private, writable view of the pinned source ``name`` below ``destination``."""
    from .sources import materialize_source

    return materialize_source(self.source_path(name), Path(destination), exclude=exclude)


def _requirements_for_run(self) -> Mapping[str, Any]:
    return compile_runtime(self).requirements


def _execution(self) -> Mapping[str, Any]:
    return compile_runtime(self).execution


class ModelAdapter(ABC):
    """Simple model integration: declare capabilities and implement ``predict``."""

    id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    # A single endpoint: a shared protocols.Protocol, or a name with explicit inputs/outputs.
    protocol: ClassVar[str | Protocol] = ""
    inputs: ClassVar[Mapping[str, PortLike]] = {}
    outputs: ClassVar[Mapping[str, PortLike]] = {}
    # Several endpoints by name: protocols.Protocol, Protocol.endpoint(...), Endpoint or a mapping.
    endpoints: ClassVar[Mapping[str, Endpoint | Protocol | Mapping[str, Any]]] = {}
    _protocol_fields: ClassVar[Mapping[str, Any]] = {}
    shared_protocol: ClassVar[Protocol | None] = None
    protocols: ClassVar[tuple[Protocol, ...]] = ()
    bound_protocol: str | None = None

    @classmethod
    def implementation_for(cls, protocol):
        return cls

    def lane_options(self, overrides):
        """Resolve runtime overrides before the scheduler assigns a lane's devices."""
        return {**self.options, **overrides}

    tags: ClassVar[tuple[str, ...]] = ()
    metadata: ClassVar[Mapping[str, Any]] = {}
    # Where predict runs and what it needs there (None: the core process, no requirements).
    runtime: ClassVar[Runtime | None] = None
    # What a user may configure: {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/org/name")}.
    # Options every model accepts (environment, gpus, endpoint_url, ...) are declared once by
    # the framework; a model option changes predictions unless its scope is "runtime".
    options: ClassVar[Mapping[str, Option]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _resolve_protocol(cls)
        _reject_derived_overrides(cls)

    def __init__(self, options: Mapping[str, Any] | None = None):
        self._path_roots = active_roots.get()
        self.options = dict(options or {})
        check_options(self.id or type(self).__name__, self.option_schema(), self.options)
        self.context: RunContext | None = None

    @classmethod
    def option_schema(cls) -> dict[str, Option]:
        """Every option this model accepts, each with its scope resolved."""
        return option_schema(cls, common=COMMON_MODEL_OPTIONS, default_scope="predict",
                             allowed=MODEL_SCOPES)

    def path(self, name: str, *, required: bool = True) -> Path | None:
        """The ``name`` option as a path, defaulting to ``paths[name]``."""
        return adapter_path(self, name, required=required)

    def option(self, name: str) -> Any:
        """The ``name`` option's value, or its declared default."""
        return self.options.get(name, self.option_schema()[name].default)

    @classmethod
    def spec(cls) -> ModelSpec:
        if not cls.id.strip():
            raise AdapterDefinitionError(f"{cls.__name__}.id is required")
        if cls.protocols:
            endpoints = {p.name: Endpoint.from_value(p, id=p.name) for p in cls.protocols}
        elif cls.endpoints:
            endpoints = {
                str(name): Endpoint.from_value(value, id=str(name))
                for name, value in cls.endpoints.items()
            }
        else:
            if not cls.protocol.strip():
                raise AdapterDefinitionError(
                    f"{cls.__name__} requires protocol or endpoints"
                )
            endpoints = {
                "default": Endpoint(
                    id="default",
                    protocol=cls.protocol,
                    definition=cls.shared_protocol,
                    inputs=parse_ports(cls.inputs),
                    outputs=parse_ports(cls.outputs),
                    **getattr(cls, "_protocol_fields", {}),
                )
            }
        return ModelSpec(
            id=cls.id,
            name=cls.name or cls.id,
            endpoints=endpoints,
            tags=tuple(cls.tags),
            metadata=dict(cls.metadata),
        )

    def start(self, context: RunContext) -> None:
        self.context = context

    def predict(self, request: Request) -> Mapping[str, Any] | ArtifactBundle:
        raise NotImplementedError(f"{type(self).__name__}.predict is not implemented")

    def service_spec(self) -> Mapping[str, Any]:
        """Where an official harness that calls an external service itself reaches this model
        (a service endpoint): the credential-free ``endpoint`` URL, the ``served_model`` to
        request there and, unless the service is keyless, ``api_key_env``, the variable holding
        its credential. A model that runs its own native server starts and calls it inside
        ``start``/``predict`` instead, behind a call endpoint."""
        raise NotImplementedError(f"{type(self).__name__} has a service endpoint but no service_spec")

    def reset(self, session_id: str) -> None:
        """Reset episode state; stateful endpoints must override this hook."""
        if any(endpoint.stateful for endpoint in self.spec().endpoints.values()):
            raise NotImplementedError(f"{type(self).__name__} must implement reset")

    def content_identity(self) -> Mapping[str, Any] | None:
        """What identifies this model's answers besides its options, once started: the verified
        fingerprint of its checkpoint, digests of the files it loaded. It is part of the handle's
        ``identity``, which keys a harness's resumable episodes; ``None`` when nothing is reported."""
        return None

    def sampling_state(self, restore: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        """The state the model samples from (its RNG), as JSON, after restoring ``restore`` when
        given. A harness snapshots it to resume or retry an episode exactly. An endpoint whose
        ``policy_rng`` constraint is not ``per_call_seed`` must implement it; that value names
        the state's format, which only the model reads."""
        raise NotImplementedError(f"{type(self).__name__} does not expose its sampling state")

    def predict_many(
        self, requests: Sequence[Request]
    ) -> Sequence[Mapping[str, Any] | ArtifactBundle]:
        """Optional batch path. The default keeps the one-request API simple."""

        return tuple(self.predict(request) for request in requests)

    def _bundle(
        self,
        request: Request,
        result: Mapping[str, Any] | ArtifactBundle,
    ) -> ArtifactBundle:
        endpoint = self.spec().endpoint(request.endpoint)
        endpoint.validate_request(request)
        if isinstance(result, ArtifactBundle):
            bundle = replace(result, request_id=request.id) if result.request_id is None else result
        else:
            requested = {name: endpoint.outputs[name] for name in request.outputs}
            outputs = normalize_artifacts(
                result,
                requested,
                owner=f"model[{self.id}].outputs",
            )
            bundle = ArtifactBundle(
                case_id=request.case_id,
                request_id=request.id,
                outputs=outputs,
                provenance={"model": self.id},
            )
        endpoint.validate_bundle(request, bundle)
        return bundle

    def invoke(self, request: Request) -> ArtifactBundle:
        self.spec().endpoint(request.endpoint).validate_request(request)
        return self._bundle(request, self.predict(request))

    def invoke_many(self, requests: Sequence[Request]) -> tuple[ArtifactBundle, ...]:
        request_list = tuple(requests)
        for request in request_list:
            self.spec().endpoint(request.endpoint).validate_request(request)
        results = tuple(self.predict_many(request_list))
        if len(results) != len(request_list):
            raise ValueError(
                f"{type(self).__name__}.predict_many returned {len(results)} "
                f"results for {len(request_list)} requests"
            )
        return tuple(
            self._bundle(request, result)
            for request, result in zip(request_list, results, strict=True)
        )

    runtime_for_run = _runtime_for_run
    runtime_id = property(_runtime_id)
    source_path = _source_path
    source_view = _source_view
    requirements_for_run = _requirements_for_run
    execution = property(_execution)

    def validate_generation_request(self, request: Request) -> None:
        """Validate a request before any sample of the batch is generated."""
        self.spec().endpoint(request.endpoint).validate_request(request)

    @classmethod
    def classify(
        cls, error: BaseException | str, *, options: Mapping[str, Any] | None = None
    ) -> Excluded | Deferred | None:
        """Classify a live or saved error without constructing a model or doing I/O.

        ``None`` is fatal. Subclasses may recognize documented provider refusals
        and opt into per-sample recovery. Classification does not submit or retry
        a task; logging redacts secrets at the shared driver boundary.
        """
        from .api.driver import GenerationPending, GenerationRejected, SubmissionStopped

        if isinstance(error, SubmissionStopped):
            return Deferred(str(error), code="submission_stopped", stop=True)
        if isinstance(error, GenerationRejected):
            return Excluded(error.code, str(error), allow_scoring=False)
        if isinstance(error, GenerationPending):
            return Deferred(str(error))
        return None

    def close(self) -> None:
        self.context = None

    def __enter__(self) -> "ModelAdapter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class AsyncModelAdapter(ModelAdapter):
    """Optional API adapter contract for durable asynchronous operations."""

    # Retry and timeout policies read by the shared driver (api.driver); an accepted task keeps
    # its identity when they change (see api.driver.operation_scope).
    options = {
        "max_retries": Option(description="retries of a failed submission or poll"),
        "retry_interval_seconds": Option(description="delay between retries"),
        "retry_failed_samples": Option(description="resubmit samples whose task failed"),
        "retry_unknown_submissions": Option(description="resubmit when a submission outcome is unknown"),
        "skip_timeouts": Option(description="exclude samples whose task timed out"),
        "continue_on_submission_timeout": Option(description="keep submitting after a submission timeout"),
        "poll_timeout_seconds": Option(description="give up polling a task after this long"),
    }

    # Opt in only when submit() persists its own intent/receipt and applies the
    # injected submission_policy when creating new tasks (including retries).
    manages_submission_policy: ClassVar[bool] = False

    def submit(self, request: Request) -> Operation:
        raise NotImplementedError

    def poll(self, operation: Operation) -> Operation:
        raise NotImplementedError

    def collect(self, operation: Operation) -> ArtifactBundle:
        raise NotImplementedError

    def cancel(self, operation: Operation) -> None:
        del operation


_Item = TypeVar("_Item")


def _benchmark_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize decimal limits from environment substitutions before schema validation."""
    values = dict(options or {})
    limit = values.get("limit")
    if isinstance(limit, str) and limit.isdecimal():
        values["limit"] = int(limit)
    return values


class BenchmarkAdapter(ABC):
    """Simple benchmark integration: declare a protocol, cases and evaluator."""

    id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    # Public MassWorld catalog entry shared by all variants of the same task.
    massworld_entry: ClassVar[str | None] = None
    # A shared protocols.Protocol (its ports become the defaults), or a name with explicit ports.
    protocol: ClassVar[str | Protocol] = ""
    shared_protocol: ClassVar[Protocol | None] = None
    protocols: ClassVar[tuple[Protocol, ...]] = ()
    bound_protocol: str | None = None

    @classmethod
    def implementation_for(cls, protocol):
        return cls

    inputs: ClassVar[Mapping[str, PortLike]] = {}
    outputs: ClassVar[Mapping[str, PortLike]] = {}
    targets: ClassVar[Mapping[str, PortLike]] = {}
    endpoint: ClassVar[str | None] = None
    tags: ClassVar[tuple[str, ...]] = ()
    blocked_reason: ClassVar[str | None] = None
    metadata: ClassVar[Mapping[str, Any]] = {}
    # Where rollouts and isolated calls run and what scoring needs (None: the core process).
    runtime: ClassVar[Runtime | None] = None
    # What a user may configure: {"data": Option(path=True, default="$WORLDAAKIT_DATA/x"), "judge": Option(scope="evaluate")}.
    # A benchmark option changes the cases unless its scope is "evaluate" (rescore only, predictions
    # are reused) or "runtime" (ignored by the cache). Common options are declared by the framework.
    options: ClassVar[Mapping[str, Option]] = {}
    # Kept outside BenchmarkSpec: changing execution must not change media identity.
    case_inputs: ClassVar[Mapping[str, PortLike] | None] = None
    rollout_outputs: ClassVar[Mapping[str, PortLike] | None] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _resolve_protocol(cls)
        if cls.shared_protocol and cls.shared_protocol.kind == "service" and cls.inputs:
            # A native harness consumes these case fields itself, outside the model call.
            if cls.case_inputs is None:
                cls.case_inputs = cls.inputs
            cls.inputs = {}
        _reject_derived_overrides(cls)

    def __init__(self, options: Mapping[str, Any] | None = None):
        self._path_roots = active_roots.get()
        self.options = _benchmark_options(options)
        check_options(self.id or type(self).__name__, self.option_schema(), self.options)

    @classmethod
    def option_schema(cls) -> dict[str, Option]:
        return option_schema(cls, common=COMMON_BENCHMARK_OPTIONS, default_scope="cases",
                             allowed=BENCHMARK_SCOPES)

    def evaluation_metadata(self):
        return {}

    def evaluation_resources(self):
        return ()

    def evaluation_session(self, context):
        from contextlib import nullcontext

        return nullcontext()

    def path(self, name: str, *, required: bool = True) -> Path | None:
        """The ``name`` option as a path, defaulting to ``paths[name]``."""
        return adapter_path(self, name, required=required)

    def option(self, name: str) -> Any:
        """The ``name`` option's value, or its declared default."""
        return self.options.get(name, self.option_schema()[name].default)

    @classmethod
    def test_options(
        cls, options: Mapping[str, Any], *, sample_limit: int | None = 8
    ) -> dict[str, Any]:
        """Default test subset; adapters may preserve required scoring groups."""
        selected = _benchmark_options(options)
        limit = selected.get("limit")
        if "limit" in selected:
            # Validate before clipping, even when the test subset would hide an invalid limit.
            cls.option_schema()["limit"].validate(f"{cls.id}: option 'limit'", limit)
        if sample_limit is not None:
            selected["limit"] = min(limit, sample_limit) if limit is not None else sample_limit
        return selected

    def apply_limit(self, items: list[_Item]) -> list[_Item]:
        """Take the requested prefix after validating and filtering the full selection."""
        limit = self.options.get("limit")
        return items if limit is None else items[:limit]

    @classmethod
    def spec(cls) -> BenchmarkSpec:
        if not cls.id.strip() or not cls.protocol.strip():
            raise AdapterDefinitionError(f"{cls.__name__}.id and protocol are required")
        return BenchmarkSpec(
            id=cls.id,
            name=cls.name or cls.id,
            protocol=cls.protocol,
            inputs=parse_ports(cls.inputs),
            outputs=parse_ports(cls.outputs),
            targets=parse_ports(cls.targets),
            named=cls.shared_protocol is not None,
            definition=cls.shared_protocol,
            routes={p.name: Endpoint.from_value(p, id=p.name) for p in cls.protocols},
            flags=cls.shared_protocol.features if cls.shared_protocol else frozenset(),
            endpoint=cls.endpoint,
            tags=tuple(cls.tags),
            blocked_reason=cls.blocked_reason,
            metadata=dict(cls.metadata),
        )

    def case(
        self,
        case_id: str,
        *,
        inputs: Mapping[str, Any],
        targets: Mapping[str, Any] | None = None,
        parameters: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Case:
        spec = self.spec()
        ports = self._case_inputs()
        return Case(
            id=str(case_id),
            inputs=normalize_artifacts(
                inputs, ports, owner=f"case[{case_id}].inputs"
            ),
            targets=normalize_artifacts(
                targets or {}, spec.targets, owner=f"case[{case_id}].targets"
            ),
            parameters=dict(parameters or {}),
            metadata=dict(metadata or {}),
        )

    def cases(self, context: RunContext | None) -> Iterable[Case]:
        raise NotImplementedError(f"{type(self).__name__}.cases is not implemented")

    def case_files(self) -> Mapping[str, Path]:
        """Mutable annotation files used by cases(), keyed by location-independent names.

        Fixed releases can rely on the adapter version. A mutable dataset should
        name its question/answer files or an immutable media manifest here.
        """
        return {}

    def case_requirements(self) -> Mapping[str, Any]:
        """Core resources used to construct cases. Archived cases do not need these.

        The declared case files are checked by default. A loader may add imports or
        paths (such as a fixed release directory) using the existing core checks.
        """
        paths = [str(path) for path in self.case_files().values()]
        return {"paths": paths} if paths else {}

    @classmethod
    def interactive(cls) -> bool:
        return (cls.turns is not BenchmarkAdapter.turns
                or cls.rollout is not BenchmarkAdapter.rollout)

    @classmethod
    def spec_for_options(cls, options):
        return cls.spec()

    def run_spec(self):
        spec = self.spec_for_options(self.options)
        return spec.for_protocol(self.bound_protocol) if self.bound_protocol else spec

    def _case_inputs(self):
        if self.case_inputs is not None:
            return parse_ports(self.case_inputs)
        ports = self.run_spec().inputs
        return ({name: replace(port, required=False) for name, port in ports.items()}
                if self.interactive() else ports)

    def turns(self, case: Case, context: RunContext):
        """A multi-turn episode as a generator: ``yield`` this turn's inputs (by this benchmark's
        input ports) to receive the model's ``ArtifactBundle`` (by its output ports); ``return``
        the episode outputs declared in ``rollout_outputs`` (``None``: only the trace). The episode
        is truncated after ``case.parameters["horizon"]`` or the ``max_turns`` option; a ``finally``
        block releases simulators. ``model.ports`` says what the model declared about each value,
        e.g. how many actions one answer holds."""
        raise NotImplementedError(f"{type(self).__name__}.turns is not implemented")

    def rollout(self, case: Case, model: Model, context: RunContext) -> ArtifactBundle:
        """Own a whole episode (search, planning, an official solver); the default drives ``turns``."""
        from .interaction import InteractionRunner

        return InteractionRunner(self, model, context).run(case)

    def validate_prediction(self, bundle: ArtifactBundle) -> None:
        if bundle.status not in {"completed", "cached"}:
            raise ValueError(f"case {bundle.case_id}: {bundle.status}: {bundle.error}")
        ports = self.rollout_outputs
        if ports is None:
            ports = {"episode_trace": "core.episode_trace"} if self.interactive() else self.run_spec().outputs
        validate_artifacts(bundle.outputs, parse_ports(ports),
                           owner=f"benchmark[{self.id}].prediction[{bundle.case_id}]",
                           allow_extra=True)

    @classmethod
    def scoring_exclusions(
        cls, cases: Sequence[Case], unavailable: set[str]
    ) -> Mapping[str, str]:
        """Explain successful cases that cannot be scored without their group."""
        return {}

    def evaluate(
        self,
        cases: tuple[Case, ...],
        predictions: tuple[ArtifactBundle, ...],
        context: RunContext,
    ) -> EvaluationResult | Mapping[str, Any]:
        raise NotImplementedError(f"{type(self).__name__}.evaluate is not implemented")

    def finalize_result(self, result: EvaluationResult) -> EvaluationResult:
        """Pure, idempotent reporting step, also applied to cached evaluations."""
        return result

    runtime_for_run = _runtime_for_run
    runtime_id = property(_runtime_id)
    source_path = _source_path
    source_view = _source_view
    requirements_for_run = _requirements_for_run
    execution = property(_execution)

    def validate_case(self, case: Case) -> None:
        spec = self.spec()
        validate_artifacts(case.inputs, self._case_inputs(), owner=f"case[{case.id}].inputs")
        validate_artifacts(case.targets, spec.targets, owner=f"case[{case.id}].targets")

    def validate_case_ids(self, ids: Sequence[str]) -> None:
        """Check the ordered selection, including when reusing a prior case manifest."""


__all__ = [
    "AdapterDefinitionError",
    "AsyncModelAdapter",
    "BenchmarkAdapter",
    "ModelAdapter",
]

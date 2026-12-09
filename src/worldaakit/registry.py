from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Iterable, Mapping

from .adapter import BenchmarkAdapter, ModelAdapter
from .protocols import Protocol


MODEL_ENTRY_POINTS = "worldaakit.models"
BENCHMARK_ENTRY_POINTS = "worldaakit.benchmarks"


class RegistryError(RuntimeError):
    pass


class RegistryConflictError(RegistryError):
    pass


@dataclass(frozen=True)
class DiscoveryIssue:
    source: str
    error: str

    def to_dict(self) -> dict[str, str]:
        return {"source": self.source, "error": self.error}


@dataclass(frozen=True)
class AdapterRecord:
    adapter: type[ModelAdapter] | type[BenchmarkAdapter]
    source: str


def _schema_subset(offered, accepted):
    """Containment for the bounds used in port declarations. Other keywords must agree."""
    if offered == accepted or not accepted:
        return True
    for key, value in accepted.items():
        if key in ("minItems", "minimum", "minLength"):
            if key not in offered or offered[key] < value:
                return False
        elif key in ("maxItems", "maximum", "maxLength"):
            if key not in offered or offered[key] > value:
                return False
        elif key == "items":
            if not _schema_subset(offered.get(key, {}), value):
                return False
        elif offered.get(key) != value:
            return False
    return True


def _check_declaration(contract, route, *, model):
    from .contracts import parse_ports

    if model and route.kind != contract.kind:
        raise RegistryConflictError(f"{contract.name}: expected {contract.kind} endpoint")
    selected = contract.flags(*route.flags)
    for ports, canonical, consumes in ((route.inputs, selected.inputs, model), (route.outputs, selected.outputs, not model)):
        shared = parse_ports(canonical)
        for name in ports.keys() | shared.keys():
            declared, defined = ports.get(name), shared.get(name)
            if declared == defined:
                continue
            if defined is None:
                if declared.required:
                    raise RegistryConflictError(f"{contract.name}: undeclared required port {name}")
                continue
            if declared is None:
                if defined.required or (model and consumes):
                    raise RegistryConflictError(f"{contract.name}: missing required port {name}")
                continue
            producer, consumer = (defined, declared) if consumes else (declared, defined)
            if (producer.type_id != consumer.type_id or producer.many != consumer.many
                    or (consumer.required and not producer.required)
                    or any(producer.constraints.get(k) != v for k, v in consumer.constraints.items())
                    or not _schema_subset(producer.schema, consumer.schema)):
                raise RegistryConflictError(f"{contract.name}: {name} does not satisfy the shared port definition")


class Registry:
    """Discover the adapters of ``worldaakit.models``, ``worldaakit.benchmarks`` and entry points."""

    def __init__(self) -> None:
        self._models: dict[str, AdapterRecord] = {}
        self._benchmarks: dict[str, AdapterRecord] = {}
        self._aliases = {"model": {}, "benchmark": {}}
        self._protocols: dict[str, Protocol] = {}
        self._untyped = {}  # Legacy string declarations awaiting a shared definition.
        self.issues: list[DiscoveryIssue] = []

    @staticmethod
    def _key(value: str) -> str:
        return value.strip().lower()

    def _register(
        self,
        adapter: type[ModelAdapter] | type[BenchmarkAdapter],
        *,
        source: str,
    ) -> None:
        if not inspect.isclass(adapter):
            raise TypeError(f"{source} does not export an adapter class")
        if issubclass(adapter, ModelAdapter):
            target = self._models
            kind = "model"
        elif issubclass(adapter, BenchmarkAdapter):
            target = self._benchmarks
            kind = "benchmark"
        else:
            raise TypeError(
                f"{source} does not export a ModelAdapter or BenchmarkAdapter"
            )
        spec = adapter.spec()
        item_id = spec.id
        key = self._key(item_id)
        aliases = self._aliases[kind]
        names = [key, *(self._key(name) for name in adapter.aliases)]
        for name in names:
            if name in target or name in aliases or names.count(name) > 1:
                prior = target.get(aliases.get(name, name))
                raise RegistryConflictError(f"duplicate {kind} id {name!r}: {prior.source if prior else source} and {source}")
        declarations = (*adapter.protocols, adapter.shared_protocol)
        if kind == "model":
            declarations += tuple(getattr(e, "definition", e) for e in adapter.endpoints.values())
        definitions = {}
        for declaration in declarations:
            if isinstance(declaration, Protocol):
                definition = declaration.flags()
                previous = definitions.get(definition.name, self._protocols.get(definition.name))
                if previous is not None and previous != definition:
                    raise RegistryConflictError(f"conflicting definitions of protocol {definition.name}")
                definitions[definition.name] = definition
        model = kind == "model"
        routes = spec.endpoints.values() if model else (spec.for_protocol(n) for n in spec.routes or (spec.protocol,))
        pending = []
        seen = set()
        for route in routes:
            definition = definitions.get(route.protocol, self._protocols.get(route.protocol))
            if definition is None:
                pending.append(route)
            else:
                if route.protocol in seen:
                    raise RegistryConflictError(f"{item_id}: multiple implementations of {route.protocol}")
                seen.add(route.protocol)
                _check_declaration(definition, route, model=model)
        for name, definition in definitions.items():
            for older, is_model in self._untyped.get(name, ()):
                _check_declaration(definition, older, model=is_model)
        if kind == "benchmark" and spec.routes and not adapter.interactive():
            output_sets = [{k: v.type_id for k, v in route.outputs.items() if v.required} for route in spec.routes.values()]
            if any(outputs != output_sets[0] for outputs in output_sets[1:]):
                raise RegistryConflictError(f"{item_id}: routes with different scoring outputs require a rollout")
        for name in definitions:
            self._untyped.pop(name, None)
        for route in pending:
            self._untyped.setdefault(route.protocol, []).append((route, model))
        self._protocols.update(definitions)
        target[key] = AdapterRecord(adapter=adapter, source=source)
        aliases.update({name: key for name in names[1:]})

    def register_model(self, adapter: type[ModelAdapter], *, source: str) -> None:
        self._register(adapter, source=source)

    def register_benchmark(
        self, adapter: type[BenchmarkAdapter], *, source: str
    ) -> None:
        self._register(adapter, source=source)

    def model(self, item_id: str) -> type[ModelAdapter]:
        key = self._key(item_id)
        try:
            return self._models[self._aliases["model"].get(key, key)].adapter  # type: ignore[return-value]
        except KeyError as error:
            raise KeyError(
                f"unknown model {item_id!r}; available: "
                f"{', '.join(self.model_ids()) or '(none)'}"
            ) from error

    def benchmark(self, item_id: str) -> type[BenchmarkAdapter]:
        key = self._key(item_id)
        try:
            return self._benchmarks[self._aliases["benchmark"].get(key, key)].adapter  # type: ignore[return-value]
        except KeyError as error:
            raise KeyError(
                f"unknown benchmark {item_id!r}; available: "
                f"{', '.join(self.benchmark_ids()) or '(none)'}"
            ) from error

    def source(self, kind: str, item_id: str) -> str:
        records = self._models if kind == "model" else self._benchmarks
        key = self._key(item_id)
        return records[self._aliases[kind].get(key, key)].source

    def model_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))

    def benchmark_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._benchmarks))

    def benchmark_catalog_record(self, item: str) -> dict[str, Any]:
        adapter = self.benchmark(item)
        spec = adapter.spec()
        if adapter.massworld_entry:
            tracks = [tag for tag in spec.tags if tag in {"T1", "T2", "T3", "T4"}]
            if len(tracks) != 1:
                raise RegistryError(f"{item}: a MassWorld entry requires exactly one T1–T4 tag")
            category = tracks[0]
        else:
            category = "框架自检" if "test" in spec.tags else "框架扩展"
        return {**spec.to_dict(), "category": category, "massworld_entry": adapter.massworld_entry}

    def matrix(self):
        from ._engine.planner import bind

        models = [self.model(i).spec() for i in self.model_ids()]
        rows = {}
        for name in self.benchmark_ids():
            benchmark = self.benchmark(name).spec()
            row = {}
            for model in models:
                matches = []
                for protocol in benchmark.routes or (benchmark.protocol,):
                    try:
                        bind(model, benchmark, protocol=protocol)
                    except ValueError:
                        continue
                    matches.append(protocol)
                if matches:
                    row[model.id] = matches
            rows[name] = row
        return rows

    def catalog(self, *, kind: str = "all") -> Mapping[str, Any]:
        if kind not in {"all", "models", "benchmarks"}:
            raise ValueError(f"unknown catalog kind {kind!r}")
        return {
            "models": [
                self.model(item).spec().to_dict() for item in self.model_ids()
            ] if kind != "benchmarks" else [],
            "benchmarks": [
                self.benchmark_catalog_record(item) for item in self.benchmark_ids()
            ] if kind != "models" else [],
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def _record_issue(self, source: str, error: BaseException, strict: bool) -> None:
        issue = DiscoveryIssue(source, f"{type(error).__name__}: {error}")
        self.issues.append(issue)
        if strict:
            raise RegistryError(f"{source}: {issue.error}") from error

    def _discover_entry_points(
        self,
        group: str,
        expected: type,
        *,
        strict: bool,
        discovered: Iterable[Any] | None = None,
    ) -> None:
        if discovered is None:
            available = entry_points()
            discovered = (
                available.select(group=group)
                if hasattr(available, "select")
                else available.get(group, ())
            )
        for entry_point in sorted(discovered, key=lambda item: item.name):
            source = f"entry-point:{group}:{entry_point.name}"
            try:
                adapter = entry_point.load()
                if not inspect.isclass(adapter) and callable(adapter):
                    adapter = adapter()
                if not inspect.isclass(adapter) or not issubclass(adapter, expected):
                    raise TypeError(
                        f"entry point must export a {expected.__name__} class"
                    )
                self._register(adapter, source=source)
            except Exception as error:
                self._record_issue(source, error, strict)

    def _discover_tree(self, name: str, base: type, *, strict: bool) -> None:
        """Every entry of the package ``name`` (``worldaakit.models`` or
        ``worldaakit.benchmarks``): its top-level public modules. ``_shared`` and
        ``_backends`` are private and imported only by the entries that use them, so deleting
        an entry with its backend leaves every other entry discoverable. A class is registered
        when its entry defines it and declares its own ``id``; bases declare none."""
        other = BenchmarkAdapter if base is ModelAdapter else ModelAdapter
        try:
            package = importlib.import_module(name)
        except Exception as error:
            self._record_issue(name, error, strict)
            return
        entries = [info.name for info in pkgutil.iter_modules(package.__path__, f"{name}.")
                   if not info.name.rsplit(".", 1)[-1].startswith("_")]
        for module_name in entries:
            source = f"module:{module_name}"
            try:
                module = importlib.import_module(module_name)
                for _, value in inspect.getmembers(module, inspect.isclass):
                    if value.__module__ != module.__name__ or "id" not in vars(value):
                        continue
                    if issubclass(value, other):
                        raise TypeError(f"{value.__name__} is a {other.__name__} under {name}")
                    if issubclass(value, base):
                        self._register(value, source=source)
            except Exception as error:
                self._record_issue(source, error, strict)

    @classmethod
    def discover(cls, *, strict: bool = False) -> "Registry":
        registry = cls()
        registry._discover_tree("worldaakit.models", ModelAdapter, strict=strict)
        registry._discover_tree("worldaakit.benchmarks", BenchmarkAdapter, strict=strict)
        registry._discover_entry_points(MODEL_ENTRY_POINTS, ModelAdapter, strict=strict)
        registry._discover_entry_points(
            BENCHMARK_ENTRY_POINTS, BenchmarkAdapter, strict=strict
        )
        return registry


_DEFAULT_REGISTRY: Registry | None = None


def default_registry(*, refresh: bool = False) -> Registry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None or refresh:
        _DEFAULT_REGISTRY = Registry.discover()
    return _DEFAULT_REGISTRY


__all__ = [
    "BENCHMARK_ENTRY_POINTS",
    "MODEL_ENTRY_POINTS",
    "DiscoveryIssue",
    "Registry",
    "RegistryConflictError",
    "RegistryError",
    "default_registry",
]

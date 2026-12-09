"""One declaration of where an adapter's code runs and what it needs there.

An adapter declares ``runtime = Runtime(...)``. The framework turns it into the setup
requirements that ``plan``, ``setup`` and ``doctor`` check and into the isolated execution
of the adapter's methods; ``requirements_for_run()`` and ``execution`` are derived and must
not be overridden. Values that depend on options are computed in ``runtime_for_run()``,
which returns an adjusted copy (``dataclasses.replace``).

The user chooses the environment with the common option ``environment``: a conda
environment name, an environment directory, or an interpreter path. ``environment_file``
lets ``setup`` create a missing conda environment. Without an environment the adapter runs
in the core process and its requirements are checked there.

References inside a declaration: ``{name}`` is the adapter's path option ``name``;
``{source:name}`` is the checkout of the pinned source ``name``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .contracts import ExecutionSpec

REFERENCE = re.compile(r"(?<!\$)\{(source:)?([A-Za-z_][\w.-]*)\}")
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


@dataclass(frozen=True)
class Runtime:
    """What an adapter needs and how it runs.

    ``environment`` is the default environment (a conda name); ``imports`` must be importable
    there and ``checks`` are Python snippets that must succeed there. ``sources`` are the pinned
    Git sources the adapter declares and ``setup`` fetches: ``{"id", "url", "revision"}`` with
    optional ``patches`` (files the declaring plugin ships, applied in order) and ``submodules``;
    ``python_paths``/``import_roots``/``variables``/``cwd`` refer to them as ``{source:id}``. ``assets`` are files or directories that must exist, ``binaries`` executables
    on PATH, ``secrets`` environment variables that must be set; ``requires`` maps an option that
    must be ``True`` to the reason shown while it is not. With an environment the adapter's own
    methods run inside it. ``isolate=False`` keeps the adapter in the core process; external commands
    need no framework installation, while ``context.call`` still uses a framework worker.
    ``launcher``, ``gpus``, ``gpus_per_replica``, ``shard`` and ``fail_fast`` describe isolated predictions.
    """

    environment: str | None = None
    environment_file: str | None = None
    imports: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    sources: tuple[Mapping[str, Any], ...] = ()
    python_paths: tuple[str, ...] = ()
    import_roots: Mapping[str, str] = field(default_factory=dict)
    variables: Mapping[str, str] = field(default_factory=dict)
    assets: tuple[str, ...] = ()
    binaries: tuple[str, ...] = ()
    secrets: tuple[str, ...] = ()
    requires: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    isolate: bool = True
    launcher: str = "python"
    gpus: Any = None
    gpus_per_replica: int | None = None
    shard: bool = False
    fail_fast: bool = False

    def __post_init__(self) -> None:
        if self.launcher not in {"python", "torchrun"}:
            raise ValueError("Runtime.launcher must be python or torchrun")
        if self.gpus_per_replica is not None and (type(self.gpus_per_replica) is not int or self.gpus_per_replica < 1):
            raise ValueError("Runtime.gpus_per_replica must be a positive integer")
        for name in ("imports", "checks", "python_paths", "assets", "binaries", "secrets"):
            value = getattr(self, name)
            if isinstance(value, str) or not all(isinstance(item, str) for item in value):
                raise TypeError(f"Runtime.{name} must be a tuple of strings")
        object.__setattr__(self, "sources", tuple(_pin(source) for source in self.sources))

    @property
    def isolated(self) -> bool:
        """Whether the adapter's code runs in its own environment rather than the core process."""
        return self.environment is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment": self.environment, "environment_file": self.environment_file,
            "imports": list(self.imports), "checks": list(self.checks),
            "sources": [dict(source) for source in self.sources],
            "python_paths": list(self.python_paths), "import_roots": dict(self.import_roots),
            "variables": dict(self.variables), "assets": list(self.assets), "binaries": list(self.binaries),
            "secrets": list(self.secrets), "requires": dict(self.requires), "cwd": self.cwd,
            "isolate": self.isolate, "launcher": self.launcher, "gpus": self.gpus, "gpus_per_replica": self.gpus_per_replica,
            "shard": self.shard, "fail_fast": self.fail_fast,
        }


@dataclass(frozen=True)
class CompiledRuntime:
    """An adapter's runtime turned into setup requirements and isolated execution."""

    id: str
    requirements: dict[str, dict[str, Any]]
    execution: dict[str, ExecutionSpec]
    sources: dict[str, Path]
    isolated: bool


# --- shared helpers --------------------------------------------------------------------------

def gpu_ids(value: Any) -> tuple[str | None, ...]:
    """The device ids of a ``gpus`` option: a count, a CSV string or a list; ``(None,)`` when unset."""
    if value is None:
        return (None,)
    if type(value) is int:
        if value < 1:
            raise ValueError("gpus must be a positive count")
        return tuple(str(index) for index in range(value))
    if isinstance(value, str):
        values = tuple(item.strip() for item in value.split(",") if item.strip())
    elif isinstance(value, (list, tuple)):
        values = tuple(str(item) for item in value)
    else:
        raise TypeError("gpus must be a count, CSV string, or list")
    if not values or len(values) != len(set(values)):
        raise ValueError("gpus must contain unique device ids")
    return values


def worker_check(target: str, roots: Sequence[str] = ()) -> str:
    """Check the framework and one adapter in the selected interpreter.

    ``roots`` are extra import roots the worker will see (the adapter's own package root).
    """
    source = str(Path(__file__).resolve().parents[1])
    message = f"Worker runtime cannot import {target}: "
    paths = list(dict.fromkeys([source, *roots]))
    return (
        f"import sys; sys.path[:0] = {paths!r}\n"
        "try:\n"
        "    from worldaakit._engine.worker import resolve_target\n"
        f"    resolve_target({target!r})\n"
        "except ImportError as error:\n"
        f"    raise RuntimeError({message!r} + str(error) + "
        "'. Install the framework base dependencies (jsonschema>=4.20, PyYAML>=6.0) "
        "and the adapter package in this runtime.') from error\n"
    )


# --- sources ---------------------------------------------------------------------------------

def local_path(value, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be an explicit filesystem path")
    return Path(os.path.expandvars(str(value))).expanduser().absolute()


def cache_root(options: Mapping[str, Any]) -> Path:
    return local_path(options.get("cache_dir", os.environ.get("WORLDAAKIT_CACHE", str(Path.home() / ".cache/worldaakit"))),
                      "cache_dir")


def _pin(source: Mapping[str, Any], *, top: bool = True) -> dict[str, Any]:
    """A declared source with its patch paths as strings; a submodule's id is optional."""
    if not isinstance(source, Mapping) or not source.get("url") or not source.get("revision") \
            or (top and not source.get("id")):
        raise TypeError("Runtime.sources entries are {id, url, revision[, patches, submodules]} mappings")
    patches = [str(patch) for patch in source.get("patches", ())]
    if not all(Path(patch).is_absolute() for patch in patches):
        raise ValueError(f"source {source.get('id')}: patches are paths of files the declaring plugin ships")
    return {**source, "patches": patches,
            "submodules": {path: _pin(child, top=False) for path, child in source.get("submodules", {}).items()}}


def source_definition(source: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """A declared source's id and its definition."""
    definition = dict(source)
    return str(definition.pop("id")), definition


def source_requirement(source: Mapping[str, Any], options: Mapping[str, Any]) -> tuple[str, Path, dict[str, Any]]:
    """``(requirement id, checkout path, git requirement)`` of a pinned source. Two plugins that
    declare the same pin share one checkout; the same id with other patches is another one."""
    from .io import digest_file, stable_hash

    name, definition = source_definition(source)
    mirrors = options.get("source_mirrors", json.loads(os.environ.get("WORLDAAKIT_SOURCE_MIRRORS", "{}")))

    def resolve(value, source_id):
        value = dict(value)
        source_id = value.pop("id", source_id)
        value["submodules"] = {path: resolve(child, path) for path, child in value.get("submodules", {}).items()}
        if source_id in mirrors:
            value["mirror"] = str(local_path(mirrors[source_id], f"source_mirrors.{source_id}"))
        return value

    value = resolve(definition, name)

    def identity(item):
        return {"url": item["url"], "revision": item["revision"],
                "patches": [digest_file(Path(patch)) for patch in item["patches"]],
                "submodules": {path: identity(child) for path, child in item["submodules"].items()}}

    path = cache_root(options) / "sources" / f"{name}-{stable_hash(identity(value))[:12]}"
    return f"source-{path.name}", path, {"kind": "git", "path": str(path), **value}


# --- environments ----------------------------------------------------------------------------

def _looks_like_path(value: str) -> bool:
    return os.sep in value or value.startswith(("~", "$", "."))


def _environment_requirement(value: str | None, environment_file: str | None) -> tuple[dict[str, Any], str | None]:
    """The environment's requirement and its Python executable, when known."""
    if value is None:
        return {}, None
    text = str(value)
    if _looks_like_path(text):
        path = local_path(text, "environment")
        if path.is_file() or path.name.startswith("python"):
            return {"kind": "core", "python": str(path), "paths": [str(path)]}, str(path)
        if environment_file:
            requirement = {"kind": "conda", "prefix": str(path), "environment_file": str(local_path(environment_file, "environment_file"))}
            return requirement, None
        return {"kind": "venv", "path": str(path)}, str(path / "bin" / "python")
    requirement = {"kind": "conda", "env_name": text}
    if environment_file:
        requirement["environment_file"] = str(local_path(environment_file, "environment_file"))
    return requirement, None


def _interpreter_environment(python: str) -> dict[str, str]:
    prefix = Path(python).parent.parent
    environment = {"PATH": str(prefix / "bin") + os.pathsep + os.environ.get("PATH", ""), "CONDA_PREFIX": str(prefix)}
    if (prefix / "bin/nvcc").exists():
        environment["CUDA_HOME"] = str(prefix)
    return environment


# --- compilation -----------------------------------------------------------------------------

def _import_root_check(module: str, root: str) -> str:
    """Assert that ``module`` is imported from below ``root`` in the target interpreter."""
    return ("import importlib.util, pathlib; "
            f"spec = importlib.util.find_spec({module!r}); "
            f"assert spec and spec.origin and pathlib.Path(spec.origin).resolve().is_relative_to("
            f"pathlib.Path({root!r}).resolve()), {module!r} + ' is not imported from ' + {root!r}")


def _module_roots(cls) -> list[str]:
    """The directory the adapter's module imports from, when it is a loaded file."""
    import sys

    module = sys.modules.get(cls.__module__)
    source = getattr(module, "__file__", None)
    if not source:
        return []
    path = Path(source).resolve()
    depth = len(cls.__module__.split(".")) + (path.name == "__init__.py")
    return [str(path.parents[depth - 1])]


def _with_package_path(check: str) -> str:
    """Let a check import worldaakit even where the package is not installed."""
    source = str(Path(__file__).resolve().parents[1])
    return f"import sys; sys.path.insert(0, {source!r})\n{check}"


def _runs_in_controller(adapter) -> bool:
    """A harness benchmark, or a model whose endpoints are all external services."""
    endpoints = getattr(type(adapter).spec(), "endpoints", None)
    if endpoints is not None:
        return all(endpoint.kind == "service" for endpoint in endpoints.values())
    return bool(getattr(type(adapter), "in_controller", False))


def compile_runtime(adapter) -> CompiledRuntime:
    """Setup requirements and execution derived from ``adapter.runtime_for_run()``."""
    runtime = adapter.runtime_for_run()
    identity = f"runtime-{adapter.id}"
    if runtime is None:
        return CompiledRuntime(identity, {}, {}, {}, False)
    options = adapter.options
    requirements: dict[str, dict[str, Any]] = {}
    sources: dict[str, Path] = {}
    source_ids = []
    for source in runtime.sources:
        source_id, path, requirement = source_requirement(source, options)
        name = source if isinstance(source, str) else str(source["id"])
        sources[name] = path
        source_ids.append(source_id)
        requirements[source_id] = requirement

    def resolve(text: str) -> str:
        def substitute(match):
            kind, name = match.group(1), match.group(2)
            if kind:
                if name not in sources:
                    raise ValueError(f"{adapter.id}: runtime references undeclared source {name!r}")
                return str(sources[name])
            return str(adapter.path(name))
        return REFERENCE.sub(substitute, text)

    def resolve_all(values: Iterable[str]) -> list[str]:
        return [resolve(value) for value in values]

    environment_value = options.get("environment", runtime.environment)
    environment_file = options.get("environment_file", runtime.environment_file)
    requirement, python = _environment_requirement(environment_value, environment_file)
    isolated = bool(requirement)
    adapter_isolated = isolated and runtime.isolate and not _runs_in_controller(adapter)
    variables = {key: resolve(value) for key, value in runtime.variables.items()}
    python_paths = resolve_all(runtime.python_paths)
    if isolated:
        environment = {}
        if runtime.sources or runtime.python_paths:
            environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        # External programs see only their declared paths, not the controller's imports.
        if python_paths or not adapter_isolated:
            environment["PYTHONPATH"] = os.pathsep.join(python_paths)
        if python:
            environment.update(_interpreter_environment(python))
        environment.update(variables)
        checks = list(runtime.checks)
        # Only an adapter executed here needs the framework and its worker interface.
        if adapter_isolated:
            target = f"{type(adapter).__module__}:{type(adapter).__qualname__}"
            checks = [*(_with_package_path(check) for check in checks),
                      worker_check(target, _module_roots(type(adapter)))]
        roots = {module: resolve(root) for module, root in runtime.import_roots.items()}
        if requirement["kind"] == "core":
            requirement["imports"] = list(runtime.imports)
            if roots:
                requirement["import_roots"] = roots
        else:
            if runtime.imports:
                checks.insert(0, "import " + ", ".join(runtime.imports))
            checks[1:1] = [_import_root_check(module, root) for module, root in roots.items()]
        requirement["python_checks"] = checks
        if environment:
            requirement["environment"] = environment
        if source_ids:
            requirement["depends_on"] = list(source_ids)
        requirements[identity] = requirement
    host: dict[str, Any] = {"kind": "core"}
    assets = resolve_all(runtime.assets)
    if assets:
        host["paths"] = assets
    if runtime.binaries:
        host["binaries"] = resolve_all(runtime.binaries)
    if runtime.secrets:
        host["secrets"] = [options[secret[1:-1]] if REFERENCE.fullmatch(secret) else secret for secret in runtime.secrets]
    if not isolated and runtime.imports:
        host["imports"] = list(runtime.imports)
    if not isolated and runtime.checks:
        host["python_checks"] = list(runtime.checks)
    if not isolated and runtime.import_roots:
        host["import_roots"] = {module: resolve(root) for module, root in runtime.import_roots.items()}
    if len(host) > 1:
        if source_ids:
            host["depends_on"] = list(source_ids)
        requirements[f"assets-{adapter.id}"] = host
    for option, reason in runtime.requires.items():
        if options.get(option) is not True:
            requirements[f"requires-{adapter.id}-{option}"] = {"kind": "core", "blocked_reason": reason}
    execution: dict[str, ExecutionSpec] = {}
    # A harness benchmark launches its processes from the controller, and a model with only service
    # endpoints is an external service that harness calls: neither isolates its stage.
    if adapter_isolated:
        replicas = runtime.gpus_per_replica or options.get("gpus_per_worker", 1)
        if type(replicas) is not int or replicas < 1:
            raise ValueError(f"{adapter.id}: gpus_per_worker must be a positive integer")
        spec = ExecutionSpec(
            runtime=identity,
            launcher=runtime.launcher,
            gpus=options.get("gpus", runtime.gpus),
            gpus_per_replica=replicas,
            shard=runtime.shard,
            environment={**({"PYTHONPATH": os.pathsep.join(python_paths)} if python_paths else {}), **variables},
            cwd=resolve(runtime.cwd) if runtime.cwd else None,
            timeout_seconds=options.get("timeout_seconds"),
            fail_fast=runtime.fail_fast,
        )
        from .adapter import BenchmarkAdapter

        if isinstance(adapter, BenchmarkAdapter):
            if adapter.interactive():
                gpus = options.get("gpus", str(options["gpu"]) if "gpu" in options else runtime.gpus)
                execution["rollout"] = replace(spec, gpus=gpus)
        else:
            execution["predict"] = spec
    return CompiledRuntime(identity, requirements, execution, sources, isolated)


__all__ = ["OFFLINE", "CompiledRuntime", "Runtime", "cache_root", "compile_runtime", "gpu_ids", "local_path",
           "source_definition", "source_requirement", "worker_check"]

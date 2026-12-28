"""Declarative adapter options: what a user may configure and how each value counts.

An adapter declares ``options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/org/name"), ...}``.
The framework rejects unknown option names, checks declared types and derives the cache
identity from each option's ``scope``:

* ``predict`` (models) – the value changes predictions.
* ``cases`` (benchmarks) – the value changes which cases exist, and therefore everything downstream.
* ``evaluate`` (benchmarks) – the value changes scoring only; predictions are reused.
* ``runtime`` – the value only chooses where or how fast the adapter runs; the cache ignores it.

A benchmark option defaults to ``cases`` and a model option to ``predict``: the conservative
reading. Options every adapter accepts (environments, GPUs, timeouts, service endpoints, API
budgets) are declared once here and never repeated by an adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Any, Iterable, Mapping

SCOPES = ("predict", "cases", "evaluate", "runtime")
MODEL_SCOPES = ("predict", "runtime")
BENCHMARK_SCOPES = ("cases", "evaluate", "runtime")


@dataclass(frozen=True)
class Option:
    """One configurable option. ``type`` is a type or tuple of types to accept; ``None`` accepts
    any JSON value. ``path=True`` marks a filesystem path, read with ``adapter.path(name)``;
    its ``default`` may use ``$WORLDAAKIT_DATA`` or ``$WORLDAAKIT_MODELS``. ``scope`` is resolved by the adapter kind
    when left ``None``."""

    type: type | tuple[type, ...] | None = None
    default: Any = None
    path: bool = False
    scope: str | None = None
    required: bool = False
    description: str = ""
    choices: tuple[Any, ...] | None = None
    minimum: int | float | None = None
    maximum: int | float | None = None

    def __post_init__(self) -> None:
        if self.scope is not None and self.scope not in SCOPES:
            raise ValueError(f"option scope must be one of {', '.join(SCOPES)}, got {self.scope!r}")
        if self.required and self.default is not None:
            raise ValueError("a required option cannot have a default")
        if self.path and self.type is not None:
            raise ValueError("a path option takes str or Path values; do not declare type")
        if self.choices is not None:
            if not isinstance(self.choices, tuple) or not self.choices:
                raise ValueError("option choices must be a non-empty tuple")
            if self.type is not None and any(not _accepts(self.type, item) for item in self.choices):
                raise TypeError(f"option choices must be {_type_name(self.type)}")
        if self.minimum is not None or self.maximum is not None:
            kinds = self.type if isinstance(self.type, tuple) else (self.type,)
            if not all(kind in (int, float) for kind in kinds):
                raise TypeError("option bounds require a numeric type")
            for bound in (self.minimum, self.maximum):
                if bound is not None and not (type(bound) is int or (type(bound) is float and isfinite(bound))):
                    raise ValueError("option bounds must be finite numbers")
            if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
                raise ValueError("option minimum exceeds maximum")
        if self.default is not None:
            self.validate("option default", self.default)

    def validate(self, label: str, value: Any) -> None:
        if value is None:
            if self.required:
                raise ValueError(f"{label} is required")
            if self.default is None:
                return
        if self.type is not None and not _accepts(self.type, value):
            raise TypeError(f"{label} must be {_type_name(self.type)}, got {type(value).__name__}")
        if self.choices is not None and value not in self.choices:
            raise ValueError(f"{label} must be one of {self.choices}, got {value!r}")
        if self.minimum is not None or self.maximum is not None:
            if isinstance(value, float) and not isfinite(value):
                raise ValueError(f"{label} must be finite")
            if self.minimum is not None and value < self.minimum:
                raise ValueError(f"{label} must be >= {self.minimum}, got {value!r}")
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f"{label} must be <= {self.maximum}, got {value!r}")

    def resolved(self, scope: str) -> "Option":
        return self if self.scope == scope else replace(self, scope=scope)

    def to_dict(self) -> dict[str, Any]:
        value = {"scope": self.scope, "default": self.default, "path": self.path, "required": self.required}
        if self.type is not None:
            value["type"] = _type_name(self.type)
        if self.choices is not None:
            value["choices"] = list(self.choices)
        if self.minimum is not None:
            value["minimum"] = self.minimum
        if self.maximum is not None:
            value["maximum"] = self.maximum
        if self.description:
            value["description"] = self.description
        return value


def _type_name(kind) -> str:
    return " | ".join(item.__name__ for item in (kind if isinstance(kind, tuple) else (kind,)))


def _accepts(kind, value) -> bool:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        return False
    return isinstance(value, kinds)


def _runtime(description: str) -> Option:
    return Option(scope="runtime", description=description)


# Accepted by every adapter; they choose where and how fast something runs, never what it computes.
COMMON_OPTIONS: dict[str, Option] = {
    "environment": _runtime("conda environment name, an environment directory, or an interpreter path"),
    "environment_file": _runtime("conda environment file used by setup to create the environment"),
    "gpus": _runtime("GPU ids or count for the adapter's processes"),
    "gpu": _runtime("the single GPU id a service or judge uses"),
    "gpus_per_worker": _runtime("GPUs grouped into one replica"),
    "per_gpu": _runtime("parallel native task slots per GPU"),
    "timeout_seconds": _runtime("overall timeout of one call"),
    "task_timeout_seconds": _runtime("timeout of one native task"),
    "startup_timeout_seconds": _runtime("timeout for a service to become ready"),
    "endpoint_url": _runtime("evaluate a model served elsewhere by `worldaakit serve`"),
    "api_key_env": _runtime("environment variable holding an API key or bearer token"),
    "allow_http": _runtime("allow a plain-HTTP endpoint_url beyond loopback"),
    "request_timeout_seconds": _runtime("timeout of one HTTP request"),
    "concurrency": _runtime("requests in flight for an asynchronous model"),
    "submit_interval_seconds": _runtime("minimum delay between paid submissions"),
    "max_new_tasks": _runtime("budget of new paid submissions in one run"),
    "poll_interval_seconds": _runtime("delay between polls of an asynchronous task"),
    "max_polls": _runtime("polls of an asynchronous task before this run stops waiting for it"),
    "cache_dir": _runtime("cache root for pinned sources and compiled artifacts"),
    "source_mirrors": _runtime("local mirrors of pinned sources"),
    "workers": _runtime("parallel simulation workers"),
    "lanes": _runtime("parallel episode lanes of an interactive benchmark"),
}

COMMON_MODEL_OPTIONS: dict[str, Option] = {
    name: option.resolved("runtime") for name, option in COMMON_OPTIONS.items()
}

COMMON_BENCHMARK_OPTIONS: dict[str, Option] = {
    **{name: option.resolved("runtime") for name, option in COMMON_OPTIONS.items()},
    "limit": Option(int, minimum=1, scope="cases", description="evaluate at most this many cases, in official order"),
    "max_turns": Option(scope="cases", description="truncate an interactive episode after this many turns"),
}


def declared_options(cls: type) -> dict[str, Option]:
    """Options declared on ``cls`` and its bases, subclasses overriding, in declaration order."""
    merged: dict[str, Option] = {}
    for base in reversed(cls.__mro__):
        own = vars(base).get("options")
        if own is None:
            continue
        if not isinstance(own, Mapping):
            raise TypeError(f"{base.__name__}.options must map option names to Option declarations")
        for name, option in own.items():
            if not isinstance(option, Option):
                raise TypeError(f"{base.__name__}.options[{name!r}] must be an Option, got {type(option).__name__}")
            merged[str(name)] = option
    return merged


def option_schema(cls: type, *, common: Mapping[str, Option], default_scope: str,
                  allowed: Iterable[str]) -> dict[str, Option]:
    """The complete schema of an adapter class: common options first, then its own declarations."""
    allowed = tuple(allowed)
    schema = dict(common)
    for name, option in declared_options(cls).items():
        if option.scope is not None and option.scope not in allowed:
            raise ValueError(f"{cls.__name__}.options[{name!r}]: scope {option.scope!r} is not one of "
                             + ", ".join(allowed))
        schema[name] = option.resolved(option.scope or default_scope)
    return schema


def check_options(owner: str, schema: Mapping[str, Option], options: Mapping[str, Any]) -> None:
    """Reject unknown names, missing required options and values of the wrong type."""
    unknown = sorted(str(key) for key in options if key not in schema)
    if unknown:
        raise ValueError(f"{owner}: unknown option(s) {', '.join(unknown)}; declared options: "
                         + (", ".join(sorted(schema)) or "(none)"))
    for name, option in schema.items():
        if option.required or name in options:
            option.validate(f"{owner}: option {name!r}", options.get(name))


def describe(schema: Mapping[str, Option], *, include_common: bool = False) -> dict[str, dict[str, Any]]:
    """A JSON view of a schema for `catalog show`; common options are omitted unless asked for."""
    return {name: option.to_dict() for name, option in schema.items()
            if include_common or name not in COMMON_OPTIONS and name != "limit"}


__all__ = [
    "BENCHMARK_SCOPES",
    "COMMON_BENCHMARK_OPTIONS",
    "COMMON_MODEL_OPTIONS",
    "COMMON_OPTIONS",
    "MODEL_SCOPES",
    "Option",
    "SCOPES",
    "check_options",
    "declared_options",
    "describe",
    "option_schema",
]

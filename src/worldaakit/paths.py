"""Data and weight roots.

Benchmarks read raw data below ``$WORLDAAKIT_DATA`` and checkpoints below
``$WORLDAAKIT_MODELS``. An adapter declares path options with defaults such as
``options = {"data": Option(path=True, default="$WORLDAAKIT_DATA/vbench2")}``; an explicit
option of the same name always wins.
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DIRS = {"WORLDAAKIT_DATA": "worldaakit_data", "WORLDAAKIT_MODELS": "worldaakit_models"}
ROOTS = {"$" + name: name for name in DEFAULT_DIRS}


def load_env(path: str | Path | None = None) -> None:
    """Load project settings, anchoring file-provided asset roots beside the dotenv file."""
    target = Path(path).expanduser().absolute() if path else Path.cwd() / ".env"
    if not target.is_file():
        if path:
            raise FileNotFoundError(f"env file not found: {target}")
        return
    from dotenv import load_dotenv

    inherited = set(os.environ)
    load_dotenv(target, override=False)
    for name in DEFAULT_DIRS.keys() - inherited:
        value = os.environ.get(name)
        if value:
            os.environ[name] = os.path.abspath(target.parent / Path(value).expanduser())


@dataclass(frozen=True)
class PathRoots:
    """Resolved data and weight directories of one suite, including inherited defaults."""

    data: Path | None
    models: Path | None

    @classmethod
    def capture(cls, *, data_root=None, models_root=None) -> PathRoots:
        def selected(value, token):
            return Path(os.path.expandvars(str(value))).expanduser().absolute() if value is not None else root(token)

        return cls(selected(data_root, "$WORLDAAKIT_DATA"), selected(models_root, "$WORLDAAKIT_MODELS"))

    @contextmanager
    def activate(self):
        token = active_roots.set(self)
        try:
            yield
        finally:
            active_roots.reset(token)

    def environment(self, base) -> dict[str, str]:
        env = dict(base)
        for name, value in (("WORLDAAKIT_DATA", self.data), ("WORLDAAKIT_MODELS", self.models)):
            if value is None:
                env.pop(name, None)
            else:
                env[name] = str(value)
        return env


active_roots: ContextVar[PathRoots | None] = ContextVar("worldaakit_path_roots", default=None)


def process_environment(roots: PathRoots | None = None) -> dict[str, str]:
    """Pass the active paths to another interpreter without changing the controller environment."""
    selected = roots or active_roots.get() or PathRoots.capture()
    return selected.environment(os.environ)


def expand_environment(value: str, *, roots: PathRoots | None = None) -> str:
    """Expand variables and literal ${VAR:-default} fallbacks once, without a shell."""
    if "$" not in value:
        return value
    scoped = roots or active_roots.get()
    env = scoped.environment(os.environ) if scoped is not None else os.environ

    def variable(match):
        name, separator, default = match[1].strip("{}").partition(":-")
        if name in ("DATA", "MODELS") and (value == match[0] or value.startswith(match[0] + "/")):
            raise ValueError(f"Unknown root ${name}. Use $WORLDAAKIT_{name} instead.")
        if separator and not env.get(name):
            return default
        if name in DEFAULT_DIRS:
            return str(Path(env.get(name) or DEFAULT_DIRS[name]).expanduser().absolute())
        return env.get(name, match[0])

    return re.sub(r"\$(\w+|\{[^{}]*\})", variable, value)


def configure(*, data_root: str | Path | None = None, models_root: str | Path | None = None) -> None:
    """Set the roots for this process and every worker it starts."""
    for variable, value in (("WORLDAAKIT_DATA", data_root), ("WORLDAAKIT_MODELS", models_root)):
        if value is not None:
            os.environ[variable] = str(Path(os.path.expandvars(str(value))).expanduser().absolute())


def root(token: str, *, roots: PathRoots | None = None) -> Path | None:
    scoped = roots or active_roots.get()
    variable = ROOTS[token]
    if scoped is not None:
        return {"WORLDAAKIT_DATA": scoped.data, "WORLDAAKIT_MODELS": scoped.models}[variable]
    return Path(os.environ.get(variable) or DEFAULT_DIRS[variable]).expanduser().absolute()


def resolve(value: str | Path, *, name: str = "path", roots: PathRoots | None = None) -> Path:
    """Expand asset roots, environment variables and the home directory, preserving symlinks."""
    text = str(value).strip()
    prefix, separator, rest = text.partition("/")
    if prefix.startswith("${") and prefix.endswith("}") and prefix[2:-1] in DEFAULT_DIRS:
        text = "$" + prefix[2:-1] + separator + rest
    if not text:
        raise ValueError(f"{name} must be a non-empty filesystem path")
    for token, variable in ROOTS.items():
        if text == token or text.startswith(token + "/"):
            base = root(token, roots=roots)
            if base is None:
                flag = variable.removeprefix("WORLDAAKIT_").lower()
                raise ValueError(
                    f"{name} defaults to {text}; set {variable} (or --{flag}-root), "
                    f"or pass the option explicitly"
                )
            return Path(os.path.abspath(str(base) + expand_environment(text[len(token):], roots=roots)))
    return Path(os.path.abspath(Path(expand_environment(text, roots=roots)).expanduser()))


def logical(value: str | Path, *, roots: PathRoots | None = None) -> str:
    """Express a path relative to a configured root, so identities survive moving the roots."""
    path = resolve(value, roots=roots)
    # Cache identities use stable short tokens, independent of configuration syntax.
    for root_token, variable in ROOTS.items():
        base = root(root_token, roots=roots)
        if base is not None and path.is_relative_to(base):
            token = "$" + variable.removeprefix("WORLDAAKIT_")
            relative = path.relative_to(base).as_posix()
            return token if relative == "." else f"{token}/{relative}"
    return str(value)


def default_checkpoint(cls: type) -> None:
    """Give a model class a ``checkpoint`` path option defaulting to ``$WORLDAAKIT_MODELS/<org>/<name>`` when
    its ``default_checkpoint_repo`` names a Hugging Face repository; other classes get no default. A class that
    declares ``checkpoint`` itself keeps its declaration."""
    from .options import Option

    own = dict(vars(cls).get("options", {}))
    if "checkpoint" not in own:
        repo = getattr(cls, "default_checkpoint_repo", "") or ""
        repository = re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        own["checkpoint"] = Option(path=True, default=f"$WORLDAAKIT_MODELS/{repo}" if repository else None)
        cls.options = own


def adapter_path(adapter: Any, name: str, *, required: bool = True) -> Path | None:
    """An option of ``adapter`` as a path, falling back to its declared default."""
    option = adapter.option_schema().get(name)
    value = adapter.options.get(name, option.default if option is not None else None)
    if value is None:
        if required:
            raise ValueError(f"{adapter.id} requires option {name!r}")
        return None
    return resolve(value, name=f"{adapter.id}.{name}", roots=getattr(adapter, "_path_roots", None))


def requirement(adapter: Any) -> dict[str, Any]:
    """A setup requirement listing the adapter's path options with defaults; unresolved roots show as missing."""
    entries = []
    for name, option in adapter.option_schema().items():
        if not option.path or option.default is None:
            continue
        try:
            entries.append(str(adapter_path(adapter, name)))
        except ValueError as error:
            entries.append(f"{name}: {error}")
    return {f"paths-{adapter.id}": {"kind": "core", "paths": entries}} if entries else {}


__all__ = ["ROOTS", "adapter_path", "configure", "load_env", "logical", "requirement", "resolve", "root"]

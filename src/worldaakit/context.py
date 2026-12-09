"""The adapter-facing execution contract and run-owned state directories."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Callable, ContextManager, TYPE_CHECKING, Any, Mapping, Protocol, Sequence

if TYPE_CHECKING:
    from .contracts import ArtifactBundle, Endpoint, Port, Request
    from ._engine.runtime import CommandResult, ManagedProcess


class CommandFailed(RuntimeError):
    """``context.command`` or a framework-managed service exited with an error."""


class RuntimeCancelled(RuntimeError):
    """Execution was cancelled; callers must not retry it as a task failure."""


class Model(Protocol):
    """The model a benchmark talks to in ``turns()`` or ``rollout()``.

    Inputs and outputs are named by the benchmark's own ports; the framework renames
    them through the planner binding, builds and validates the ``Request`` and
    validates the answer; inputs the model does not consume are dropped. ``ports``
    holds the model's bound ports by the benchmark's names, so a benchmark reads what
    the model declared about a value (``ports["actions"].constraints["chunk"]``);
    ``identity`` names the model that answers (id, version, identity options).
    """

    endpoint: Endpoint
    ports: Mapping[str, Port]
    identity: Mapping[str, Any] | None

    def reset(self, session_id: str) -> None:
        """Start a new episode; stateful endpoints drop their memory."""
        ...

    def invoke(
        self, inputs: Mapping[str, Any], *, turn: int | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> ArtifactBundle:
        """One call. ``parameters`` override the run's parameters for this call only."""
        ...

    def invoke_many(
        self, batch: Sequence[Mapping[str, Any]], *,
        parameters: Mapping[str, Any] | Sequence[Mapping[str, Any] | None] | None = None,
    ) -> tuple[ArtifactBundle, ...]:
        """Independent calls, batched; ``parameters`` is one mapping for all or one per call."""
        ...

    def serve(self) -> ContextManager[str]:
        """This handle on a loopback URL while the block runs, for an official harness that asks
        for actions from its own process: there ``worldaakit.api.channel.connect(url)`` returns
        a client with the same ``invoke``/``reset``, taking plain values."""
        ...


class RunContext(Protocol):
    """Paths and execution helpers available to models and benchmarks.

    State belongs to the run; work directories may be private to a worker or
    rollout lane. Runtime management and native shutdown remain engine-owned.
    """

    run_dir: Path
    rank: int
    world_size: int
    # The run's generation parameters and, inside an interaction, the bound model endpoint.
    parameters: Mapping[str, Any]
    endpoint: Endpoint | None
    protocol: str | None

    @property
    def work_dir(self) -> Path: ...

    def child(self, work_dir: str | Path) -> RunContext:
        """The same run with a private work directory, e.g. for a rollout lane or task slot."""
        ...

    def state_dir(self, name: str) -> Path:
        """Create a named directory under this run's persistent state root."""
        ...

    def log(self, message: str) -> None:
        """One user-facing line in the run's progress output (not a progress count)."""
        ...

    def output_path(self, request: Request, filename: str) -> Path: ...

    def record_prediction(self, request: Request, result: ArtifactBundle) -> ArtifactBundle: ...

    def report_progress(
        self, completed: int, total: int | None = None, *,
        description: str = "", source: str = "default", unit: str = "items",
    ) -> None: ...

    def command(
        self, arguments: list[str] | tuple[str, ...], *, runtime: str = "core", name: str = "adapter",
        cwd: str | Path | None = None, environment: Mapping[str, str] | None = None,
        python: bool = False, timeout_seconds: float | None = None,
        inactivity_timeout_seconds: float | None = None,
        progress_startup_timeout_seconds: float | None = None,
    ) -> CommandResult: ...

    def start_process(
        self, arguments: Sequence[str], *, runtime: str = "core", name: str = "service",
        cwd: str | Path | None = None, environment: Mapping[str, str] | None = None,
        python: bool = False,
    ) -> ManagedProcess: ...

    def call(
        self, target: Callable[..., Any] | str, payload: Any, *, runtime: str = "core", name: str = "call",
        cwd: str | Path | None = None, environment: Mapping[str, str] | None = None,
        timeout_seconds: float | None = None, launcher: str = "python",
        nproc_per_node: int = 1, with_context: bool = False,
        work_dir: str | Path | None = None, native_record: str | Path | None = None,
    ) -> Any: ...


def _relative_name(name: str) -> Path:
    if not isinstance(name, str):
        raise TypeError("state directory name must be a string")
    if (
        not name or "\x00" in name or "\\" in name
        or Path(name).is_absolute() or PureWindowsPath(name).drive
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError("state directory name must be a nonempty relative path without '.' or '..'")
    return Path(name)


def state_dir(root: str | Path, name: str) -> Path:
    """Create ``root/name`` without allowing a path or existing symlink to escape root."""
    relative = _relative_name(name)
    root = Path(root).expanduser().resolve()
    directory = (root / relative).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("state directory must stay within its root")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


__all__ = ["CommandFailed", "Model", "RunContext", "RuntimeCancelled", "state_dir"]

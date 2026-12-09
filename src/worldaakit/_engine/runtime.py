from __future__ import annotations

import os
import json
import math
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..context import CommandFailed, RuntimeCancelled
from ..contracts import RuntimeSpec
from ..io import stable_hash
from ..paths import active_roots, process_environment
from .progress import progress


@dataclass(frozen=True)
class CommandResult:
    command: tuple[str, ...]
    returncode: int
    duration_seconds: float
    stdout: str
    stderr: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": list(self.command),
            "returncode": self.returncode,
            "duration_seconds": self.duration_seconds,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


class CommandStalled(TimeoutError):
    """The process is alive but its explicit semantic progress stopped."""


def _owned_listener(pid, host, port, proc_root=Path('/proc')):
    """Linux readiness without sending an invalid request to a WebSocket server.

    Return None when procfs is unavailable, retaining the portable TCP fallback.
    A port owned by an unrelated process must not satisfy service readiness.
    """
    process = proc_root / str(pid)
    tables = [process/'net/tcp', process/'net/tcp6']
    if not tables[0].is_file():
        return None
    inodes = set()
    try:
        for table in tables:
            if not table.exists():
                continue
            for line in table.read_text().splitlines()[1:]:
                fields = line.split()
                if len(fields) < 10 or fields[3] != '0A':
                    continue
                address, local_port = fields[1].split(':')
                if int(local_port, 16) != port:
                    continue
                raw = bytes.fromhex(address)
                if len(raw) == 4:
                    bound = socket.inet_ntop(socket.AF_INET, raw[::-1])
                else:
                    raw = b''.join(raw[i:i+4][::-1] for i in range(0, 16, 4))
                    bound = socket.inet_ntop(socket.AF_INET6, raw)
                allowed = {host, '0.0.0.0', '::'}
                if host == 'localhost':
                    allowed.update(('127.0.0.1', '::1'))
                if bound in allowed:
                    inodes.add(fields[9])
        if not inodes:
            return False
        pending, visited = [pid], set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            directory = proc_root / str(current)
            try:
                for fd in (directory/'fd').iterdir():
                    try:
                        link = os.readlink(fd)
                    except FileNotFoundError:
                        continue
                    if link.startswith('socket:[') and link[8:-1] in inodes:
                        return True
                for children in (directory/'task').glob('*/children'):
                    pending.extend(int(value) for value in children.read_text().split())
            except FileNotFoundError:
                continue
        return False
    except (OSError, ValueError):
        return None


class ManagedProcess:
    """A framework-owned service with logs and whole-process-group cleanup."""
    def __init__(self, process, arguments, stdout_path, stderr_path, started, *, cancelled=None):
        self.process = process
        self.arguments = tuple(arguments)
        self.stdout_path = Path(stdout_path)
        self.stderr_path = Path(stderr_path)
        self.started = started
        self.closed = False
        self.cancelled = cancelled

    @property
    def pid(self):
        return self.process.pid

    def check_cancelled(self):
        if self.cancelled is not None and self.cancelled.is_set():
            raise RuntimeCancelled("runtime cancelled")

    def wait_for_port(self, host, port, timeout_seconds=600, *, verify_owner=False):
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            self.check_cancelled()
            if self.process.poll() is not None:
                detail = self.stderr_path.read_text(errors="replace")[-2000:]
                raise CommandFailed(f"service exited {self.process.returncode} before readiness: {detail}")
            listening = _owned_listener(self.pid, host, port) if verify_owner else None
            if listening:
                return
            if listening is False:
                time.sleep(0.2)
                continue
            try:
                with socket.create_connection((host, int(port)), timeout=1):
                    return
            except OSError:
                time.sleep(0.2)
        self.check_cancelled()
        raise TimeoutError(f"service did not become ready on {host}:{port} within {timeout_seconds}s")

    def close(self):
        if self.closed:
            return
        self.closed = True
        RuntimeExecutor._cleanup(self.process, self.stdout_path.stem)

    def result(self):
        return CommandResult(command=self.arguments, returncode=self.process.returncode,
                             duration_seconds=time.monotonic() - self.started,
                             stdout=str(self.stdout_path), stderr=str(self.stderr_path))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ProgressReader:
    """Read only the explicit JSONL progress channel; arbitrary logs are not parsed."""

    def __init__(self, path: Path, callback):
        self.path, self.callback = path, callback
        self.offset = 0
        self.pending = b""

    def poll(self):
        try:
            with self.path.open("rb") as stream:
                if stream.seek(0, os.SEEK_END) < self.offset:
                    self.offset, self.pending = 0, b""
                stream.seek(self.offset)
                chunk = stream.read(65536)
                self.offset = stream.tell()
        except FileNotFoundError:
            self.offset, self.pending = 0, b""
            return  # A missing progress channel must not stop the worker.
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        if len(self.pending) > 4096:
            self.pending = b""  # Invalid oversized events carry no progress.
        for line in lines:
            if len(line) > 4096:
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or "completed" not in event:
                    continue
                if set(event) - {"completed", "total", "description", "unit"}:
                    continue
                self.callback(event)
            except (ValueError, TypeError, OSError):
                continue


class RuntimeExecutor:
    def __init__(self, runtime: RuntimeSpec):
        self.runtime = runtime
        self._path_roots = active_roots.get()
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Wake all commands, including shard commands running in pool threads."""
        self._cancelled.set()

    @staticmethod
    def _cleanup(process, name: str) -> None:
        # The shell/conda parent may already have exited while its server lives.
        # Always address our own process group, never a name or all GPU processes.
        deadline = time.monotonic() + 2.0
        while True:
            process.poll()
            try:
                os.killpg(process.pid, signal.SIGTERM)
                break
            except ProcessLookupError:
                process.wait()
                return
            except PermissionError:
                # macOS can report EPERM while the leader is exiting, before
                # waitpid can reap it. Do not mistake that race for cleanup.
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        progress(name, "reaping command process group...")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            process.poll()  # reap the direct child before testing the group
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass  # Keep checking until disappearance or the bounded kill.
            time.sleep(0.05)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()

    def fingerprint(self) -> str:
        return stable_hash(
            {
                "runtime": self.runtime.to_dict(),
                "python": sys.version,
                "platform": platform.platform(),
            }
        )

    def _command(
        self, command: Sequence[str], cwd: str | Path | None
    ) -> tuple[list[str], str | Path | None]:
        values = list(command)
        if self.runtime.kind == "core":
            if values and values[0] == "python":
                values[0] = str(self.runtime.options.get("python", sys.executable))
            return values, cwd
        if self.runtime.kind == "conda":
            conda = shutil.which("conda")
            env_name = self.runtime.options.get("env_name")
            prefix = self.runtime.options.get("prefix")
            if not conda or not (env_name or prefix):
                raise RuntimeError("conda runtime requires conda and options.env_name or prefix")
            if values and values[0] == "python":
                values[0] = str(self.runtime.options.get("python", "python"))
            return [
                conda,
                "run",
                "--no-capture-output",
                "--prefix" if prefix else "-n",
                str(prefix or env_name),
                *values,
            ], cwd
        if self.runtime.kind == "venv":
            root = self.runtime.options.get("path")
            python = self.runtime.options.get("python")
            executable = Path(str(python or (Path(str(root)) / "bin" / "python")))
            executable = Path(os.path.expandvars(str(executable))).expanduser()
            if not executable.is_file():
                raise RuntimeError(f"venv Python executable not found: {executable}")
            if values and values[0] == "python":
                values[0] = str(executable)
            return values, cwd
        raise RuntimeError(f"unsupported runtime kind: {self.runtime.kind}")

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None,
        log_dir: str | Path,
        name: str,
        environment: Mapping[str, str] | None = None,
        timeout_seconds: float | None = None,
        inactivity_timeout_seconds: float | None = None,
        progress_startup_timeout_seconds: float | None = None,
        on_progress=None,
    ) -> CommandResult:
        timeout = timeout_seconds if timeout_seconds is not None else self.runtime.options.get("timeout_seconds")
        if timeout is not None and float(timeout) <= 0:
            raise ValueError("timeout_seconds must be positive")
        for key, value in (("inactivity_timeout_seconds", inactivity_timeout_seconds),
                           ("progress_startup_timeout_seconds", progress_startup_timeout_seconds)):
            if value is not None and (isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0):
                raise ValueError(f"{key} must be finite and positive")
        activity = {"completed": 0.0, "last_at": time.monotonic(), "started": False, "description": ""}

        def progress_event(event):
            # Observation must not change the callback contract for other adapters.
            if on_progress is not None:
                on_progress(event)
            completed, total = event.get("completed"), event.get("total")
            if (isinstance(completed, bool) or not isinstance(completed, (int, float))
                    or not math.isfinite(completed) or completed < 0):
                return
            if total is not None and (isinstance(total, bool) or not isinstance(total, (int, float))
                    or not math.isfinite(total) or total < completed):
                return
            if completed > activity["completed"]:
                activity.update(completed=completed, last_at=time.monotonic(), started=True,
                                description=str(event.get("description", "")))

        monitor_progress = (inactivity_timeout_seconds is not None
                            or progress_startup_timeout_seconds is not None)
        service = self.start(command, cwd=cwd, log_dir=log_dir, name=name, environment=environment,
                             on_progress=progress_event if monitor_progress else on_progress)
        activity["last_at"] = service.started
        try:
            deadline = None if timeout is None else service.started + float(timeout)
            while True:
                if service.progress_reader is not None:
                    service.progress_reader.poll()
                if self._cancelled.is_set():
                    raise RuntimeCancelled("runtime cancelled")
                # Completion takes precedence over a deadline observed at the same poll.
                if service.process.poll() is not None:
                    break
                idle_limit = (inactivity_timeout_seconds if activity["started"]
                              else progress_startup_timeout_seconds or inactivity_timeout_seconds)
                if idle_limit is not None and time.monotonic() - activity["last_at"] >= float(idle_limit):
                    detail = {"reason": "semantic_progress_stalled", "pid": service.pid,
                              "last_completed": activity["completed"], "description": activity["description"],
                              "idle_seconds": time.monotonic() - activity["last_at"],
                              "limit_seconds": float(idle_limit), "stdout": str(service.stdout_path),
                              "stderr": str(service.stderr_path)}
                    service.stdout_path.with_suffix(".watchdog.json").write_text(json.dumps(detail, indent=2))
                    raise CommandStalled(f"no semantic progress for {idle_limit}s; see {service.stdout_path}")
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise subprocess.TimeoutExpired(command, float(timeout))
                try:
                    service.process.wait(timeout=0.2 if remaining is None else min(0.2, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
            result = service.result()
            if result.returncode:
                raise CommandFailed(f"command failed with exit code {result.returncode}; see {result.stderr}")
            return result
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f"command timed out after {timeout}s") from error
        finally:
            try:
                service.close()
            finally:
                if service.progress_reader is not None:
                    service.progress_reader.poll()

    def start(self, command, *, cwd, log_dir, name, environment=None, on_progress=None) -> ManagedProcess:
        arguments, host_cwd = self._command(command, cwd)
        target = Path(log_dir)
        target.mkdir(parents=True, exist_ok=True)
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("process log name must be a single safe path component")
        original = name
        attempt = 1
        while (target / f"{name}.stdout.log").exists() or (target / f"{name}.stderr.log").exists():
            attempt += 1
            name = f"{original}.attempt-{attempt}"
        stdout_path = target / f"{name}.stdout.log"
        stderr_path = target / f"{name}.stderr.log"
        env = {
            **process_environment(self._path_roots),
            **{
                str(key): str(value)
                for key, value in dict(
                    self.runtime.options.get("environment", {})
                ).items()
            },
            **{str(key): str(value) for key, value in dict(environment or {}).items()},
        }
        reader = None
        if on_progress is not None:
            progress_path = (target / f"{name}.progress.jsonl").resolve()
            progress_path.write_text("")
            env["WORLDAAKIT_PROGRESS_FILE"] = str(progress_path)
            reader = ProgressReader(progress_path, on_progress)
        started = time.monotonic()
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            if self._cancelled.is_set():
                raise RuntimeCancelled("runtime cancelled")
            process = subprocess.Popen(
                arguments,
                cwd=host_cwd,
                env=env,
                stdout=stdout,
                stderr=stderr,
                text=True,
                start_new_session=True,
            )
        service = ManagedProcess(process, arguments, stdout_path, stderr_path, started,
                                 cancelled=self._cancelled)
        service.progress_reader = reader
        return service


@contextmanager
def managed_runtimes(executors):
    """Cancel shard threads before their pool starts waiting during unwinding."""
    executors = tuple(executors)
    previous = {}

    def interrupt(signum, frame):
        for executor in executors:
            executor.cancel()
        # Allow one bounded cleanup to finish even if Ctrl+C is pressed again.
        for number in previous:
            signal.signal(number, signal.SIG_IGN)
        progress("runtime", "received exit signal, stopping active workers and judge services...")
        raise KeyboardInterrupt(f"received signal {signum}")

    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.getsignal(number)
            signal.signal(number, interrupt)
    try:
        yield
    finally:
        for executor in executors:
            executor.cancel()
        for number, handler in previous.items():
            signal.signal(number, handler)


__all__ = ["CommandFailed", "CommandResult", "ManagedProcess", "RuntimeCancelled", "RuntimeExecutor"]

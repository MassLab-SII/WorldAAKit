"""Execute a native Python entrypoint and persist its actual import origins.

A harness wraps every simulator or policy command with ``audited_entry``; the wrapped process
records which files it imported, at exit and at each ``checkpoint`` its code requests.
"""
from __future__ import annotations

import argparse
import atexit
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import threading
import traceback
import uuid


def audited_entry(arguments, record, *, hooks=()):
    """Python arguments that run ``arguments`` (a script and its arguments, or ``-m module``)
    with an import audit written to ``record``. ``hooks`` are module-level context-manager
    factories entered in the audited process around the command (progress, rendering setup)."""
    from .._engine.invocation import target_name

    return ["-m", "worldaakit._engine.worker", "--native", "--record", str(record),
            *(item for hook in hooks for item in ("--hook", target_name(hook))), "--", *arguments]


def checkpoint(phase):
    """Persist this process's import record now, labelled ``phase``. Call it before a native
    engine may terminate the process without running Python ``finally`` blocks."""
    record = getattr(sys, "_worldaakit_record_imports", None)
    if not callable(record):
        raise RuntimeError("not running under audited_entry")
    return record(phase)


def bound_failure_exit(error, *, timeout_seconds=30, preserve_at_shutdown=False):
    """Bound shutdown after an uncaught error in an audited native process.

    Normal exits keep their status. If native threads or finalizers stall after
    an error, persist its traceback and force the original nonzero exit status.
    ``preserve_at_shutdown`` also protects the error from native exit callbacks
    that terminate the interpreter with a success status. Outside
    ``audited_entry`` this does nothing.
    """
    code = 130 if isinstance(error, KeyboardInterrupt) else 1
    if isinstance(error, SystemExit):
        code = error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
    record = getattr(sys, "_worldaakit_record_path", None)
    if code == 0 or record is None:
        return
    from .episodes import atomic_json

    checkpoint("native_exception")
    failure = {"status": "forced_after_native_error", "error_type": type(error).__name__,
               "exit_code": code, "timeout_seconds": timeout_seconds,
               "traceback": "".join(traceback.format_exception(error))}

    def exit_failed(status="forced_after_native_error"):
        try:
            atomic_json(Path(record).with_suffix(".failed-exit.json"), {**failure, "status": status})
        finally:
            os._exit(code)

    if preserve_at_shutdown:
        atexit.register(exit_failed, "preserved_native_error")

    # A normal interpreter exit does not wait for this daemon. Only an already
    # failed process still alive after the grace period takes the forced path.
    timer = threading.Timer(timeout_seconds, exit_failed)
    timer.daemon = True
    timer.start()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--hook", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("native entry requires a Python script or -m module")
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    def record_imports(phase="python_finally"):
        origins, parents = {}, {}
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if not isinstance(file, str) or file.startswith("<"):
                continue
            path = Path(file).absolute()
            parent = str(path.parent)
            if parent not in parents:
                parents[parent] = str(path.parent.resolve())
            origins[name] = str(Path(parents[parent]) / path.name)
        args.record.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.record.with_name(args.record.name + f".{uuid.uuid4().hex}.tmp")
        record = {"python": sys.executable, "prefix": sys.prefix, "command": command,
                  "origins": origins, "capture_phase": phase}
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(args.record)
        return record

    # Native engines can terminate in C++ before Python finally/atexit runs.
    # Their integration calls this hook immediately before native shutdown.
    sys._worldaakit_record_imports = record_imports
    sys._worldaakit_record_path = str(args.record)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, lambda _signum, _frame: record_imports("checkpoint_request"))
    from worldaakit._engine.worker import resolve_target
    activity = ExitStack()
    try:
        with activity:
            for target in args.hook:
                activity.enter_context(resolve_target(target)())
            if command[0] == "-m":
                sys.argv = [command[1], *command[2:]]
                runpy.run_module(command[1], run_name="__main__", alter_sys=True)
            else:
                script = Path(command[0]).resolve()
                sys.path.insert(0, str(script.parent))
                sys.argv = [str(script), *command[1:]]
                runpy.run_path(str(script), run_name="__main__")
    finally:
        record_imports()


if __name__ == "__main__":
    main()

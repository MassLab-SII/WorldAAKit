from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit._engine.runtime import CommandFailed, RuntimeExecutor, managed_runtimes
from worldaakit.contracts import RuntimeSpec
from worldaakit.runner import LocalContext, runtime_executors
from worldaakit.runtime import Runtime, compile_runtime


class RuntimeTest(unittest.TestCase):
    def test_external_program_runtime_checks_dependencies_without_worker_import(self):
        class Adapter:
            id = "runtime-contract"
            options = {"environment": sys.executable}
            runtime = Runtime(isolate=False, imports=("json",))

            def runtime_for_run(self):
                return self.runtime

            @staticmethod
            def path(name):
                return name

        compiled = compile_runtime(Adapter())
        requirement = compiled.requirements["runtime-runtime-contract"]
        self.assertEqual(requirement["kind"], "core")
        self.assertEqual(requirement["python"], sys.executable)
        self.assertEqual(requirement["imports"], ["json"])
        self.assertEqual(requirement.get("python_checks", []), [])
        self.assertNotIn("worldaakit._engine.worker", str(requirement))

    def test_external_program_runtime_executes_without_framework_in_python39(self):
        legacy_python = os.environ.get("WORLDAAKIT_TEST_PYTHON39")
        if not legacy_python or not Path(legacy_python).is_file():
            self.skipTest("set WORLDAAKIT_TEST_PYTHON39 to an existing Python 3.9 interpreter")
        with tempfile.TemporaryDirectory() as directory:
            class Adapter:
                id = "native-runtime"
                options = {"environment": legacy_python}
                runtime = Runtime(isolate=False, imports=("json",))

                def runtime_for_run(self):
                    return self.runtime

                @staticmethod
                def path(name):
                    return name

            benchmark = Adapter()
            requirements = compile_runtime(benchmark).requirements
            requirement = requirements["runtime-native-runtime"]
            self.assertNotIn("worldaakit._engine.worker", str(requirement))
            context = LocalContext(directory, history_root=directory)
            context._active_executors = runtime_executors(SimpleNamespace(runtimes={}), requirements)
            code = ("import importlib.util,json,sys; "
                    "print(json.dumps([sys.version_info.major,sys.version_info.minor,sys.executable, "
                    "importlib.util.find_spec('worldaakit') is None]))")
            result = context.command(["-c", code], runtime="runtime-native-runtime", python=True,
                                    cwd=directory, name="native-success")
            self.assertEqual(result.returncode, 0)
            record = json.loads(Path(result.stdout).read_text().strip())
            self.assertEqual(record[:2], [3, 9])
            self.assertEqual(record[2], legacy_python)
            self.assertTrue(record[3])
            with self.assertRaises(CommandFailed):
                context.command(["-c", "raise SystemExit(7)"], runtime="runtime-native-runtime",
                                python=True, cwd=directory, name="native-failure")

    def test_external_program_runtime_executes_by_conda_name_without_framework(self):
        environment = os.environ.get("WORLDAAKIT_TEST_CONDA_ENV")
        if not environment:
            self.skipTest("set WORLDAAKIT_TEST_CONDA_ENV to an existing Python 3.9 conda environment")
        with tempfile.TemporaryDirectory() as directory:
            class Adapter:
                id = "native-conda-runtime"
                options = {"environment": environment}
                runtime = Runtime(isolate=False, imports=("json",))

                def runtime_for_run(self):
                    return self.runtime

                @staticmethod
                def path(name):
                    return name

            requirements = compile_runtime(Adapter()).requirements
            requirement = requirements["runtime-native-conda-runtime"]
            self.assertEqual(requirement["kind"], "conda")
            self.assertEqual(requirement["env_name"], environment)
            self.assertNotIn("worldaakit._engine.worker", str(requirement))
            context = LocalContext(directory, history_root=directory)
            context._active_executors = runtime_executors(SimpleNamespace(runtimes={}), requirements)
            code = ("import importlib.util,json,sys; "
                    "print(json.dumps([sys.version_info.major,sys.version_info.minor,sys.executable, "
                    "importlib.util.find_spec('worldaakit') is None]))")
            result = context.command(["-c", code], runtime="runtime-native-conda-runtime", python=True,
                                    cwd=directory, name="native-conda-success")
            record = json.loads(Path(result.stdout).read_text().strip())
            self.assertEqual(record[:2], [3, 9])
            self.assertTrue(record[3])

    def test_core_runtime_uses_argument_arrays_and_captures_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            executor = RuntimeExecutor(RuntimeSpec())
            result = executor.run(
                ["python", "-c", "print('hello')"],
                cwd=None,
                log_dir=directory,
                name="command",
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(Path(result.stdout).read_text().strip(), "hello")

    def test_timeout_stops_the_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            executor = RuntimeExecutor(RuntimeSpec(options={"timeout_seconds": 0.05}))
            with self.assertRaisesRegex(TimeoutError, "timed out"):
                executor.run(
                    ["python", "-c", "import time; time.sleep(10)"],
                    cwd=None,
                    log_dir=directory,
                    name="timeout",
                )

    @pytest.mark.slow
    def test_sigterm_records_cancellation_and_reaps_service(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "cancel.py"
            script.write_text("\n".join([
                "import sys,time",
                "from pathlib import Path",
                "from worldaakit.runner import _termination_guard",
                "from worldaakit._engine.runtime import RuntimeExecutor, managed_runtimes",
                "from worldaakit.contracts import RuntimeSpec",
                "root=Path(sys.argv[1])",
                "executor=RuntimeExecutor(RuntimeSpec())",
                "try:",
                " with _termination_guard(root), managed_runtimes([executor]):",
                "  with executor.start(['python','-c','import time; time.sleep(60)'],cwd=root,log_dir=root,name='service') as child:",
                "   (root/'child.pid').write_text(str(child.pid))",
                "   time.sleep(60)",
                "except KeyboardInterrupt:",
                " raise SystemExit(130)",
            ]))
            process = subprocess.Popen([sys.executable, str(script), directory])
            try:
                deadline = time.monotonic() + 10
                while not (root / "child.pid").exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue((root / "child.pid").exists())
                child = int((root / "child.pid").read_text())
                process.send_signal(signal.SIGTERM)
                self.assertEqual(process.wait(timeout=15), 130)
                self.assertTrue((root / "cancelled.json").is_file())
                with self.assertRaises(ProcessLookupError):
                    os.kill(child, 0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    @staticmethod
    def _listener(path):
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(path))
        listener.listen(4)
        listener.settimeout(5)
        return listener

    @pytest.mark.slow
    def test_background_child_cleaned_after_success_failure_and_timeout(self):
        for mode in ("success", "failure", "timeout"):
            with (
                self.subTest(mode=mode),
                tempfile.TemporaryDirectory(dir="/tmp") as directory,
            ):
                root = Path(directory)
                with self._listener(root / "alive.sock") as listener:
                    child = root / "child.py"
                    child.write_text(
                        "import os, signal, socket, time\nfrom pathlib import Path\n"
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        "connection = socket.socket(socket.AF_UNIX)\n"
                        "connection.connect('alive.sock')\n"
                        "Path('child.pid').write_text(str(os.getpid()))\n"
                        "time.sleep(60)\n"
                    )
                    parent = (
                        "import subprocess, sys, time\nfrom pathlib import Path\n"
                        "subprocess.Popen([sys.executable, 'child.py'])\n"
                        "while not Path('child.pid').exists(): time.sleep(.01)\n"
                        + (
                            "time.sleep(60)"
                            if mode == "timeout"
                            else "sys.exit(1)"
                            if mode == "failure"
                            else "sys.exit(0)"
                        )
                    )
                    executor = RuntimeExecutor(RuntimeSpec())
                    try:
                        if mode == "success":
                            result = executor.run(
                                ["python", "-c", parent],
                                cwd=root,
                                log_dir=root,
                                name=mode,
                            )
                            self.assertEqual(result.returncode, 0)
                        else:
                            with self.assertRaises(
                                TimeoutError if mode == "timeout" else CommandFailed
                            ):
                                executor.run(
                                    ["python", "-c", parent],
                                    cwd=root,
                                    log_dir=root,
                                    name=mode,
                                    timeout_seconds=1 if mode == "timeout" else None,
                                )
                        connection, _ = listener.accept()
                        with connection:
                            connection.settimeout(3)
                            # Child holds this connection throughout its sleep.
                            # EOF verifies cleanup even when an orphan becomes a zombie.
                            self.assertEqual(connection.recv(1), b"")
                    finally:
                        if (root / "child.pid").exists():
                            try:
                                os.kill(
                                    int((root / "child.pid").read_text()),
                                    signal.SIGKILL,
                                )
                            except ProcessLookupError:
                                pass

    @pytest.mark.slow
    def test_signals_cancel_threaded_shards_without_killing_unrelated_process(self):
        for number in (signal.SIGINT, signal.SIGTERM):
            with (
                self.subTest(signal=number),
                tempfile.TemporaryDirectory(dir="/tmp") as directory,
            ):
                root = Path(directory)
                unrelated = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"],
                    start_new_session=True,
                )
                executors = [RuntimeExecutor(RuntimeSpec()) for _ in range(2)]
                previous = signal.getsignal(number)
                try:
                    with self._listener(root / "alive.sock") as listener:
                        with self.assertRaises(KeyboardInterrupt):
                            with (
                                managed_runtimes(executors),
                                ThreadPoolExecutor(2) as pool,
                            ):
                                for i, executor in enumerate(executors):
                                    pool.submit(
                                        executor.run,
                                        [
                                            "python",
                                            "-c",
                                            f"import os,time,socket; from pathlib import Path; c=socket.socket(socket.AF_UNIX); c.connect('alive.sock'); Path('{i}.pid').write_text(str(os.getpid())); time.sleep(60)",
                                        ],
                                        cwd=root,
                                        log_dir=root,
                                        name=str(i),
                                    )
                                deadline = time.monotonic() + 5
                                while len(list(root.glob("*.pid"))) < 2:
                                    if time.monotonic() > deadline:
                                        self.fail("workers did not start")
                                    time.sleep(0.02)
                                os.kill(os.getpid(), number)
                        self.assertEqual(signal.getsignal(number), previous)
                        self.assertIsNone(unrelated.poll())
                        for _ in executors:
                            connection, _ = listener.accept()
                            with connection:
                                connection.settimeout(3)
                                self.assertEqual(connection.recv(1), b"")
                finally:
                    for executor in executors:
                        executor.cancel()
                    unrelated.terminate()
                    unrelated.wait(timeout=5)

    def test_explicit_timeout_must_be_positive(self):
        with tempfile.TemporaryDirectory() as directory:
            executor = RuntimeExecutor(RuntimeSpec())
            with self.assertRaisesRegex(ValueError, "must be positive"):
                executor.run(
                    ["python", "-c", "pass"],
                    cwd=directory,
                    log_dir=directory,
                    name="invalid-timeout",
                    timeout_seconds=0,
                )

    def test_conda_runtime_uses_environment_python(self):
        executor = RuntimeExecutor(
            RuntimeSpec("worker", "conda", {"env_name": "model-env"})
        )
        with patch("worldaakit._engine.runtime.shutil.which", return_value="/conda"):
            command, cwd = executor._command(["python", "worker.py"], "/work")
        self.assertEqual(
            command,
            [
                "/conda",
                "run",
                "--no-capture-output",
                "-n",
                "model-env",
                "python",
                "worker.py",
            ],
        )
        self.assertEqual(cwd, "/work")

    def test_venv_runtime_uses_explicit_python(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "bin" / "python"
            python.parent.mkdir()
            python.write_text("", encoding="utf-8")
            executor = RuntimeExecutor(RuntimeSpec("worker", "venv", {"path": directory}))
            command, cwd = executor._command(["python", "--version"], None)
        self.assertEqual(command, [str(python), "--version"])
        self.assertIsNone(cwd)


if __name__ == "__main__":
    unittest.main()

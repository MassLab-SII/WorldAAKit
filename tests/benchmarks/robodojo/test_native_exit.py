from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from repo_paths import SRC

from worldaakit.benchmarks._backends.robodojo.diagnostics import execution_scope
from worldaakit.harness.audit import audited_entry

pytestmark = pytest.mark.slow


def run_entry(script):
    record = script.parent / "imports.json"
    args = audited_entry([str(script)], record, hooks=(execution_scope,))
    result = subprocess.run([sys.executable, *args], env={**os.environ, "PYTHONPATH": str(SRC)},
                            capture_output=True, text=True, timeout=5, check=False)
    return result, record


class NativeEntryTest(unittest.TestCase):
    def test_robodojo_failure_survives_native_zero_exit_callback(self):
        cases = (("RuntimeError('native action failed')", 1, "simulation_app.simulation_app"),
                 ("SystemExit(7)", 7, "isaacsim.simulation_app.simulation_app"))
        for failure, code, module_name in cases:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / 'failed_engine.py'
                script.write_text(
                    "import atexit, os, sys, types\n"
                    f"name = {module_name!r}\n"
                    "sys.modules[name] = types.ModuleType(name)\n"
                    "atexit.register(lambda: os._exit(0))\n"
                    f"raise {failure}\n"
                )
                result, record = run_entry(script)
                self.assertEqual(result.returncode, code)
                self.assertEqual(json.loads(record.read_text())['capture_phase'], 'python_finally')
                failure_record = json.loads(record.with_suffix('.failed-exit.json').read_text())
                self.assertEqual(failure_record['exit_code'], code)
                self.assertEqual(failure_record['status'], 'preserved_native_error')

    def test_robodojo_failure_exits_when_native_threads_stall(self):
        for failure, code in (("NativeFailure('model transport failed')", 1), ("SystemExit(7)", 7)):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / 'failed_engine.py'
                script.write_text(
                    "import threading\n"
                    "from worldaakit.harness import audit\n"
                    "guard = audit.bound_failure_exit\n"
                    "audit.bound_failure_exit = lambda error: guard(error, timeout_seconds=.2)\n"
                    "class NativeFailure(BaseException): pass\n"
                    "threading.Thread(target=threading.Event().wait, daemon=False).start()\n"
                    f"raise {failure}\n"
                )
                result, record = run_entry(script)
                self.assertEqual(result.returncode, code)
                imports = json.loads(record.read_text())
                self.assertEqual(imports['capture_phase'], 'python_finally')
                self.assertIn('threading', imports['origins'])
                failure_record = json.loads(record.with_suffix('.failed-exit.json').read_text())
                self.assertEqual(failure_record['exit_code'], code)
                self.assertEqual(failure_record['status'], 'forced_after_native_error')
                if code == 1:
                    self.assertIn('NativeFailure: model transport failed', result.stderr)
                    self.assertIn('NativeFailure: model transport failed', failure_record['traceback'])

    def test_robodojo_failure_preserves_evidence_when_cleanup_stalls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'failed_cleanup.py'
            script.write_text(
                "import os, threading\n"
                "from worldaakit.benchmarks._backends.robodojo import diagnostics\n"
                "from worldaakit.harness import audit\n"
                "guard = audit.bound_failure_exit\n"
                "audit.bound_failure_exit = lambda error: guard(error, timeout_seconds=.2)\n"
                "os.environ['WORLDAAKIT_ISAAC_RECEIPT'] = 'fixture'\n"
                "diagnostics.install = lambda: threading.Event().wait\n"
                "with diagnostics.execution_scope():\n"
                "    raise RuntimeError('cleanup stalled after failure')\n"
            )
            result, record = run_entry(script)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(record.read_text())['capture_phase'], 'native_exception')
            failure = json.loads(record.with_suffix('.failed-exit.json').read_text())
            self.assertIn('RuntimeError: cleanup stalled after failure', failure['traceback'])

    def test_robodojo_completed_entry_keeps_its_exit_status(self):
        for ending, code in (("pass", 0), ("raise SystemExit(0)", 0), ("raise SystemExit(9)", 9)):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / 'engine.py'
                script.write_text(ending + '\n')
                result, record = run_entry(script)
                self.assertEqual(result.returncode, code)
                self.assertEqual(json.loads(record.read_text())['capture_phase'], 'python_finally')
                self.assertFalse(record.with_suffix('.failed-exit.json').exists())

    def test_shutdown_hook_records_before_native_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'engine.py'
            script.write_text('import os,sys\nsys._worldaakit_record_imports("before_native_shutdown")\nos._exit(0)\n')
            record = root / 'imports.json'
            result = subprocess.run(
                [sys.executable, *audited_entry([str(script)], record)],
                env={**os.environ, 'PYTHONPATH': str(SRC)},
                check=False,
            )
            self.assertEqual(result.returncode, 0)
            data = json.loads(record.read_text())
            self.assertEqual(data['capture_phase'], 'before_native_shutdown')
            self.assertIn('os', data['origins'])

"""A native exec restart must keep separate diagnostics despite retaining its PID."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class IsaacRestartTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "execv"), "native exec restart requires execv")
    def test_same_pid_exec_restart_retains_both_launch_records(self):
        worker = Path(__file__).parents[2] / "src/worldaakit/benchmarks/_backends/robodojo/diagnostics.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "restart.py"
            script.write_text(
                "import json, os, pathlib, runpy, sys, types\n"
                "class AppLauncher:\n    def __init__(self): pass\n"
                "package = types.ModuleType('isaaclab')\n"
                "app = types.ModuleType('isaaclab.app'); app.AppLauncher = AppLauncher\n"
                "sys.modules.update({'isaaclab': package, 'isaaclab.app': app})\n"
                f"root = pathlib.Path({str(root)!r})\n"
                "os.environ.pop('WORLDAAKIT_ROBODOJO_TRACE', None)\n"
                "os.environ['WORLDAAKIT_ISAAC_RECEIPT'] = str(root / 'effective.json')\n"
                f"runpy.run_path({str(worker)!r})['install']()\n"
                "if len(sys.argv) == 1:\n"
                "    (root / 'first-pid').write_text(str(os.getpid()))\n"
                "    os.execv(sys.executable, [sys.executable, __file__, 'restarted'])\n"
                "assert (root / 'first-pid').read_text() == str(os.getpid())\n"
                "records = list(root.glob('process-*/events.jsonl'))\n"
                "assert len(records) == 2, records\n"
                "for path in records:\n"
                "    events = [json.loads(line) for line in path.read_text().splitlines()]\n"
                "    assert [row['phase'] for row in events] == ['isaaclab_import_begin', 'isaaclab_import_end']\n"
            )
            result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

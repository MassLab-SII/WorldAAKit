import os
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from worldaakit.benchmarks.mock import MockBenchmark
from worldaakit.models.wan2p2 import Wan2p2TI2V5B
from worldaakit.runner import LocalContext, runtime_executors
from worldaakit.runtime import Runtime, worker_check
from worldaakit.setup import CondaProvider, CoreProvider, Requirement, VenvProvider
from worldaakit.cli import main


class RuntimeChecksTest(unittest.TestCase):
    def test_external_program_checks_and_commands_need_no_framework(self):
        check = "import importlib.util; assert importlib.util.find_spec('worldaakit') is None"

        class OfficialProgram(MockBenchmark):
            runtime = Runtime(isolate=False, imports=("json",), checks=(check,))

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
        ):
            root = Path(directory)
            env = root / "official"
            venv.EnvBuilder(with_pip=False, symlinks=sys.platform != "win32").create(env)
            for environment, provider in ((env, VenvProvider()), (env / "bin/python", CoreProvider())):
                with self.subTest(environment=environment):
                    benchmark = OfficialProgram({"environment": str(environment)})
                    requirements = benchmark.requirements_for_run()
                    requirement = Requirement.from_value(benchmark.runtime_id, requirements[benchmark.runtime_id])
                    probe = provider.probe(requirement)
                    self.assertTrue(probe.ready, probe.message)
                    context = LocalContext(root, history_root=root)
                    context._active_executors = runtime_executors(SimpleNamespace(runtimes={}), requirements)
                    result = context.command(["-c", check + "; import sys; print(sys.prefix)"],
                                             runtime=benchmark.runtime_id, python=True, cwd=root)
                    self.assertEqual(Path(Path(result.stdout).read_text().strip()).resolve(), env.resolve())
                    result = context.command(["bash", "-c", "python -c 'import sys; print(sys.prefix)'"],
                                             runtime=benchmark.runtime_id, cwd=root, name="official-shell")
                    self.assertEqual(Path(Path(result.stdout).read_text().strip()).resolve(), env.resolve())

                    missing = {**requirements[benchmark.runtime_id], "python_checks": ["import missing_official_dependency"]}
                    probe = provider.probe(Requirement.from_value(benchmark.runtime_id, missing))
                    self.assertFalse(probe.ready)
                    self.assertIn("missing_official_dependency", probe.message)

    def test_explicit_python_runtime_runs_and_reports_worker_checks(self):
        for interpreter in (None, sys.executable):
            with self.subTest(interpreter=interpreter):
                options = {"python_checks": ["raise ImportError('missing worker interface')"]}
                if interpreter:
                    options["python"] = interpreter
                result = CoreProvider().probe(Requirement.from_value("native", options))
                self.assertFalse(result.ready)
                self.assertIn("missing worker interface", result.message)

    def test_adapters_keep_checks_for_conda_names_and_venv_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            for environment, kind in (("target-env", "conda"), (directory, "venv")):
                with self.subTest(kind=kind):
                    model = Wan2p2TI2V5B({"environment": environment, "checkpoint": directory})
                    runtime = model.requirements_for_run()[model.runtime_id]
                    self.assertEqual(runtime["kind"], kind)
                    for check in Wan2p2TI2V5B.runtime.checks:
                        self.assertTrue(any(item.endswith(check) for item in runtime["python_checks"]), check)
                    self.assertIn(worker_check("worldaakit.models.wan2p2:Wan2p2TI2V5B"), runtime["python_checks"])

    def test_worker_preflight_resolves_adapter_outside_checkout_without_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            code = "import sys; sys.modules['torch'] = None; sys.modules['diffusers'] = None\n"
            code += worker_check("worldaakit.models.wan2p2:Wan2p2TI2V5B")
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=directory,
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_preflight_explains_missing_base_dependencies(self):
        code = "import sys; sys.modules['jsonschema'] = None\n"
        code += worker_check("worldaakit.models.wan2p2:Wan2p2TI2V5B")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Worker runtime cannot import", result.stderr)
        self.assertIn("jsonschema>=4.20", result.stderr)

    def test_conda_prefix_is_used_for_runtime_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "conda-meta").mkdir()
            requirement = Requirement.from_value("env", {
                "kind": "conda", "prefix": directory, "python_checks": ["import json"],
            })
            with (
                patch("worldaakit.setup.shutil.which", return_value="conda"),
                patch("worldaakit.setup.subprocess.run", side_effect=[
                    subprocess.CompletedProcess([], 0, "[]", ""),
                    subprocess.CompletedProcess([], 0, "", ""),
                ]) as run,
            ):
                self.assertTrue(CondaProvider().probe(requirement).ready)
            self.assertEqual(run.call_args.args[0][1:5],
                             ["run", "--no-capture-output", "--prefix", directory])

    def test_venv_checks_execute_in_declared_python_and_report_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / "checked"
            code = "import os; from pathlib import Path; Path(os.environ['CHECK_PATH']).write_text('ok')"
            options = {
                "kind": "venv", "python": sys.executable,
                "environment": {"CHECK_PATH": str(sentinel)},
                "python_checks": [code],
            }
            provider = VenvProvider()
            self.assertTrue(provider.probe(Requirement.from_value("env", options)).ready)
            self.assertEqual(sentinel.read_text(), "ok")
            options["python_checks"] = ["raise ImportError('missing runtime dependency')"]
            result = provider.probe(Requirement.from_value("env", options))
            self.assertFalse(result.ready)
            self.assertIn("missing runtime dependency", result.evidence["failures"][0]["error"])

    def test_failed_suite_preflight_does_not_run_models(self):
        with (
            patch("worldaakit.cli.load_suite"),
            patch("worldaakit.cli.SuiteRunner") as runner,
            patch("worldaakit.cli._print"),
        ):
            runner.return_value.doctor.return_value = {"success": False}
            result = main(["suite", "run", "--config", "test.yaml", "--preflight"])
        self.assertEqual(result, 1)
        runner.return_value.run.assert_not_called()

    def test_target_environment_failure_keeps_actual_error(self):
        requirement = Requirement.from_value(
            "wan",
            {
                "kind": "conda",
                "env_name": "target-env",
                "python_checks": ["import ftfy", "import cv2"],
            },
        )
        results = [
            subprocess.CompletedProcess([], 0, "[]", ""),
            subprocess.CompletedProcess([], 1, "", "ModuleNotFoundError: ftfy"),
            subprocess.CompletedProcess([], 1, "", "ImportError: libGL.so.1"),
        ]
        with (
            patch.object(CondaProvider, "_exists", return_value=True),
            patch("worldaakit.setup.shutil.which", return_value="conda"),
            patch("worldaakit.setup.subprocess.run", side_effect=results) as run,
        ):
            result = CondaProvider().probe(requirement)
        self.assertFalse(result.ready)
        self.assertIn("ftfy", result.message)
        self.assertIn("libGL.so.1", result.message)
        self.assertEqual(len(result.evidence["failures"]), 2)
        self.assertEqual(
            run.call_args.args[0][1:5],
            ["run", "--no-capture-output", "-n", "target-env"],
        )

    def test_wan_checks_execute_prompt_cleaning_without_weights(self):
        checks = Wan2p2TI2V5B.runtime.checks
        self.assertTrue(any("basic_clean('preflight')" in code for code in checks))
        self.assertFalse(any("from_pretrained" in code for code in checks))

    def test_timeout_is_reported(self):
        requirement = Requirement.from_value(
            "env",
            {
                "kind": "conda",
                "env_name": "target",
                "python_checks": ["import torch"],
            },
        )
        with (
            patch.object(CondaProvider, "_exists", return_value=True),
            patch("worldaakit.setup.shutil.which", return_value="conda"),
            patch(
                "worldaakit.setup.subprocess.run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, "[]", ""),
                    subprocess.TimeoutExpired([], 120),
                ],
            ),
        ):
            result = CondaProvider().probe(requirement)
        self.assertFalse(result.ready)
        self.assertIn("timed out", result.message)

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from worldaakit.contracts import Plan, Stage
from worldaakit.setup import CoreProvider, Probe, Provider, Requirement, SetupManager
from unittest.mock import patch


class FakeProvider(Provider):
    def __init__(self):
        self.fingerprint = "observed-one"
        self.prepared = 0

    def probe(self, requirement):
        del requirement
        return Probe(
            self.prepared > 0,
            "ready" if self.prepared else "missing",
            self.fingerprint if self.prepared else None,
        )

    def prepare(self, requirement):
        del requirement
        self.prepared += 1
        return Probe(True, "ready", self.fingerprint)


class SetupTest(unittest.TestCase):
    def test_equal_requirements_share_one_setup_action(self):
        provider = FakeProvider()
        manager = SetupManager(
            {
                "model-env": {"kind": "core", "imports": ["json"]},
                "bench-env": {"kind": "core", "imports": ["json"]},
            },
            providers={"core": provider},
        )
        plan = Plan(
            "setup",
            (Stage("work", "noop"),),
            requirements=("model-env", "bench-env"),
        )
        report = manager.inspect(plan, prepare=True)
        self.assertTrue(report.ready)
        self.assertEqual(len(report.actions), 1)
        self.assertEqual(report.actions[0].requirement_ids, ("bench-env", "model-env"))

    def test_core_failure_names_missing_dependencies_without_secret_values(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = str(Path(directory) / "missing-judge")
            requirement = Requirement.from_value(
                "judge-assets",
                {
                    "kind": "core",
                    "paths": [missing_path],
                    "binaries": ["missing-judge-command"],
                    "secrets": ["JUDGE_API_KEY"],
                },
            )
            with (
                patch.dict("os.environ", {}, clear=True),
                patch("shutil.which", return_value=None),
            ):
                result = CoreProvider().probe(requirement)
            self.assertFalse(result.ready)
            self.assertIn(missing_path, result.message)
            self.assertIn("missing-judge-command", result.message)
            self.assertIn("JUDGE_API_KEY", result.message)
            self.assertEqual(result.evidence["missing"]["paths"], [missing_path])

    def test_undefined_requirement_is_blocked(self):
        plan = Plan(
            "missing",
            (Stage("work", "noop"),),
            requirements=("unknown",),
        )
        report = SetupManager({}).inspect(plan)
        self.assertFalse(report.ready)
        self.assertEqual(report.actions[0].status, "blocked")

    def test_lock_detects_environment_drift(self):
        provider = FakeProvider()
        manager = SetupManager({"env": {"kind": "core"}}, providers={"core": provider})
        plan = Plan("drift", (Stage("work", "noop"),), requirements=("env",))
        report = manager.inspect(plan, prepare=True)
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "setup.lock.json"
            manager.write_lock(report, lock)
            manager.validate_lock(plan, lock)
            provider.fingerprint = "observed-two"
            with self.assertRaisesRegex(RuntimeError, "changed"):
                manager.validate_lock(plan, lock)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

from worldaakit.adapter import BenchmarkAdapter, ModelAdapter
from worldaakit.registry import Registry, RegistryConflictError


class ModelA(ModelAdapter):
    id = "test.model"
    protocol = "test.echo"
    inputs = {"prompt": "core.text"}
    outputs = {"answer": "core.text"}


class ModelB(ModelA):
    pass


class RegistryTest(unittest.TestCase):
    def test_builtin_modules_are_discovered_without_a_registration_table(self):
        registry = Registry.discover(strict=True)
        self.assertIn("mock", registry.model_ids())
        self.assertIn("mock", registry.benchmark_ids())
        self.assertIn(
            "module:worldaakit.models.mock", registry.source("model", "mock")
        )

    def test_duplicate_ids_report_both_sources(self):
        registry = Registry()
        registry.register_model(ModelA, source="first.py")
        with self.assertRaisesRegex(RegistryConflictError, "first.py.*second.py"):
            registry.register_model(ModelB, source="second.py")

    def test_adding_one_module_is_enough_for_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "my_benchmarks"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "worldinworld.py").write_text(
                "\n".join(
                    (
                        "from worldaakit.adapter import BenchmarkAdapter",
                        "class WorldInWorld(BenchmarkAdapter):",
                        "    id = 'worldinworld'",
                        "    version = 'official-commit'",
                        "    protocol = 'video.understanding'",
                        "    inputs = {'video': 'core.video', 'question': 'core.text'}",
                        "    outputs = {'answer': 'core.text'}",
                        "    def cases(self, context): return ()",
                        "    def evaluate(self, cases, predictions, context): return {}",
                    )
                ),
                encoding="utf-8",
            )
            sys.path.insert(0, directory)
            try:
                importlib.invalidate_caches()
                registry = Registry()
                registry._discover_tree(
                    "my_benchmarks", BenchmarkAdapter, strict=True
                )
                self.assertEqual(registry.benchmark_ids(), ("worldinworld",))
            finally:
                sys.path.remove(directory)
                for name in tuple(sys.modules):
                    if name == "my_benchmarks" or name.startswith("my_benchmarks."):
                        sys.modules.pop(name)

    def test_broken_module_isolated_from_healthy_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "mixed_models"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "broken.py").write_text(
                "raise RuntimeError('broken optional integration')\n", encoding="utf-8"
            )
            (package / "good.py").write_text(
                "\n".join(
                    (
                        "from worldaakit.adapter import ModelAdapter",
                        "class Good(ModelAdapter):",
                        "    id = 'good'",
                        "    protocol = 'test.echo'",
                        "    inputs = {'prompt': 'core.text'}",
                        "    outputs = {'answer': 'core.text'}",
                    )
                ),
                encoding="utf-8",
            )
            sys.path.insert(0, directory)
            try:
                importlib.invalidate_caches()
                registry = Registry()
                registry._discover_tree("mixed_models", ModelAdapter, strict=False)
                self.assertEqual(registry.model_ids(), ("good",))
                self.assertEqual(len(registry.issues), 1)
            finally:
                sys.path.remove(directory)
                for name in tuple(sys.modules):
                    if name == "mixed_models" or name.startswith("mixed_models."):
                        sys.modules.pop(name)


class TreeDiscoveryTest(unittest.TestCase):
    def test_entries_are_scanned_and_backends_load_only_when_an_entry_imports_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tree_models"
            for name in ("_backends/policy", "_backends/unused", "_shared"):
                (root / name).mkdir(parents=True)
                (root / name / "__init__.py").write_text("")
            (root / "__init__.py").write_text("")
            (root / "_backends" / "__init__.py").write_text("")
            (root / "_backends" / "policy" / "worker.py").write_text("ANSWER = 'loaded'\n")
            (root / "_backends" / "unused" / "__init__.py").write_text("raise RuntimeError('never imported')\n")
            (root / "_shared" / "base.py").write_text("\n".join((
                "from worldaakit.adapter import ModelAdapter",
                "class Base(ModelAdapter):",
                "    protocol = 'test.echo'",
                "    inputs = {'prompt': 'core.text'}",
                "    outputs = {'answer': 'core.text'}",
            )))
            (root / "policy.py").write_text("\n".join((
                "from ._shared.base import Base",
                "from ._backends.policy.worker import ANSWER",
                "class Released(Base):",
                "    id = 'entry-released'",
            )))
            sys.path.insert(0, directory)
            try:
                importlib.invalidate_caches()
                registry = Registry()
                registry._discover_tree("tree_models", ModelAdapter, strict=True)
                self.assertEqual(registry.model_ids(), ("entry-released",))
                self.assertEqual(registry.source("model", "entry-released"), "module:tree_models.policy")
                self.assertEqual(registry.issues, [])
                self.assertIn("tree_models._backends.policy.worker", sys.modules)
                self.assertNotIn("tree_models._backends.unused", sys.modules)
            finally:
                sys.path.remove(directory)
                for name in tuple(sys.modules):
                    if name.startswith("tree_models"):
                        sys.modules.pop(name)

    def test_a_benchmark_under_models_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "wrong_models"
            root.mkdir()
            (root / "__init__.py").write_text("")
            (root / "bench.py").write_text("\n".join((
                "from worldaakit.adapter import BenchmarkAdapter",
                "class Bench(BenchmarkAdapter):",
                "    id = 'misplaced'",
                "    protocol = 'test.echo'",
                "    inputs = {'prompt': 'core.text'}",
                "    outputs = {'answer': 'core.text'}",
                "    def cases(self, context): return ()",
                "    def evaluate(self, cases, predictions, context): return {}",
            )))
            sys.path.insert(0, directory)
            try:
                importlib.invalidate_caches()
                registry = Registry()
                with self.assertRaisesRegex(Exception, "BenchmarkAdapter under wrong_models"):
                    registry._discover_tree("wrong_models", ModelAdapter, strict=True)
            finally:
                sys.path.remove(directory)
                for name in tuple(sys.modules):
                    if name.startswith("wrong_models"):
                        sys.modules.pop(name)


if __name__ == "__main__":
    unittest.main()

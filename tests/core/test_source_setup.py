from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from worldaakit.contracts import Plan, Stage
from worldaakit.setup import CoreProvider, Requirement, SetupManager
from worldaakit.sources import GitProvider, materialize_source


class SourceSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "original"
        self.repo.mkdir()
        self.git(self.repo, "init", "-q")
        (self.repo / "program.py").write_text("VALUE = 1\n")
        self.git(self.repo, "add", "program.py")
        self.git(self.repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
        self.revision = self.git(self.repo, "rev-parse", "HEAD").strip()

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.STDOUT, text=True)

    def requirement(self, **extra):
        return Requirement.from_value("code", {"kind": "git", "url": self.repo.as_uri(),
            "revision": self.revision, "path": str(self.root / "cache"), "mirror": str(self.repo), **extra})

    def test_setup_materializes_pinned_source_and_survives_mirror_removal(self):
        provider = GitProvider()
        requirement = self.requirement()
        self.assertFalse(provider.probe(requirement).ready)
        self.assertFalse((self.root / "cache").exists())
        self.assertTrue(provider.prepare(requirement).ready)
        shutil.rmtree(self.repo)
        self.assertTrue(provider.probe(requirement).ready)
        materialize_source(self.root / "cache", self.root / "run-view")
        self.assertEqual((self.root / "run-view/program.py").read_text(), "VALUE = 1\n")

    def test_patch_is_part_of_identity_and_source_drift_is_rejected(self):
        patch = self.root / "fix.patch"
        patch.write_text("diff --git a/program.py b/program.py\n--- a/program.py\n+++ b/program.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n")
        provider = GitProvider()
        requirement = self.requirement(patches=[str(patch)])
        self.assertTrue(provider.prepare(requirement).ready)
        self.assertEqual((self.root / "cache/program.py").read_text(), "VALUE = 2\n")
        (self.root / "cache/program.py").write_text("VALUE = 3\n")
        self.assertFalse(provider.probe(requirement).ready)

    def test_unpinned_revision_is_rejected(self):
        provider = GitProvider()
        self.assertFalse(provider.prepare(self.requirement(revision="main")).ready)
        self.assertFalse((self.root / "cache").exists())

    def test_setup_dependencies_run_in_order_and_plan_does_not_prepare(self):
        first, second = self.root / "first", self.root / "second"
        reqs = {
            "second": {"kind": "core", "paths": [str(second)], "depends_on": ["first"],
                       "prepare_command": [sys.executable, "-c", "from pathlib import Path; import sys; assert Path(sys.argv[1]).exists(); Path(sys.argv[2]).write_text('ok')", str(first), str(second)]},
            "first": {"kind": "core", "paths": [str(first)],
                      "prepare_command": [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('ok')", str(first)]},
        }
        manager = SetupManager(reqs)
        plan = Plan(id="dependencies", stages=(Stage(id="fixture", uses="fixture"),), requirements=("second",))
        self.assertFalse(manager.inspect(plan).ready)
        self.assertFalse(first.exists())
        self.assertTrue(manager.inspect(plan, prepare=True).ready)
        self.assertTrue(second.exists())

    def test_setup_dependency_cycle_is_rejected(self):
        manager = SetupManager({"a": {"depends_on": ["b"]}, "b": {"depends_on": ["a"]}})
        with self.assertRaisesRegex(ValueError, "cyclic"):
            manager.inspect(Plan(id="cycle", stages=(Stage(id="fixture", uses="fixture"),), requirements=("a",)))

    def test_external_interpreter_probe_uses_declared_pythonpath(self):
        modules = self.root / "modules"
        modules.mkdir()
        (modules / "only_in_runtime.py").write_text("VALUE = 1\n")
        value = Requirement.from_value("runtime", {"kind": "core", "python": sys.executable,
            "imports": ["only_in_runtime"], "environment": {"PYTHONPATH": str(modules)}})
        self.assertTrue(CoreProvider().probe(value).ready)
        self.assertFalse(CoreProvider().probe(Requirement.from_value("runtime", {"kind": "core", "python": sys.executable,
            "imports": ["only_in_runtime"]})).ready)


if __name__ == "__main__":
    unittest.main()


class ImportSourcePreflightTest(unittest.TestCase):
    def test_external_runtime_rejects_editable_import_from_wrong_tree(self):
        from worldaakit.setup import CoreProvider, Requirement
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, prepared = root / 'old', root / 'prepared'
            old.mkdir()
            prepared.mkdir()
            (old / 'native_package.py').write_text('value = 1\n')
            (prepared / 'native_package.py').write_text('value = 2\n')
            options = {'python': sys.executable,
                       'environment': {'PYTHONPATH': str(old)},
                       'import_roots': {'native_package': str(prepared)}}
            rejected = CoreProvider().probe(Requirement('imports', options=options))
            self.assertFalse(rejected.ready)
            self.assertIn('native_package', rejected.evidence['missing']['import_roots'])
            options['environment']['PYTHONPATH'] = str(prepared)
            self.assertTrue(CoreProvider().probe(Requirement('imports', options=options)).ready)

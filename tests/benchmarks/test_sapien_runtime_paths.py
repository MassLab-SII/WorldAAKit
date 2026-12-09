import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from worldaakit.benchmarks._backends.robotwin import client
from worldaakit.benchmarks._backends.robotwin.sapien_runtime import sapien_egl_vendor


class SapienRuntimePathsTests(unittest.TestCase):
    def test_native_script_directory_does_not_shadow_the_sapien_package(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / "sapien"
            package.mkdir()
            (package / "__init__.py").write_text("")
            (package / "render.py").write_text("READY = True\n")
            # audited_entry puts client.py's directory first on sys.path, just
            # as starting Python from that directory does here.
            result = subprocess.run(
                [sys.executable, "-c", "import sapien.render; assert sapien.render.READY"],
                cwd=Path(client.__file__).parent, env={**os.environ, "PYTHONPATH": folder},
                capture_output=True, text=True, timeout=10, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_two_version_aliases_select_the_same_actual_icd(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/'lib/python3.11/site-packages/sapien/vulkan_library/10_nvidia.json'
            path.parent.mkdir(parents=True)
            path.write_text('{}')
            (root/'lib/python3.1').symlink_to('python3.11')
            self.assertEqual(sapien_egl_vendor(root/'bin/python'), str(path.resolve()))

    def test_two_distinct_installations_are_not_silently_chosen(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for version in ('3.10', '3.11'):
                path = root/f'lib/python{version}/site-packages/sapien/vulkan_library/10_nvidia.json'
                path.parent.mkdir(parents=True)
                path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'ambiguous SAPIEN EGL'):
                sapien_egl_vendor(root/'bin/python')


if __name__ == '__main__':
    unittest.main()

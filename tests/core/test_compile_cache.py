from pathlib import Path
import tempfile
import unittest

from worldaakit.models._backends.pi05.compile_cache import CompileCache


class CompileCacheTests(unittest.TestCase):
    def test_restart_reuses_cache_but_concurrent_owner_gets_isolated_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = CompileCache(root/'shared', {'model':'a','runtime':'v1'}, 'task', root/'private')
            original = first.path
            (original/'inductor/kernel').write_text('compiled')
            second = CompileCache(root/'shared', first.identity, 'task', root/'private')
            try:
                self.assertFalse(second.shared)
                self.assertNotEqual(first.path, second.path)
                self.assertFalse((second.path/'inductor/kernel').exists())
            finally:
                second.close()
                first.close()
            restarted = CompileCache(root/'shared', first.identity, 'task', root/'private')
            try:
                self.assertEqual(restarted.path, original)
                self.assertEqual((restarted.path/'inductor/kernel').read_text(), 'compiled')
            finally:
                restarted.close()

    def test_runtime_model_or_worker_changes_cannot_share_writable_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            caches = [CompileCache(folder, identity, namespace, Path(folder)/'private')
                      for identity, namespace in [({'model':'a','runtime':'v1'},'task-a'),
                                                  ({'model':'a','runtime':'v2'},'task-a'),
                                                  ({'model':'b','runtime':'v1'},'task-a'),
                                                  ({'model':'a','runtime':'v1'},'task-b')]]
            try:
                self.assertEqual(len({c.path for c in caches}), 4)
            finally:
                for cache in caches:
                    cache.close()


if __name__ == '__main__':
    unittest.main()

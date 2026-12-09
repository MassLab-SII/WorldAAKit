"""Native process lifecycle: readiness waits observe cancellation, task slots and device mappings
are checked up front, and worker calls commit their result before deferred cleanup."""
from pathlib import Path
import tempfile
import threading
import time
import unittest

from worldaakit.benchmarks.libero import Libero
from worldaakit._engine.runtime import RuntimeCancelled, RuntimeExecutor
from worldaakit.contracts import RuntimeSpec


class NativeServiceLifecycleTests(unittest.TestCase):
    def test_readiness_in_a_pool_thread_observes_cancellation(self):
        with tempfile.TemporaryDirectory() as directory:
            executor = RuntimeExecutor(RuntimeSpec())
            timer = threading.Timer(.2, executor.cancel)
            started = time.monotonic()
            try:
                with executor.start(["python", "-c", "import time; time.sleep(30)"],
                                    cwd=directory, log_dir=directory, name="waiting") as process:
                    timer.start()
                    with self.assertRaises(RuntimeCancelled):
                        process.wait_for_port("127.0.0.1", 1, 20)
            finally:
                timer.cancel()
                timer.join()
            self.assertLess(time.monotonic() - started, 5)
            self.assertIsNotNone(process.result().returncode)

    def test_slots_validate_replica_count_without_explicit_gpu_list(self):
        benchmark = Libero({"gpu": 7, "per_gpu": 2})
        self.assertEqual(benchmark.slots(), ("7", "7"))
        self.assertEqual(benchmark.options["lanes"], [{"gpu": "7", "model": {"gpus": "7"}}] * 2)
        with self.assertRaises(ValueError):
            Libero({"per_gpu": 0})

    def test_native_multi_device_mapping_is_rejected_at_construction(self):
        from worldaakit.benchmarks.robodojo import RoboDojo
        for options in ({"gpus": [0, 1]}, {"gpus": [0, 1], "policy_gpu": 0,
                        "simulator_gpu": 0, "colocate_policy_simulator": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "explicitly mapped GPU"):
                RoboDojo(options)

    def test_failed_call_commits_error_before_deferred_native_cleanup(self):
        from worldaakit._engine.worker import WorkerContext
        from worldaakit._engine.invocation import InvocationError
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            context = WorkerContext({"run_dir": str(root), "work_dir": str(root)})
            try:
                marker = root / "cleanup"
                with self.assertRaises(InvocationError):
                    context.call("native_service_fixtures:fail_with_deferred_cleanup",
                                 {"marker": str(marker)}, with_context=True)
                self.assertEqual(marker.read_text(), "failed")
            finally:
                context.close()

    def test_call_labels_accept_native_suite_task_identifiers(self):
        from worldaakit._engine.worker import WorkerContext
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            context = WorkerContext({"run_dir": str(root), "work_dir": str(root)})
            try:
                self.assertEqual(context.call("builtins:abs", -7, name="libero_spatial/0"), 7)
                self.assertTrue((root / "logs/libero_spatial_0.stdout.log").is_file())
            finally:
                context.close()

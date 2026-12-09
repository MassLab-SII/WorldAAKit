"""Where and when native simulators start: RoboDojo's GPU pool and the harness start stagger."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from worldaakit.benchmarks._backends.robodojo import harness
from worldaakit.benchmarks.robodojo import RoboDojo, SimulatorGpus, lost_device
from worldaakit.context import CommandFailed
from worldaakit.harness import supervision
from worldaakit.harness.benchmark import stagger_start

LOST = "[Error] [carb.graphics-vulkan.plugin] VkResult: ERROR_DEVICE_LOST\n"


class SimulatorGpuPoolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_lane_leaves_its_gpu_only_after_that_gpu_lost_its_device(self):
        gpus = SimulatorGpus()
        self.assertEqual(gpus.acquire("0", ["0", "1", "2"]), "0")
        gpus.release("0", lost=True)
        busy = gpus.acquire("2", ["0", "1", "2"])  # a healthy GPU keeps its own lane
        self.assertEqual(busy, "2")
        self.assertEqual(gpus.acquire("0", ["0", "1", "2"]), "1")  # the least-loaded healthy one
        gpus.release(busy, lost=False)
        for gpu in ("1", "2"):
            gpus.release(gpu, lost=True)
        self.assertEqual(gpus.acquire("0", ["0", "1", "2"]), "0")  # nothing healthy left: stay

    def test_the_device_loss_is_read_from_the_failed_command_or_the_isaac_log(self):
        log = self.root / "task.stderr.log"
        log.write_text("starting\n")
        error = CommandFailed(f"command failed with exit code -11; see {log}")
        self.assertFalse(lost_device(error, self.root))
        log.with_name("task.stdout.log").write_text(LOST)
        self.assertTrue(lost_device(error, self.root))
        kit = self.root / "attempt" / "batch-000" / "isaac-runtime" / "kit.log"
        kit.parent.mkdir(parents=True)
        kit.write_text(LOST)
        self.assertTrue(lost_device(CommandFailed("no log named"), self.root / "attempt"))

    def test_execute_task_moves_the_next_simulator_off_a_lost_gpu(self):
        bench = RoboDojo({"simulator_gpu": "3", "policy_gpu": "3", "colocate_policy_simulator": True,
                          "simulator_gpu_pool": "3,4"})
        used, said = [], []
        context = SimpleNamespace(log=said.append)

        def run_task(case, service, workspace, attempt_dir, context, timeout_seconds, gpu):
            used.append(gpu)
            if len(used) == 1:
                (attempt_dir / "isaac-runtime").mkdir(parents=True)
                (attempt_dir / "isaac-runtime" / "kit.log").write_text(LOST)
                raise CommandFailed("simulator exited with -11")
            return attempt_dir / "_result.json"

        attempts = [self.root / name for name in ("first", "second")]
        for attempt in attempts:
            attempt.mkdir()
        with patch.object(harness, "SIMULATOR_GPUS", SimulatorGpus()), \
                patch.object(RoboDojo, "run_task", side_effect=run_task, autospec=False):
            case = SimpleNamespace(id="stack_bowls")
            with self.assertRaises(CommandFailed):
                bench.execute_task(case, {}, self.root, attempts[0], context, 10)
            bench.execute_task(case, {}, self.root, attempts[1], context, 10)
        self.assertEqual(used, ["3", "4"])
        self.assertEqual([json.loads((a / "simulator_gpu.json").read_text()) for a in attempts],
                         [{"assigned": "3", "used": "3", "lost_device": True},
                          {"assigned": "3", "used": "4", "lost_device": False}])
        self.assertTrue(any("GPU 3 lost its Vulkan device" in line for line in said))

    def test_a_lost_device_reported_as_resource_pressure_still_moves_the_simulator(self):
        # Isaac's crash notice reads "a device lost, out of memory, or an unexpected bug", which
        # supervision takes for resource pressure; the GPU is still marked lost.
        bench = RoboDojo({"simulator_gpu": "2", "policy_gpu": "0", "simulator_gpu_pool": "2,3"})
        used = []

        def run_task(case, service, workspace, attempt_dir, context, timeout_seconds, gpu):
            used.append(gpu)
            if len(used) == 1:
                (attempt_dir / "native" / "isaac-runtime").mkdir(parents=True)
                (attempt_dir / "native" / "isaac-runtime" / "kit.log").write_text(LOST)
                try:
                    raise CommandFailed("command failed with exit code -11")
                except CommandFailed as error:
                    raise supervision.ResourcePressure("the lane's GPU had no memory for the unit") from error
            return attempt_dir / "_result.json"

        attempts = [self.root / name for name in ("first", "second")]
        for attempt in attempts:
            attempt.mkdir()
        context = SimpleNamespace(log=lambda line: None)
        with patch.object(harness, "SIMULATOR_GPUS", SimulatorGpus()), \
                patch.object(RoboDojo, "run_task", side_effect=run_task, autospec=False):
            case = SimpleNamespace(id="press_by_number")
            with self.assertRaises(supervision.ResourcePressure):
                bench.execute_task(case, {}, self.root, attempts[0], context, 10)
            bench.execute_task(case, {}, self.root, attempts[1], context, 10)
        self.assertEqual(used, ["2", "3"])
        self.assertTrue(json.loads((attempts[0] / "simulator_gpu.json").read_text())["lost_device"])

    def test_without_a_pool_the_simulator_stays_on_its_gpu(self):
        bench = RoboDojo({"simulator_gpu": "5", "policy_gpu": "0"})
        with patch.object(RoboDojo, "run_task", return_value="ok") as run_task:
            self.assertEqual(bench.execute_task(SimpleNamespace(id="t"), {}, self.root, self.root, None, 10), "ok")
        self.assertEqual(run_task.call_args.args[-1], "5")
        self.assertFalse((self.root / "simulator_gpu.json").exists())


class StartStaggerTest(unittest.TestCase):
    def test_starts_of_one_process_are_spaced(self):
        stagger_start(0)
        started = time.monotonic()
        stagger_start(0.2)
        stagger_start(0.2)
        self.assertGreaterEqual(time.monotonic() - started, 0.19)
        with self.assertRaises(ValueError):
            stagger_start(-1)


if __name__ == "__main__":
    unittest.main()

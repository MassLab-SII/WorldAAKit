"""What a failed command's output adds to its kind: a model API that gave up or refused the
content is named, and a GPU without memory is no failure of the unit at all."""
import json
from pathlib import Path
import tempfile
import unittest

from worldaakit._engine.runtime import CommandFailed, CommandStalled
from worldaakit.harness import supervision
from worldaakit.harness.supervision import AttemptLedger, ResourcePressure, classify, diagnose, supervise


class CauseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def failed(self, stderr="", stdout="", name="sim"):
        """A failed command as the runtime reports it, with what it wrote."""
        (self.root / f"{name}.stderr.log").write_text(stderr)
        (self.root / f"{name}.stdout.log").write_text(stdout)
        return CommandFailed(f"command failed with exit code 1; see {self.root / f'{name}.stderr.log'}")

    def test_without_a_sign_the_process_alone_tells(self):
        error = self.failed("Segmentation fault\n", "step: 3 / 400\n")
        self.assertIs(diagnose(error), error)
        self.assertEqual(classify(error), supervision.CRASH)
        stalled = CommandStalled("no semantic progress for 900s; see missing.log")
        self.assertEqual(classify(diagnose(stalled)), supervision.HANG)
        self.assertEqual(classify(diagnose(TimeoutError("command timed out after 5s"))), supervision.TIMEOUT)

    def test_an_api_that_gave_up_or_refused_the_content_is_named(self):
        gateway = self.failed('HTTP 422: {"error": {"code": "gateway_terminal_error"}}\n')
        self.assertEqual(classify(diagnose(gateway)), supervision.API)
        refused = self.failed(stdout='HTTP 400: {"code": "DataInspectionFailed"}\n', name="other")
        self.assertEqual(classify(diagnose(refused)), supervision.REJECTED)  # the other log of the command counts too
        # What a harness's worker reported counts like the logs.
        reported = CommandFailed("worker: RuntimeError: API transport failed")
        self.assertEqual(classify(diagnose(reported, ["HTTP 422: gateway_terminal_error"])), supervision.API)
        self.assertEqual(classify(diagnose(CommandFailed("worker: RuntimeError: x"), ["HTTP 500: upstream"])),
                         supervision.CRASH)

    def test_a_gpu_without_memory_is_raised_and_never_counted(self):
        for text in ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
                     "vk::Device::createBuffer: cannot create buffer", "CUDA error: Out Of Memory"):
            with self.subTest(text=text):
                with self.assertRaises(ResourcePressure) as raised:
                    diagnose(self.failed(text + "\n"))
                self.assertIsInstance(raised.exception.__cause__, CommandFailed)
                with self.assertRaises(ResourcePressure):
                    diagnose(CommandFailed("worker: " + text))
        # Only the end of a long log is read: what an earlier stage wrote long ago is not this failure.
        error = self.failed("out of memory\n" + "x" * 100000 + "\nSegmentation fault\n")
        self.assertEqual(classify(diagnose(error)), supervision.CRASH)
        ledger = AttemptLedger(self.root / "records", "run-a")

        def run(attempt):
            raise diagnose(self.failed("CUDA out of memory\n", name=f"attempt-{attempt}"))

        with self.assertRaises(ResourcePressure):
            supervise(run, unit="u", attempts=2, ledger=ledger)
        self.assertEqual(ledger.records("u"), [])

    def test_the_named_kind_is_what_the_ledger_and_the_outcome_carry(self):
        ledger = AttemptLedger(self.root / "records", "run-a")

        def run(attempt):
            raise diagnose(self.failed("gateway_terminal_error\n", name=f"attempt-{attempt}"))

        _, abnormal = supervise(run, unit="u", attempts=2, ledger=ledger)
        self.assertEqual((abnormal.kind, abnormal.attempts), (supervision.API, 2))
        rows = [json.loads(line) for line in (self.root / "records" / "u.jsonl").read_text().splitlines()]
        self.assertEqual([row["kind"] for row in rows], [supervision.API, supervision.API])


if __name__ == "__main__":
    unittest.main()

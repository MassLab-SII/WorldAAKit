"""Supervised units: bounded attempts counted across runs, one outcome each, visible reports."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from worldaakit._engine.runtime import CommandFailed, CommandStalled
from worldaakit.harness import supervision
from worldaakit.harness.supervision import (
    Abnormal, AttemptLedger, DeadlineExhausted, FaultGuard, LaneFault, abnormal_statistics, classify,
    report_abnormal, settings, supervise,
)


def failing(errors, value="native"):
    """A unit that raises ``errors`` in turn, then returns ``value``; records its attempts."""
    errors, calls = list(errors), []

    def run(attempt):
        calls.append(attempt)
        if errors:
            raise errors.pop(0)
        return value
    return run, calls


class SupervisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_what_the_process_did_is_classified(self):
        self.assertEqual(classify(CommandStalled("no semantic progress for 900s; see x")), supervision.HANG)
        self.assertEqual(classify(TimeoutError("command timed out after 5s")), supervision.TIMEOUT)
        self.assertEqual(classify(CommandFailed("command failed with exit code -11; see x")), supervision.CRASH)
        self.assertEqual(classify(ValueError("x")), "unknown")

    def test_a_native_result_is_returned_and_a_transient_failure_is_retried(self):
        recovered = []
        run, calls = failing([CommandFailed("exit 1")])
        result, abnormal = supervise(run, unit="u", attempts=2, ledger=AttemptLedger(self.root, "run-a"),
                                     recover=lambda: recovered.append(1))
        self.assertEqual((result, abnormal, calls, recovered), ("native", None, [1, 2], [1]))

    def test_a_unit_that_fails_every_allowed_attempt_is_abnormal(self):
        seen = []
        run, calls = failing([CommandStalled("no semantic progress; see x"), CommandFailed("exit 1")])
        result, abnormal = supervise(run, unit="u", attempts=2, ledger=AttemptLedger(self.root, "run-a"),
                                     failed=lambda attempt, error: seen.append((attempt, type(error).__name__)))
        self.assertIsNone(result)
        self.assertEqual((abnormal.kind, abnormal.attempts, abnormal.confirmed), (supervision.CRASH, 2, False))
        self.assertEqual((calls, seen), ([1, 2], [(1, "CommandStalled"), (2, "CommandFailed")]))

    def test_attempts_count_across_runs_and_an_earlier_run_confirms(self):
        run, _ = failing([CommandFailed("exit 1"), KeyboardInterrupt()])  # the job is killed in its retry
        with self.assertRaises(KeyboardInterrupt):
            supervise(run, unit="u", attempts=2, ledger=AttemptLedger(self.root, "run-a"))
        run, calls = failing([CommandFailed("exit 1")])
        _, abnormal = supervise(run, unit="u", attempts=2, ledger=AttemptLedger(self.root, "run-b"))
        self.assertEqual((calls, abnormal.attempts, abnormal.confirmed), ([1], 2, True))
        # Another unit, and a ledger without a directory, start from nothing.
        self.assertEqual(AttemptLedger(self.root, "run-b").records("other"), [])
        self.assertEqual(supervise(failing([])[0], unit="u", attempts=1, ledger=AttemptLedger())[0], "native")

    def test_records_of_the_runtime_patch_and_torn_lines_are_read(self):
        (self.root / "u.jsonl").write_text(json.dumps({"at": "t", "error": "no semantic progress"}) + '\n{"at": "t", "er')
        ledger = AttemptLedger(self.root, "run-b")
        self.assertEqual(len(ledger.records("u")), 1)
        self.assertTrue(ledger.confirmed("u"))  # a record that names no run is an earlier one
        self.assertEqual(ledger.record("u", supervision.HANG, "again"), 2)

    def test_the_budget_of_the_task_and_other_errors_are_not_failures_of_the_unit(self):
        for error in (DeadlineExhausted("task deadline exhausted"), ValueError("invalid result")):
            ledger = AttemptLedger(self.root, "run-a")
            with self.assertRaises(type(error)):
                supervise(failing([error])[0], unit="u", attempts=2, ledger=ledger)
            self.assertEqual(ledger.records("u"), [])

    def test_a_policy_that_no_longer_answers_is_not_a_property_of_the_unit(self):
        def dead():
            raise ConnectionError("policy gone")

        ledger = AttemptLedger(self.root, "run-b")
        (self.root / "u.jsonl").write_text(json.dumps({"at": "t", "run": "run-a", "kind": "x", "error": "e"}) + "\n")
        for arguments in ({"attempts": 3, "recover": dead}, {"attempts": 2, "alive": dead}):
            with self.assertRaises(ConnectionError):
                supervise(failing([CommandFailed("exit 1")])[0], unit="u", ledger=ledger, **arguments)
            self.assertEqual([row["run"] for row in ledger.records("u")], ["run-a"])  # this run's are forgotten
        memory = AttemptLedger()
        with self.assertRaises(ConnectionError):
            supervise(failing([CommandFailed("exit 1")])[0], unit="u", attempts=1, ledger=memory, alive=dead)
        self.assertEqual(memory.records("u"), [])

    def test_a_streak_no_earlier_run_confirms_is_a_lane_fault(self):
        guard = FaultGuard(3, "task")
        guard.abnormal("a", 1, False)
        guard.abnormal("b", 2, True)  # confirmed elsewhere: held, but no evidence against this lane
        guard.abnormal("c", 3, False)
        self.assertEqual(guard.release(), ["a", "b", "c"])  # a native result: the lane works
        self.assertEqual(guard.release(), [])
        guard.abnormal("d", 4, False)
        guard.abnormal("e", 5, False)
        with self.assertRaisesRegex(LaneFault, r"3 consecutive abnormal episodes \(4, 5, 6\)"):
            guard.abnormal("f", 6, False)

    def test_options_are_validated_and_never_part_of_an_identity(self):
        self.assertEqual(settings({}), {"abnormal_episodes": "fail", "abnormal_attempts": 2,
                                        "abnormal_streak_limit": 3, "abnormal_warn_ratio": 0.1})
        for options in ({"abnormal_episodes": "skip"}, {"abnormal_attempts": 0}, {"abnormal_streak_limit": True},
                        {"abnormal_warn_ratio": 0}, {"abnormal_warn_ratio": 1.5}):
            with self.assertRaises(ValueError):
                settings(options)
        self.assertEqual({option.scope for option in supervision.OPTIONS.values()}, {"runtime"})
        self.assertEqual(set(supervision.OPTIONS), set(supervision.DEFAULTS))

    def test_evidence_keeps_hashed_copies_of_the_named_logs(self):
        (self.root / "sim.stdout.log").write_text("step: 3 / 400\n")
        (self.root / "sim.stderr.log").write_text("Segmentation fault\n")
        logs = supervision.evidence(CommandFailed(f"command failed with exit code -11; see {self.root / 'sim.stderr.log'}"),
                                    self.root / "kept")
        self.assertEqual(sorted(Path(item["original_path"]).name for item in logs), ["sim.stderr.log", "sim.stdout.log"])
        self.assertTrue(all(Path(item["path"]).read_bytes() == Path(item["original_path"]).read_bytes() for item in logs))
        self.assertEqual(supervision.evidence(TimeoutError("command timed out after 5s"), self.root / "kept"), [])

    def test_the_report_is_saved_and_printed_with_a_reminder_above_the_ratio(self):
        native = [{"task": "t", "episode_id": f"t/{i}", "success": bool(i % 2)} for i in range(8)]
        self.assertIsNone(abnormal_statistics(native))
        marked = [{"task": "t", "episode_id": "t/8", "success": False, "failure_kind": supervision.HANG,
                   "accounting_policy": supervision.POLICY, "native_observation": False},
                  {"task": "u", "episode_id": "u/0", "success": False, "failure_kind": supervision.CRASH,
                   "accounting_policy": supervision.POLICY, "native_observation": False}]
        statistics = abnormal_statistics(native + marked)
        self.assertEqual((statistics["failed_tasks"], statistics["failed_episodes"], statistics["native_episodes"]), (2, 2, 8))
        self.assertEqual(statistics["kinds"], {supervision.CRASH: 1, supervision.HANG: 1})
        self.assertEqual(statistics["ratio"], 0.2)
        with self.assertRaises(ValueError):  # an abnormal row never counts as a success or a native observation
            abnormal_statistics(native + [{**marked[0], "success": True}])
        context = SimpleNamespace(run_dir=self.root)
        for ratio, reminded in ((0.1, True), (0.25, False)):
            output = io.StringIO()
            with redirect_stderr(output):
                report_abnormal(context, statistics, ratio)
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[0], "Abnormal episodes counted as failure: tasks=2, episodes=2 "
                                       "(simulator_crash=1, simulator_hang=1); native episodes=8; abnormal ratio=20.00%")
            self.assertEqual(len(lines) == 2 and lines[1].startswith("REMINDER: 20.0% of the scored episodes are abnormal"),
                             reminded)
        self.assertEqual(json.loads((self.root / "abnormal-episodes.json").read_text())["failed_episodes"], 2)

    def test_notify_uses_the_run_output_when_there_is_one(self):
        said = []
        supervision.notify(SimpleNamespace(log=said.append), "now")
        output = io.StringIO()
        with redirect_stderr(output):
            supervision.notify(SimpleNamespace(), "plain")
        self.assertEqual((said, output.getvalue()), (["now"], "plain\n"))
        self.assertIsInstance(Abnormal("k", ValueError(), 1, False), Abnormal)


if __name__ == "__main__":
    unittest.main()

"""Fault injection for RoboDojo: its native unit is a batch (or, without sealed batches, the whole
task), so a unit that fails all its attempts ends the task with its validated native prefix kept
and every remaining episode a labelled failure of the shared policy."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

from worldaakit._engine.cache import identity_options
from worldaakit._engine.runtime import CommandFailed
from worldaakit.benchmarks.robodojo import RoboDojo, RoboDojoRoboProbe
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness import supervision

from .simulation import EPISODES, POLICY, TASK, Lab


class RoboDojoSupervisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def lab(self, script=None, **options):
        self.count += 1
        root = Path(self.tmp.name) / f"lab-{self.count}"
        root.mkdir()
        return Lab(root, script, **options)

    def test_a_clean_task_is_unchanged_and_a_transient_failure_is_retried(self):
        lab = self.lab()
        rows = lab.rows(lab.run())
        self.assertEqual((len(rows), lab.said, lab.benchmark.proved), (EPISODES, [], True))
        self.assertFalse(any("failure_kind" in row for row in rows))
        self.assertFalse((lab.store().root / "stall-records").exists())
        self.assertFalse((lab.attempt / "abnormal-unit.json").exists())
        lab = self.lab({(TASK, 1): ["crash", "ok"]})
        rows = lab.rows(lab.run())
        self.assertFalse(any("failure_kind" in row for row in rows))
        self.assertEqual(lab.calls, [(TASK, 0), (TASK, 1), (TASK, 1), (TASK, 2)])
        self.assertEqual(lab.rng["counter"], 30)  # the retry started from the state the batch started from
        self.assertEqual(lab.said, [f"{TASK} batch 1: simulator_crash (failed attempt 1 of 2 allowed)"])

    def test_a_batch_that_always_fails_ends_the_task_with_its_native_prefix_kept(self):
        lab = self.lab({(TASK, 1): ["crash"]})
        result = lab.run()
        rows = lab.rows(result)
        self.assertEqual(lab.calls, [(TASK, 0), (TASK, 1), (TASK, 1)])  # bounded: two attempts
        self.assertEqual([row["episode_id"] for row in rows],
                         [f"{TASK}/layout-0", f"{TASK}/layout-1"] + [f"{TASK}/abnormal-unresolved-{i:05d}" for i in range(4)])
        self.assertEqual([row["success"] for row in rows], [False, True, False, False, False, False])
        for row in rows[2:]:
            self.assertEqual((row["failure_kind"], row["accounting_policy"], row["native_observation"], row["source"],
                              row["episode_return"], row["layout_id"], row["dimension"]),
                             (supervision.CRASH, supervision.POLICY, False, "failure_accounting", 0.0, None,
                              "generalization"))
        record = json.loads(result.read_text())
        self.assertEqual(result, lab.attempt / "abnormal-accounted-result.json")
        self.assertEqual((record["accounting_policy"], record["failed_episodes"], record["policy"]),
                         (supervision.POLICY, 4, POLICY))
        detail = record["accounted_failure"]
        self.assertEqual((detail["kind"], detail["unit"], detail["batch"], detail["attempts"],
                          detail["confirmed_by_earlier_run"]), (supervision.CRASH, f"{TASK}-batch-001", 1, 2, False))
        self.assertIn("Segmentation fault", Path(detail["logs"][0]["path"]).read_text())
        self.assertEqual(len(record["provenance"]["native_prefix"]["batch_records"]), 1)
        self.assertEqual((lab.stored(), len(lab.ledger(1))), ([0], 2))  # the store keeps native batches only
        self.assertEqual(lab.said, [
            f"{TASK} batch 1: simulator_crash (failed attempt 1 of 2 allowed)",
            f"{TASK} batch 1: simulator_crash (failed attempt 2 of 2 allowed)",
            f"abnormal episodes scored as failures: {TASK}, 4 of 6 episodes from {TASK}-batch-001 "
            "(simulator_crash, 2 failed attempts)"])
        # A changed record is refused, and so is any record of the shared policy under raise.
        for change in ({"failed_episodes": 3}, {"task": "other"}, {"native_rows": record["native_rows"][:1]}):
            with self.assertRaises(ValueError):
                lab.benchmark.validate_result({**record, **change}, lab.case())
        strict = RoboDojo({"episodes": EPISODES, "abnormal_episodes": "raise"})
        with self.assertRaisesRegex(ValueError, "cannot reuse episodes recorded as abnormal"):
            strict.validate_result(result, lab.case())

    def test_a_lane_that_has_proved_nothing_is_the_suspect_until_an_earlier_run_confirms(self):
        lab = self.lab({(TASK, 0): ["crash"]})
        with self.assertRaisesRegex(supervision.LaneFault, "no earlier run confirms it and this lane has not completed"):
            lab.run()
        self.assertEqual((lab.stored(), len(lab.ledger(0))), ([], 2))
        self.assertFalse((lab.attempt / "abnormal-accounted-result.json").exists())
        self.assertFalse(any("scored as failures" in line for line in lab.said))
        calls = len(lab.calls)
        rows = lab.rows(lab.run(new_lane=True))  # another job: the batch fails again, so it is the batch
        self.assertEqual(lab.calls[calls:], [(TASK, 0)])  # one more attempt, not two
        self.assertEqual([row.get("failure_kind") for row in rows], [supervision.CRASH] * EPISODES)
        self.assertTrue(json.loads((lab.attempt / "abnormal-accounted-result.json").read_text())
                        ["accounted_failure"]["confirmed_by_earlier_run"])

    def test_a_batch_sealed_without_outcomes_does_not_prove_the_lane(self):
        lab = self.lab({(TASK, 0): ["skip", "crash"]})
        with self.assertRaisesRegex(supervision.LaneFault, "this lane has not completed"):
            lab.run()
        self.assertFalse(lab.benchmark.proved)
        self.assertFalse((lab.attempt / "abnormal-accounted-result.json").exists())

    def test_a_lane_that_completed_a_native_task_counts_a_first_batch_failure_at_once(self):
        other = "stack_bowls_random"
        lab = self.lab({(other, 0): ["crash"]})
        lab.run()  # a native task on this lane
        rows = lab.rows(lab.run(other), other)
        self.assertEqual([row.get("failure_kind") for row in rows], [supervision.CRASH] * EPISODES)

    def test_a_gateway_outage_stops_the_lane_in_every_job(self):
        lab = self.lab({(TASK, 0): ["gateway"]})
        for new_lane in (False, True, True):
            with self.assertRaises(supervision.LaneFault):
                lab.run(new_lane=new_lane)
            self.assertEqual({row["kind"] for row in lab.ledger(0)}, {supervision.API})
        lab.script = {(TASK, 1): ["gateway"]}  # once the lane has delivered a batch, an API failure is the batch's
        rows = lab.rows(lab.run(new_lane=True))
        self.assertEqual([row.get("failure_kind") for row in rows], [None, None] + [supervision.API] * 4)

    def test_a_gpu_without_memory_is_no_failure_of_the_batch(self):
        lab = self.lab({(TASK, 1): ["oom", "ok"]})
        with self.assertRaisesRegex(supervision.ResourcePressure, "no memory for the unit"):
            lab.run()
        self.assertEqual((lab.stored(), lab.ledger(1), lab.said), ([0], [], []))
        self.assertFalse((lab.attempt / "abnormal-unit.json").exists())
        self.assertFalse(any("failure_kind" in row for row in lab.rows(lab.run())))

    def test_raise_keeps_the_task_failing(self):
        lab = self.lab({(TASK, 1): ["crash"]}, abnormal_episodes="raise", batch_attempts=1)
        with self.assertRaises(CommandFailed):
            lab.run()
        self.assertEqual((lab.calls, lab.stored(), lab.ledger(1), lab.said),
                         ([(TASK, 0), (TASK, 1)], [0], [], []))
        self.assertFalse((lab.attempt / "abnormal-unit.json").exists())

    def test_cuda700_accounting_still_comes_first_for_whoever_sets_it(self):
        lab = self.lab({(TASK, 1): ["cuda700"]}, cuda700_failure_policy="score")
        result = lab.run()
        self.assertEqual(result, lab.attempt / "cuda700-accounted-result.json")
        rows = lab.rows(result)
        self.assertEqual({row.get("accounting_policy") for row in rows[2:]}, {"cuda700_as_failure_v1"})
        self.assertFalse(any("scored as failures" in line for line in lab.said))
        # A first-batch CUDA 700 is accounted as before, whatever the lane has proved.
        first = self.lab({(TASK, 0): ["cuda700"]}, cuda700_failure_policy="score")
        self.assertEqual(len(first.rows(first.run())), EPISODES)
        # Any other failure of a run that scores CUDA 700 follows the shared policy.
        other = self.lab({(TASK, 1): ["crash"]}, cuda700_failure_policy="score")
        self.assertEqual({row.get("accounting_policy") for row in other.rows(other.run())[2:]}, {supervision.POLICY})
        # Without the option a CUDA 700 is a simulator crash like any other.
        plain = self.lab({(TASK, 1): ["cuda700"]})
        self.assertEqual({row.get("failure_kind") for row in plain.rows(plain.run())[2:]}, {supervision.CRASH})

    def test_the_evaluation_reports_shared_rows_and_leaves_cuda700_alone(self):
        tasks = [TASK, "stack_bowls_random"]
        lab = self.lab({(TASK, 1): ["crash"]}, tasks=tasks)
        cases = [lab.case(task) for task in tasks]
        bundles = [ArtifactBundle(request_id=task, case_id=task, outputs={
            "episodes": Artifact.file("robot.episode_records", lab.run(task))}) for task in tasks]
        for ratio, reminded in ((0.1, True), (0.5, False)):
            benchmark = RoboDojo({"episodes": EPISODES, "tasks": tasks, "abnormal_warn_ratio": ratio})
            run_dir = lab.root / f"evaluate-{ratio}"
            run_dir.mkdir()
            output = io.StringIO()
            with redirect_stderr(output):
                evaluation = benchmark.evaluate(cases, bundles, SimpleNamespace(run_dir=run_dir))
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[0], "Abnormal episodes counted as failure: tasks=1, episodes=4 (simulator_crash=4); "
                                       "native episodes=8; abnormal ratio=33.33%")
            self.assertEqual(len(lines) == 2 and lines[1].startswith("REMINDER: 33.3% of the scored episodes are abnormal"),
                             reminded)
            metrics, metadata = evaluation.metrics, evaluation.metadata
            self.assertEqual((metrics["episodes"], metrics["abnormal_episodes"], metrics["native_episodes"]), (12, 4, 8))
            self.assertEqual(metrics["episode_success_rate"], 4 / 12)  # the failed slots stay in the denominator
            self.assertFalse(any("cuda700" in key for key in metrics))
            self.assertEqual((metadata["protocol_complete"], metadata["claim_level"], metadata["accounting_policy"]),
                             (False, "evaluation_with_accounted_failures", [supervision.POLICY]))
            self.assertEqual(metadata["abnormal_episodes"]["tasks"][0]["failed_episodes"], 4)
            self.assertEqual(json.loads((run_dir / "abnormal-episodes.json").read_text())["warn_ratio"], ratio)
        # With CUDA 700 rows too, each record keeps its own count and the native count is shared.
        mixed = self.lab({(TASK, 1): ["cuda700"], ("stack_bowls_random", 1): ["crash"]}, tasks=tasks,
                         cuda700_failure_policy="score")
        bundles = [ArtifactBundle(request_id=task, case_id=task, outputs={
            "episodes": Artifact.file("robot.episode_records", mixed.run(task))}) for task in tasks]
        output = io.StringIO()
        with redirect_stderr(output):
            evaluation = mixed.benchmark.evaluate(cases, bundles, SimpleNamespace(run_dir=mixed.root))
        self.assertEqual((evaluation.metrics["cuda700_failed_episodes"], evaluation.metrics["abnormal_episodes"],
                          evaluation.metrics["native_episodes"]), (4, 8, 4))
        self.assertEqual(evaluation.metadata["cuda700_failures"]["native_episodes"], 4)
        self.assertEqual(evaluation.metadata["abnormal_episodes"]["kinds"], {"cuda_700": 4, "simulator_crash": 4})
        self.assertIn("CUDA 700 counted as failure: tasks=1, episodes=4; native episodes=4", output.getvalue())
        self.assertIn("Abnormal episodes counted as failure: tasks=2, episodes=8", output.getvalue())

    def test_the_options_enter_no_identity(self):
        options = {"abnormal_episodes": "raise", "abnormal_attempts": 5, "abnormal_streak_limit": 9,
                   "abnormal_warn_ratio": 0.5}
        for adapter in (RoboDojo, RoboDojoRoboProbe):
            self.assertEqual(identity_options(adapter, {"episodes": 2, **options}), {"episodes": 2})
        with self.assertRaises(ValueError):
            RoboDojo({"abnormal_episodes": "skip"}).task_definitions()
        self.assertEqual(RoboDojo({}).task_definitions(), RoboDojo(options).task_definitions())

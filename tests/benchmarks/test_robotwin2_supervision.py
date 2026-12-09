"""Fault injection: a simulator that hangs, crashes, times out and is killed mid-episode.

Whatever the simulator and the job do, a task ends with exactly one outcome per episode, and a
run that was killed and resumed yields the rows of the same run left alone.
"""
from contextlib import redirect_stderr
import copy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from worldaakit._engine.cache import identity_options
from worldaakit._engine.runtime import CommandFailed, CommandStalled
from worldaakit.benchmarks.robotwin2 import RoboTwin2, parse_robotwin2_result
from worldaakit.harness import supervision
from worldaakit.harness.episodes import EpisodeStore

TASK, EPISODES = "adjust_bottle", 6
POLICY = {"model": "m", "version": "1"}
SERVICE = {"url": "http://127.0.0.1:9/t", "model": {"id": "m", "version": "1", "options": {}, "content": {"weights": "w"}}}


def manifest():
    value = {"benchmark": "robotwin", "task": TASK, "mode": "demo_randomized",
             "entries": [{"episode": i, "seed": 100000 + i, "instructions": {"unseen": "test"}} for i in range(EPISODES)]}
    checksum = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**value, "manifest_hash": "sha256:" + checksum}


class Killed(BaseException):
    """The job is killed while the simulator runs (a platform reclaim)."""


class Lab:
    """One task against a scripted simulator. ``script`` maps an episode to what its simulator
    does on each call (the last entry repeats): ok, crash, hang or timeout. Every call consumes
    policy sampling state, and a native episode's length records the state it started from, so
    rows show whether the sampling stream was continued exactly."""

    def __init__(self, root, script=None, options=None):
        self.root, self.script, self.options = Path(root), script or {}, options or {}
        self.calls, self.done, self.said, self.runs = [], {}, [], 0
        self.manifest = manifest()
        (self.root / "policy.yaml").write_text("{}")

    def store(self):
        return EpisodeStore(self.root / "cache", {"model": "same", "task": TASK})

    def run(self, *, kill=None, start=0, dead_policy=False, stateful=True):
        """One job: a fresh policy session at sampling state ``start``; ``kill`` = (episode, call of this job)."""
        self.runs += 1
        name = f"run-{self.runs}"
        rng = {"format": "torch_rng_v1", "counter": start}
        seen, lab = {}, self

        class Channel:
            ports = {"joint_action": {}}
            endpoint = {"constraints": {"policy_rng": "torch_rng_v1" if stateful else "per_call_seed"}}

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def sampling_state(self, restore=None):
                if dead_policy and restore is not None:
                    raise ConnectionError("policy gone")
                if restore is not None:
                    rng.clear()
                    rng.update(restore)
                return dict(rng)

        def command(arguments, **kwargs):
            output = Path(arguments[arguments.index("--result-file") + 1])
            audit = Path(arguments[arguments.index("--record") + 1])
            if arguments[arguments.index("--operation") + 1] == "build_manifest":
                output.write_text(json.dumps(lab.manifest))
                audit.write_text('{"origins": {}}')
                return
            index = int(arguments[arguments.index("--episode-start") + 1])
            seen[index] = seen.get(index, 0) + 1
            if kill == (index, seen[index]):
                raise Killed()
            lab.calls.append(index)
            lab.done[index] = lab.done.get(index, 0) + 1
            plan = lab.script.get(index, ["ok"])
            action = plan[min(lab.done[index], len(plan)) - 1]
            before = rng["counter"]
            rng["counter"] += 7
            log = lab.root / name / f"sim-{index}-{lab.done[index]}.stdout.log"
            log.write_text(f"step: {before} / 400\n")
            if action == "crash":
                raise CommandFailed(f"command failed with exit code -11; see {log}")
            if action == "hang":
                raise CommandStalled(f"no semantic progress for 900.0s; see {log}")
            if action == "timeout":
                raise TimeoutError("command timed out after 5s")
            entry = lab.manifest["entries"][index]
            success = (index + before // 7) % 2 == 0
            output.write_text(json.dumps({
                "operation": "run_eval", "instruction_type": "unseen", "task": TASK, "mode": "demo_randomized",
                "episode_start": index, "num_episodes": 1, "total_episodes": EPISODES,
                "manifest_hash": lab.manifest["manifest_hash"], "successes": int(success), "policy": POLICY,
                "episodes": [{"episode": index, "seed": entry["seed"], "instruction": "test", "success": success,
                              "steps": 10 + before}]}))
            audit.write_text('{"origins": {}}')

        (self.root / name).mkdir()
        attempt = self.root / name / "attempt"
        attempt.mkdir()
        benchmark = RoboTwin2({"episodes": EPISODES, "environment": "/usr/bin/python3", "assets": str(self.root),
                               "rollout_chunk_size": 1, "episode_cache_dir": str(self.root / "cache"), **self.options})
        self.case = SimpleNamespace(id=TASK, metadata=benchmark.task_definitions()[TASK])
        context = SimpleNamespace(command=command, run_dir=self.root / name, log=self.said.append)
        self.rng, self.attempt, self.benchmark = rng, attempt, benchmark
        with patch("worldaakit.benchmarks.robotwin2.recovery_store", side_effect=lambda *_: self.store()), \
                patch("worldaakit.benchmarks.robotwin2.connect", return_value=Channel()), \
                patch.object(RoboTwin2, "client", return_value=(self.root, self.root / "native.py", self.root / "policy.yaml")):
            return benchmark.execute_task(self.case, SERVICE, self.root, attempt, context, 1000)

    def rows(self, result):
        rows = parse_robotwin2_result(result, task=TASK, definition=self.case.metadata)
        return [{key: value for key, value in row.items() if key != "source"} for row in rows]

    def stored(self):
        return sorted(int(path.stem.split("-")[1]) for path in self.store().root.glob("episode-*.json"))

    def ledger(self, index):
        path = self.root / "cache" / "stall-records" / f"{TASK}-episode-{index:03d}.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


class RoboTwinSupervisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.count = 0

    def tearDown(self):
        self.tmp.cleanup()

    def lab(self, script=None, **options):
        self.count += 1
        root = Path(self.tmp.name) / f"lab-{self.count}"
        root.mkdir()
        return Lab(root, script, options)

    def assertOneOutcomeEach(self, lab, rows):
        self.assertEqual([row["episode_id"] for row in rows], [f"{TASK}/{i}" for i in range(EPISODES)])
        self.assertEqual(lab.stored(), list(range(EPISODES)))

    def test_a_clean_run_is_unchanged_and_says_nothing(self):
        lab = self.lab()
        rows = lab.rows(lab.run())
        self.assertOneOutcomeEach(lab, rows)
        self.assertEqual(lab.calls, list(range(EPISODES)))
        self.assertFalse(any("failure_kind" in row for row in rows))
        self.assertEqual([row["episode_length"] for row in rows], [10 + 7 * i for i in range(EPISODES)])
        self.assertEqual(lab.said, [])
        self.assertFalse((lab.root / "cache" / "stall-records").exists())
        self.assertNotIn("accounted_failure", json.loads((lab.attempt / "native/result.json").read_text()))

    def test_a_transient_failure_is_retried_and_the_episode_stays_native(self):
        for action in ("crash", "hang", "timeout"):
            with self.subTest(action=action):
                lab = self.lab({2: [action, "ok"]}, episode_timeout_seconds=5)
                rows = lab.rows(lab.run())
                self.assertOneOutcomeEach(lab, rows)
                self.assertFalse(any("failure_kind" in row for row in rows))
                # The retry starts from the state the episode started from: the stream is unbroken.
                self.assertEqual([row["episode_length"] for row in rows], [10 + 7 * i for i in range(EPISODES)])
                self.assertEqual(lab.calls, [0, 1, 2, 2, 3, 4, 5])
                self.assertEqual(len(lab.said), 1)
                self.assertIn(f"{TASK} episode 2: simulator_", lab.said[0])

    def test_an_episode_that_always_fails_is_one_labelled_failure_and_the_task_goes_on(self):
        kinds = {"crash": supervision.CRASH, "hang": supervision.HANG, "timeout": supervision.TIMEOUT}
        for action, kind in kinds.items():
            with self.subTest(action=action):
                lab = self.lab({3: [action]}, episode_timeout_seconds=5)
                result = lab.run()
                rows = lab.rows(result)
                self.assertOneOutcomeEach(lab, rows)
                self.assertEqual(lab.calls, [0, 1, 2, 3, 3, 4, 5])  # bounded: two attempts, then on
                abnormal = [row for row in rows if "failure_kind" in row]
                self.assertEqual([(row["episode_id"], row["failure_kind"], row["success"], row["native_observation"],
                                   row["accounting_policy"]) for row in abnormal],
                                 [(f"{TASK}/3", kind, False, False, supervision.POLICY)])
                # The skipped episode consumed no sampling state: episode 4 starts where episode 3 did.
                self.assertEqual([row["episode_length"] for row in rows], [10, 17, 24, 1, 31, 38])
                piece = json.loads((lab.store().root / "episode-00003.json").read_text())["payload"]
                self.assertEqual(piece["policy"], POLICY)  # named after a native episode of the task
                self.assertEqual(piece["policy_state_before"], piece["policy_state_after"])
                detail = piece["accounted_failure"]
                self.assertEqual((detail["kind"], detail["attempts"], detail["confirmed_by_earlier_run"]), (kind, 2, False))
                self.assertEqual(bool(detail["logs"]), action != "timeout")
                self.assertTrue((lab.attempt / "native/episode-003-accounted-failure.json").is_file())
                self.assertEqual(len(lab.ledger(3)), 2)
                self.assertIn(f"abnormal episode scored as a failure: {TASK} episode 3 ({kind}, 2 failed attempts)", lab.said)

    def test_a_killed_and_resumed_run_yields_the_rows_of_the_run_left_alone(self):
        script = {1: ["crash", "ok"], 3: ["hang"], 5: ["crash"]}
        reference = self.lab(script)
        expected = reference.rows(reference.run())
        self.assertEqual([row.get("failure_kind") for row in expected],
                         [None, None, None, supervision.HANG, None, supervision.CRASH])
        # Kills while episode 0 starts, in a retry, in the last attempt of an abnormal episode, after
        # an abnormal episode that is still held, and at the very end; and several kills in one history.
        for kills in ([(0, 1)], [(1, 2)], [(3, 2)], [(4, 1)], [(5, 2)], [(1, 1), (3, 1), (4, 1), (5, 1)]):
            with self.subTest(kills=kills):
                lab = self.lab(script)
                for kill in kills:
                    with self.assertRaises(Killed):
                        lab.run(kill=kill)
                rows = lab.rows(lab.run())
                self.assertOneOutcomeEach(lab, rows)
                self.assertEqual(rows, expected)
                self.assertEqual(lab.rng, reference.rng)  # and the policy ends in the same sampling state

    def test_attempts_count_across_jobs_so_a_long_hang_is_bounded(self):
        lab = self.lab({2: ["hang"]})
        with self.assertRaises(Killed):
            lab.run(kill=(2, 2))  # the job dies in the second attempt, as a reclaimed job does
        self.assertEqual(len(lab.ledger(2)), 1)
        calls = len(lab.calls)
        rows = lab.rows(lab.run())
        self.assertEqual(lab.calls[calls:], [2, 3, 4, 5])  # one more attempt, not two
        detail = json.loads((lab.store().root / "episode-00002.json").read_text())["payload"]["accounted_failure"]
        self.assertEqual((detail["attempts"], detail["confirmed_by_earlier_run"]), (2, True))
        self.assertEqual(rows[2]["failure_kind"], supervision.HANG)

    def test_a_streak_on_one_lane_is_a_lane_fault_and_an_earlier_run_confirms_it(self):
        lab = self.lab({1: ["crash"], 2: ["hang"], 3: ["crash"]})
        with self.assertRaisesRegex(supervision.LaneFault, r"3 consecutive abnormal episodes \(1, 2, 3\)"):
            lab.run()
        self.assertEqual(lab.stored(), [0])  # nothing of the streak is kept
        self.assertEqual(lab.calls, [0, 1, 1, 2, 2, 3, 3])
        calls = len(lab.calls)
        rows = lab.rows(lab.run())  # another job: the same episodes fail again, so it is the episodes
        self.assertOneOutcomeEach(lab, rows)
        self.assertEqual(lab.calls[calls:], [1, 2, 3, 4, 5])
        self.assertEqual([row.get("failure_kind") for row in rows],
                         [None, supervision.CRASH, supervision.HANG, supervision.CRASH, None, None])

    def test_a_dead_policy_fails_the_task_and_counts_nothing(self):
        lab = self.lab({1: ["crash"]})
        with self.assertRaises(ConnectionError):
            lab.run(dead_policy=True)
        self.assertEqual((lab.stored(), lab.ledger(1)), ([0], []))
        self.assertFalse(any("scored as a failure" in line for line in lab.said))

    def test_the_first_episode_can_be_abnormal_and_a_task_without_a_native_episode_fails(self):
        lab = self.lab({0: ["hang"]})
        rows = lab.rows(lab.run())
        self.assertOneOutcomeEach(lab, rows)
        self.assertEqual(rows[0]["failure_kind"], supervision.HANG)
        self.assertEqual(json.loads((lab.store().root / "episode-00000.json").read_text())["payload"]["policy"], POLICY)
        nothing = self.lab({i: ["crash"] for i in range(EPISODES)}, abnormal_streak_limit=EPISODES + 1)
        with self.assertRaisesRegex(ValueError, "no native episode names the policy"):
            nothing.run()
        self.assertEqual(nothing.stored(), [])

    def test_a_chain_that_started_mid_session_is_continued_exactly(self):
        reference = self.lab()
        expected = reference.rows(reference.run(start=700))  # the task ran second on its lane
        lab = self.lab()
        with self.assertRaises(Killed):
            lab.run(start=700, kill=(3, 1))
        rows = lab.rows(lab.run(start=0))  # resumed in a fresh policy session
        self.assertEqual(rows, expected)
        record = json.loads((lab.attempt / "rng-chain-resume.json").read_text())
        self.assertEqual((record["policy"], record["first_cached_episode"], record["cached_episodes_changed"]),
                         ("rng_chain_resume_v1", 0, False))
        self.assertEqual(lab.said, [])
        self.assertFalse((reference.attempt / "rng-chain-resume.json").exists())

    def test_what_the_runtime_patch_recorded_is_read_as_it_is(self):
        lab = self.lab({4: ["hang"]})
        with self.assertRaises(Killed):
            lab.run(kill=(2, 1))
        store, state = lab.store(), {"format": "torch_rng_v1", "counter": 14}
        entry = lab.manifest["entries"][2]
        legacy = {"operation": "run_eval", "instruction_type": "unseen", "task": TASK, "mode": "demo_randomized",
                  "manifest_hash": lab.manifest["manifest_hash"], "policy": POLICY, "episode_start": 2, "num_episodes": 1,
                  "total_episodes": EPISODES, "successes": 0, "sealed_manifest": lab.manifest,
                  "episodes": [{"episode": 2, "seed": entry["seed"], "instruction": "test", "success": False, "steps": 1,
                                "accounted_failure": "simulator_hang_as_failure_v1"}],
                  "accounted_failure": {"policy": "simulator_hang_as_failure_v1", "kind": "simulator_hang"},
                  "policy_state_before": state, "policy_state_after": state}
        proof = lab.root / "legacy-audit.json"
        proof.write_text("{}")
        with store.locked():
            store.save(2, legacy, provenance=[("imports", proof)], validate=lambda payload: None)
        records = lab.root / "cache" / "stall-records"
        records.mkdir(parents=True)
        (records / f"{TASK}-episode-004.jsonl").write_text(json.dumps({"at": "t", "error": "no semantic progress"}) + "\n")
        calls = len(lab.calls)
        rows = lab.rows(lab.run())
        self.assertOneOutcomeEach(lab, rows)
        self.assertEqual(lab.calls[calls:], [3, 4, 5])  # episode 2 is reused; the patch's count for 4 stands
        self.assertEqual([(row.get("failure_kind"), row.get("accounting_policy")) for row in rows][2:5],
                         [(supervision.HANG, "simulator_hang_as_failure_v1"), (None, None),
                          (supervision.HANG, supervision.POLICY)])

    def test_raise_keeps_the_task_failing_and_refuses_recorded_abnormal_episodes(self):
        lab = self.lab({3: ["crash"]})
        result = lab.run()
        strict = RoboTwin2({"episodes": EPISODES, "assets": str(lab.root), "abnormal_episodes": "raise"})
        with self.assertRaisesRegex(ValueError, "cannot reuse episodes recorded as abnormal"):
            strict.validate_result(result, lab.case)
        other = self.lab({3: ["crash"]}, abnormal_episodes="raise")
        with self.assertRaises(CommandFailed):
            other.run()
        self.assertEqual((other.calls, other.stored(), other.ledger(3)), ([0, 1, 2, 3], [0, 1, 2], []))
        retried = self.lab({3: ["crash", "ok"]}, abnormal_episodes="raise", episode_attempts=2)
        self.assertFalse(any("failure_kind" in row for row in retried.rows(retried.run())))

    def test_the_budget_of_the_task_is_not_a_failure_of_an_episode(self):
        lab = self.lab({2: ["timeout"]})  # no episode limit: the timeout was the task's remaining time
        with self.assertRaises(supervision.DeadlineExhausted):
            lab.run()
        self.assertEqual((lab.calls, lab.ledger(2)), ([0, 1, 2], []))

    def test_a_stateless_policy_is_supervised_too(self):
        lab = self.lab({3: ["hang"]})
        rows = lab.rows(lab.run(stateful=False))
        self.assertOneOutcomeEach(lab, rows)
        self.assertEqual(rows[3]["failure_kind"], supervision.HANG)
        self.assertNotIn("policy_state_before", json.loads((lab.store().root / "episode-00003.json").read_text())["payload"])

    def test_the_evaluation_marks_saves_and_prints_what_was_counted(self):
        lab = self.lab({3: ["hang"]})
        result = lab.run()
        prediction = SimpleNamespace(case_id=TASK, outputs={"episodes": SimpleNamespace(uri=str(result))})
        for ratio, reminded in ((0.1, True), (0.5, False)):
            benchmark = RoboTwin2({"episodes": EPISODES, "assets": str(lab.root), "tasks": [TASK],
                                   "abnormal_warn_ratio": ratio})
            run_dir = lab.root / f"evaluate-{ratio}"
            run_dir.mkdir()
            output = io.StringIO()
            with redirect_stderr(output):
                evaluation = benchmark.evaluate([lab.case], [prediction], SimpleNamespace(run_dir=run_dir))
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[0], "Abnormal episodes counted as failure: tasks=1, episodes=1 (simulator_hang=1); "
                                       "native episodes=5; abnormal ratio=16.67%")
            self.assertEqual(len(lines) == 2 and lines[1].startswith("REMINDER: 16.7% of the scored episodes are abnormal"),
                             reminded)
            metadata = evaluation.metadata
            self.assertEqual((metadata["protocol_complete"], metadata["claim_level"], metadata["accounting_policy"]),
                             (False, "evaluation_with_accounted_failures", [supervision.POLICY]))
            self.assertEqual(metadata["abnormal_episodes"]["tasks"], [{"task": TASK, "failed_episodes": 1,
                                                                       "episodes": [f"{TASK}/3"]}])
            self.assertEqual((evaluation.metrics["abnormal_episodes"], evaluation.metrics["native_episodes"]), (1.0, 5.0))
            saved = json.loads((run_dir / "abnormal-episodes.json").read_text())
            self.assertEqual((saved["failed_episodes"], saved["native_episodes"], saved["warn_ratio"]), (1, 5, ratio))
            marked = [row for row in evaluation.samples if row.get("failure_kind")]
            self.assertEqual([row["episode_id"] for row in marked], [f"{TASK}/3"])
            summary = json.loads((run_dir / "native/summary.json").read_text())
            self.assertEqual(summary["abnormal_episodes"]["failed_episodes"], 1)
        clean = self.lab()
        prediction = SimpleNamespace(case_id=TASK, outputs={"episodes": SimpleNamespace(uri=str(clean.run()))})
        output = io.StringIO()
        with redirect_stderr(output):
            evaluation = RoboTwin2({"episodes": EPISODES, "assets": str(clean.root), "tasks": [TASK]}).evaluate(
                [clean.case], [prediction], SimpleNamespace(run_dir=clean.root))
        self.assertEqual(output.getvalue(), "")
        self.assertFalse((clean.root / "abnormal-episodes.json").exists())
        self.assertFalse({"abnormal_episodes", "native_episodes", "abnormal_ratio"} & set(evaluation.metrics))
        self.assertNotIn("abnormal_episodes", evaluation.metadata)

    def test_the_options_enter_no_identity(self):
        options = {"abnormal_episodes": "raise", "abnormal_attempts": 5, "abnormal_streak_limit": 9,
                   "abnormal_warn_ratio": 0.5}
        self.assertEqual(identity_options(RoboTwin2, {"episodes": 2, **options}), {"episodes": 2})
        with self.assertRaises(ValueError):
            RoboTwin2({"abnormal_episodes": "skip"}).task_definitions()
        self.assertEqual(copy.deepcopy(RoboTwin2({}).task_definitions()), RoboTwin2(options).task_definitions())


if __name__ == "__main__":
    unittest.main()

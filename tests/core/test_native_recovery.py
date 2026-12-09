import json
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from worldaakit.harness.episodes import EpisodeStore
from worldaakit._engine.runtime import CommandFailed, CommandStalled, RuntimeExecutor
from worldaakit.benchmarks.robotwin2 import RoboTwin2, parse_robotwin2_result
from worldaakit.harness.activity import OutputProgress
from worldaakit.benchmarks._backends.robodojo.progress import parse as robodojo_progress
from worldaakit.benchmarks._backends.robotwin.progress import parse as robotwin_progress
from worldaakit.contracts import RuntimeSpec


def result_fixture():
    manifest = {"benchmark": "robotwin", "task": "adjust_bottle", "mode": "demo_randomized",
                "entries": [{"episode": i, "seed": 100000 + i, "instructions": {"unseen": "test"}}
                            for i in range(2)]}
    checksum = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest["manifest_hash"] = "sha256:" + checksum
    return {"task": "adjust_bottle", "mode": "demo_randomized", "num_episodes": 2, "total_episodes": 2,
            "episode_start": 0, "manifest_hash": manifest["manifest_hash"], "sealed_manifest": manifest,
            "successes": 1, "instruction_type": "unseen", "policy": {"model": "m", "version": "1"},
            "episodes": [{"episode": i, "seed": 100000 + i, "instruction": "test", "success": i == 0,
                          "steps": 7 + i} for i in range(2)]}


class NativeRecoveryTest(unittest.TestCase):
    def test_noisy_live_process_and_repeated_counters_do_not_mask_stall(self):
        with tempfile.TemporaryDirectory() as directory:
            command = ["python", "-c", "import os,json,time; p=os.environ['WORLDAAKIT_PROGRESS_FILE']; "
                       "[(open(p,'a').write(json.dumps({'completed':1})+'\\n'),print('heartbeat',flush=True),time.sleep(.02)) for _ in range(100)]"]
            with self.assertRaises(CommandStalled):
                RuntimeExecutor(RuntimeSpec()).run(command, cwd=directory, log_dir=directory, name="stall",
                                               inactivity_timeout_seconds=.15, progress_startup_timeout_seconds=1)
            detail = json.loads(next(Path(directory).glob("*.watchdog.json")).read_text())
            self.assertEqual(detail["last_completed"], 1)

    def test_semantic_progress_prevents_stall_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory:
            command = ["python", "-c", "import os,json,time; p=os.environ['WORLDAAKIT_PROGRESS_FILE']; "
                       "[(open(p,'a').write(json.dumps({'completed':i+1})+'\\n'),time.sleep(.05)) for i in range(8)]"]
            result = RuntimeExecutor(RuntimeSpec()).run(command, cwd=directory, log_dir=directory, name="active",
                                                    inactivity_timeout_seconds=.3, progress_startup_timeout_seconds=1)
            self.assertEqual(result.returncode, 0)

    def test_native_bridge_ignores_noise_and_duplicate_action_counters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            path.touch()
            activity = OutputProgress(str(path), robotwin_progress)
            for line in ("heartbeat", "step: 2 / 1", "step: 0 / 400", "step: 1 / 400",
                         "step: 1 / 400", "\rstep: \x1b[92m2 / 400\x1b[0m"):
                activity.observe(line)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([x["completed"] for x in records], [1, 2])

    def test_feedback_decisions_advance_while_native_motion_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            path.touch()
            activity = OutputProgress(str(path), robotwin_progress)
            for line in ("step: 11 / 400", "feedback decision completed: 20",
                         "feedback decision completed: 20", "feedback decision completed: 19",
                         "feedback decision completed: 21", "step: 11 / 400",
                         "request started", "feedback decision completed: 0"):
                activity.observe(line)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([x["completed"] for x in records], [1, 2, 3])
            self.assertEqual(records[-1]["unit"], "control events")
            self.assertIsNone(records[-1]["total"])

    def test_robodojo_does_not_accept_robotwin_decision_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.jsonl"
            path.touch()
            OutputProgress(str(path), robodojo_progress).observe("feedback decision completed: 1")
            self.assertEqual(path.read_text(), "")

    def test_unchanged_model_failure_is_reused_and_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit = root / "audit.json"
            audit.write_text(json.dumps({"origins": {}}))
            identity = {"checkpoint": "sha256:a", "task": "a", "seed": 7}
            store = EpisodeStore(root / "cache", identity)
            def validate(value):
                if value["episode"] != 0 or type(value["success"]) is not bool:
                    raise ValueError("wrong episode")
            with store.locked():
                store.set_manifest({"seed": 7})
                store.save(0, {"episode": 0, "success": False}, provenance=[("imports", audit)], validate=validate)
                self.assertFalse(store.load(0, validate)["payload"]["success"])
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    store.save(0, {"episode": 0, "success": True}, provenance=[("imports", audit)], validate=validate)
                with self.assertRaisesRegex(ValueError, "manifest changed"):
                    store.set_manifest({"seed": 8})
                audit.write_text("{}")  # A service can legitimately update its final import record.
                record = store.load(0, validate)
                Path(record["provenance"][0]["path"]).write_text("{}")
                with self.assertRaisesRegex(ValueError, "provenance changed"):
                    store.load(0, validate)
            other = EpisodeStore(root / "cache", {**identity, "checkpoint": "sha256:b"})
            with other.locked():
                self.assertIsNone(other.load(0, validate))

    def test_interrupted_adapter_resumes_only_missing_episode_and_keeps_failure(self):
        self._interrupted_adapter(False)

    def test_interrupted_adapter_restores_policy_rng_stream(self):
        self._interrupted_adapter(True)

    def _interrupted_adapter(self, stateful, policy_contract="torch_rng_v1"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "policy.yaml"
            config.write_text("{}")
            service = {"url": "http://127.0.0.1:9/t",
                       "model": {"id": "m", "version": "1", "options": {}, "content": {"weights": "w"}}}
            context = SimpleNamespace(command=None)
            client = (root, root / "native.py", config)
            rng = {"format": policy_contract, "counter": 0}

            class Channel:
                """The lane's model as the harness reaches it: its action, RNG contract and state."""
                ports = {"joint_action": {}}
                endpoint = {"constraints": {"policy_rng": policy_contract if stateful else "per_call_seed"}}

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    pass

                def sampling_state(self, restore=None):
                    if restore is not None:
                        rng.clear()
                        rng.update(restore)
                    return dict(rng)
            # abnormal_episodes=raise: the task fails on a simulator failure, as it did before episodes
            # were supervised (the default now records the episode as a failure; test_robotwin2_supervision).
            benchmark = RoboTwin2({"episodes": 2, "environment": "/usr/bin/python3", "assets": str(root),
                                   "rollout_chunk_size": 1, "episode_cache_dir": str(root / "cache"),
                                   "abnormal_episodes": "raise"})
            case = SimpleNamespace(id="adjust_bottle", metadata=benchmark.task_definitions()["adjust_bottle"])
            fixture = result_fixture()
            fixture["episodes"][0]["success"] = False
            fixture["episodes"][1]["success"] = True
            calls = []
            fail_second = True

            def command(arguments, **kwargs):
                nonlocal fail_second
                operation = arguments[arguments.index("--operation") + 1]
                output = Path(arguments[arguments.index("--result-file") + 1])
                audit = Path(arguments[arguments.index("--record") + 1])
                if operation == "build_manifest":
                    calls.append("manifest")
                    output.write_text(json.dumps(fixture["sealed_manifest"]))
                else:
                    index = int(arguments[arguments.index("--episode-start") + 1])
                    calls.append(index)
                    rng["counter"] += 7
                    if index == 1 and fail_second:
                        raise CommandFailed("simulated renderer failure")
                    piece = copy.deepcopy(fixture)
                    piece.update(episode_start=index, num_episodes=1, episodes=[fixture["episodes"][index]],
                                 successes=int(fixture["episodes"][index]["success"]))
                    output.write_text(json.dumps(piece))
                audit.write_text('{"origins": {}}')

            context.command = command

            def store(*_):
                return EpisodeStore(root / "cache", {"model": "same", "task": case.id})

            with patch("worldaakit.benchmarks.robotwin2.recovery_store", side_effect=store), \
                 patch("worldaakit.benchmarks.robotwin2.connect", return_value=Channel()), \
                 patch.object(RoboTwin2, "client", return_value=client):
                attempt = root / "attempt1"
                attempt.mkdir()
                with self.assertRaises(CommandFailed):
                    benchmark.execute_task(case, service, root, attempt, context, 100)
                self.assertEqual(calls, ["manifest", 0, 1])
                calls.clear()
                rng["counter"] = 0  # The next attempt starts from a reset policy.
                fail_second = False
                attempt = root / "attempt2"
                attempt.mkdir()
                result = benchmark.execute_task(case, service, root, attempt, context, 100)
            self.assertEqual(calls, [1])
            self.assertEqual(json.loads(result.read_text())["reused_episode_indices"], [0])
            rows = parse_robotwin2_result(result, task=case.id, definition=case.metadata)
            self.assertEqual([row["success"] for row in rows], [False, True])
            if stateful:
                self.assertEqual(rng["counter"], 14)


if __name__ == "__main__":
    unittest.main()

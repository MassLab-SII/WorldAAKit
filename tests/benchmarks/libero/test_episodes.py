import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from worldaakit.benchmarks._backends.libero import unified
from worldaakit.io import digest_file

from .simulation import Environment


class UnifiedEpisodeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_episode(self, env, act=None, name="trace.jsonl"):
        return unified.run_episode(env, act or (lambda obs, prompt: [2, 0, 0, 0, 0, 0, 1]),
                                   [3.5], "move", unified.episode_seed("libero_spatial/0", 0),
                                   self.root / name)

    def test_full_failure_has_600_policy_steps_in_addition_to_five_settle_steps(self):
        env = Environment()
        record = self.run_episode(env)
        self.assertEqual((record["policy_steps"], record["env_steps"], record["success"]), (600, 605, False))
        self.assertEqual(env.actions[:5], [[0.0] * 7] * 5)
        self.assertEqual(env.actions[5:], [[2, 0, 0, 0, 0, 0, 1]] * 600)
        self.assertEqual(env.state, [3.5])
        unified.validate_episode(record)

    def test_only_native_success_stops_policy_steps(self):
        for success_at, steps in [(1, 1), (8, 3), (605, 600)]:
            with self.subTest(success_at=success_at):
                record = self.run_episode(Environment(success_at), name=f"{success_at}.jsonl")
                self.assertEqual((record["policy_steps"], record["success"]), (steps, True))
                unified.validate_episode(record)

    def test_policy_randomness_does_not_change_environment_trace(self):
        def noisy(obs, prompt):
            np.random.random(37)
            random.random()
            return [2, 0, 0, 0, 0, 0, 1]

        first = self.run_episode(Environment(14), name="first.jsonl")
        second = self.run_episode(Environment(14), noisy, name="second.jsonl")
        self.assertEqual(first["trace_sha256"], second["trace_sha256"])

    def test_rng_restored_even_after_simulator_exception(self):
        outer_numpy, outer_python = np.random.get_state(), random.getstate()
        domain = unified.EnvironmentRNG(17)

        def fail():
            np.random.random()
            random.random()
            raise RuntimeError("simulator error")

        with self.assertRaisesRegex(RuntimeError, "simulator error"):
            domain.call(fail)
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], outer_numpy[0])
        np.testing.assert_array_equal(after_numpy[1], outer_numpy[1])
        self.assertEqual(after_numpy[2:], outer_numpy[2:])
        self.assertEqual(random.getstate(), outer_python)
        expected_numpy, expected_python = np.random.RandomState(17), random.Random(17)
        expected_numpy.random_sample()
        expected_python.random()
        self.assertEqual(domain.call(np.random.random), expected_numpy.random_sample())
        self.assertEqual(domain.call(random.random), expected_python.random())

    def test_invalid_action_and_infrastructure_error_propagate_with_partial_trace(self):
        for index, action in enumerate(([0] * 6, [0] * 8, [float("nan")] * 7, [float("inf")] * 7)):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "finite native 7D"):
                self.run_episode(Environment(), lambda obs, prompt, action=action: action, f"invalid-{index}.jsonl")
            self.assertEqual(len((self.root / f"invalid-{index}.jsonl").read_text().splitlines()), 5)
        env = Environment()
        with (patch.object(env, "step", side_effect=RuntimeError("physics failed")),
              self.assertRaisesRegex(RuntimeError, "physics failed")):
            self.run_episode(env, name="physics.jsonl")
        self.assertEqual((self.root / "physics.jsonl").read_text(), "")

    def test_trace_cannot_overwrite_previous_evidence(self):
        self.run_episode(Environment(8))
        with self.assertRaises(FileExistsError):
            self.run_episode(Environment(8))

    def test_resealed_invalid_trace_is_rejected(self):
        record = self.run_episode(Environment(8))
        original = Path(record["trace"]).read_text()
        changes = [
            lambda rows: rows.pop(),
            lambda rows: rows[0].update(step=True),
            lambda rows: rows[1].update(step=0),
            lambda rows: rows[0].update(observation_sha256="bad"),
            lambda rows: rows[0].update(action=[0] * 6),
            lambda rows: rows[0].update(action=[float("nan")] * 7),
            lambda rows: rows[0].update(action=[1] * 7),
            lambda rows: rows[5].update(success=True),
            lambda rows: rows[-1].update(success=False),
            lambda rows: rows[-1].update(success=1),
        ]
        for change in changes:
            rows = [json.loads(line) for line in original.splitlines()]
            change(rows)
            Path(record["trace"]).write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            record["trace_sha256"] = digest_file(record["trace"])
            with self.assertRaises(ValueError):
                unified.validate_episode(record)

    def test_result_cannot_turn_short_run_or_error_into_scored_failure(self):
        record = self.run_episode(Environment(8))
        for change in ({"success": False}, {"error": "CUDA failure"}, {"policy_steps": True},
                       {"env_steps": 7}, {"policy_steps": 601, "env_steps": 606}, {"trace_sha256": "0" * 64}):
            modified = copy.deepcopy(record)
            modified.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                unified.validate_episode(modified)

    def test_episode_seeds_match_archived_population(self):
        # Published preflight records for episode zero, one task from each suite.
        self.assertEqual([unified.episode_seed(suite + "/0", 0) for suite in
                          ("libero_spatial", "libero_object", "libero_goal", "libero_10")],
                         [470323424, 3269651154, 2036356482, 3021048598])
        self.assertNotEqual(unified.episode_seed("libero_spatial/0", 0),
                            unified.episode_seed("libero_spatial/0", 1))

    def test_physics_runtime_is_checked_before_simulator_imports(self):
        versions = {"robosuite": "1.4.0", "mujoco": "2.3.7", "numpy": "1.22.4", "torch": "2.5.1+cpu", "scipy": "1.10.1"}
        with (patch.object(unified.sys, "version_info", (3, 10, 13)),
              patch.object(unified.importlib.metadata, "version", side_effect=versions.__getitem__)):
            self.assertEqual(unified.check_runtime()["packages"]["torch"], "2.5.1")
            versions["robosuite"] = "1.4.1"
            with self.assertRaisesRegex(ValueError, "runtime differs"):
                unified.check_runtime()

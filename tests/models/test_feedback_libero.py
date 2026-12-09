"""LIBERO feedback bridge (OSC action units) and servo execution tests."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from worldaakit.benchmarks._backends.libero.clients.feedback import execute
from worldaakit.benchmarks._backends.libero.clients.feedback_utils import pose_action, robot_state
from worldaakit.harness.geometry import matrix_to_rot6, rpy_matrix


class FeedbackBridgeTests(unittest.TestCase):
    def test_libero_osc_units_and_gripper_direction(self):
        obs = {
            "robot0_eef_pos": [0, 0, 0.3],
            "robot0_eef_quat": [0, 0, 0, 1],
            "robot0_gripper_qpos": [0.04, -0.04],
        }
        target = robot_state(obs)
        target["arm"]["position"] = [0.025, 0, 0.35]
        target["arm"]["rotation6d"] = matrix_to_rot6(rpy_matrix([0, 0, 0.1]))
        target["arm"]["gripper"] = 0
        action = pose_action(target, obs, np.array([0.05] * 3 + [0.5] * 3))
        np.testing.assert_allclose(action, [0.5, 0, 1, 0, 0, 0.2, 1], atol=1e-7)
        np.testing.assert_allclose(
            pose_action(robot_state(obs), obs, np.array([0.05] * 3 + [0.5] * 3)),
            np.zeros(7),
            atol=1e-10,
        )


def state(degrees):
    return {"arm": {"position": [0, 0, 1], "rotation6d": matrix_to_rot6(rpy_matrix([0, 0, float(np.deg2rad(degrees))])), "gripper": 1.0}}


class ServoTests(unittest.TestCase):
    def test_feedback_tolerance_is_not_used_as_servo_stop_tolerance(self):
        class Env:
            def __init__(self):
                self.states = iter([state(4), state(8), state(8), state(8)])
                self.env = SimpleNamespace(control_freq=20)
            def step(self, action):
                return next(self.states), 0, False, {}
        command = {"kind": "move_eef", "command_id": 0,
                   "targets": {"arm": {**state(10)["arm"], "pose_requested": True, "gripper_requested": False}}}
        with patch("worldaakit.benchmarks._backends.libero.clients.feedback.robot_state", side_effect=copy.deepcopy), patch("worldaakit.benchmarks._backends.libero.clients.feedback.pose_action", return_value=np.zeros(7)):
            _, steps, _, report = execute(Env(), state(0), command, np.ones(6), 100)
        self.assertEqual(steps, 4)
        self.assertTrue(report["execution_detail"]["arm_target_reached_before_gripper"])
        self.assertEqual(report["execution_detail"]["servo_position_tolerance_m"], 0.005)

    def test_blocked_pose_returns_before_budget_and_does_not_close_gripper(self):
        class Env:
            env = SimpleNamespace(control_freq=20)
            def step(self, action):
                return state(0), 0, False, {}
        command = {"kind": "move_eef", "command_id": 0,
                   "targets": {"arm": {**state(40)["arm"], "gripper": 0.0,
                                          "pose_requested": True, "gripper_requested": True}}}
        with patch("worldaakit.benchmarks._backends.libero.clients.feedback.robot_state", side_effect=copy.deepcopy), patch("worldaakit.benchmarks._backends.libero.clients.feedback.pose_action", return_value=np.zeros(7)):
            obs, steps, done, report = execute(Env(), state(0), command, np.ones(6), 100)
        self.assertLess(steps, 100)
        self.assertFalse(done)
        self.assertEqual(report["planner_status"], "servo_stalled")
        self.assertEqual(obs["arm"]["gripper"], 1.0)
        self.assertEqual(report["gripper_settle"], {})

    def test_slow_continuous_progress_is_not_mistaken_for_stall(self):
        class Env:
            env = SimpleNamespace(control_freq=20)
            def __init__(self): self.steps = 0
            def step(self, action):
                self.steps += 1
                return state(min(self.steps * 0.2, 9)), 0, False, {}
        command = {"kind": "move_eef", "command_id": 0,
                   "targets": {"arm": {**state(10)["arm"], "pose_requested": True, "gripper_requested": False}}}
        with patch("worldaakit.benchmarks._backends.libero.clients.feedback.robot_state", side_effect=copy.deepcopy), patch("worldaakit.benchmarks._backends.libero.clients.feedback.pose_action", return_value=np.zeros(7)):
            _, steps, _, report = execute(Env(), state(0), command, np.ones(6), 100)
        self.assertGreater(steps, 20)
        self.assertEqual(report["planner_status"], "accepted")

    def test_short_remaining_budget_is_respected(self):
        class Env:
            env = SimpleNamespace(control_freq=20)
            def step(self, action): return state(0), 0, False, {}
        command = {"kind": "move_eef", "command_id": 0,
                   "targets": {"arm": {**state(40)["arm"], "pose_requested": True, "gripper_requested": False}}}
        with patch("worldaakit.benchmarks._backends.libero.clients.feedback.robot_state", side_effect=copy.deepcopy), patch("worldaakit.benchmarks._backends.libero.clients.feedback.pose_action", return_value=np.zeros(7)):
            _, steps, _, report = execute(Env(), state(0), command, np.ones(6), 7)
        self.assertEqual(steps, 7)
        self.assertEqual(report["planner_status"], "servo_timeout")


if __name__ == "__main__":
    unittest.main()

import unittest

from worldaakit.benchmarks.vidman_calvin import VidManCalvin, VidManCalvinFeedback
from worldaakit.models.calvin_feedback import CalvinFeedbackResponses


class CalvinFeedbackTests(unittest.TestCase):
    def test_controller_contract_and_fresh_scenes(self):
        suite = VidManCalvinFeedback({"limit": 5})
        self.assertEqual(suite.protocol, CalvinFeedbackResponses.protocol)
        self.assertNotEqual(suite.protocol, VidManCalvin.protocol)
        definitions = list(suite.task_definitions().values())
        self.assertEqual([row["first"] for row in definitions], list(range(5)))
        for row in definitions:
            self.assertEqual(row["last"], row["first"] + 1)
            self.assertEqual(row["controller"], "feedback-v4")
        with self.assertRaisesRegex(ValueError, "shard_size"):
            VidManCalvinFeedback({"shard_size": 2})

    def test_reset_clears_prior_images(self):
        model = CalvinFeedbackResponses({})
        model.previous = ["previous subtask image"]
        model.reset("next-subtask")
        self.assertEqual(model.previous, [])

    def test_servo_stops_immediately_at_native_success(self):
        try:
            import numpy as np

            from worldaakit.benchmarks._backends.vidman_calvin import servo
        except ImportError:
            self.skipTest("servo test requires the CALVIN simulator dependencies")
        obs = {"robot_obs": np.array([0.0] * 14 + [1.0])}
        cmd = {"command": "move", "gripper": -1}
        target = {"xyz": [0.12, 0, 0], "quaternion_xyzw": [0, 0, 0, 1], "gripper": -1}
        actions = []

        def step(action):
            actions.append(action)
            return obs, True

        _, feedback = servo.execute(cmd, target, None, obs, 360, step)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0][0], [0.02, 0, 0])
        self.assertEqual(actions[0][2], 1)
        self.assertEqual(feedback["native_steps"], 1)

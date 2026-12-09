"""Feedback geometry, embodiment frames, tolerant decision extraction, and transport retry tests."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from worldaakit.benchmarks._backends.libero.feedback_scaffold import (
    ChatFeedbackController,
    EpisodeMemory,
    VERSION,
    configuration,
    extract_decision,
    model_view,
    scaffold_hash,
    world_axes,
)
from worldaakit.harness.geometry import matrix_quat, matrix_to_rot6, quat_matrix, rpy_matrix
from worldaakit.models._shared.chat_api import APIConnectionError, APIHTTPError, ExternalChatAPI, options

from qwen_feedback_fixtures import (
    BIMANUAL,
    LIBERO_ROBOT,
)


class FeedbackGeometryTests(unittest.TestCase):
    def test_rotation_roundtrip(self):
        for angle in (0, 0.1, 1.2, np.pi):
            m = rpy_matrix([angle, -0.4, 0.7])
            np.testing.assert_allclose(quat_matrix(matrix_quat(m)), m, atol=1e-12)


# --- Embodiment and robot frame tests ---


def measured_state(rotation, arm="arm"):
    return {
        arm: {
            "position": [-0.21, -0.01, 1.17],
            "rotation6d": matrix_to_rot6(rotation),
            "gripper": 0.97,
        }
    }


class EmbodimentTests(unittest.TestCase):
    def test_recorded_panda_initial_pose_reports_downward_approach(self):
        # Actual native-validation initial RPY; expected vector independently
        # follows the Panda hand-to-fingertip +Z geometry in installed MJCF.
        rotation = rpy_matrix(
            [-3.141113458680725, 0.0558548847332274, -0.0017999942175431155]
        )
        view = model_view(measured_state(rotation), LIBERO_ROBOT)["arm"]
        np.testing.assert_allclose(
            view["approach"], [-0.055824967, 0.000579676, -0.998440405], atol=2e-6
        )
        self.assertLess(view["approach"][2], -0.99)
        self.assertLess(abs(view["approach"][0]), 0.06)

    def test_rotated_panda_axes_and_other_robots_are_distinct(self):
        rotation = rpy_matrix([0, np.pi / 2, 0])
        np.testing.assert_allclose(world_axes(rotation, LIBERO_ROBOT)["approach"], [1, 0, 0], atol=1e-8)
        np.testing.assert_allclose(world_axes(rotation, BIMANUAL)["approach"], [0, 0, -1], atol=1e-8)
        np.testing.assert_allclose(world_axes(rotation, LIBERO_ROBOT)["finger_axis"], [0, 1, 0], atol=1e-8)

    def test_invalid_and_mismatched_robots_fail(self):
        for robot in ({**LIBERO_ROBOT, "arms": []}, {**LIBERO_ROBOT, "orientation": "quaternion"},
                      {k: v for k, v in LIBERO_ROBOT.items() if k != "approach_axis_local"},
                      {**LIBERO_ROBOT, "approach_axis_local": [0.0, 1.0]}):
            with self.subTest(robot=robot), self.assertRaisesRegex(ValueError, "wire protocol"):
                configuration(robot=robot)
        with self.assertRaises(ValueError):
            model_view(measured_state(np.eye(3)), BIMANUAL)
        with self.assertRaises(ValueError):
            world_axes(np.zeros((3, 3)), LIBERO_ROBOT)
        with self.assertRaises(TypeError):
            configuration(robot=LIBERO_ROBOT, embodiment="libero-panda")

    def test_axes_do_not_change_native_action_orientation(self):
        rotation = rpy_matrix([0.3, -0.2, 0.4])
        state = measured_state(rotation)
        before = json.dumps(state)
        view = model_view(state, LIBERO_ROBOT)["arm"]
        np.testing.assert_allclose(view["rpy"], [0.3, -0.2, 0.4], atol=1e-8)
        self.assertEqual(json.dumps(state), before)

    def test_request_and_restore_bind_geometry(self):
        config = configuration(robot=LIBERO_ROBOT)
        self.assertEqual((config["embodiment"], config["robot_spec"]), ("libero-panda", LIBERO_ROBOT))
        with tempfile.TemporaryDirectory() as directory:
            controller = ChatFeedbackController(SimpleNamespace(), Path(directory), config)
            _, _, _, observation, _ = controller._build_request(
                "task", measured_state(np.eye(3)), {}, None, {}
            )
            self.assertEqual(observation["robot_spec"], LIBERO_ROBOT)
            self.assertEqual(observation["robot_state"]["arm"]["approach"], [0, 0, 1])
        prior = EpisodeMemory(configuration(robot=BIMANUAL)).snapshot()
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            EpisodeMemory(config).restore(prior)

    def test_scaffold_hash_tracks_file_content(self):
        self.assertEqual(len(scaffold_hash()), 64)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "scaffold.py"
            target.write_text("initial")
            old = scaffold_hash(target)
            target.write_text("changed")
            self.assertNotEqual(old, scaffold_hash(target))
            moved = Path(directory) / "elsewhere.py"
            moved.write_bytes(target.read_bytes())
            self.assertEqual(scaffold_hash(target), scaffold_hash(moved))


# --- Tolerant decision extraction and bounded Chat Completions transport retry ---


DECISION = {"program": "move_eef(arm_xyz=[0.0, 0.0, 0.95])", "memory": "raise"}


class ExtractDecisionTests(unittest.TestCase):
    def test_direct_json_is_unchanged(self):
        self.assertEqual(extract_decision("\n" + json.dumps(DECISION)), (DECISION, "direct"))

    def test_prose_with_one_fenced_block(self):
        raw = "\n\nI will raise the gripper.\n\n```json\n" + json.dumps(DECISION, indent=2) + "\n```\n"
        self.assertEqual(extract_decision(raw), (DECISION, "fenced"))

    def test_unlabelled_fence_and_single_embedded_object(self):
        self.assertEqual(extract_decision("ok ```" + json.dumps(DECISION) + "```"), (DECISION, "fenced"))
        self.assertEqual(extract_decision("Plan: " + json.dumps(DECISION) + " done."), (DECISION, "embedded"))

    def test_nested_braces_inside_strings_do_not_split_the_object(self):
        value = {"program": 'locate(points=[{"camera": "agentview", "u": 1, "v": 2}])', "memory": "{x}"}
        self.assertEqual(extract_decision("Use locate. " + json.dumps(value)), (value, "embedded"))

    def test_ambiguous_or_missing_objects_are_rejected(self):
        two_fences = '```json\n{"program": "a", "memory": ""}\n```\n```json\n{"program": "b", "memory": ""}\n```'
        two_objects = '{"program": "a", "memory": ""} or {"program": "b", "memory": ""}'
        for raw in (two_fences, two_objects, "no json here", "```json\n{broken\n```", ""):
            with self.assertRaises(ValueError):
                extract_decision(raw)

    def test_degenerate_deep_nesting_is_an_invalid_reply_not_a_crash(self):
        for raw in ("[" * 100000, "Plan: " + '{"a": ' * 100000):
            with self.assertRaises(ValueError):
                extract_decision(raw)

    def test_protocol_version(self):
        self.assertEqual(VERSION, "libero-feedback-v4.1")


class Server(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self.reply(200, {"data": [{"id": "qwen-test"}]})

    def do_POST(self):
        self.server.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        action = self.server.script.pop(0) if self.server.script else 200
        if action == "drop":
            self.close_connection = True
            self.connection.close()
            return
        if action != 200:
            self.reply(action, {"error": {"code": "upstream"}})
            return
        self.reply(200, {"model": "qwen-test", "system_fingerprint": "fp",
                         "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(DECISION),
                                                                           "reasoning_content": "think"}}]})


class TransportRetryTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        self.server.script, self.server.bodies = [], []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        env = patch.dict(os.environ, {"TEST_KEY": "k"})
        env.start()
        self.addCleanup(env.stop)
        sleep = patch("worldaakit.models._shared.chat_api.time.sleep")
        self.sleeps = sleep.start()
        self.addCleanup(sleep.stop)

    def api(self, attempts):
        return ExternalChatAPI(self.url, "qwen-test", {"api_key_env": "TEST_KEY", "dialect": "sglang",
                                                       "max_attempts": attempts})

    def body(self):
        return {"model": "qwen-test", "messages": [], "reasoning_effort": "medium"}

    def test_server_errors_and_dropped_connections_are_retried_with_the_same_body(self):
        self.server.script = [500, "drop", 503]
        api = self.api(6)
        self.assertEqual(api.complete(self.body())["choices"][0]["message"]["content"], json.dumps(DECISION))
        self.assertEqual(len(self.server.bodies), 4)
        self.assertTrue(all(b == self.server.bodies[0] for b in self.server.bodies))
        self.assertEqual(api.transport_retries, 3)
        self.assertEqual(api.calls, 1)
        self.assertEqual(api.binding["transport_retry_policy"]["attempts_per_decision"], 6)

    def test_retries_are_bounded_and_client_errors_are_not_retried(self):
        self.server.script = [500] * 6
        with self.assertRaises(APIHTTPError):
            self.api(3).complete(self.body())
        self.assertEqual(len(self.server.bodies), 3)
        self.server.script, self.server.bodies = [400], []
        with self.assertRaises(APIHTTPError):
            self.api(6).complete(self.body())
        self.assertEqual(len(self.server.bodies), 1)

    def test_single_attempt_configuration_keeps_the_frozen_behaviour(self):
        self.server.script = ["drop"]
        with self.assertRaises(APIConnectionError):
            self.api(1).complete(self.body())
        self.assertEqual(len(self.server.bodies), 1)
        self.assertNotIn("transport_retry_policy", self.api(1).binding)

    def test_attempt_limits(self):
        self.assertEqual(options({"dialect": "sglang", "max_attempts": 6})["max_attempts"], 6)
        for bad in ({"dialect": "sglang", "max_attempts": 7}, {"dialect": "openai_responses", "max_attempts": 4}):
            with self.assertRaises(ValueError):
                options(bad)


if __name__ == "__main__":
    unittest.main()

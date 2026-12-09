"""LIBERO chat-feedback route tests: scaffold parsing, channel calls, budgets, and result validation."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from worldaakit.benchmarks._backends.libero import feedback as fb
from worldaakit.benchmarks._backends.libero import feedback_scaffold as scaffold
from worldaakit.benchmarks._backends.libero import unified
from worldaakit.benchmarks._backends.libero.clients.feedback import execute
from worldaakit.benchmarks._backends.libero.clients.feedback_utils import pose_report
from worldaakit.benchmarks._backends.libero.clients.motion import GripperMonitor
from worldaakit.benchmarks.libero import LiberoFeedback
from worldaakit.harness.geometry import flange_to_tcp, tcp_to_flange
from worldaakit.io import write_json

TASK = "libero_spatial/0"


def arm_state(x=0.0):
    return {
        "arm": {
            "position": [x, 0.0, 0.9],
            "rotation6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "gripper": 1.0,
        }
    }


def bimanual_state(x=0.0):
    return {
        "left": {"position": [x, 0.0, 0.9], "rotation6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "gripper": 1.0},
        "right": {"position": [0.3, 0.0, 0.9], "rotation6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "gripper": 1.0},
    }


class FakeChatChannel:
    """In-memory CHAT channel recording messages/images/parameters and replaying scripted replies."""

    def __init__(self, replies, model="qwen3.8-27b", finish_reasons=None):
        self.replies = list(replies)
        self.finish_reasons = list(finish_reasons) if finish_reasons is not None else ["stop"] * len(replies)
        self.model = {"id": model, "version": "local-bf16-qa3"}
        self.calls = []
        self.provenance = {}

    def invoke(self, inputs, *, turn=None, parameters=None):
        self.calls.append({"inputs": copy.deepcopy(inputs), "parameters": copy.deepcopy(parameters)})
        reply = self.replies.pop(0)
        reason = self.finish_reasons.pop(0)
        if isinstance(reply, dict):
            self.provenance = reply.get("provenance", {"model": self.model["id"], "finish_reason": reason})
            return {"message": reply["message"], **({"usage": reply["usage"]} if "usage" in reply else {})}
        self.provenance = {"model": self.model["id"], "version": self.model["version"], "finish_reason": reason}
        return {"message": {"role": "assistant", "content": reply}}


class FeedbackScaffoldTests(unittest.TestCase):
    def test_tcp_roundtrip_and_typed_program_parsing(self):
        pose = [0.1, 0.2, 0.7, 0.5, -0.5, 0.5, 0.5]
        for offset in (0, 0.12, 0.1501):
            np.testing.assert_allclose(tcp_to_flange(flange_to_tcp(pose, offset), offset), pose, atol=1e-8)

        cmd = scaffold.parse_program("move_eef(left_xyz=[0.1,0,0.9], right_gripper=0)", bimanual_state())
        self.assertTrue(cmd["targets"]["left"]["pose_requested"])
        self.assertFalse(cmd["targets"]["left"]["gripper_requested"])
        self.assertTrue(cmd["targets"]["right"]["gripper_requested"])

        loc = scaffold.parse_program('locate(points=[{"camera": "agentview", "u": 12, "v": 34}])', arm_state())
        self.assertEqual(loc["kind"], "locate")
        self.assertEqual(loc["points"], [{"camera": "agentview", "u": 12, "v": 34}])

        for bad in (
            "move_eef(left_xyz=[1,0,0.9])",
            '__import__("os")',
            "move_eef(left_xyz=x)",
            "move_eef(**{})",
            "move_eef(unknown_gripper=0)",
            "hold(steps=True)",
            "hold(steps=51)",
            "give_up(reason='x')",
            "move_eef(left_gripper=0); move_eef(right_gripper=0)",
        ):
            with self.subTest(bad=bad), self.assertRaises((ValueError, SyntaxError)):
                scaffold.parse_program(bad, bimanual_state())

    def test_pose_report_and_gripper_monitor(self):
        c = scaffold.parse_program("move_eef(left_xyz=[0.1,0,0.9])", bimanual_state())
        c["command_id"] = 3
        report = pose_report(bimanual_state(), bimanual_state(0.02), c, planner_status="accepted", steps=7)
        self.assertFalse(report["arms"]["left"]["target_reached"])
        self.assertEqual(report["arms"]["left"]["motion_outcome"], "partial_motion")
        self.assertAlmostEqual(report["arms"]["left"]["position_error_m"], 0.08)

        monitor = GripperMonitor({"arm": 1.0}, {"arm": 0.0}, hz=20.0)
        settled = False
        for opening in (0.8, 0.5, 0.2, *[0.01] * 12):
            settled = monitor.update({"arm": opening})
            if settled:
                break
        self.assertTrue(settled)
        self.assertEqual(monitor.report()["arm"]["status"], "settled")

    def test_chat_controller_sends_interleaved_images_and_parses_a1_and_a(self):
        views = {
            "agentview": np.full((8, 8, 3), 10, dtype=np.uint8),
            "wrist": np.full((8, 8, 3), 200, dtype=np.uint8),
        }
        fenced = 'Thinking...\n```json\n{"program": "move_eef(arm_xyz=[0.05, 0.0, 0.9])", "memory": "step1"}\n```'
        direct = json.dumps({"program": "hold(steps=2)", "memory": "step2"})

        with tempfile.TemporaryDirectory() as td:
            channel = FakeChatChannel([fenced, direct])
            config = scaffold.configuration(memory=True, image_history_turns=2, reasoning_effort="medium")
            ctrl = scaffold.ChatFeedbackController(channel, Path(td) / "a1", config)

            cmd0 = ctrl.decide("pick bowl", arm_state(), views, None, {"remaining_native_steps": 600})
            self.assertEqual((cmd0["command_id"], cmd0["kind"]), (0, "move_eef"))
            self.assertEqual(len(channel.calls[0]["inputs"]["images"]), 2)
            self.assertEqual(channel.calls[0]["parameters"]["reasoning_effort"], "medium")
            user_content0 = channel.calls[0]["inputs"]["messages"][1]["content"]
            img_refs0 = [p["image_url"]["url"] for p in user_content0 if p["type"] == "image_url"]
            self.assertEqual(img_refs0, ["image:0", "image:1"])

            fb0 = pose_report(arm_state(), arm_state(0.05), cmd0, planner_status="accepted", steps=5)
            cmd1 = ctrl.decide("pick bowl", arm_state(0.05), views, fb0, {"remaining_native_steps": 595})
            self.assertEqual((cmd1["command_id"], cmd1["kind"], cmd1["steps"]), (1, "hold", 2))
            # image_history_turns=2 sends previous turn's 2 images + current turn's 2 images.
            self.assertEqual(len(channel.calls[1]["inputs"]["images"]), 4)
            user_content1 = channel.calls[1]["inputs"]["messages"][1]["content"]
            img_refs1 = [p["image_url"]["url"] for p in user_content1 if p["type"] == "image_url"]
            self.assertEqual(img_refs1, ["image:0", "image:1", "image:2", "image:3"])

            # Protocol A rejects fenced JSON and falls back to 1-step hold with validation_error.
            channel_a = FakeChatChannel([fenced])
            ctrl_a = scaffold.ChatFeedbackController(
                channel_a, Path(td) / "a", scaffold.configuration(feedback_protocol="A")
            )
            cmd_a = ctrl_a.decide("pick bowl", arm_state(), views, None, {"remaining_native_steps": 600})
            self.assertEqual((cmd_a["kind"], cmd_a["steps"]), ("hold", 1))
            self.assertIn("protocol A", cmd_a["validation_error"])
            self.assertNotIn("reasoning_effort", channel_a.calls[0]["parameters"])

    def test_chat_controller_handles_length_truncation_budget_and_responder_change(self):
        views = {"agentview": np.zeros((4, 4, 3), dtype=np.uint8), "wrist": np.zeros((4, 4, 3), dtype=np.uint8)}
        ok = json.dumps({"program": "hold(steps=1)", "memory": ""})
        with tempfile.TemporaryDirectory() as td:
            # Truncated finish_reason -> invalid_program_hold, then budget exhaustion -> give_up.
            channel = FakeChatChannel([ok], finish_reasons=["length"])
            ctrl = scaffold.ChatFeedbackController(channel, Path(td) / "t1", scaffold.configuration(max_calls=1))
            cmd0 = ctrl.decide("task", arm_state(), views, None, {"remaining_native_steps": 100})
            self.assertEqual((cmd0["kind"], cmd0["steps"]), ("hold", 1))
            self.assertIn("finish normally", cmd0["validation_error"])
            fb0 = pose_report(arm_state(), arm_state(), cmd0, planner_status="accepted", steps=1)
            cmd1 = ctrl.decide("task", arm_state(), views, fb0, {"remaining_native_steps": 99})
            self.assertEqual((cmd1["kind"], cmd1["reason"]), ("give_up", "model_call_budget"))

            # Responder identity change mid-episode raises.
            channel2 = FakeChatChannel([
                {"message": {"role": "assistant", "content": ok}, "provenance": {"model": "m1", "finish_reason": "stop"}},
                {"message": {"role": "assistant", "content": ok}, "provenance": {"model": "m2", "finish_reason": "stop"}},
            ])
            ctrl2 = scaffold.ChatFeedbackController(channel2, Path(td) / "t2", scaffold.configuration(max_calls=5))
            c0 = ctrl2.decide("task", arm_state(), views, None, {"remaining_native_steps": 100})
            f0 = pose_report(arm_state(), arm_state(), c0, planner_status="accepted", steps=1)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                ctrl2.decide("task", arm_state(), views, f0, {"remaining_native_steps": 99})

    def test_locate_uses_zero_native_steps(self):
        command = {"command_id": 0, "kind": "locate", "targets": {}, "points": [{"camera": "agentview", "u": 1, "v": 2}]}
        with patch("worldaakit.benchmarks._backends.libero.clients.feedback.locate",
                   return_value=[{"camera": "agentview", "u": 1, "v": 2, "world_xyz_m": [0.1, 0.2, 0.3]}]), \
             patch("worldaakit.benchmarks._backends.libero.clients.feedback.robot_state", return_value=arm_state()):
            _, steps, done, report = execute(SimpleNamespace(), {}, command, np.ones(6), 100)
        self.assertEqual((steps, done, report["native_steps"]), (0, False, 0))
        self.assertEqual(report["locate_results"][0]["world_xyz_m"], [0.1, 0.2, 0.3])


class LiberoFeedbackRouteTests(unittest.TestCase):
    def make_result(self, definition, scaffold_config, *, steps=12, success=True, model="qwen3.8-27b"):
        ep_seed = unified.episode_seed(TASK, 0, root_seed=definition["seed"])
        return {
            "status": "completed",
            "policy": {"model": model, "version": "local-bf16-qa3"},
            "scaffold": {
                "controller": scaffold_config["version"],
                "scaffold_sha256": scaffold.scaffold_hash(),
                "action_type": scaffold.ACTION_TYPE,
                "configuration": scaffold_config,
                "robot_spec": scaffold.ROBOT,
            },
            "protocol": {
                "seed": definition["seed"],
                "environment_rng": unified.SETTINGS["environment_rng"],
                "num_steps_wait": definition["num_steps_wait"],
                "settle_action": list(unified.SETTINGS["settle_action"]),
                "max_steps": definition["max_steps"],
                "image_resolution": 256,
                "rotate_images": False,
                "image_orientation": "diag_true_view_vertical_flip_only",
                "feedback_protocol": scaffold_config["feedback_protocol"],
                "action_transform": "feedback_pose_to_native_osc_v1",
                "motion_completion": "measured_pose_or_bounded_native_steps",
                "success": unified.SETTINGS["success"],
                "osc_output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
            },
            "episode_records": [{
                "episode_index": 0,
                "init_state_index": 0,
                "suite": definition["suite"],
                "task_index": definition["task_index"],
                "task_name": definition["task_name"],
                "seed": ep_seed,
                "success": success,
                "steps": steps,
                "env_steps": steps + definition["num_steps_wait"],
                "decisions": 2,
                "init_state_sha256": "a" * 64,
            }],
        }

    def test_parse_feedback_result_supports_custom_hyperparameters_and_give_up(self):
        bench = LiberoFeedback({"episodes": 1, "seed": 9, "wait_steps": 2, "max_steps": 150, "feedback_protocol": "A"})
        definition = bench.task_definitions()[TASK]
        cfg = bench.scaffold_configuration()
        # Early give_up with steps < max_steps and success=False is valid for feedback route.
        value = self.make_result(definition, cfg, steps=1, success=False, model="openai-chat")
        rows = fb.parse_feedback_result(value, task=TASK, definition=definition, scaffold_config=cfg)
        self.assertEqual((rows[0]["benchmark"], rows[0]["success"], rows[0]["episode_length"]), ("libero", False, 1))
        # Zero-step success is impossible and must be rejected.
        zero_step_success = self.make_result(definition, cfg, steps=0, success=True, model="openai-chat")
        with self.assertRaisesRegex(ValueError, "zero native steps"):
            fb.parse_feedback_result(zero_step_success, task=TASK, definition=definition, scaffold_config=cfg)
        # Mismatched scaffold config or protocol seed is rejected.
        with self.assertRaises(ValueError):
            fb.parse_feedback_result(
                value, task=TASK, definition=definition, scaffold_config=scaffold.configuration(feedback_protocol="A1")
            )
        default_def = LiberoFeedback({"episodes": 1}).task_definitions()[TASK]
        with self.assertRaises(ValueError):
            fb.parse_feedback_result(value, task=TASK, definition=default_def, scaffold_config=cfg)

    def test_feedback_cache_isolates_distinct_scaffold_configs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets, freeze, egl = [root / n for n in ("assets.json", "freeze.txt", "egl.json")]
            write_json(assets, {"sha256": "a" * 64})
            freeze.write_text("freeze")
            egl.write_text("{}")
            common = {
                "episodes": 1,
                "episode_cache_dir": str(root / "cache"),
                "assets_manifest": str(assets),
                "runtime_freeze": str(freeze),
                "egl_manifest": str(egl),
            }
            calls = []

            def run_with(extra, attempt_name):
                bench = LiberoFeedback({**common, **extra})
                case = SimpleNamespace(id=TASK, metadata=bench.task_definitions()[TASK])
                cfg = bench.scaffold_configuration()

                def cmd(argv, **kwargs):
                    calls.append(extra)
                    req = json.loads(Path(argv[argv.index("--request") + 1]).read_text())
                    write_json(Path(argv[argv.index("--record") + 1]), {"ok": True})
                    write_json(Path(req["output"]) / "episode-000.json", self.make_result(req["definition"], cfg))

                attempt = root / attempt_name
                attempt.mkdir()
                with patch.object(bench, "egl_environment", return_value={}), \
                     patch.object(fb, "source_identity", return_value="src"):
                    return bench.execute_task(
                        case,
                        {"url": "http://127.0.0.1:9/t", "model": {"id": "qwen3.8-27b", "version": "v1"}},
                        root,
                        attempt,
                        SimpleNamespace(command=cmd),
                        60,
                    )

            run_with({"feedback_protocol": "A1"}, "a1-first")
            run_with({"feedback_protocol": "A1"}, "a1-second")  # cache hit
            run_with({"feedback_protocol": "A"}, "a-first")     # different scaffold -> cache miss
            self.assertEqual(len(calls), 2)

    def test_feedback_retries_isolate_attempt_numbers_and_audits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets, freeze, egl = [root / n for n in ("assets.json", "freeze.txt", "egl.json")]
            write_json(assets, {"sha256": "a" * 64})
            freeze.write_text("freeze")
            egl.write_text("{}")
            bench = LiberoFeedback({
                "episodes": 1,
                "assets_manifest": str(assets),
                "runtime_freeze": str(freeze),
                "egl_manifest": str(egl),
                "abnormal_attempts": 2,
                "episode_timeout_seconds": 10,
            })
            case = SimpleNamespace(id=TASK, metadata=bench.task_definitions()[TASK])
            cfg = bench.scaffold_configuration()
            seen_attempts = []

            def cmd(argv, **kwargs):
                attempt = int(argv[argv.index("--attempt") + 1])
                seen_attempts.append(attempt)
                if attempt == 1:
                    raise TimeoutError("transient timeout")
                req = json.loads(Path(argv[argv.index("--request") + 1]).read_text())
                write_json(Path(argv[argv.index("--record") + 1]), {"ok": True})
                write_json(Path(req["output"]) / "episode-000.json", self.make_result(req["definition"], cfg))

            attempt_dir = root / "retry-test"
            attempt_dir.mkdir()
            with patch.object(bench, "egl_environment", return_value={}), \
                 patch.object(fb, "source_identity", return_value="src"):
                result = bench.execute_task(
                    case,
                    {"url": "http://127.0.0.1:9/t", "model": {"id": "qwen3.8-27b", "version": "v1"}},
                    root,
                    attempt_dir,
                    SimpleNamespace(command=cmd),
                    60,
                )
            self.assertEqual(seen_attempts, [1, 2])
            self.assertTrue(result.is_file())


if __name__ == "__main__":
    unittest.main()

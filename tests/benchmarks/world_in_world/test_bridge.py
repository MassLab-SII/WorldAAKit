"""World-in-World: the benchmark serves the world model under test on the solver's socket."""
from __future__ import annotations

import json
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from worldaakit import Artifact, ArtifactBundle
from worldaakit._engine.planner import Binding
from worldaakit.benchmarks._backends.world_in_world import bridge
from worldaakit.benchmarks.world_in_world import (
    WORLD_MODEL_NAME,
    WorldInWorldManipulation,
)
from worldaakit.contracts import Endpoint
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO

from .support import cv2, np, write_video


def model_handle(invoke):
    endpoint = Endpoint.from_value(IMAGE_TEXT_TO_VIDEO, id="i2v")
    return SimpleNamespace(endpoint=endpoint, invoke=invoke,
                           binding=Binding("i2v", {"image": "image", "prompt": "prompt"}, {"video": "video"}))


def framed_roundtrip(served, request):
    host, port = served.address.split(":")
    with socket.create_connection((host, int(port))) as sock:
        bridge.write_framed(sock, request)
        try:
            return bridge.read_framed(sock)
        except EOFError:
            if served.error is not None:
                raise AssertionError(f"the bridge failed: {served.error!r}") from served.error
            raise


class BridgeTest(unittest.TestCase):
    def test_prompts_match_the_pinned_text_conditioned_servers(self):
        self.assertEqual(bridge.prompt_for("navigation", [4, 1, 1, 2, 3, 4, 0]),
                         "Follow this sequence of camera motions: ['forward 0.2m', 'forward 0.2m', "
                         "'turn_left 22.5°', 'turn_right 22.5°', 'stop', 'placeholder'].")
        if np is not None:
            self.assertEqual(bridge.prompt_for("navigation", np.array([4, 1], dtype=np.int64)),
                             "Follow this sequence of camera motions: ['forward 0.2m'].")
        self.assertEqual(bridge.prompt_for("manipulation", "push the red button"),
                         "Follow the instruction to move the robotic arm: push the red button.")
        with self.assertRaisesRegex(ValueError, "zero_shot_text"):
            WorldInWorldManipulation({"wm_condition_mode": "action", "eval_sets": ["push_buttons"]})
        self.assertEqual(bridge.sample_frames(list("abc"), 5), list("abccc"))
        self.assertEqual(bridge.sample_frames(list("abcdefgh"), 3), list("adh"))

    def test_bridge_serves_framed_batches_from_the_model_handle(self):
        if cv2 is None:
            self.skipTest("opencv is needed to write fixture videos")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            requests = []

            def invoke(request):
                requests.append(request)
                video = root / f"{request.id}.mp4"
                write_video(video, frames=5 if len(requests) == 1 else 20)
                return ArtifactBundle(request.case_id, {"video": Artifact.file("core.video", video)},
                                      request_id=request.id, provenance={"model": "fixture", "version": "1"})

            save_dirs = [str(root / f"PredA-{index}") for index in range(2)]
            for path in save_dirs:
                Path(path).mkdir()
            served = bridge.WorldModelBridge(model_handle(invoke), case=SimpleNamespace(id="episode"),
                                             parameters={"seed": 42}, task_type="navigation",
                                             work_dir=root / "work", frame_size=(32, 24))
            with served:
                reply = framed_roundtrip(served, {
                    "b_action": np.array([[4, 1, 1] + [1] * 11, [4, 2] + [1] * 12], dtype=np.int64),
                    "save_dirs": save_dirs, "request_model_name": WORLD_MODEL_NAME,
                    "b_image": np.full((2, 3, 48, 64), 7, dtype=np.uint8), "return_objects": [True, True]})
                self.assertEqual(reply["save_dirs"], save_dirs)
                self.assertEqual(reply["pred_frames"].shape, (2, 14, 3, 24, 32))
                self.assertEqual(reply["pred_frames"].dtype, np.uint8)
                # Five generated frames are padded with the last one; twenty are subsampled.
                self.assertTrue((reply["pred_frames"][0, 4] == reply["pred_frames"][0, 13]).all())
                self.assertLess(int(reply["pred_frames"][1, 0].mean()), int(reply["pred_frames"][1, 13].mean()))
                # Without b_image the solver's cond_rgb.png is the conditioning frame.
                cv2.imwrite(str(Path(save_dirs[0]) / "cond_rgb.png"), np.zeros((48, 64, 3), dtype=np.uint8))
                reply = framed_roundtrip(served, {
                    "b_action": np.array([[4, 3] + [1] * 12], dtype=np.int64), "save_dirs": save_dirs[:1],
                    "request_model_name": WORLD_MODEL_NAME})
                self.assertEqual(reply["pred_frames"].shape, (1, 14, 3, 24, 32))
            self.assertIsNone(served.error)
            self.assertEqual(served.calls, 3)
            self.assertEqual([request.inputs["prompt"].data for request in requests], [
                "Follow this sequence of camera motions: " + str(["forward 0.2m"] * 13) + ".",
                "Follow this sequence of camera motions: " + str(["turn_left 22.5°"] + ["forward 0.2m"] * 12) + ".",
                "Follow this sequence of camera motions: " + str(["turn_right 22.5°"] + ["forward 0.2m"] * 12) + "."])
            self.assertTrue(all(request.parameters == {"seed": 42} and request.endpoint == "i2v" for request in requests))
            self.assertTrue((root / "work" / "world-model" / "call-000001" / "cond_rgb.png").is_file())
            rows = [json.loads(line) for line in served.log_path.read_text().splitlines()]
            self.assertEqual([row["call"] for row in rows], [1, 2, 3])
            self.assertEqual(rows[0]["request_model_name"], WORLD_MODEL_NAME)
            self.assertEqual(served.model_identity, {"model": "fixture", "version": "1"})

    def test_bridge_failure_closes_the_client_and_is_reported(self):
        if np is None:
            self.skipTest("numpy is needed for the solver payload")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def invoke(request):
                raise RuntimeError("no GPU")

            served = bridge.WorldModelBridge(model_handle(invoke), case=SimpleNamespace(id="episode"),
                                             parameters={}, task_type="navigation", work_dir=root)
            with served:
                with self.assertRaisesRegex(AssertionError, "no GPU"):  # the client only sees EOF
                    framed_roundtrip(served, {
                        "b_action": np.array([[4, 1]], dtype=np.int64), "save_dirs": [str(root)],
                        "b_image": np.zeros((1, 3, 8, 8), dtype=np.uint8), "request_model_name": "x"})
            self.assertIsInstance(served.error, RuntimeError)

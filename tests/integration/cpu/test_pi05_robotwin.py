"""CPU integration test for the PyTorch-backed Pi05 RoboTwin policy runtime."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from worldaakit.contracts import Artifact
from worldaakit.models.pi05 import Pi05RoboTwin

pytestmark = pytest.mark.integration


@unittest.skipUnless(
    importlib.util.find_spec("torch"),
    "torch is required for Pi05 RoboTwin sampling-stream tests",
)
class Pi05RoboTwinRuntimeTest(unittest.TestCase):
    def test_pi05_restarts_its_sampling_stream_like_a_new_server_and_exposes_it(self):
        import torch
        from PIL import Image

        from worldaakit.models._backends.pi05.robotwin import SavedPolicy, observation_batch

        policy = SavedPolicy.__new__(SavedPolicy)
        cleared = []
        policy.policy = policy.pre = policy.post = SimpleNamespace(
            reset=lambda: cleared.append(1)
        )
        torch.manual_seed(0)
        policy.loaded = policy.rng_state()
        first = torch.rand(3)
        policy.reset()
        self.assertTrue(torch.equal(torch.rand(3), first))
        self.assertEqual(len(cleared), 3)
        saved = policy.rng_state()
        later = torch.rand(3)
        self.assertEqual(policy.rng_state(saved), saved)
        self.assertTrue(torch.equal(torch.rand(3), later))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            policy.rng_state({"format": "jax_rng_v1"})
        model = Pi05RoboTwin({"checkpoint": "/c", "tokenizer": "/t"})
        model.policy = policy
        self.assertEqual(model.sampling_state(), policy.rng_state())

        with tempfile.TemporaryDirectory() as directory:
            Image.fromarray(np.full((2, 3, 3), 255, np.uint8)).save(
                Path(directory) / "frame.png"
            )
            frame = Artifact.file("core.image", Path(directory) / "frame.png")
            batch = observation_batch(
                {
                    "head_image": frame,
                    "left_wrist_image": frame,
                    "right_wrist_image": frame,
                    "joint_state": Artifact.value("core.state", [0.1] * 14),
                    "prompt": Artifact.value("core.text", "lift"),
                }
            )
        self.assertEqual(batch["task"], "lift")
        self.assertEqual(tuple(batch["observation.images.cam_high"].shape), (3, 2, 3))
        self.assertEqual(float(batch["observation.images.cam_left_wrist"].max()), 1.0)
        self.assertEqual(batch["observation.state"].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()

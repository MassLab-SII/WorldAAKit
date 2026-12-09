"""Pi0.5 LIBERO policy binding, preprocessing, JAX sampling state, and contract semantics tests."""
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from worldaakit._engine.planner import bind
from worldaakit.benchmarks.libero import Libero
from worldaakit.contracts import Artifact
from worldaakit.models._backends.pi05.libero import Policy, quat2axisangle
from worldaakit.models.pi05 import Pi05Libero
from worldaakit.registry import default_registry


class OpenPILiberoTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("jax"), "OpenPI sampling-state test needs JAX")
    def test_sampling_state_restores_the_next_draw_for_typed_and_legacy_keys(self):
        import jax

        for initial in (jax.random.key(17), jax.random.PRNGKey(17)):
            policy = Policy.__new__(Policy)
            policy.policy = SimpleNamespace(_rng=initial)
            policy.initial_rng = initial
            saved = policy.rng_state()
            expected = np.asarray(jax.random.normal(policy.policy._rng, (8,)))
            policy.policy._rng, _ = jax.random.split(policy.policy._rng)
            self.assertNotEqual(policy.rng_state(), saved)
            self.assertEqual(policy.rng_state(saved), saved)
            np.testing.assert_array_equal(np.asarray(jax.random.normal(policy.policy._rng, (8,))), expected)
            for values in ([True, 1], [-1, 0], [2**32, 1], [1]):
                with self.assertRaises(ValueError):
                    policy.rng_state({**saved, "key": values})

    def test_the_policy_binds_by_what_it_consumes_and_produces(self):
        registry = default_registry()
        self.assertFalse(registry.issues)
        self.assertIs(registry.model("pi05-libero").implementation_for("robot.libero.osc_pose"), Pi05Libero)
        self.assertIs(registry.benchmark("libero"), Libero)
        binding = bind(Pi05Libero.spec(), Libero.spec())
        self.assertEqual(set(binding.inputs), {"image", "wrist_image", "eef_pos", "eef_quat", "gripper_qpos", "prompt"})
        self.assertEqual(binding.outputs, {"actions": "actions"})
        self.assertEqual(binding.protocol, "robot.libero.osc_pose")
        self.assertEqual(bind(registry.model("openwam-alpha-libero").spec(), Libero.spec()).protocol,
                         "robot.libero.osc_pose")

    def test_equal_shapes_with_other_semantics_fail_registration(self):
        from dataclasses import replace
        from worldaakit import ModelAdapter
        from worldaakit.registry import Registry, RegistryConflictError
        from worldaakit.protocols import ROBOT_LIBERO_OSC_POSE as contract

        for name, changes in (("actions", {"reference": "absolute"}), ("actions", {"controller": "joint_position"}),
                              ("eef_quat", {"rotation": "quaternion_wxyz"}), ("image", {"transform": "none"})):
            direction = "outputs" if name == "actions" else "inputs"
            ports = getattr(contract, direction)
            changed = replace(ports[name], constraints={**ports[name].constraints, **changes})

            class Policy(ModelAdapter):
                id = "wrong-semantics"
                endpoints = {"policy": contract.endpoint(**{direction: {**ports, name: changed}})}

            with self.subTest(name=name), self.assertRaisesRegex(RegistryConflictError, name):
                Registry().register_model(Policy, source="fixture")

    def test_the_model_preprocesses_like_openpi_and_resets_its_rng(self):
        image_tools = ModuleType("openpi_client.image_tools")
        image_tools.resize_with_pad = lambda image, height, width: ("resized", image.shape, height, width)
        image_tools.convert_to_uint8 = lambda value: value
        received = {}

        class Network:
            _rng = "key-0"

            def infer(self, element):
                received.update(element)
                self._rng = "key-1"
                return {"actions": np.zeros((10, 7), dtype=np.float32)}

        policy = Policy.__new__(Policy)
        policy.policy, policy.initial_rng, policy.identity = Network(), "key-0", {}
        with tempfile.TemporaryDirectory() as directory:
            from PIL import Image

            path = Path(directory) / "frame.png"
            Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(path)
            frame = Artifact.file("core.image", path)
            inputs = {
                "image": frame,
                "wrist_image": frame,
                "prompt": Artifact.value("core.text", "go"),
                "eef_pos": Artifact.value("core.state", [0.1, 0.2, 0.3]),
                "eef_quat": Artifact.value("core.state", [0.0, 0.0, math.sin(0.25), math.cos(0.25)]),
                "gripper_qpos": Artifact.value("core.state", [0.04, -0.04]),
            }
            with patch.dict(sys.modules, {"openpi_client": ModuleType("openpi_client"),
                                          "openpi_client.image_tools": image_tools}):
                self.assertEqual(policy.infer(inputs), [[0.0] * 7] * 10)
        self.assertEqual(received["observation/image"], ("resized", (256, 256, 3), 224, 224))
        np.testing.assert_allclose(received["observation/state"], [0.1, 0.2, 0.3, 0, 0, 0.5, 0.04, -0.04])
        self.assertEqual(received["prompt"], "go")
        policy.reset()
        self.assertEqual(policy.policy._rng, "key-0")
        np.testing.assert_array_equal(quat2axisangle([0, 0, 0, 1]), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()

"""OpenWAM LIBERO policy binding and observation payload tests."""
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from worldaakit._engine.planner import bind
from worldaakit.benchmarks.libero import Libero
from worldaakit.contracts import Artifact
from worldaakit.models._backends.openwam import policy as openwam
from worldaakit.models.openwam import OpenWAMLibero


def fake_modules(**modules):
    entries = {}
    for name, module in modules.items():
        parts = name.split(".")
        for index in range(1, len(parts)):
            entries.setdefault(".".join(parts[:index]), ModuleType(".".join(parts[:index])))
        entries[name] = module
    return patch.dict(sys.modules, entries)


class OpenWAMLiberoModelTest(unittest.TestCase):
    def test_the_policy_binds_by_the_native_osc_semantics(self):
        binding = bind(OpenWAMLibero.spec(), Libero.spec())
        self.assertEqual(binding.protocol, "robot.libero.osc_pose")
        self.assertEqual(set(binding.inputs), {"image", "wrist_image", "eef_pos", "eef_quat", "gripper_qpos", "prompt"})
        self.assertEqual(binding.outputs, {"actions": "actions"})

    def test_the_model_sends_what_the_official_client_sends(self):
        calls = []

        class Server:
            def _init_policy(self):
                calls.append("init")

            def predict(self, message):
                calls.append(message)
                return {"action": [0.5] * 10}

            def reset(self):
                calls.append("reset")

        server = ModuleType("server")
        server._build_argparser = lambda: SimpleNamespace(parse_args=lambda argv: SimpleNamespace(
            argv=argv, device=argv[argv.index("--device") + 1], ckpt_name=argv[argv.index("--ckpt-name") + 1]))
        server.resolve_deploy_args = lambda args: ({"argv": args.argv}, "/c")
        server.build_server_from_config = lambda **options: calls.append(options) or Server()
        utils = ModuleType("utils")
        utils.resize_for_lshape_slot = lambda image, slot: (slot, image.shape)
        utils.encode_numpy_b64 = lambda value: value
        utils.libero_obs_to_eef10 = lambda pos, quat, qpos: np.asarray([*pos, *quat, *qpos], dtype=np.float32)
        utils.build_payload = lambda **fields: dict(fields)
        with tempfile.TemporaryDirectory() as directory:
            from PIL import Image

            path = Path(directory) / "frame.png"
            Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(path)
            frame = Artifact.file("core.image", path)
            inputs = {
                "image": frame,
                "wrist_image": frame,
                "prompt": Artifact.value("core.text", "go"),
                "eef_pos": Artifact.value("core.state", [0.0] * 3),
                "eef_quat": Artifact.value("core.state", [0.0, 0.0, 0.0, 1.0]),
                "gripper_qpos": Artifact.value("core.state", [0.04, -0.04]),
            }
            with fake_modules(**{"openwam.deploy.server": server, "benchmarks.utils": utils}):
                policy = openwam.Server("/c", "step.safetensors")
                self.assertEqual(policy.act(openwam.libero_payload(inputs)).tolist(), [0.5] * 10)
                policy.reset()
        build, init, message, reset = calls
        self.assertEqual((build["ckpt_dir"], build["device"], build["ckpt_name"]), ("/c", "cuda:0", "step.safetensors"))
        self.assertEqual((init, reset), ("init", "reset"))
        self.assertEqual(message["head"], ("head_camera", (256, 256, 3)))
        self.assertEqual(message["left_wrist"], ("left_wrist_camera", (256, 256, 3)))
        self.assertEqual((message["prompt"], message["type"]), ("go", "obs"))
        self.assertEqual(len(message["state"]), 9)


if __name__ == "__main__":
    unittest.main()

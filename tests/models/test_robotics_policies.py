import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.models.openwam import OpenWAMRoboDojo
from worldaakit.models.pi05 import Pi05RoboDojo
from worldaakit.models.pi05 import Pi05RoboTwin
from worldaakit.registry import Registry
from worldaakit.io import digest_file
from worldaakit._engine.planner import bind
from worldaakit.models._shared.xpolicylab import robot_action_dimensions


class NewRoboticsPoliciesTests(unittest.TestCase):
    def test_discovery_and_full_scope(self):
        registry = Registry.discover(strict=True)
        self.assertIs(registry.model("pi05-robotwin").implementation_for("robot.robotwin.joint"), Pi05RoboTwin)
        self.assertIs(registry.model("pi05-robodojo-sim10").implementation_for("robot.robodojo.joint"), Pi05RoboDojo)
        self.assertIs(registry.model("openwam-alpha-robodojo"), OpenWAMRoboDojo)
        for action_type in ("joint", "ee"):
            tasks = RoboDojo({"action_type": action_type}).task_definitions()
            self.assertEqual(len(tasks), 54)
            self.assertEqual(sum(t["episodes"] for t in tasks.values()), 2100)
            self.assertEqual({t["action_type"] for t in tasks.values()}, {action_type})
        with self.assertRaises(ValueError):
            RoboDojo({"action_type": "qpos"}).task_definitions()

    def test_vpp2_and_internw0_delta_implement_each_robot_contract(self):
        from worldaakit.models.internw0_delta import (
            InternW0DeltaLibero, InternW0DeltaRoboDojo, InternW0DeltaRoboTwin)
        from worldaakit.models.vpp2 import VPP2Libero, VPP2RoboDojo, VPP2RoboTwin

        registry = Registry.discover(strict=True)
        expected = {
            "vpp2": {"libero": ("robot.libero.osc_pose", VPP2Libero, "vpp2-libero"),
                     "robotwin2": ("robot.robotwin.joint", VPP2RoboTwin, "vpp2-robotwin-clean2500"),
                     "robodojo": ("robot.robodojo.eef", VPP2RoboDojo, "vpp2-robodojo")},
            "internw0-delta": {
                "libero": ("robot.libero.osc_pose_joints", InternW0DeltaLibero, "internw0-delta-libero"),
                "robotwin2": ("robot.robotwin.joint", InternW0DeltaRoboTwin, "internw0-delta-robotwin-clean2random"),
                "robodojo": ("robot.robodojo.joint", InternW0DeltaRoboDojo, "internw0-delta-robodojo")}}
        for model, benchmarks in expected.items():
            family = registry.model(model)
            for benchmark, (protocol, implementation, alias) in benchmarks.items():
                with self.subTest(model=model, benchmark=benchmark):
                    binding = bind(family.spec(), registry.benchmark(benchmark).spec())
                    self.assertEqual(binding.protocol, protocol)
                    self.assertIs(family.implementation_for(protocol), implementation)
                    self.assertIs(registry.model(alias), family)
                    self.assertEqual(family.aliases[alias], protocol)
        # Transition alias libero-unified binds identically to libero.
        self.assertEqual(bind(registry.model("internw0-delta").spec(), registry.benchmark("libero-unified").spec()).protocol,
                         "robot.libero.osc_pose_joints")
        self.assertEqual(bind(registry.model("vpp2").spec(), registry.benchmark("libero-unified").spec()).protocol,
                         "robot.libero.osc_pose")
        # Both RoboDojo packages see every executed step; only InternW0_delta steps environments in a batch.
        for family, protocol, batch in ((registry.model("vpp2"), "robot.robodojo.eef", False),
                                        (registry.model("internw0-delta"), "robot.robodojo.joint", True)):
            self.assertEqual(dict(family.spec().endpoint(protocol).constraints),
                             {"batch": batch, "policy_rng": "per_call_seed", "observations": "every_step"})

    def test_robodojo_contract_accepts_every_reported_observation(self):
        from worldaakit.protocols.robot import ROBOT_ROBODOJO_JOINT

        def request(slots, observations, steps=None):
            inputs = {**{camera: [None] * observations for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                      "state": SimpleNamespace(data=[{}] * observations),
                      "instruction": SimpleNamespace(data=["go"] * observations),
                      "env_idx": SimpleNamespace(data=slots)}
            if steps is not None:
                inputs["steps"] = SimpleNamespace(data=steps)
            return SimpleNamespace(inputs=inputs)

        ROBOT_ROBODOJO_JOINT.validate_call(request([0, 1], 2))
        ROBOT_ROBODOJO_JOINT.validate_call(request([0, 1], 4, steps=[3, 1]))
        for bad in (request([0, 1], 3), request([0, 1], 4, steps=[3]), request([0, 1], 3, steps=[3, 1])):
            with self.assertRaises(ValueError):
                ROBOT_ROBODOJO_JOINT.validate_call(bad)

    def start(self, cls, root, options):
        """Start ``cls`` against a fixture view of its pinned XPolicyLab tree whose model.py records
        the deploy config it is built with and answers a fixed chunk."""
        source = root / "source"
        package = source / "policy" / cls.policy_name
        package.mkdir(parents=True)
        (source / "policy/Other").mkdir()   # another policy's package, left out of the view
        (package / "deploy.yml").write_text("eval_batch: false\nseed: 1\ntask_name: from-yml\n")
        (package / "__init__.py").write_text("")
        # The lookup is imported by a base module the package's Model inherits (as InternW0_delta's
        # _adapter_base.py does), not by model.py itself.
        (package / "model.py").write_text("from ._adapter_base import Model\n")
        (package / "_adapter_base.py").write_text(
            "import numpy as np\n"
            "from pathlib import Path\n"
            "def get_robot_action_dim_info(name):\n"
            "    return (Path(__file__).parents[3] / 'env_cfg' / (name + '.yml')).read_text()\n"
            "class Model:\n"
            "    def __init__(self, cfg):\n"
            "        self.cfg, self.calls = cfg, []\n"
            "        self.dimensions = get_robot_action_dim_info(cfg['env_cfg_type'])\n"
            "        self.policy = type('P', (), {'_is_pytorch_model': False, '_rng': None})()\n"
            "    def reset(self):\n        self.calls.append('reset')\n"
            "    def update_obs_batch(self, obs):\n        self.calls.append(('obs', obs))\n"
            "    def get_action_batch(self, slots):\n"
            "        self.calls.append(('act', slots))\n"
            "        return [[{'left_ee_pose': np.zeros(7, np.float32)}] * 2 for _ in slots]\n")
        (source / ".worldaakit-source.json").write_text(json.dumps({"files": {
            str(path.relative_to(source)): {"sha256": digest_file(path)} for path in source.rglob("*") if path.is_file()},
            "source_fingerprint": "pin"}))
        model = cls({key: value for key, value in options.items() if key in cls.option_schema()})
        with patch.object(cls, "source_path", return_value=source), patch.dict(os.environ), \
                patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules):
            for name in [name for name in sys.modules if name.startswith("XPolicyLab")]:
                del sys.modules[name]
            if cls is Pi05RoboDojo:
                with patch.object(Pi05RoboDojo, "sampling_state", return_value={"format": "jax_rng_v1", "key": [1]}):
                    model.start(SimpleNamespace(work_dir=root / "lane"))
            else:
                model.start(SimpleNamespace(work_dir=root / "lane"))
        return model

    def test_policies_run_their_package_model_with_its_own_keys_only(self):
        for cls, action, rng, batch in ((Pi05RoboDojo, "joint", "jax_rng_v1", True),
                                        (OpenWAMRoboDojo, "ee", "per_call_seed", True)):
            endpoint = cls.spec().endpoint(bind(cls.spec(), RoboDojo.spec()).endpoint)
            self.assertEqual(dict(endpoint.constraints), {"batch": batch, **({"policy_rng": rng} if rng else {})})
            self.assertEqual(list(endpoint.outputs), [action + "_actions"])
            self.assertEqual(bind(cls.spec(), RoboDojo.spec()).outputs, {action + "_actions": action + "_actions"})
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                options = {"checkpoint": str(root / "exact-checkpoint"), "tokenizer_cache": str(root / "tokens"),
                           "base_checkpoint": str(root / "wan"), "cfg": 2.0}
                model = self.start(cls, root, options)
                config = model.model.cfg
                # RoboDojo's per-task keys never reach the model; its embodiment and own keys do.
                self.assertEqual({key: config[key] for key in ("bench_name", "task_name", "ckpt_name")},
                                 {"bench_name": None, "task_name": None, "ckpt_name": None})
                self.assertEqual((config["env_cfg_type"], config["action_type"], config["action_dim"], config["seed"]),
                                 ("arx_x5", action, 14, 42))
                self.assertFalse(config["allow_dummy_policy"])
                self.assertFalse((root / "lane/xpolicylab/env_cfg").exists())
                self.assertEqual(model.model.dimensions, {"arm_dim": [6, 6], "ee_dim": [1, 1]})
                self.assertFalse((root / "lane/xpolicylab/XPolicyLab/policy/Other").exists())
                self.assertEqual(model.identity["checkpoint"], str((root / "exact-checkpoint").resolve()))
                self.assertTrue(model.identity["source"] and model.identity["config_sha256"])
                self.assertIsNone(model.content_identity())  # no verified download receipt
                if cls is Pi05RoboDojo:
                    self.assertEqual((config["checkpoint_num"], config["model_path"], config["repo_id"]),
                                     (15000, str(root / "exact-checkpoint"), "arx_x5_sim"))

    def test_dimension_lookup_rejects_other_embodiments_and_returns_private_lists(self):
        with self.assertRaisesRegex(ValueError, "arx_x5 embodiment"):
            robot_action_dimensions("another_robot")
        dimensions = robot_action_dimensions("arx_x5")
        dimensions["arm_dim"][0] = 999
        self.assertEqual(robot_action_dimensions("arx_x5")["arm_dim"], [6, 6])

    def test_a_call_is_one_observation_batch_and_one_action_batch(self):
        import numpy as np
        from PIL import Image

        from worldaakit.contracts import Artifact, Request

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.start(OpenWAMRoboDojo, root, {"checkpoint": str(root / "c")})
            frame = root / "frame.png"
            Image.fromarray(np.full((2, 3, 3), 9, np.uint8)).save(frame)
            images = (Artifact.file("core.image", frame),) * 2
            state = {"left_ee_pose": [0.5, 0.25, 0, 1, 0, 0, 0], "left_ee_joint_state": [0.04]}
            request = Request("case", "policy", {
                **{camera: images for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                "state": Artifact.value("core.state", [state, state]),
                "instruction": Artifact.value("core.json", ["stack", "stack"]),
                "env_idx": Artifact.value("core.json", [3, 7])}, ("ee_actions",))
            answer = model.predict(request)
        (_, observations), (_, slots) = model.model.calls
        self.assertEqual(slots, [3, 7])
        self.assertEqual([obs["env_idx"] for obs in observations], [3, 7])
        self.assertEqual(observations[0]["vision"]["cam_head"]["color"].shape, (2, 3, 3))
        self.assertEqual(observations[0]["state"]["left_ee_pose"].dtype, np.float32)
        self.assertEqual(observations[1]["instruction"], "stack")
        self.assertEqual(answer.outputs["ee_actions"].data, [[{"left_ee_pose": [0.0] * 7}] * 2] * 2)

    def test_single_gpu_requires_explicit_matching_placement(self):
        with self.assertRaises(ValueError):
            RoboDojo({"policy_gpu": 2, "simulator_gpu": 2}).model_gpu()
        options = {"policy_gpu": 2, "simulator_gpu": 2, "colocate_policy_simulator": True}
        self.assertEqual(RoboDojo(options).model_gpu(), "2")
        self.assertEqual(RoboDojo(options).required_gpus(), 1)
        with self.assertRaises(ValueError):
            RoboDojo({**options, "simulator_gpu": 3}).model_gpu()


if __name__ == "__main__":
    unittest.main()

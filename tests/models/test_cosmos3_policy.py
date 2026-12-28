import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from repo_paths import FIXTURES
from registry_fixture import builtin_registry
from worldaakit._engine.planner import bind
from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.contracts import Artifact, Request
from worldaakit.models import cosmos3_policy as policies
from worldaakit.models._backends.cosmos3_policy import codec
from worldaakit.models._backends.cosmos3_policy.fluxvla import model_config, release_configs

POLICY_FIXTURES = FIXTURES / "cosmos3_policy"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class Cosmos3PolicyBindingTests(unittest.TestCase):
    def test_each_architecture_binds_its_contract_and_backend_on_the_standard_benchmarks(self):
        registry = builtin_registry()
        expected = {
            "cosmos3-edge-policy": {
                "libero": (policies.Cosmos3EdgeLibero, "per_call_seed"),
                "robodojo": (policies.Cosmos3EdgeRoboDojo, "torch_rng_v1"),
                "robotwin2": (policies.Cosmos3EdgeRoboTwin, "numpy_pcg64_v1")},
            "cosmos3-nano-policy": {
                "libero": (policies.Cosmos3NanoLibero, "per_call_seed"),
                "robodojo": (policies.Cosmos3NanoRoboDojo, "torch_rng_v1"),
                "robotwin2": (policies.Cosmos3NanoRoboTwin, "torch_rng_v1")},
            "cosmos3-super-policy": {
                "libero": (policies.Cosmos3SuperLibero, "per_call_seed"),
                "robodojo": (policies.Cosmos3SuperRoboDojo, "numpy_pcg64_v1"),
                "robotwin2": (policies.Cosmos3SuperRoboTwin, "numpy_pcg64_v1")}}
        protocols = {
            "libero": "robot.libero.osc_pose",
            "robodojo": "robot.robodojo.joint",
            "robotwin2": "robot.robotwin.joint",
        }
        for model, benchmarks in expected.items():
            family = registry.model(model)
            for benchmark, (implementation, rng) in benchmarks.items():
                with self.subTest(model=model, benchmark=benchmark):
                    binding = bind(family.spec(), registry.benchmark(benchmark).spec())
                    self.assertEqual(binding.protocol, protocols[benchmark])
                    self.assertIs(family.implementation_for(binding.protocol), implementation)
                    self.assertEqual(implementation.id, model)
                    self.assertEqual(family.spec().endpoint(binding.endpoint).constraints["policy_rng"], rng)
            # Every RoboDojo call answers each running environment.
            self.assertTrue(family.spec().endpoint("robot.robodojo.joint").constraints["batch"])
        with self.assertRaisesRegex(ValueError, "unknown option"):
            policies.Cosmos3NanoRoboDojo({"tokenizer": "/x"})

    def test_fluxvla_source_is_pinned_with_its_lazy_import_patch(self):
        (source,) = policies.Cosmos3NanoRoboTwin({"binding": "/b", "checkpoint": "/c"}).runtime_for_run().sources
        self.assertEqual((source["url"], source["revision"]),
                         ("https://github.com/FluxVLA/FluxVLA.git", "cd9206a0f7de7be7623a3a3617f706177468033d"))
        (patch,) = map(Path, source["patches"])
        text = patch.read_text()
        # The three registries import their optional policies only where those dependencies exist.
        self.assertEqual(re.findall(r"^\+\+\+ b/(\S+)", text, re.M), [
            "fluxvla/models/backbones/vlms/__init__.py", "fluxvla/models/heads/__init__.py",
            "fluxvla/models/vlas/__init__.py"])
        self.assertEqual(text.count("runtime_missing_names="), 3)

    def test_runtimes_follow_the_bound_backend(self):
        flux = policies.Cosmos3NanoRoboDojo({"binding": "/b", "checkpoint": "/c/model.pt", "flux_source": "/f",
                                             "statistics": "/s.json"}).runtime_for_run()
        self.assertEqual(flux.import_roots, {"fluxvla": "{flux_source}/fluxvla"})
        self.assertIn("{statistics}", flux.assets)
        self.assertEqual(flux.variables["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual((flux.sources, flux.python_paths), ((), ("{flux_source}",)))
        native = policies.Cosmos3SuperRoboTwin({"checksums": "/sums.json", "library_path": "/a:/b"}).runtime_for_run()
        self.assertEqual(native.import_roots, {"cosmos_framework": "{source:cosmos-framework}/cosmos_framework"})
        self.assertEqual([(s["url"], s["revision"], s["patches"]) for s in native.sources],
                         [("https://github.com/NVIDIA/cosmos-framework.git", "f44bc4775e748a7c61abc1c4a919c9449d1e5985", [])])
        local = policies.Cosmos3SuperRoboDojo({"framework_source": "/fw"}).runtime_for_run()
        self.assertEqual((local.sources, local.python_paths), ((), ("{framework_source}",)))
        self.assertEqual(local.import_roots, {"cosmos_framework": "{framework_source}/cosmos_framework"})
        self.assertIn("{checksums}", native.assets)
        self.assertEqual(native.variables["LD_LIBRARY_PATH"], "/a:/b")
        self.assertEqual((policies.Cosmos3EdgeRoboDojo.deterministic, policies.Cosmos3NanoRoboDojo.deterministic),
                         (True, False))
        self.assertEqual((policies.Cosmos3EdgeRoboTwin.domain, policies.Cosmos3SuperRoboTwin.domain,
                          policies.Cosmos3SuperRoboDojo.domain), (11, 21, 31))
        self.assertEqual((policies.Cosmos3EdgeRoboTwin.pair, policies.Cosmos3SuperRoboTwin.pair,
                          policies.Cosmos3SuperRoboDojo.pair), (False, True, True))


class Cosmos3CodecTests(unittest.TestCase):
    def test_joint_layout_matches_xpolicylab(self):
        recorded = json.loads((POLICY_FIXTURES / "xpolicylab_joint_codec.json").read_text())
        packed = codec.pack_joints(recorded["state"])
        self.assertEqual(packed.dtype, np.float32)
        self.assertEqual(packed.tolist(), recorded["packed"])
        self.assertEqual(codec.plain(codec.unpack_joints(recorded["chunk"])), recorded["unpacked"])
        with self.assertRaises(ValueError):
            codec.unpack_joints(np.zeros((16, 14)))

    def test_seed_streams_continue_the_accepted_runs(self):
        # The accepted Super RoboTwin run (super-startup-r4-authority, lane session a7d48294) drew
        # 1826701614 for its first chunk from the lane's PCG64 stream seeded 0.
        self.assertEqual(codec.twin_seed(np.random.default_rng(0)), 1826701614)
        # RoboDojo draws with the native robolab bound 2**31.
        self.assertEqual(codec.dojo_seed(np.random.default_rng(0)), 1826701615)
        rng = np.random.default_rng(0)
        state = codec.pcg64_state(rng)
        first = [codec.twin_seed(rng) for _ in range(3)]
        codec.pcg64_state(rng, json.loads(json.dumps(state)))
        self.assertEqual([codec.twin_seed(rng) for _ in range(3)], first)
        with self.assertRaises(ValueError):
            codec.pcg64_state(rng, {"format": "torch_rng_v1"})

    def test_chunk_queue_executes_one_step_per_call_and_restarts_on_a_new_instruction(self):
        calls = []

        def generate(inputs):
            calls.append(inputs["prompt"])
            return np.arange(32 * 14, dtype=np.float32).reshape(32, 14) + len(calls)

        queue = codec.ChunkQueue(generate)
        request = {"joint_state": [0.] * 14, "prompt": "a",
                   **{name: np.zeros((4, 4, 3), np.uint8) for name in ("head_image", "left_wrist_image", "right_wrist_image")}}
        steps = [queue.step(request) for _ in range(33)]
        self.assertEqual(len(calls), 2)
        self.assertEqual(steps[1].tolist(), (np.arange(14, 28) + 1).tolist())
        queue.step({**request, "prompt": "b"})
        self.assertEqual(calls, ["a", "a", "b"])
        queue.reset()
        queue.step({**request, "prompt": "b"})
        self.assertEqual(len(calls), 4)
        with self.assertRaises(ValueError):
            queue.step({**request, "joint_state": [0.] * 13})


class Cosmos3ReleaseConfigTests(unittest.TestCase):
    def test_a_released_fluxvla_run_is_loaded_from_its_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            release = Path(directory)
            published = {
                "model": {"ori_action_dim": 14, "action_horizon": 32},
                "inference_model": {"pretrained_name_or_path": "./checkpoints/Cosmos3-Nano/transformer",
                                    "reinitialize_action_policy": True, "packed_attention_backend": "flash2",
                                    "vision_vae": {"pretrained_name_or_path": None},
                                    "vlm_backbone": {"vision_encoder_path": "./checkpoints/Cosmos3-Nano/vision_encoder",
                                                     "vlm_config": {"text_config": {"rms_norm_eps": "1e-06"}}}},
                "eval": {"eval_chunk_size": 32, "denormalize_action": {"norm_type": "quantile"},
                         "dataset": {"transforms": [{"type": "A"}, {"type": "B", "tokenizer": {"model_path": "./tok"}}]}}}
            (release / "config.json").write_text(json.dumps(published))
            config, evaluation = release_configs(release)
            config = model_config(config)
        self.assertEqual((config["pretrained_name_or_path"], config["vision_vae"]["pretrained_name_or_path"],
                          config["vlm_backbone"]["vision_encoder_path"], config["reinitialize_action_policy"]),
                         (None, None, None, False))
        self.assertEqual(config["packed_attention_backend"], "sdpa")
        self.assertEqual(config["vlm_backbone"]["vlm_config"]["text_config"]["rms_norm_eps"], 1e-06)
        self.assertEqual(evaluation["dataset"]["transforms"][1]["tokenizer"]["model_path"], str(release / "tokenizer"))
        self.assertEqual(published["inference_model"]["packed_attention_backend"], "flash2")  # the file is untouched


def image(root, name, value):
    path = root / f"{name}.png"
    Image.fromarray(np.full((6, 8, 3), value, np.uint8)).save(path)
    return Artifact.file("core.image", path)


def dojo_request(root, slots):
    state = {"left_arm_joint_state": [0.1] * 6, "left_ee_joint_state": [0.02],
             "right_arm_joint_state": [0.3] * 6, "right_ee_joint_state": [0.04], "left_ee_pose": [0.] * 7,
             "right_ee_pose": [0.] * 7}
    return Request("case", "robot.robodojo.joint", {
        **{camera: tuple(image(root, f"{camera}{i}", 10 * i + k) for i in range(len(slots)))
           for k, camera in enumerate(CAMERAS)},
        "state": Artifact.value("core.state", [state] * len(slots)),
        "instruction": Artifact.value("core.json", [f"task {slot}" for slot in slots]),
        "env_idx": Artifact.value("core.json", slots)}, ("joint_actions",))


class Cosmos3AdapterTests(unittest.TestCase):
    def test_fluxvla_robodojo_answers_a_chunk_per_environment_in_slot_order(self):
        seen = []

        class Policy:
            def act(self, observations):
                seen.extend(observations)
                return [np.full((32, 14), index, np.float32) for index, _ in enumerate(observations)]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = policies.Cosmos3EdgeRoboDojo({"binding": str(root), "checkpoint": str(root / "model.pt")})
            model.policy = Policy()
            answer = model.predict(dojo_request(root, [4, 1]))
        self.assertEqual([obs["instruction"] for obs in seen], ["task 4", "task 1"])
        self.assertEqual(seen[1]["vision"]["cam_left_wrist"][0, 0].tolist(), [11] * 3)
        self.assertEqual(codec.pack_joints(seen[0]["state"]).tolist()[6], np.float32(0.02).item())
        chunks = answer.outputs["joint_actions"].data
        self.assertEqual((len(chunks), len(chunks[0])), (2, 32))
        self.assertEqual(chunks[1][0]["right_ee_joint_state"], [1.0])

    def test_super_robodojo_draws_one_native_seed_per_environment(self):
        calls = []

        def engine(observation, seed):
            calls.append((observation["prompt"], observation["head_image"][0, 0, 0], seed))
            return np.zeros((32, 14), np.float32)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = policies.Cosmos3SuperRoboDojo({})
            model.engine, model.rng = engine, np.random.default_rng(0)
            answer = model.predict(dojo_request(root, [0, 7]))
            state = model.sampling_state()
        expected = np.random.default_rng(0)
        self.assertEqual(calls, [("task 0", 0, codec.dojo_seed(expected)), ("task 7", 10, codec.dojo_seed(expected))])
        self.assertEqual(answer.provenance["seeds"], [seed for *_, seed in calls])
        self.assertEqual(state["format"], "numpy_pcg64_v1")

    def test_native_robotwin_seeds_each_chunk_and_resets_between_episodes(self):
        seeds = []

        def engine(inputs, seed):
            seeds.append(seed)
            return np.ones((32, 14), np.float32) * len(seeds)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = policies.Cosmos3EdgeRoboTwin({})
            (root / "binding").mkdir()
            for name in ("native-config.yaml", "normalization.json"):
                (root / "binding" / name).write_text("{}")
            with patch("worldaakit.models._backends.cosmos3_policy.native.LocalEngine",
                       side_effect=lambda spec, path: engine), \
                    patch.object(policies.Cosmos3EdgeRoboTwin, "path", lambda self, name: root / name):
                model.start(SimpleNamespace(work_dir=root))
            self.assertEqual((model.identity["domain_id"], model.identity["ranks"]), (11, 1))
            request = Request("case", "robot.robotwin.joint", {
                **{name: image(root, name, 3) for name in ("head_image", "left_wrist_image", "right_wrist_image")},
                "joint_state": Artifact.value("core.state", [0.] * 14),
                "endpose": Artifact.value("core.state", {}), "prompt": Artifact.value("core.text", "go")}, ("joint_action",))
            first = [model.predict(request).outputs["joint_action"].data for _ in range(33)]
            model.reset("episode-1")
            model.predict(request)
        rng = np.random.default_rng(0)
        self.assertEqual(seeds, [codec.twin_seed(rng) for _ in range(3)])
        self.assertEqual((first[0], first[32]), ([1.0] * 14, [2.0] * 14))


    def test_an_unusable_gpu_reports_torchs_reason(self):
        from worldaakit.models._backends.cosmos3_policy.native import LocalEngine

        def init():
            raise RuntimeError("The NVIDIA driver on your system is too old (found version 12080)")

        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, init=init))
        with patch.dict("sys.modules", {"torch": torch}), self.assertRaisesRegex(RuntimeError, "driver .* too old"):
            LocalEngine({}, Path("unused"))


class RoboDojoLaneTests(unittest.TestCase):
    def test_a_lane_gpu_places_its_policy_and_simulator(self):
        colocated = RoboDojo({"gpu": "3", "colocate_policy_simulator": True, "policy_gpu": 0, "simulator_gpu": 0})
        self.assertEqual((colocated.options["policy_gpu"], colocated.options["simulator_gpu"]), ("3", "3"))
        self.assertEqual(colocated.model_gpu(), "3")
        apart = RoboDojo({"gpu": "1", "simulator_gpu_offset": 4})
        self.assertEqual((apart.options["policy_gpu"], apart.options["simulator_gpu"]), ("1", "5"))
        # Without colocation or an offset every lane keeps the explicit devices.
        fixed = RoboDojo({"gpu": "2", "policy_gpu": 0, "simulator_gpu": 1})
        self.assertEqual((fixed.options["policy_gpu"], fixed.options["simulator_gpu"]), (0, 1))
        for bad in ({"gpu": "1", "simulator_gpu_offset": 0}, {"gpu": "1", "simulator_gpu_offset": 2,
                                                              "colocate_policy_simulator": True}):
            with self.assertRaises(ValueError):
                RoboDojo(bad)
        # The benchmark that holds the lanes keeps its own options; each lane copy derives its devices.
        lanes = [{"gpu": "0", "model": {"gpus": "0"}}, {"gpu": "1", "model": {"gpus": "1"}}]
        parent = RoboDojo({"lanes": lanes, "colocate_policy_simulator": True, "policy_gpu": 0, "simulator_gpu": 0})
        self.assertEqual(parent.options["policy_gpu"], 0)

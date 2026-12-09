import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from worldaakit.benchmarks._backends.robotwin import CLIENT, recovery as _recovery
from worldaakit.benchmarks._backends.robotwin.client import channel_policy
from worldaakit.benchmarks._backends.robotwin.progress import progress
from worldaakit.benchmarks._backends.robotwin.scoring import aggregate_robotwin
from worldaakit.benchmarks._backends.robotwin.sapien_runtime import sapien_egl_scope
from worldaakit.benchmarks.robotwin2 import CLIENT_CONFIG, CLIENT_DRIVER, RoboTwin2, parse_robotwin2_result
from worldaakit.contracts import Artifact
from worldaakit.harness.episodes import EpisodeStore
from worldaakit.models.openwam import OpenWAMRoboTwin
from worldaakit.models.pi05 import Pi05RoboTwin
from worldaakit.models.vpp2 import VPP2RoboTwin
from worldaakit.models.internw0_delta import InternW0DeltaRoboTwin
from worldaakit.models._backends.vpp2.robotwin import ChunkStepper, read_manifest
from worldaakit.sources import MARKER
from worldaakit._engine.invocation import target_name
from worldaakit._engine.planner import Planner, bind
from worldaakit.registry import default_registry

POLICY = {"model": "openwam-alpha-robotwin-full", "identity": {"checkpoint": "/c"}}
MODEL = {"id": "openwam-alpha-robotwin-full", "options": {"checkpoint": "/c"}}


def result_fixture():
    manifest = {"benchmark": "robotwin", "task": "adjust_bottle", "mode": "demo_randomized",
        "entries": [{"episode": i, "seed": 100000 + i, "instructions": {"seen": "seen", "unseen": "test"}}
                    for i in range(2)]}
    digest = "sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest["manifest_hash"] = digest
    return {"task": "adjust_bottle", "mode": "demo_randomized", "num_episodes": 2, "total_episodes": 2,
        "episode_start": 0, "manifest_hash": digest, "sealed_manifest": manifest, "successes": 1,
        "instruction_type": "unseen", "policy": POLICY, "episodes": [{"episode": i, "seed": 100000 + i,
            "instruction": "test", "success": i == 0, "steps": 7 + i} for i in range(2)]}


def pinned(root, fingerprint):
    """A materialized source view: the marker source_identity reads."""
    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER).write_text(json.dumps({"source_fingerprint": fingerprint, "source": "/pinned"}))
    return root


class Channel:
    """The lane's model as the harness process connects to it: which action it answers, its
    ``policy_rng`` and a sampling state the harness may snapshot and restore."""

    def __init__(self, action="eef_action", rng="per_call_seed"):
        self.ports, self.endpoint = {action: {}}, {"constraints": {"policy_rng": rng}}
        self.state, self.calls = {"format": rng, "counter": 0}, []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def sampling_state(self, restore=None):
        self.calls.append(("sampling_state", restore))
        if restore is not None:
            self.state = dict(restore)
        return dict(self.state)


def client_command(commands):
    """A stand-in for context.command running the RoboTwin client: it writes the sealed manifest,
    the episode results and the import audit the harness expects."""
    fixture = result_fixture()

    def command(arguments, **kwargs):
        commands.append((arguments, kwargs))
        output = Path(arguments[arguments.index("--result-file") + 1])
        if "build_manifest" in arguments:
            output.write_text(json.dumps(fixture["sealed_manifest"]))
        else:
            output.write_text(json.dumps({**fixture, "sealed_manifest": None}))
        Path(arguments[arguments.index("--record") + 1]).write_text('{"origins": {}}')
    return command


def fake_modules(**modules):
    """``modules`` (dotted name: module) importable, with their parent packages."""
    entries = {}
    for name, module in modules.items():
        parts = name.split(".")
        for index in range(1, len(parts)):
            entries.setdefault(".".join(parts[:index]), ModuleType(".".join(parts[:index])))
        entries[name] = module
    return patch.dict(sys.modules, entries)


class RoboTwin2Tests(unittest.TestCase):
    def parse(self, result):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            path.write_text(json.dumps(result))
            return parse_robotwin2_result(path, task="adjust_bottle",
                definition=RoboTwin2({"episodes": 2}).task_definitions()["adjust_bottle"])

    def test_result_is_self_contained_and_preserves_failures(self):
        rows = self.parse(result_fixture())
        self.assertEqual([r["success"] for r in rows], [True, False])
        self.assertEqual([r["episode_length"] for r in rows], [7, 8])
        metrics, _ = aggregate_robotwin(rows)
        self.assertEqual(metrics["success_rate"], 0.5)

    def test_changed_manifest_split_and_coverage_are_rejected(self):
        mutations = [lambda v: v["sealed_manifest"]["entries"][0].update(seed=123),
            lambda v: v["episodes"][1].update(episode=0), lambda v: v["episodes"].pop(),
            lambda v: v.update(mode="demo_clean"), lambda v: v.update(successes=2),
            lambda v: v.update(episode_start=False), lambda v: v["episodes"][0].update(instruction="different")]
        for mutate in mutations:
            value = copy.deepcopy(result_fixture())
            mutate(value)
            with self.assertRaises(ValueError):
                self.parse(value)

    def test_native_chunk_keeps_original_episode_and_sealed_manifest(self):
        value = result_fixture()
        value.update(episode_start=1, num_episodes=1, successes=0, episodes=value["episodes"][1:])
        definition = {"task_config": "demo_randomized", "episodes": 1, "total_episodes": 2, "episode_start": 1}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunk.json"
            path.write_text(json.dumps(value))
            rows = parse_robotwin2_result(path, task="adjust_bottle", definition=definition)
            self.assertEqual(rows[0]["episode_id"], "adjust_bottle/1")
            self.assertEqual(rows[0]["seed"], 100001)
            self.assertFalse(rows[0]["success"])
            # A later slice cannot be promoted to the full task or first slice.
            for changed in ({**definition, "episode_start": 0},
                            {"task_config": "demo_randomized", "episodes": 2}):
                with self.assertRaises(ValueError):
                    parse_robotwin2_result(path, task="adjust_bottle", definition=changed)

    def test_discovery_binding_and_split_separation(self):
        registry = default_registry()
        self.assertFalse(registry.issues)
        self.assertIs(registry.benchmark("robotwin2"), RoboTwin2)
        self.assertIs(registry.model("openwam-alpha-robotwin-full"), OpenWAMRoboTwin)
        for alias, implementation in (("vpp2-robotwin-clean2500", VPP2RoboTwin),
                                      ("internw0-delta-robotwin-clean2random", InternW0DeltaRoboTwin)):
            family = registry.model(alias)
            self.assertIs(family.implementation_for(family.aliases[alias]), implementation)
        for model in (OpenWAMRoboTwin, Pi05RoboTwin, VPP2RoboTwin, InternW0DeltaRoboTwin):
            self.assertNotEqual(Planner().plan(model.spec(), RoboTwin2.spec()).status, "not_applicable")
        for mode in ("demo_clean", "demo_randomized"):
            tasks = RoboTwin2({"task_config": mode}).task_definitions()
            self.assertEqual(len(tasks), 50)
            self.assertEqual(sum(t["episodes"] for t in tasks.values()), 5000)
            self.assertEqual({t["task_config"] for t in tasks.values()}, {mode})
        for options in ({"task_config": "mixed"}, {"seed": True}, {"episodes": 101}):
            with self.assertRaises(ValueError):
                RoboTwin2(options).task_definitions()

    def test_policies_bind_by_the_action_robotwin_executes(self):
        for cls, action, rng in ((OpenWAMRoboTwin, "eef_action", "per_call_seed"),
                                 (Pi05RoboTwin, "joint_action", "torch_rng_v1"),
                                 (VPP2RoboTwin, "joint_action", "per_call_seed"),
                                 (InternW0DeltaRoboTwin, "joint_action", "per_call_seed")):
            binding = bind(cls.spec(), RoboTwin2.spec())
            self.assertEqual(binding.outputs, {action: action})
            self.assertEqual(dict(cls.spec().endpoint(binding.endpoint).constraints), {"policy_rng": rng})
        for cls in (Pi05RoboTwin, VPP2RoboTwin, InternW0DeltaRoboTwin):
            self.assertEqual(set(bind(cls.spec(), RoboTwin2.spec()).inputs),
                             {"head_image", "left_wrist_image", "right_wrist_image", "joint_state", "endpose", "prompt"})
        self.assertEqual(set(bind(OpenWAMRoboTwin.spec(), RoboTwin2.spec()).inputs),
                         {"head_image", "left_wrist_image", "right_wrist_image", "joint_state", "endpose", "prompt"})

    def test_vpp2_executes_the_head_of_each_chunk_and_checks_its_bundle(self):
        chunks = iter([np.arange(32 * 14, dtype=np.float32).reshape(32, 14), np.ones((32, 14)), np.ones((32, 14))])
        calls = []
        stepper = ChunkStepper(lambda: calls.append(1) or next(chunks), replan=24)
        actions = [stepper.step() for _ in range(25)]
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(actions[23], np.arange(23 * 14, 24 * 14))
        np.testing.assert_array_equal(actions[24], np.ones(14))
        stepper.reset()
        stepper.step()
        self.assertEqual(len(calls), 3)
        with self.assertRaisesRegex(ValueError, "at least 24"):
            ChunkStepper(lambda: np.zeros((8, 14)), replan=24).step()
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                read_manifest(bundle)
            for name in ("action.pt", "video.pt", "dataset_stats.json"):
                (bundle / name).write_text("x")
            (bundle / "manifest.json").write_text(json.dumps({"format": "vpp2-robodojo-bundle-v1"}))
            with self.assertRaisesRegex(ValueError, "vpp2-robotwin-bundle-v1"):
                read_manifest(bundle)

    def test_a_policy_must_answer_exactly_one_action(self):
        case = SimpleNamespace(id="adjust_bottle", metadata=RoboTwin2().task_definitions()["adjust_bottle"])
        for ports in ({}, {"joint_action": None, "eef_action": None}):
            with self.subTest(ports=ports), self.assertRaisesRegex(ValueError, "exactly one of"):
                RoboTwin2().rollout(case, SimpleNamespace(ports=ports), SimpleNamespace(parameters={}))

    def test_openwam_checks_its_checkpoint_and_sends_the_official_message(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "normalization_stats.npy").write_bytes(b"stats")
            config = {"dataloader": {"action_mode": "eef", "unify_action_map": ["0-9", "34-43"]}}
            (root / "config.yaml").write_text(yaml.safe_dump(config))
            built = []
            from worldaakit.models._backends.openwam import policy as openwam

            server = lambda checkpoint, name: built.append(name) or SimpleNamespace(  # noqa: E731
                act=lambda payload: np.zeros(20, np.float32), reset=lambda: built.append("reset"))
            with patch.object(openwam, "Server", server), patch.dict(os.environ):
                for alias, name in (("openwam-alpha-robotwin-full", "checkpoint_step_118655.safetensors"),
                                    ("openwam-alpha-robotwin-clean2random", "checkpoint_step_10740.safetensors")):
                    from worldaakit.runner import EvaluationRunner

                    run = EvaluationRunner(model=alias, benchmark="robotwin2", output_dir=root,
                                           model_options={"checkpoint": str(root)})
                    model = run.model
                    self.assertEqual(model.id, "openwam-alpha-robotwin")
                    model.start(SimpleNamespace(work_dir=root))
                    self.assertEqual(built[-1], name)
                    self.assertEqual(model.identity["checkpoint"], str(root))
                config["dataloader"]["unify_action_map"] = ["0-9"]
                (root / "config.yaml").write_text(yaml.safe_dump(config))
                with self.assertRaisesRegex(ValueError, "requires a checkpoint trained with"):
                    OpenWAMRoboTwin({"checkpoint": str(root)}).start(SimpleNamespace(work_dir=root))

        utils, conversion, multiview = (ModuleType(name) for name in ("utils", "action_conversion", "multiview"))
        utils.encode_numpy_b64 = lambda image: image.shape
        utils.build_payload = lambda **fields: fields
        conversion.robotwin_endpose_to_eef20d = lambda left, right, lg, rg: np.asarray([*left, lg, *right, rg])
        multiview.format_prompt_for_inference = lambda prompt: "template: " + prompt
        from worldaakit.models._backends.openwam.policy import robotwin_payload
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(Path(directory) / "frame.png")
            frame = Artifact.file("core.image", Path(directory) / "frame.png")
            endpose = {"left_endpose": [1.0] * 7, "right_endpose": [2.0] * 7, "left_gripper": 0.5, "right_gripper": 1}
            inputs = {"head_image": frame, "left_wrist_image": frame, "right_wrist_image": frame,
                      "endpose": Artifact.value("core.state", endpose), "prompt": Artifact.value("core.text", "lift")}
            with fake_modules(**{"benchmarks.utils": utils, "benchmarks.utils.action_conversion": conversion,
                                 "openwam.dataloader.transforms.multiview": multiview}):
                message = robotwin_payload(inputs)
        self.assertEqual(message["prompt"], "template: lift")
        self.assertEqual((message["head"], message["left_wrist"], message["right_wrist"]), ((3, 4, 3),) * 3)
        self.assertEqual(message["state"], [1.0] * 7 + [0.5] + [2.0] * 7 + [1.0])

    def test_the_adapter_keeps_the_official_environment_side(self):
        native = ModuleType("openwam2robotwin_interface")
        overrides, executed = [], []
        native._apply_step_lim_override = overrides.append
        native._BENCHMARK_RNG_DOMAIN = None
        conversion = ModuleType("action_conversion")
        conversion.eef20d_to_ee16d = lambda action: ("ee16", action.tolist())
        frame = np.zeros((2, 2, 3), np.uint8)
        observation = {"observation": {name: {"rgb": frame} for name in ("head_camera", "left_camera", "right_camera")},
                       "joint_action": {"vector": np.arange(14.0)},
                       "endpose": {"left_endpose": [0.0] * 7, "right_endpose": [1.0] * 7, "left_gripper": 0.0,
                                   "right_gripper": 1.0, "extra": None}}
        env = SimpleNamespace(get_instruction=lambda: "lift",
                              take_action=lambda action, action_type: executed.append((action, action_type)))
        for action, rng, take in (("eef_action", "per_call_seed", "ee"), ("joint_action", "torch_rng_v1", "qpos")):
            log, sent = [], []

            class Lane(Channel):
                def reset(self, session):
                    log.append(("reset", session))

                def invoke(self, inputs):
                    sent.append(inputs)
                    return {action: [0.5] * (16 if action == "eef_action" else 14)}

            channel = Lane(action, rng)
            channel.calls = log
            with fake_modules(**{"benchmarks.utils.action_conversion": conversion}):
                channel_policy(native, channel)
            model = native.get_model({"host": None})
            native.reset_model(model)
            native.eval(env, model, observation)
            native.eval(env, model, observation)
            resets = [entry for entry in log if entry[0] == "reset"]
            # The episode boundary, then the instruction it sets: the official adapter's two resets.
            self.assertEqual(resets, [("reset", "episode-0"), ("reset", "episode-0")])
            if rng == "torch_rng_v1":  # each reset keeps the task's sampling stream
                self.assertEqual([entry[0] for entry in log], ["sampling_state", "reset", "sampling_state"] * 2)
            self.assertEqual(len(sent), 2)
            self.assertEqual(set(sent[0]), {"head_image", "left_wrist_image", "right_wrist_image", "joint_state",
                                            "endpose", "prompt"})
            self.assertNotIn("extra", sent[0]["endpose"])
            self.assertEqual(sent[0]["prompt"], "lift")
            self.assertEqual(executed[-1][1], take)
        np.testing.assert_array_equal(executed[0][0], [0.5] * 16)
        np.testing.assert_array_equal(executed[-1][0], [0.5] * 14)
        self.assertEqual(len(overrides), 4)

    def test_robotwin2_runs_its_own_client_with_hooks_as_callables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = pinned(root / "openwam-view", "sha256:openwam")
            (client / "benchmarks/robotwin").mkdir(parents=True)
            (client / CLIENT_CONFIG).write_text(yaml.safe_dump({"send_state": True, "state_dim": 20,
                                                                "action_type": "ee", "instruction_type": "unseen"}))
            (client / CLIENT_DRIVER).write_text("")
            commands = []
            benchmark = RoboTwin2({"episodes": 2, "assets": str(root / "assets")})
            case = SimpleNamespace(id="adjust_bottle", metadata=benchmark.task_definitions()["adjust_bottle"])
            context = SimpleNamespace(command=client_command(commands))
            service = {"url": "http://127.0.0.1:9/t", "model": MODEL}
            attempt = root / "attempt"
            attempt.mkdir()
            with patch.object(RoboTwin2, "client", return_value=(client, client / CLIENT_DRIVER, client / CLIENT_CONFIG)), \
                    patch("worldaakit.benchmarks.robotwin2.connect", return_value=Channel("joint_action")):
                result = benchmark.execute_task(case, service, pinned(root / "robotwin2", "sha256:sim"), attempt,
                                                context, 100)
            raw = json.loads(result.read_text())
            self.assertEqual(raw["policy"], POLICY)
            recorded = json.loads((attempt / "native" / _recovery.IDENTITY_RECORD).read_text())
            self.assertEqual((recorded["policy"], recorded["action"]), (MODEL, "joint_action"))
            # The official adapter's own settings do not apply; the executed action type does.
            config = yaml.safe_load((attempt / "native/policy.yaml").read_text())
            self.assertEqual(config, {"action_type": "qpos", "instruction_type": "unseen", "debug": False})
            (manifest, _), (evaluation, _) = commands
            self.assertEqual(manifest[manifest.index("--") + 1], str(client / CLIENT_DRIVER))
            entry = evaluation[evaluation.index("--") + 1:]
            self.assertEqual(entry[:4], [str(CLIENT), "--policy", "http://127.0.0.1:9/t", "labtasker"])
            self.assertNotIn("--host", entry)
            for arguments, kwargs in commands:
                hooks = [arguments[i + 1] for i, item in enumerate(arguments) if item == "--hook"]
                self.assertEqual(hooks, [target_name(progress), target_name(sapien_egl_scope)])
                self.assertNotIn("WORLDAAKIT_NATIVE_HOOKS", kwargs["environment"])
                self.assertEqual(kwargs["environment"]["PYTHONPATH"].split(os.pathsep),
                                 [str(root / "robotwin2"), str(client), str(client / "benchmarks/robotwin")])


class RoboTwin2RecoveryIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.root = Path(self.tmp.name)
        self.workspace = pinned(root / "backend/robotwin2", "sha256:simulator")
        self.client = pinned(root / "backend/openwam", "sha256:openwam")
        (self.client / "benchmarks/robotwin").mkdir(parents=True)
        (self.client / CLIENT_DRIVER).write_text("print('client')")
        (self.client / CLIENT_CONFIG).write_text(yaml.safe_dump({"send_state": True}))
        self.options = {"assets": str(root / "assets"), "environment": "/envs/robotwin/bin/python"}
        self.case = SimpleNamespace(id="adjust_bottle",
                                    metadata=RoboTwin2({"episodes": 2}).task_definitions()["adjust_bottle"])

    def tearDown(self):
        self.tmp.cleanup()

    def client_files(self):
        return self.client, self.client / CLIENT_DRIVER, self.client / CLIENT_CONFIG

    def current(self, rng="per_call_seed"):
        return _recovery.recovery_store(self.root / "cache", self.case, MODEL,
                                        {"action": "eef_action", "policy_rng": rng}, self.workspace,
                                        self.client_files(), self.options)

    def test_identity_names_the_model_its_action_and_the_client(self):
        identity = self.current().identity
        self.assertEqual(set(identity), {
            "schema", "task", "task_config", "total_episodes", "policy", "action", "policy_rng", "rng_sequence_start",
            "simulator_source", "client_source", "client_driver_sha256", "client_config_sha256", "simulator_runtime",
            "assets", "curobo_build_sha256"})
        self.assertEqual((identity["policy"], identity["action"], identity["client_source"]),
                         (MODEL, "eef_action", "sha256:openwam"))
        self.assertIsNone(identity["rng_sequence_start"])
        self.assertEqual(self.current("torch_rng_v1").identity["rng_sequence_start"], 0)

    def test_attempts_without_an_episode_store_record_their_identity_for_later_imports(self):
        benchmark = RoboTwin2({"episodes": 2, **self.options})
        attempt = self.root / "attempt"
        attempt.mkdir()
        with patch.object(RoboTwin2, "client", return_value=self.client_files()), \
                patch("worldaakit.benchmarks.robotwin2.connect", return_value=Channel()):
            benchmark.execute_task(self.case, {"url": "http://127.0.0.1:9/t", "model": MODEL}, self.workspace,
                                   attempt, SimpleNamespace(command=client_command([])), 100)
        recorded = json.loads((attempt / "native" / _recovery.IDENTITY_RECORD).read_text())
        self.assertEqual(recorded, self.current().identity)

    def test_import_previous_takes_only_attempts_with_the_same_identity(self):
        store = self.current()
        run = self.root / "frozen"
        (run / "release").mkdir(parents=True)
        (run / "manifest.json").write_text(json.dumps({"release_files": {}, "benchmark_options": self.options}))
        task = run / "shards/0/runs/r/cells/c/tasks/adjust_bottle"
        (task / "old/native").mkdir(parents=True)  # recorded no identity
        new = task / "new/native"
        new.mkdir(parents=True)
        (new / _recovery.IDENTITY_RECORD).write_text(json.dumps(store.identity))
        (new.parent / "policy_imports.json").write_text("{}")
        (new.parent / "simulator_imports-000.json").write_text("{}")
        piece = result_fixture()
        piece.update(episode_start=0, num_episodes=1, successes=1, episodes=piece["episodes"][:1])
        (new / "chunk-000.json").write_text(json.dumps(piece))
        seen = []
        with store.locked():
            report = _recovery.import_previous(store, [str(run)], self.case, lambda payload, index: seen.append(index))
            self.assertIsNotNone(store.load(0, lambda payload: None))
        self.assertEqual(sorted((Path(item["attempt"]).name, item["status"]) for item in report),
                         [("new", "imported"), ("old", "incompatible_protocol_or_checkpoint")])
        self.assertIn(0, seen)
        other = EpisodeStore(self.root / "cache", {**store.identity, "policy_rng": "torch_rng_v1"})
        with other.locked():
            report = _recovery.import_previous(other, [str(run)], self.case, lambda payload, index: None)
        self.assertEqual({item["status"] for item in report}, {"incompatible_protocol_or_checkpoint"})


if __name__ == "__main__":
    unittest.main()

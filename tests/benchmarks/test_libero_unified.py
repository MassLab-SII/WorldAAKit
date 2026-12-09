import copy
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pytest

from worldaakit._engine.planner import bind
from worldaakit._engine.rollout import lane_specs
from worldaakit.benchmarks import libero as entry
from worldaakit.benchmarks._backends.libero import prepare_unified, unified
from worldaakit.benchmarks._backends.libero.clients import unified as client
from worldaakit.harness.episodes import digest
from worldaakit.io import digest_file, stable_hash, write_json
from worldaakit.models._shared.libero_actions import convert_action
from worldaakit.protocols.robot import LIBERO_OBSERVATION, ROBOT_LIBERO_OSC_POSE, ROBOT_LIBERO_OSC_POSE_JOINTS
from worldaakit.registry import Registry
from worldaakit.suite import load_suite


class Environment:
    def __init__(self, success_at=None):
        self.success_at = success_at
        self.actions = []

    def seed(self, seed):
        np.random.seed(seed)
        random.seed(seed)

    def observation(self):
        return {"agentview_image": np.random.randint(0, 256, (2, 2, 3), dtype=np.uint8),
                "robot0_eef_pos": [random.random(), 0, 0]}

    def reset(self):
        return self.observation()

    def set_init_state(self, state):
        self.state = state
        return self.observation()

    def step(self, action):
        self.actions.append(action)
        # Deliberately disagree with native success to exercise the stop boundary.
        return self.observation(), 1.0, True, {"success": True}

    def check_success(self):
        return self.success_at is not None and len(self.actions) >= self.success_at


class UnifiedEpisodeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_episode(self, env, act=None, name="trace.jsonl"):
        return unified.run_episode(env, act or (lambda obs, prompt: [2, 0, 0, 0, 0, 0, 1]),
                                   [3.5], "move", unified.episode_seed("libero_spatial/0", 0),
                                   self.root / name)

    def test_full_failure_has_600_policy_steps_in_addition_to_five_settle_steps(self):
        env = Environment()
        record = self.run_episode(env)
        self.assertEqual((record["policy_steps"], record["env_steps"], record["success"]), (600, 605, False))
        self.assertEqual(env.actions[:5], [[0.0] * 7] * 5)
        self.assertEqual(env.actions[5:], [[2, 0, 0, 0, 0, 0, 1]] * 600)
        self.assertEqual(env.state, [3.5])
        unified.validate_episode(record)

    def test_only_native_success_stops_policy_steps(self):
        for success_at, steps in [(1, 1), (8, 3), (605, 600)]:
            with self.subTest(success_at=success_at):
                record = self.run_episode(Environment(success_at), name=f"{success_at}.jsonl")
                self.assertEqual((record["policy_steps"], record["success"]), (steps, True))
                unified.validate_episode(record)

    def test_policy_randomness_does_not_change_environment_trace(self):
        def noisy(obs, prompt):
            np.random.random(37)
            random.random()
            return [2, 0, 0, 0, 0, 0, 1]

        first = self.run_episode(Environment(14), name="first.jsonl")
        second = self.run_episode(Environment(14), noisy, name="second.jsonl")
        self.assertEqual(first["trace_sha256"], second["trace_sha256"])

    def test_rng_restored_even_after_simulator_exception(self):
        outer_numpy, outer_python = np.random.get_state(), random.getstate()
        domain = unified.EnvironmentRNG(17)

        def fail():
            np.random.random()
            random.random()
            raise RuntimeError("simulator error")

        with self.assertRaisesRegex(RuntimeError, "simulator error"):
            domain.call(fail)
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], outer_numpy[0])
        np.testing.assert_array_equal(after_numpy[1], outer_numpy[1])
        self.assertEqual(after_numpy[2:], outer_numpy[2:])
        self.assertEqual(random.getstate(), outer_python)
        expected_numpy, expected_python = np.random.RandomState(17), random.Random(17)
        expected_numpy.random_sample()
        expected_python.random()
        self.assertEqual(domain.call(np.random.random), expected_numpy.random_sample())
        self.assertEqual(domain.call(random.random), expected_python.random())

    def test_invalid_action_and_infrastructure_error_propagate_with_partial_trace(self):
        for index, action in enumerate(([0] * 6, [0] * 8, [float("nan")] * 7, [float("inf")] * 7)):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "finite native 7D"):
                self.run_episode(Environment(), lambda obs, prompt, action=action: action, f"invalid-{index}.jsonl")
            self.assertEqual(len((self.root / f"invalid-{index}.jsonl").read_text().splitlines()), 5)
        env = Environment()
        with (patch.object(env, "step", side_effect=RuntimeError("physics failed")),
              self.assertRaisesRegex(RuntimeError, "physics failed")):
            self.run_episode(env, name="physics.jsonl")
        self.assertEqual((self.root / "physics.jsonl").read_text(), "")

    def test_trace_cannot_overwrite_previous_evidence(self):
        self.run_episode(Environment(8))
        with self.assertRaises(FileExistsError):
            self.run_episode(Environment(8))

    def test_resealed_invalid_trace_is_rejected(self):
        record = self.run_episode(Environment(8))
        original = Path(record["trace"]).read_text()
        changes = [
            lambda rows: rows.pop(),
            lambda rows: rows[0].update(step=True),
            lambda rows: rows[1].update(step=0),
            lambda rows: rows[0].update(observation_sha256="bad"),
            lambda rows: rows[0].update(action=[0] * 6),
            lambda rows: rows[0].update(action=[float("nan")] * 7),
            lambda rows: rows[0].update(action=[1] * 7),
            lambda rows: rows[5].update(success=True),
            lambda rows: rows[-1].update(success=False),
            lambda rows: rows[-1].update(success=1),
        ]
        for change in changes:
            rows = [json.loads(line) for line in original.splitlines()]
            change(rows)
            Path(record["trace"]).write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            record["trace_sha256"] = digest_file(record["trace"])
            with self.assertRaises(ValueError):
                unified.validate_episode(record)

    def test_result_cannot_turn_short_run_or_error_into_scored_failure(self):
        record = self.run_episode(Environment(8))
        for change in ({"success": False}, {"error": "CUDA failure"}, {"policy_steps": True},
                       {"env_steps": 7}, {"policy_steps": 601, "env_steps": 606}, {"trace_sha256": "0" * 64}):
            modified = copy.deepcopy(record)
            modified.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                unified.validate_episode(modified)

    def test_episode_seeds_match_archived_population(self):
        # Published preflight records for episode zero, one task from each suite.
        self.assertEqual([unified.episode_seed(suite + "/0", 0) for suite in
                          ("libero_spatial", "libero_object", "libero_goal", "libero_10")],
                         [470323424, 3269651154, 2036356482, 3021048598])
        self.assertNotEqual(unified.episode_seed("libero_spatial/0", 0),
                            unified.episode_seed("libero_spatial/0", 1))

    def test_physics_runtime_is_checked_before_simulator_imports(self):
        versions = {"robosuite": "1.4.0", "mujoco": "2.3.7", "numpy": "1.22.4", "torch": "2.5.1+cpu", "scipy": "1.10.1"}
        with (patch.object(unified.sys, "version_info", (3, 10, 13)),
              patch.object(unified.importlib.metadata, "version", side_effect=versions.__getitem__)):
            self.assertEqual(unified.check_runtime()["packages"]["torch"], "2.5.1")
            versions["robosuite"] = "1.4.1"
            with self.assertRaisesRegex(ValueError, "runtime differs"):
                unified.check_runtime()


class Observations(Environment):
    def observation(self):
        value = super().observation()
        return {**value, "robot0_eef_pos": np.asarray(value["robot0_eef_pos"]),
                "robot0_eye_in_hand_image": value["agentview_image"] + 1,
                "robot0_eef_quat": np.array([0, 0, 0, 1]), "robot0_gripper_qpos": np.zeros(2),
                "robot0_joint_pos": np.arange(7.0)}


class Policy:
    model: ClassVar = {"id": "fixture", "version": "v", "content": {"weights": "verified"}}
    endpoint: ClassVar = {"constraints": {"policy_rng": "per_call_seed"}}
    provenance: ClassVar = {"model": "fixture", "version": "v", "identity": {"weights": "verified"}}
    info: ClassVar = {"inputs": dict.fromkeys(LIBERO_OBSERVATION)}

    def __init__(self, interface="osc"):
        self.interface = interface
        self.requests = []

    def invoke(self, inputs):
        self.requests.append(inputs)
        if self.interface == "osc":
            return {"actions": [[i / 10, 0, 0, 0, 0, 0, 1] for i in range(10)]}
        action = [0.1, 0.2, 0.3, 1, 0, 0, 0, 1, 0, 0.25]
        return {"action": action} if self.interface == "rot6d-step" else {"actions": [action] * 16}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class UnifiedEntryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.task = "libero_spatial/0"

    def manifest(self, definition):
        manifest = {"task": self.task, "states": [str(i) * 64 for i in range(definition["episodes"])],
                    "bddl_sha256": "b" * 64,
                    "seeds": [unified.episode_seed(self.task, i, root_seed=definition["seed"])
                              for i in range(definition["episodes"])]}
        return {**manifest, "sha256": stable_hash(manifest)}

    def piece(self, request, index):
        definition, interface = request["definition"], request["interface"]
        manifest = self.manifest(definition)
        policy = Policy(interface)
        actions = client.Actions(policy, interface, definition["replan_steps"])
        wait_steps, max_steps = definition["num_steps_wait"], definition["max_steps"]
        record = unified.run_episode(
            Observations(wait_steps + 7),
            actions,
            None,
            "move",
            manifest["seeds"][index],
            Path(request["output"]) / f"trace-{index}.jsonl",
            wait_steps=wait_steps,
            max_steps=max_steps,
        )
        rng = {"mode": "per_call_seed"}
        record.update(episode_index=index, seed=manifest["seeds"][index],
                      initial_state_sha256=manifest["states"][index], queries=actions.queries,
                      rng_before=rng, rng_after=rng, rng_before_sha256=digest(rng), rng_after_sha256=digest(rng))
        return {"task": self.task, "definition": definition, "protocol": unified.effective_settings(definition),
                "interface": interface, "identity": request["identity"], "manifest": manifest,
                "runtime": {"python": [3, 10, 13], "packages": unified.SETTINGS["packages"],
                            "action_packages": {"scipy": "1.10.1"}},
                "records": [record], "successes": 1, "success_rate": 1.0}

    def request(self, benchmark=entry.Libero, episodes=1, **options):
        return {"definition": benchmark({"episodes": episodes, **options}).task_definitions()[self.task],
                "interface": benchmark.interface, "output": str(self.root),
                "identity": {"policy": Policy.model, **{key: "a" * 64 for key in
                    ("source_revision", "simulator_source", "assets_sha256", "worker_sha256", "runtime_freeze_sha256")}}}

    def test_final_policies_bind_by_semantics_without_a_model_lookup(self):
        registry = Registry.discover(strict=True)
        for model in ("pi05", "openwam-alpha-libero", "vpp2", "internw0-delta", "cosmos3-nano-policy",
                      "cosmos3-edge-policy", "cosmos3-super-policy", "hf-chat", "openai-chat"):
            binding = bind(registry.model(model).spec(), entry.Libero.spec())
            expected = (
                "robot.libero.osc_pose_joints" if model == "internw0-delta"
                else "chat" if model in ("hf-chat", "openai-chat")
                else "robot.libero.osc_pose"
            )
            self.assertEqual(binding.protocol, expected)
            if expected != "chat":
                self.assertEqual(binding.outputs, {"actions": "actions"})

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "rotation projection needs SciPy")
    def test_native_rotations_and_grippers_project_to_osc(self):
        action = [2.0, 0, 0, 1, 0, 0, 0, 1, 0, 0.25]
        np.testing.assert_allclose(convert_action(action, "rot6d"), [2, 0, 0, 0, 0, 0, 0.5])
        np.testing.assert_allclose(convert_action(action, "rot6d-step"), [1, 0, 0, 0, 0, 0, -0.25])

    def test_the_arm_joints_reach_only_policies_bound_by_the_joints_contract(self):
        obs = Observations().observation()
        for contract in (ROBOT_LIBERO_OSC_POSE, ROBOT_LIBERO_OSC_POSE_JOINTS):
            policy = Policy()
            policy.info = {"inputs": dict.fromkeys(contract.inputs)}
            client.Actions(policy, "osc", 5)(obs, "move")
            self.assertEqual("joint_pos" in policy.requests[0], contract is ROBOT_LIBERO_OSC_POSE_JOINTS)
        self.assertEqual(policy.requests[0]["joint_pos"], list(range(7)))

    def test_no_policy_specific_preprocessing_occurs_in_the_harness(self):
        policy = Policy()
        actions = client.Actions(policy, "osc", 5)
        obs = Observations().observation()
        actions(obs, "move")
        self.assertEqual(policy.requests[0]["image"].shape, (2, 2, 3))
        np.testing.assert_array_equal(policy.requests[0]["image"], obs["agentview_image"][::-1, ::-1])
        self.assertEqual(policy.requests[0]["eef_quat"], obs["robot0_eef_quat"].tolist())

    def test_corrupt_population_query_rng_and_runtime_are_rejected(self):
        request = self.request()
        value = self.piece(request, 0)
        changes = [lambda v: v["manifest"]["states"].pop(),
                   lambda v: v["records"][0].update(episode_index=1),
                   lambda v: v["records"][0].update(seed=7),
                   lambda v: v["records"][0].update(rng_after={"changed": True}),
                   lambda v: v["records"][0]["queries"].pop(),
                   lambda v: v["records"][0]["queries"][0].update(observation_sha256="changed"),
                   lambda v: v["records"][0]["queries"][0]["actions"][0].__setitem__(0, 0.4),
                   lambda v: v["records"][0]["queries"][0]["policy"].update(model="other"),
                   lambda v: v["runtime"]["packages"].update(robosuite="1.4.1"),
                   lambda v: v.update(successes=0)]
        for change in changes:
            altered = copy.deepcopy(value)
            change(altered)
            with self.assertRaises(ValueError):
                client.parse_result(altered, task=self.task, definition=request["definition"], interface="osc")

    def test_controller_seals_only_exited_episodes_and_reuses_verified_prefix(self):
        assets, freeze, egl = [self.root / name for name in ("assets.json", "freeze.txt", "egl.json")]
        write_json(assets, {"sha256": "a" * 64})
        freeze.write_text("fixture")
        egl.write_text("{}")
        benchmark = entry.Libero({"episodes": 2, "episode_cache_dir": str(self.root / "cache"),
            "assets_manifest": str(assets), "runtime_freeze": str(freeze), "egl_manifest": str(egl)})
        case = SimpleNamespace(id=self.task, metadata=benchmark.task_definitions()[self.task])
        executions = []
        interrupt = True

        def command(argv, **kwargs):
            nonlocal interrupt
            request = json.loads(Path(argv[argv.index("--request") + 1]).read_text())
            out = Path(request["output"])
            audit = Path(argv[argv.index("--record") + 1])
            write_json(audit, {"fixture": "normal process exit"})
            if "--episode" in argv:
                index = int(argv[argv.index("--episode") + 1])
                executions.append(index)
                write_json(out / f"episode-{index:03d}.json", self.piece(request, index))
                if index == 1 and interrupt:
                    interrupt = False
                    raise RuntimeError("simulator exited abnormally after writing its result")
            else:
                write_json(out / "manifest.json", self.manifest(request["definition"]))

        context = SimpleNamespace(command=command)
        with (patch.object(benchmark, "egl_environment", return_value={}),
              patch.object(entry, "source_identity", return_value="source"),
              patch.object(entry, "connect", side_effect=lambda _: Policy())):
            interrupted = self.root / "interrupted"
            interrupted.mkdir()
            with self.assertRaisesRegex(RuntimeError, "exited abnormally"):
                benchmark.execute_task(case, {"url": "fixture", "model": Policy.model},
                                       self.root, interrupted, context, 60)
            self.assertEqual(len(list((self.root / "cache").rglob("episode-*.json"))), 1)
            for name in ("resume", "reuse"):
                attempt = self.root / name
                attempt.mkdir()
                path = benchmark.execute_task(case, {"url": "fixture", "model": Policy.model},
                                              self.root, attempt, context, 60)
                value = json.loads(path.read_text())
                self.assertEqual(value["reused_episodes"], [0] if name == "resume" else [0, 1])
                self.assertEqual(len(benchmark.validate_result(path, case)), 2)
        self.assertEqual(executions, [0, 1, 1])

    def test_episode_pieces_require_a_continuous_sampling_sequence(self):
        request = self.request(episodes=2)
        first, second = self.piece(request, 0), self.piece(request, 1)
        record = second["records"][0]
        record["rng_before"] = {"format": "fixture", "key": [0, 1]}
        record["rng_before_sha256"] = digest(record["rng_before"])
        value = {**first, "records": first["records"] + second["records"], "successes": 2}
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            client.parse_result(value, task=self.task, definition=request["definition"], interface="osc")

    def test_custom_hyperparameters_flow_end_to_end_and_isolate_cache(self):
        request = self.request(episodes=1, seed=7, wait_steps=3, max_steps=120, replan_steps=8)
        definition = request["definition"]
        self.assertEqual((definition["seed"], definition["num_steps_wait"], definition["max_steps"],
                          definition["replan_steps"]), (7, 3, 120, 8))
        value = self.piece(request, 0)
        rows = client.parse_result(value, task=self.task, definition=definition, interface="osc")
        self.assertEqual(rows[0]["seed"], unified.episode_seed(self.task, 0, root_seed=7))
        self.assertEqual(rows[0]["env_steps"], rows[0]["policy_steps"] + 3)
        # Default-profile definition must reject a custom-seed / custom-wait result.
        default_def = self.request(episodes=1)["definition"]
        with self.assertRaises(ValueError):
            client.parse_result(value, task=self.task, definition=default_def, interface="osc")
        # Full failure respects custom wait_steps and max_steps.
        failed = unified.run_episode(
            Environment(),
            lambda obs, prompt: [0.0] * 7,
            [1.0],
            "move",
            unified.episode_seed(self.task, 0, root_seed=7),
            self.root / "custom-fail.jsonl",
            wait_steps=3,
            max_steps=12,
        )
        self.assertEqual((failed["policy_steps"], failed["env_steps"], failed["success"]), (12, 15, False))
        unified.validate_episode(failed, wait_steps=3, max_steps=12)
        with self.assertRaises(ValueError):
            unified.validate_episode(failed)
        # Custom hyperparameters mark protocol_complete=False via Profile.followed.
        cases = [SimpleNamespace(metadata=definition)]
        self.assertFalse(entry.Libero.profile.followed(cases))
        self.assertEqual(unified.effective_settings(definition)["episodes"], 1)

    def test_attempt_and_protocol_changes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "retry"):
            entry.Libero({"attempts": 2})
        self.assertEqual(entry.Libero({"replan_steps": 16}).task_definitions()[self.task]["replan_steps"], 16)
        with self.assertRaisesRegex(ValueError, "EGL"):
            entry.Libero({"mujoco_gl": "osmesa"})
        with self.assertRaisesRegex(ValueError, "feedback options"):
            entry.Libero({"feedback_protocol": "A"})
        with self.assertRaisesRegex(ValueError, "replan_steps"):
            entry.LiberoFeedback({"replan_steps": 5})

    def test_examples_keep_all_model_ranks_separate_from_simulator(self):
        root = Path(__file__).resolve().parents[2] / "examples/libero"
        registry = Registry.discover(strict=True)
        for filename in ("libero_unified.yaml", "cosmos3_selftrained_libero.yaml"):
            if not (root / filename).is_file():
                continue
            for run in load_suite(root / filename).runs:
                with self.subTest(example=filename, model=run.model.id):
                    from worldaakit.runner import EvaluationRunner
                    runner = EvaluationRunner(model=run.model.id, benchmark=run.benchmark.id, model_options=run.model.options,
                                              benchmark_options=run.benchmark.options, registry=registry)
                    model, benchmark = runner.model, runner.benchmark
                    self.assertTrue(bind(model.spec(), benchmark.spec()).outputs)
                    for lane in lane_specs(benchmark, model):
                        devices = lane["model"]["gpus"].split(",")
                        self.assertEqual(len(set(devices)), model.runtime.gpus_per_replica or 1)
                        self.assertNotIn(str(lane["gpu"]), devices)

    def test_simulator_checks_can_import_framework_outside_the_checkout(self):
        benchmark = entry.Libero({"libero_root": str(self.root)})
        with patch.object(benchmark, "egl_environment", return_value={}):
            checks = benchmark.runtime_for_run().checks
        # Test runtimes may lack simulator packages or use different versions. The check
        # must reach package inspection, even when its environment omits the checkout.
        for code in checks:
            result = subprocess.run([sys.executable, "-c", code], cwd=self.root,
                                    env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
                                    capture_output=True, text=True, check=False)
            if result.returncode:
                self.assertTrue("runtime differs" in result.stderr or "PackageNotFoundError" in result.stderr,
                                result.stderr)
                self.assertNotIn("ModuleNotFoundError", result.stderr)


FREEZE = {"packages": {"mujoco": "2.3.7", "robosuite": "1.4.0"}, "python": [3, 10, 13]}


def inputs(root):
    assets = root / "LIBERO" / prepare_unified.ASSETS
    (assets / "scenes").mkdir(parents=True)
    (assets / "scenes/table.xml").write_text("<mujoco/>")
    (assets / "textures.png").write_bytes(b"\x89PNG")
    egl = root / "egl"
    egl.mkdir()
    (egl / "libEGL.so.1.1.0").write_bytes(b"glvnd egl")
    (egl / "libEGL.so.1").symlink_to("libEGL.so.1.1.0")
    return root / "LIBERO", egl


def generate(root):
    libero, egl = inputs(root)
    with patch.object(prepare_unified, "simulator_freeze", return_value=FREEZE):
        return prepare_unified.prepare(libero, root / "sim/bin/python", egl, root / "out")


def test_generated_artifacts_pass_the_benchmark_checks_and_a_changed_asset_fails(tmp_path):
    options = generate(tmp_path)
    assert json.loads((tmp_path / "out/simulator-freeze.json").read_text()) == FREEZE
    config = json.loads((tmp_path / "out/libero-config/config.yaml").read_text())
    assert config["assets"] == str(tmp_path / "LIBERO" / prepare_unified.ASSETS)
    benchmark = entry.Libero({"episodes": 1, **options})
    assert benchmark.egl_environment()["LD_LIBRARY_PATH"].startswith(str(tmp_path / "egl"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with patch("worldaakit.benchmarks._backends.libero.base.isolated_layout", return_value=workspace):
        (workspace / "libero-data.json").write_text("{}")
        benchmark.materialize(SimpleNamespace(work_dir=tmp_path))
        manifest = json.loads((tmp_path / "out/libero-assets.json").read_text())
        assert json.loads((workspace / "unified-assets.json").read_text())["sha256"] == manifest["sha256"]
        (tmp_path / "LIBERO" / prepare_unified.ASSETS / "scenes/table.xml").write_text("<mujoco></mujoco>")
        with pytest.raises(ValueError, match="differ from the sealed manifest"):
            entry.Libero({"episodes": 1, **options}).materialize(SimpleNamespace(work_dir=tmp_path))
    (tmp_path / "egl/libEGL.so.1.1.0").write_bytes(b"other egl")
    with pytest.raises(ValueError, match="EGL runtime changed"):
        benchmark.egl_environment()


def test_the_same_inputs_give_identical_artifacts_and_the_output_is_never_reused(tmp_path):
    generate(tmp_path)
    first = {p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
    again = (tmp_path / "LIBERO", tmp_path / "sim/bin/python", tmp_path / "egl")
    with patch.object(prepare_unified, "simulator_freeze", return_value=FREEZE):
        with pytest.raises(FileExistsError):
            prepare_unified.prepare(*again, tmp_path / "out")
        (tmp_path / "out").rename(tmp_path / "first")
        prepare_unified.prepare(*again, tmp_path / "out")
    assert {p.name: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()} == first


def test_driver_libraries_and_links_leaving_the_egl_directory_are_rejected(tmp_path):
    _, egl = inputs(tmp_path)
    (egl / "libEGL_nvidia.so.0").write_bytes(b"driver")
    with pytest.raises(ValueError, match="driver libraries"):
        prepare_unified.egl_manifest(egl)
    (egl / "libEGL_nvidia.so.0").unlink()
    (egl / "libOpenGL.so.0").symlink_to(tmp_path / "LIBERO" / prepare_unified.ASSETS / "textures.png")
    with pytest.raises(ValueError, match="files within"):
        prepare_unified.egl_manifest(egl)


def test_an_interpreter_outside_the_pinned_physics_stack_is_rejected():
    with pytest.raises(subprocess.CalledProcessError):
        prepare_unified.simulator_freeze(sys.executable)


if __name__ == "__main__":
    unittest.main()

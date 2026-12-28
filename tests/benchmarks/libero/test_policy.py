import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from registry_fixture import builtin_registry
from repo_paths import EXAMPLES

from worldaakit._engine.planner import bind
from worldaakit._engine.rollout import lane_specs
from worldaakit.benchmarks import libero as entry
from worldaakit.benchmarks._backends.libero import unified
from worldaakit.benchmarks._backends.libero.clients import unified as client
from worldaakit.harness.episodes import digest
from worldaakit.io import stable_hash, write_json
from worldaakit.models._shared.libero_actions import convert_action
from worldaakit.protocols.robot import ROBOT_LIBERO_OSC_POSE, ROBOT_LIBERO_OSC_POSE_JOINTS
from worldaakit.suite import load_suite

from .simulation import Environment, Observations, Policy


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
        registry = builtin_registry()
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
        root = EXAMPLES / "libero"
        registry = builtin_registry()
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

"""RoboDojo through the unified call: the simulator-side client, the channel and RoboProbe profiles."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from worldaakit._engine.runtime import CommandResult
from worldaakit.benchmarks._backends.robodojo import channel
from worldaakit.benchmarks._backends.robodojo.isaac import asset_mirror_config
from worldaakit.benchmarks._backends.robodojo.diagnostics import execution_scope
from worldaakit.benchmarks._backends.robodojo.roboprobe import agent
from worldaakit.benchmarks.robodojo import CHANNEL, CKPT_NAME, RoboDojo, RoboDojoRoboProbe
from worldaakit.sources import MARKER

MODEL = {"id": "pi05-robodojo-sim10", "version": "v", "options": {}, "content": {"weights": "w"}}


def observation(slot):
    frame = np.full((2, 3, 3), slot, np.uint8)
    return {"vision": {camera: {"color": frame, "depth": np.zeros((2, 3), np.float32)} for camera in channel.CAMERAS},
            "state": {"left_arm_joint_state": np.arange(6, dtype=np.float32)}, "instruction": "stack", "env_idx": slot}


class Channel:
    """The lane's model as the simulator process reaches it."""

    def __init__(self, action="joint_actions", rng="jax_rng_v1"):
        self.ports, self.endpoint = {action: {}}, {"constraints": {"policy_rng": rng, "batch": True}}
        self.log, self.state = [], {"format": rng, "key": [1]}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def sampling_state(self, restore=None):
        self.log.append(("sampling_state", restore))
        return dict(restore or self.state)

    def reset(self, session):
        self.log.append(("reset", session))

    def invoke(self, inputs):
        self.log.append(("invoke", inputs))
        return {next(iter(self.ports)): [[{"left_arm_joint_state": [0.5] * 6}] * 2 for _ in inputs["env_idx"]]}

    def close(self):
        self.log.append(("close",))


def pinned(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / MARKER).write_text(json.dumps({"source_fingerprint": root.name}))
    return root


class ChannelModelClientTest(unittest.TestCase):
    def client(self, lane):
        with patch("worldaakit.api.channel.connect", return_value=lane):
            return channel.ChannelModelClient(url="http://127.0.0.1:9/t", evaluation_id="e", trial_id="t")

    def test_the_deploy_loop_methods_become_unified_calls(self):
        lane = Channel()
        client = self.client(lane)
        client.call(func_name="reset")
        client.call(func_name="update_obs_batch", obs=[observation(3), observation(7)])
        chunks = client.call(func_name="get_action_batch", obs=[7, 3])
        kind, inputs = lane.log[-1]
        self.assertEqual(inputs["env_idx"], [7, 3])  # in the order the loop asks for
        np.testing.assert_array_equal(inputs["cam_head"][0], observation(7)["vision"]["cam_head"]["color"])
        self.assertEqual(set(inputs), {*channel.CAMERAS, "state", "instruction", "env_idx"})
        self.assertEqual(chunks[0][0]["left_arm_joint_state"].dtype, np.float32)
        self.assertEqual(len(chunks), 2)
        # One episode boundary keeps the sampling stream: snapshot, reset, restore.
        self.assertEqual([entry[0] for entry in lane.log[:3]], ["sampling_state", "reset", "sampling_state"])
        client.call(func_name="update_obs", obs=observation(0))
        self.assertEqual(len(client.call(func_name="get_action")), 2)
        with self.assertRaisesRegex(ValueError, "update_obs_batch first"):
            client.call(func_name="get_action_batch", obs=[5])
        with self.assertRaisesRegex(ValueError, "does not answer"):
            client.call(func_name="get_info")
        client.close()
        self.assertEqual(lane.log[-1], ("close",))

    def test_a_policy_observing_every_step_receives_every_reported_observation_in_order(self):
        lane = Channel(action="joint_actions", rng="per_call_seed")
        lane.endpoint["constraints"]["observations"] = "every_step"
        client = self.client(lane)
        client.call(func_name="reset")
        client.call(func_name="update_obs_batch", obs=[observation(3), observation(7)])
        client.call(func_name="get_action_batch", obs=[3, 7])
        self.assertEqual(lane.log[-1][1]["steps"], [1, 1])
        # The loop acknowledges executed actions; environment 7 ended after one.
        client.call(func_name="update_obs_batch", obs=[observation(3), observation(7)])
        client.call(func_name="update_obs_batch", obs=[observation(3)])
        client.call(func_name="update_obs_batch", obs=[observation(3)])
        client.call(func_name="get_action_batch", obs=[3])
        inputs = lane.log[-1][1]
        self.assertEqual((inputs["env_idx"], inputs["steps"], len(inputs["cam_head"])), ([3], [3], 3))
        client.call(func_name="reset")
        client.call(func_name="update_obs", obs=observation(0))
        client.call(func_name="get_action")
        self.assertEqual(lane.log[-1][1]["steps"], [1])  # the reset dropped environment 7's observation

    def test_a_stateless_policy_is_only_reset_and_the_hook_swaps_the_websocket_client(self):
        lane = Channel(action="ee_actions", rng="per_call_seed")
        self.client(lane).call(func_name="reset")
        self.assertEqual(lane.log, [("reset", "reset-0")])
        transport = ModuleType("client_server.ws.model_client")
        transport.WsModelClient = object
        package = ModuleType("client_server.ws")
        package.model_client = transport
        with patch.dict(sys.modules, {"client_server": ModuleType("client_server"), "client_server.ws": package,
                                      "client_server.ws.model_client": transport}):
            with channel.client():
                self.assertIs(transport.WsModelClient, channel.ChannelModelClient)
            self.assertIs(transport.WsModelClient, object)


class RoboDojoChannelProfileTest(unittest.TestCase):
    def test_bound_routes_share_cases_and_scoring_with_their_own_control_mode(self):
        from worldaakit.protocols import CHAT, ROBOT_ROBODOJO_EEF, ROBOT_ROBODOJO_JOINT

        for protocol, action, implementation in (
            (ROBOT_ROBODOJO_JOINT, "joint", RoboDojo),
            (ROBOT_ROBODOJO_EEF, "ee", RoboDojo),
            (CHAT, "joint", RoboDojoRoboProbe),
        ):
            with self.subTest(protocol=protocol.name):
                cls = RoboDojo.implementation_for(protocol.name)
                self.assertIs(cls, implementation)
                bench = cls()
                bench.bound_protocol = protocol.name
                definitions = bench.task_definitions()
                self.assertEqual(len(definitions), 54)
                self.assertEqual({row["action_type"] for row in definitions.values()}, {action})
                self.assertIs(cls.evaluate, RoboDojo.evaluate)

    def test_asset_alias_scope_cleans_up_when_native_execution_fails(self):
        cleanup = Mock()
        with patch.dict(os.environ, {"WORLDAAKIT_ISAAC_ASSET_ALIASES": "/attempt/aliases.json"}), \
                patch("worldaakit.benchmarks._backends.robodojo.diagnostics.install", return_value=cleanup), \
                self.assertRaisesRegex(RuntimeError, "native failure"), execution_scope():
            raise RuntimeError("native failure")
        cleanup.assert_called_once_with()

    def test_asset_mirror_keeps_original_urls_and_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / "original.mdl"
            asset.write_bytes(b"original material")
            manifest = root / "manifest.json"
            url = "https://assets.example/material.mdl"
            manifest.write_text(json.dumps({"files": {asset.name: {
                "url": url, "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}}}))
            config = asset_mirror_config(manifest, root)
            self.assertEqual(json.loads(config.read_text())["app"]["client"]["aliases"],
                             [{"alias": url, "path": str(asset.resolve())}])
            asset.write_bytes(b"changed material")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                asset_mirror_config(manifest, root)

    def case(self, benchmark, name="stack_bowls"):
        return SimpleNamespace(id=name, metadata=benchmark.task_definitions()[name])

    def test_the_policy_must_answer_the_track(self):
        benchmark = RoboDojo({"action_type": "ee"})
        for ports in ({"joint_actions": None}, {}):
            with self.subTest(ports=ports), self.assertRaisesRegex(ValueError, "ee_actions of the ee track"):
                benchmark.rollout(self.case(benchmark), SimpleNamespace(ports=ports), SimpleNamespace(parameters={}))

    def test_the_simulator_runs_the_benchmark_deploy_loop_against_the_channel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = pinned(root / "work", {"XPolicyLab/policy/__init__.py": ""})
            (workspace / "XPolicyLab/policy/Stale").mkdir()   # an earlier task's package
            extensions = root / "pinned-extensions"
            extensions.mkdir()
            benchmark = RoboDojo({"action_type": "joint", "episodes": 2, "isaac_extension_cache": str(extensions)})
            case = self.case(benchmark)
            service = {"url": "http://127.0.0.1:4321/token", "model": MODEL}
            attempt = root / "attempt"
            attempt.mkdir()
            calls = []

            def command(arguments, **kwargs):
                calls.append((arguments, kwargs))
                result = (workspace / f"eval_result/RoboDojo/stack_bowls/{CHANNEL}/arx_x5/0_ckpt_name={CKPT_NAME},action_type=joint"
                          / "worldaakit-attempt/_result.json")
                result.parent.mkdir(parents=True)
                result.write_text(json.dumps({"eval_time": 0}))
                return CommandResult(tuple(arguments), 0, 0.01, str(root / 'stdout.log'), str(root / 'stderr.log'))

            with patch("worldaakit.benchmarks._backends.robodojo.policy_route.connect", return_value=Channel()):
                output = benchmark.execute_task(case, service, workspace, attempt, SimpleNamespace(
                    work_dir=root, command=command), 100)
            (arguments, kwargs), = calls
            kit_args = next(value.removeprefix("--kit_args=").split() for value in arguments if value.startswith("--kit_args="))
            self.assertEqual(kit_args[kit_args.index("--ext-folder") + 1], str(extensions))
            self.assertIn("{isaac_extension_cache}", benchmark.runtime_for_run().assets)
            argument = lambda name: arguments[arguments.index(name) + 1]  # noqa: E731
            self.assertEqual((argument("--policy_name"), argument("--policy_server_url"), argument("--port"),
                              argument("--host")), (CHANNEL, service["url"], "4321", "127.0.0.1"))
            hooks = [arguments[i + 1] for i, item in enumerate(arguments) if item == "--hook"]
            self.assertTrue(hooks[1].endswith("robodojo.channel:client"), hooks)
            package = workspace / "XPolicyLab/policy" / CHANNEL
            self.assertEqual(sorted(path.name for path in (workspace / "XPolicyLab/policy").iterdir()),
                             [CHANNEL, "__init__.py"])
            self.assertTrue((package / "deploy.py").read_text().startswith('"""XPolicyLab\'s deploy loops'))
            config = yaml.safe_load((package / "deploy.yml").read_text())
            self.assertEqual((config["eval_batch"], config["task_name"], config["action_type"]),
                             (True, "stack_bowls", "joint"))
            self.assertEqual(json.loads(output.read_text())["policy"], MODEL)


class RoboProbeProfileTest(unittest.TestCase):
    def test_unseeded_chat_cannot_resume_native_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = RoboDojoRoboProbe({"episodes": 1, "batch_cache_dir": str(root / "cache")})
            case = SimpleNamespace(id="stack_bowls", metadata=benchmark.task_definitions()["stack_bowls"])
            service = {"url": "http://127.0.0.1:4321/token", "model": {"id": "openai-chat", "content": None}}
            context = SimpleNamespace(work_dir=root, command=Mock())
            with patch.object(benchmark, "install_policy", return_value=benchmark.PACKAGE), \
                    patch.object(benchmark, "scaffold", return_value={}), \
                    patch("worldaakit.benchmarks._backends.robodojo.harness.run_managed") as managed:
                with self.assertRaisesRegex(ValueError, "recoverable chat sampling state"):
                    benchmark.execute_task(case, service, root, root / "attempt", context, 100)
                managed.assert_not_called()
            context.command.assert_not_called()
            self.assertFalse((root / "cache").exists())

    def reference(self, root):
        files = {"policy/RoboDojo_Agent_L3_Inspect/deploy.py": "", "policy/RoboDojo_Agent_L3_Inspect_EEF/deploy.yml":
                 "policy_name: RoboDojo_Agent_L3_Inspect_EEF\neval_batch: false\n",
                 "utils/live_frames.py": "", "utils/openai_responses.py": "", "utils/model_template.py": "", "LICENSE": "x"}
        reference = pinned(root / "roboprobe", files)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({name: hashlib.sha256((reference / name).read_bytes()).hexdigest()
                                        for name in files}))
        return reference, manifest

    def test_the_scaffold_is_installed_byte_verified_and_named_in_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference, manifest = self.reference(root)
            tree = pinned(root / "tree", {"policy/__init__.py": "", "utils/common.py": ""})
            benchmark = RoboDojoRoboProbe({"roboprobe_source": str(reference), "roboprobe_manifest": str(manifest),
                                           "episodes": 1})
            self.assertEqual({d["action_type"] for d in benchmark.task_definitions().values()}, {"joint"})
            with self.assertRaisesRegex(ValueError, "one native environment"):
                RoboDojoRoboProbe({"num_envs": 10}).task_definitions()
            case = SimpleNamespace(id="stack_bowls", metadata=benchmark.task_definitions()["stack_bowls"])
            service = {"url": "http://127.0.0.1:9/t", "model": {"id": "openai-chat", "version": "v", "options": {},
                                                                 "content": None}}
            name = benchmark.install_policy(case, service, SimpleNamespace(work_dir=root), tree)
            package = tree / "policy" / name
            scaffold = json.loads((package / "scaffold.json").read_text())
            self.assertEqual((scaffold["policy"], scaffold["model"]), (service["url"], "openai-chat"))
            self.assertEqual(yaml.safe_load((package / "deploy.yml").read_text())["seed"], 0)
            self.assertIn("roboprobe.agent import eval_one_episode", (package / "deploy.py").read_text())
            record = benchmark.policy_record(service, None)
            self.assertEqual(record["policy"], service["model"])
            self.assertEqual(record["scaffold"]["reference_commit"], RoboDojoRoboProbe.REFERENCE_COMMIT)
            self.assertEqual(set(record["scaffold"]["driver"]), set(RoboDojoRoboProbe.CONTROLLER))
            (reference / "utils/live_frames.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "pinned RoboProbe source changed"):
                benchmark.install_policy(case, service, SimpleNamespace(work_dir=root), tree)

    def test_each_completion_is_one_chat_call_with_the_scaffold_bytes(self):
        png = b"\x89PNG fixture"
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]},
            {"role": "assistant", "content": None, "reasoning_content": "r",
             "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "move", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "ok"}]
        tools = [{"type": "function", "function": {"name": "move"}}]
        sent = []

        class Lane:
            model = {"id": "openai-chat"}
            provenance = {"model": "openai-chat", "response_model": "qwen", "response_id": "r1",
                          "finish_reason": "tool_calls", "system_fingerprint": "fp"}

            def __init__(self, directory):
                self.directory = Path(directory)
                self.directory.mkdir(parents=True)

            def invoke(self, inputs, parameters):
                sent.append((inputs, parameters, [path.read_bytes() for path in inputs["images"]]))
                return {"message": {"role": "assistant", "content": "done", "reasoning_content": "think"},
                        "usage": {"total_tokens": 3}}

        with tempfile.TemporaryDirectory() as directory:
            with patch("worldaakit.api.channel.connect", side_effect=lambda url, directory: Lane(directory)):
                client = agent.ChannelToolClient("http://127.0.0.1:9/t", Path(directory) / "trace")
                answer = client.complete(messages, tools)
                records = sorted(path.name for path in client.output.iterdir())
        (inputs, parameters, images), = sent
        self.assertEqual(images, [png])
        self.assertEqual(inputs["messages"][0]["content"][1]["image_url"]["url"], "image:0")
        self.assertEqual(inputs["messages"][1:], messages[1:])  # tool call ids and arguments unchanged
        self.assertEqual((inputs["tools"], parameters), (tools, agent.PARAMETERS))
        self.assertEqual(answer["choices"][0], {"index": 0, "finish_reason": "tool_calls",
                                                "message": {"role": "assistant", "content": "done",
                                                            "reasoning_content": "think"}})
        self.assertEqual((answer["model"], answer["system_fingerprint"], answer["usage"]), ("qwen", "fp", {"total_tokens": 3}))
        self.assertEqual(records, ["attempt.json", "images", "request-0000.json", "response-0000.json"])

    def test_tool_reply_without_visible_reasoning_reaches_native_scaffold_unchanged(self):
        message = {"role": "assistant", "content": "Inspect the scene.", "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "move_eef", "arguments": '{"targets":{"right_z":1.05}}'}}]}
        class Lane:
            model = {"id": "openai-chat"}
            provenance = {"model": "openai-chat", "response_model": "MiniMax-M3.1-Flash", "response_id": "r1",
                          "finish_reason": "tool_calls", "system_fingerprint": None}
            def __init__(self, directory):
                self.directory = Path(directory)
                self.directory.mkdir(parents=True)
            def invoke(self, inputs, parameters):
                return {"message": message, "usage": {"total_tokens": 143}}
        with tempfile.TemporaryDirectory() as directory:
            with patch("worldaakit.api.channel.connect", side_effect=lambda url, directory: Lane(directory)):
                client = agent.ChannelToolClient("http://127.0.0.1:9/t", Path(directory) / "trace")
                answer = client.complete([{"role": "user", "content": "inspect"}], [])
                audit = json.loads((client.output / "response-0000.json").read_text())
        self.assertEqual(answer["choices"][0]["message"], message)
        self.assertFalse(audit["reasoning_observed"])
        self.assertEqual(audit["status"], "received")
        self.assertNotIn("reasoning_content", answer["choices"][0]["message"])

    def reply_through_client(self, message):
        class Lane:
            def __init__(self, directory):
                self.model = {"id": "openai-chat"}
                self.provenance = {"model": "openai-chat", "response_model": "MiniMax-M3.1-Flash", "response_id": "r1",
                                   "finish_reason": "stop", "system_fingerprint": None}
                self.directory = Path(directory)
                self.directory.mkdir(parents=True)

            def invoke(self, inputs, parameters):
                return {"message": message, "usage": {"total_tokens": 3}}

        with (tempfile.TemporaryDirectory() as directory,
              patch("worldaakit.api.channel.connect", side_effect=lambda url, directory: Lane(directory))):
            client = agent.ChannelToolClient("http://127.0.0.1:9/t", Path(directory) / "trace")
            answer = client.complete([{"role": "user", "content": "inspect"}], [])
            audit = json.loads((client.output / "response-0000.json").read_text())
        return answer["choices"][0]["message"], audit

    def test_a_reasoning_only_reply_reaches_the_scaffold_as_an_empty_message_and_the_audit_keeps_the_original(self):
        sent = {"role": "assistant", "reasoning_content": "thinking"}
        message, audit = self.reply_through_client(sent)
        self.assertEqual(message, {"role": "assistant", "reasoning_content": "thinking", "content": ""})
        self.assertEqual(audit["message"], sent)
        self.assertIs(audit["empty_reply_normalized"], True)
        self.assertIs(audit["reasoning_observed"], True)

    def test_a_tool_call_without_content_is_not_rewritten(self):
        sent = {"role": "assistant", "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "move_eef", "arguments": "{}"}}]}
        message, audit = self.reply_through_client(sent)
        self.assertEqual(message, sent)
        self.assertNotIn("empty_reply_normalized", audit)

    def test_native_success_ends_the_episode_and_the_task_is_restored_afterwards(self):
        class Task:
            ended, success = False, None

            def is_episode_end(self):
                return self.ended

        task = Task()
        original = task.is_episode_end
        with agent.success_is_terminal(task):
            self.assertIs(task.is_episode_end(), False)   # no success published yet
            task.success = [False]
            self.assertIs(task.is_episode_end(), False)
            task.success = [True]
            self.assertIs(task.is_episode_end(), True)
            task.success = np.array([True])
            self.assertIs(task.is_episode_end(), True)
            task.success, task.ended = np.array([False]), True
            self.assertIs(task.is_episode_end(), True)    # the native end is never masked
        self.assertEqual(task.is_episode_end, original)
        with self.assertRaises(RuntimeError), agent.success_is_terminal(task):
            raise RuntimeError("episode failed")
        self.assertEqual(task.is_episode_end, original)

    def test_an_image_that_would_not_round_trip_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            broken = [{"role": "user", "content": [{"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(b"x").decode() + "\n"}}]}]
            with self.assertRaises(ValueError):
                agent.outline(broken, Path(directory))


if __name__ == "__main__":
    unittest.main()


class XPolicyLabModelTest(unittest.TestCase):
    """The model side: a package driven exactly as XPolicyLab's server drives it."""

    def model(self, batch, every_step):
        from worldaakit.models._shared.xpolicylab import XPolicyLabModel, policy_endpoint

        class Package:
            def __init__(self):
                self.calls = []

            def update_obs(self, obs):
                self.calls.append(("update_obs", obs["env_idx"], int(obs["vision"]["cam_head"]["color"][0, 0, 0])))

            def update_obs_batch(self, obs_list):
                self.calls.append(("update_obs_batch", [(o["env_idx"], int(o["vision"]["cam_head"]["color"][0, 0, 0]))
                                                        for o in obs_list]))

            def get_action(self):
                self.calls.append(("get_action",))
                return [{"left_arm_joint_state": np.zeros(6)}]

            def get_action_batch(self, slots):
                self.calls.append(("get_action_batch", slots))
                return [[{"left_arm_joint_state": np.zeros(6)}] for _ in slots]

        class Model(XPolicyLabModel):
            id, version, policy_name, action_type = "fixture-xpolicylab", "v", "Fixture", "joint"
            endpoints = {"policy": policy_endpoint("joint", "per_call_seed", batch=batch, every_step=every_step)}

            def policy_config(self, package):
                return {}

        model = Model({})
        model.model, model.identity = Package(), {}
        return model

    def request(self, root, frames, slots, steps=None):
        from PIL import Image

        paths = []
        for index, value in enumerate(frames):
            path = Path(root) / f"{index}.png"
            Image.fromarray(np.full((2, 3, 3), value, np.uint8)).save(path)
            paths.append(SimpleNamespace(uri=str(path)))
        inputs = {**{camera: paths for camera in channel.CAMERAS},
                  "state": SimpleNamespace(data=[{"left_arm_joint_state": [0.0] * 6}] * len(frames)),
                  "instruction": SimpleNamespace(data=["stack"] * len(frames)),
                  "env_idx": SimpleNamespace(data=slots), **({"steps": SimpleNamespace(data=steps)} if steps else {})}
        return SimpleNamespace(inputs=inputs, case_id="c", id="r")

    def test_every_step_reaches_a_batch_package_in_report_order(self):
        model = self.model(batch=True, every_step=True)
        with tempfile.TemporaryDirectory() as root:
            model.predict(self.request(root, [1, 2, 3, 9], [3, 7], steps=[3, 1]))
        self.assertEqual(model.model.calls, [("update_obs_batch", [(3, 1)]), ("update_obs_batch", [(3, 2)]),
                                             ("update_obs_batch", [(3, 3)]), ("update_obs_batch", [(7, 9)]),
                                             ("get_action_batch", [3, 7])])

    def test_a_single_environment_package_is_stepped_with_update_obs_and_get_action(self):
        model = self.model(batch=False, every_step=True)
        with tempfile.TemporaryDirectory() as root:
            result = model.predict(self.request(root, [4, 5], [0], steps=[2]))
            with self.assertRaisesRegex(ValueError, "one environment per call"):
                model.predict(self.request(root, [4, 5], [0, 1], steps=[1, 1]))
        self.assertEqual(model.model.calls[:3], [("update_obs", 0, 4), ("update_obs", 0, 5), ("get_action",)])
        self.assertEqual(len(result.outputs["joint_actions"].data), 1)

    def test_without_steps_a_batch_package_gets_one_update_as_before(self):
        model = self.model(batch=True, every_step=False)
        with tempfile.TemporaryDirectory() as root:
            model.predict(self.request(root, [1, 2], [3, 7]))
        self.assertEqual(model.model.calls, [("update_obs_batch", [(3, 1), (7, 2)]), ("get_action_batch", [3, 7])])

"""RoboTwin 2.0 as OpenWAM's client evaluates it (benchmarks/robotwin/eval_policy_wrapper.py of
OpenWAM, patched), with its policy adapter asking the lane's model.

The adapter keeps what the official one (``openwam2robotwin_interface``) does on the
environment's side: the per-task step limits, the benchmark RNG domain around environment calls
and the selection of RoboTwin's native controller. It sends what RoboTwin observes and executes the joint or end-effector action the
policy answers; prompt templates and state layouts are the model's. The policy is reset at every
episode boundary and when the instruction changes, as the official adapter resets its server;
a restorable sampling stream continues across episodes, as with one policy server per task.
The result records the provenance of the policy's last answer.
"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import NamedTuple

from worldaakit.protocols import ROBOT_ROBOTWIN_EEF, ROBOT_ROBOTWIN_JOINT, Protocol


class ControlRoute(NamedTuple):
    protocol: Protocol
    controller: str


ROUTES = {
    "joint_action": ControlRoute(ROBOT_ROBOTWIN_JOINT, "qpos"),
    "eef_action": ControlRoute(ROBOT_ROBOTWIN_EEF, "ee"),
}
ENDPOSE = ("left_endpose", "right_endpose", "left_gripper", "right_gripper")


def action_port(ports):
    matched = ROUTES.keys() & ports
    if len(matched) != 1:
        raise ValueError(f"robotwin2: the policy must answer exactly one of {', '.join(ROUTES)}")
    return matched.pop()


def channel_policy(native, channel):
    """Replace the policy hooks of ``native`` (the official adapter module) with ``channel``."""
    import numpy as np

    from worldaakit.harness.recovery import keeps_sampling_state

    action = action_port(channel.ports)
    controller = ROUTES[action].controller
    restorable = keeps_sampling_state(channel.endpoint["constraints"].get("policy_rng"))

    class Policy:
        def __init__(self):
            self.instruction, self.episode = "", -1

        def reset(self, instruction=""):
            if not instruction:
                self.episode += 1
            self.instruction = instruction
            state = channel.sampling_state() if restorable else None
            channel.reset(f"episode-{self.episode}")
            if state is not None:
                channel.sampling_state(state)

        def step(self, instruction, observation):
            if instruction and instruction != self.instruction:
                self.reset(instruction)
            cameras = observation["observation"]
            answer = channel.invoke({
                "head_image": cameras["head_camera"]["rgb"], "left_wrist_image": cameras["left_camera"]["rgb"],
                "right_wrist_image": cameras["right_camera"]["rgb"],
                "joint_state": observation["joint_action"]["vector"],
                "endpose": {key: observation["endpose"][key] for key in ENDPOSE}, "prompt": instruction})[action]
            return np.asarray(answer, dtype=np.float32)

    def step(task_env, model, observation):
        native._apply_step_lim_override(task_env)
        command = model.step(str(task_env.get_instruction()), observation)
        domain = native._BENCHMARK_RNG_DOMAIN
        with nullcontext() if domain is None else domain.activate():
            task_env.take_action(command, action_type=controller)

    policy = Policy()
    native.get_model = lambda usr_args: policy
    native.reset_model = lambda model: model.reset()
    native.eval = step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--result-file", required=True)
    ours, argv = parser.parse_known_args()
    import eval_policy_wrapper
    import openwam2robotwin_interface

    from worldaakit.api.channel import connect

    with connect(ours.policy) as channel:
        channel_policy(openwam2robotwin_interface, channel)
        code = eval_policy_wrapper.main([*argv, "--result-file", ours.result_file])
        result = Path(ours.result_file)
        result.write_text(json.dumps({**json.loads(result.read_text()), "policy": channel.provenance}, indent=2))
    raise SystemExit(code)


if __name__ == "__main__":
    main()

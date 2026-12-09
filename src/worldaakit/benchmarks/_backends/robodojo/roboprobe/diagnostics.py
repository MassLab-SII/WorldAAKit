"""Scripted, no-LLM tracking diagnostics around an unchanged reference policy."""

import json
from pathlib import Path
import numpy as np


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def append(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(plain(value), allow_nan=False) + "\n")


class ScriptedTools:
    def __init__(self, config, output):
        self.model = config.get("served_model", "scripted")
        self.plan = json.loads(Path(config["diagnostic_programs"]).read_text())
        self.calls = 0
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)

    def complete(self, messages, tools):
        if self.calls >= len(self.plan):
            raise RuntimeError("scripted native sequence exhausted")
        item = self.plan[self.calls]
        self.calls += 1
        append(
            self.output / "scripted-calls.jsonl",
            {"call": self.calls, "tool": item, "uses_llm": False},
        )
        return {
            "id": f"scripted-{self.calls}",
            "model": self.model,
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"scripted-{self.calls}",
                                "type": "function",
                                "function": {
                                    "name": item["name"],
                                    "arguments": json.dumps(item["arguments"]),
                                },
                            }
                        ],
                    },
                }
            ],
        }

    def provider_status(self):
        return {
            "provider": "scripted_native_diagnostic",
            "requests": 0,
            "scripted_actions": self.calls,
            "uses_llm": False,
        }


def instrument(task_env, planner, output):
    """Read-only recording at existing action and observation boundaries."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    take = task_env.take_action
    get = task_env.get_obs
    last = {}

    def take_action(action):
        before = {}
        for robot in task_env.robot_manager.robot_list:
            if robot.type == "target":
                before[robot.arm_name] = task_env.robot_manager.get_joint(
                    robot, env_idx_list=[0]
                )[0]
        value = take(action)
        last.clear()
        last.update(
            {
                "action": plain(action),
                "before_joints": plain(before),
                "env_step": int(task_env.take_action_cnt[0]),
            }
        )
        return value

    def get_obs(*args, **kwargs):
        obs = get(*args, **kwargs)
        if last:
            articulations = {}
            for robot, key in zip(
                task_env.robot_manager.robot_list, task_env.robot_manager.robot_key
            ):
                if robot.type != "target":
                    continue
                values = {
                    "joint_names": key.joint_names,
                    "arm_indices": robot.arm_joint_indices,
                }
                for field in (
                    "joint_pos",
                    "joint_vel",
                    "joint_pos_target",
                    "applied_torque",
                    "computed_torque",
                    "joint_pos_limits",
                ):
                    try:
                        values[field] = plain(getattr(key.data, field)[0])
                    except AttributeError:
                        values[field] = None
                articulations[robot.arm_name] = values
            append(
                output / "tracking.jsonl",
                {**last, "measured": obs["state"], "articulations": articulations},
            )
            last.clear()
        return obs

    def plan(*, arm, target_pose):
        value = planner(arm=arm, target_pose=target_pose)
        append(
            output / "plans.jsonl",
            {"arm": arm, "target_pose": target_pose, "plan": value},
        )
        return value

    task_env.take_action = take_action
    task_env.get_obs = get_obs
    return plan

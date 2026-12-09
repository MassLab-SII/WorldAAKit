"""Execute one measured-feedback command at a time in the native CALVIN scene."""

import numpy as np
from PIL import Image, ImageDraw

from . import servo
from .native import emit


def reset_seed(value):
    """Historical controller's FNV-1 over the UTF-8 initial-condition values."""
    result = 0x811C9DC5
    for byte in value.encode("utf-8"):
        result = ((result * 0x01000193) & 0xFFFFFFFF) ^ byte
    return result


def views(obs, calibration):
    static = Image.fromarray(obs["rgb_obs"]["rgb_static"])
    grid = static.resize((600, 600))
    draw = ImageDraw.Draw(grid)
    for v in range(0, 200, 20):
        draw.line((v * 3, 0, v * 3, 600), fill=(110, 110, 110))
        draw.line((0, v * 3, 600, v * 3), fill=(110, 110, 110))
        draw.text(
            (v * 3 + 2, 2), str(v), fill="yellow", stroke_width=1, stroke_fill="black"
        )
        draw.text(
            (2, v * 3 + 2), str(v), fill="yellow", stroke_width=1, stroke_fill="black"
        )
    uv = next(c["measured_tcp_pixel_uv"] for c in calibration if c["name"] == "static")
    if uv is not None:
        x, y = [v * 3 for v in uv]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="cyan", width=2)
        draw.text((x + 6, y), "TCP", fill="cyan")
    return {
        "grid": np.asarray(grid),
        "image": np.asarray(static.resize((600, 600), Image.Resampling.NEAREST)),
        "wrist_image": np.asarray(
            Image.fromarray(obs["rgb_obs"]["rgb_gripper"]).resize(
                (336, 336), Image.Resampling.NEAREST
            )
        ),
    }


def rollout(
    env,
    policy,
    oracle,
    task,
    annotations,
    debug,
    eval_dir,
    subtask_i,
    sequence_i,
    ep_len,
):
    policy.reset()
    obs = env.get_obs()
    initial = env.get_info()
    record = policy.subtasks[-1]
    record["instruction"] = annotations[task][0]
    calls, memory, history, feedback = 0, "", [], None

    def step(action):
        policy.turn += 1
        new_obs, _, _, info = env._call(
            "step", {"absolute_action": action}, action, applied=True
        )
        return new_obs, bool(oracle.get_task_info_for_set(initial, info, {task}))

    while record["steps"] < ep_len and not record["success"]:
        remaining = ep_len - record["steps"]
        if calls >= 60:
            obs, feedback = servo.execute(
                {"command": "hold", "hold_steps": min(30, remaining)},
                None,
                env,
                obs,
                remaining,
                step,
            )
            continue
        state = servo.context(env, obs, feedback, history, memory, remaining, calls)
        inputs = {
            "observation": state,
            "prompt": record["instruction"],
            **views(obs, state["camera_calibration"]),
        }
        emit(policy.trace, "calvin.policy.input", inputs, **policy.ids())
        reply = policy.channel.invoke(inputs, turn=policy.turn)
        emit(policy.trace, "calvin.policy.output", reply, **policy.ids())
        emit(
            policy.trace,
            "calvin.policy.provenance",
            policy.channel.provenance,
            **policy.ids(),
        )
        calls += 1
        try:
            command, target = servo.parse(reply["command"], env, obs)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            obs, _ = servo.execute(
                {"command": "hold", "hold_steps": 1}, None, env, obs, remaining, step
            )
            feedback = {
                "status": "rejected_invalid_command",
                "reason": str(exc),
                "native_steps": 1,
                "measured_robot": servo.state(obs),
            }
            history.append({"call": calls - 1, "feedback": feedback})
            continue
        memory = command["memory"]
        obs, feedback = servo.execute(command, target, env, obs, remaining, step)
        history.append({"call": calls - 1, "command": command, "feedback": feedback})
    return record["success"]

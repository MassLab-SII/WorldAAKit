"""CALVIN RGB/proprioception feedback adapter. No scene state or task oracle access."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from worldaakit.protocols.calvin_feedback import SCHEMA


def matrices(camera):
    v = getattr(camera, "viewMatrix", None)
    p = getattr(camera, "projectionMatrix", None)
    if v is None:
        v = camera.view_matrix
    if p is None:
        p = camera.projection_matrix
    return np.asarray(p).reshape(4, 4, order="F") @ np.asarray(v).reshape(
        4, 4, order="F"
    )


def project(camera, xyz):
    clip = matrices(camera) @ np.r_[xyz, 1.0]
    if clip[3] <= 0:
        return None
    ndc = clip[:3] / clip[3]
    return [(ndc[0] + 1) * camera.width / 2, (1 - ndc[1]) * camera.height / 2]


def pixel_plane(camera, uv, z):
    if not (0 <= uv[0] < camera.width and 0 <= uv[1] < camera.height):
        raise ValueError("Pixel outside original image")
    inv = np.linalg.inv(matrices(camera))
    points = []
    for depth in [-1.0, 1.0]:
        q = inv @ np.array(
            [2 * uv[0] / camera.width - 1, 1 - 2 * uv[1] / camera.height, depth, 1.0]
        )
        points.append(q[:3] / q[3])
    start, end = points
    if abs(end[2] - start[2]) < 1e-8:
        raise ValueError("Ray parallel to requested plane")
    scale = (z - start[2]) / (end[2] - start[2])
    if not 0 <= scale <= 1:
        raise ValueError("Plane behind camera or outside clipping range")
    return start + scale * (end - start)


def state(obs):
    a = np.asarray(obs["robot_obs"], dtype=float)
    return {
        "tcp_world_m": a[:3].tolist(),
        "tcp_rpy_rad": a[3:6].tolist(),
        "gripper_width_m": float(a[6]),
        "joint_angles_rad": a[7:14].tolist(),
        "last_gripper_command": int(a[14]),
    }


def context(env, obs, feedback, history, memory, remaining, calls):
    s = state(obs)
    rotation = Rotation.from_euler("xyz", s["tcp_rpy_rad"]).as_matrix()
    anchors = [
        [0.0, -0.1, 0.46],
        [0.1, -0.1, 0.46],
        [0.0, 0.0, 0.46],
        [0.0, -0.1, 0.56],
    ]
    return {
        "measured_robot": s,
        "tcp_axes_world_columns": rotation.tolist(),
        "camera_calibration": [
            {
                "name": c.name,
                "original_size_wh": [c.width, c.height],
                "measured_tcp_pixel_uv": project(c, s["tcp_world_m"]),
                "reference_points_not_objects": [
                    {"xyz_m": p, "pixel_uv": project(c, p)} for p in anchors
                ],
            }
            for c in env.cameras
        ],
        "execution_feedback": feedback,
        "recent_history": history[-6:],
        "memory": memory,
        "remaining_native_steps": remaining,
        "remaining_model_calls": 60 - calls,
    }


def vector(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Invalid finite vector")
    return a


def normalize_answer(answer):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON field")
            obj[key] = value
        return obj

    cmd = json.loads(answer, object_pairs_hook=unique)
    if type(cmd) is not dict:
        raise ValueError("Command must be a JSON object")
    notes = []
    if "action" in cmd and "command" not in cmd:
        cmd["command"] = cmd.pop("action")
        notes.append("action_alias_to_command")
    if "memory" not in cmd:
        cmd["memory"] = ""
        notes.append("missing_non_action_memory_to_empty")
    return cmd, notes


def parse(answer, env, obs):
    cmd, _ = normalize_answer(answer)
    if set(cmd) != set(SCHEMA["required"]):
        raise ValueError("Command fields mismatch")
    if cmd["command"] not in ["move", "hold"]:
        raise ValueError("Unknown command; only benchmark terminates")
    if type(cmd["memory"]) is not str or len(cmd["memory"]) > 4000:
        raise ValueError("Invalid memory")
    if cmd["gripper"] is not None and (
        type(cmd["gripper"]) is not int or cmd["gripper"] not in [-1, 1]
    ):
        raise ValueError("Invalid gripper")
    if type(cmd["hold_steps"]) is not int:
        raise ValueError("Invalid hold steps")
    if cmd["command"] != "move":
        if any(
            cmd[k] is not None
            for k in [
                "target_xyz_m",
                "target_static_pixel_uv",
                "target_z_m",
                "target_rpy_rad",
                "world_rotation_vector_rad",
                "gripper",
            ]
        ):
            raise ValueError("Non-move command contains motion fields")
        if cmd["command"] == "hold" and not 1 <= cmd["hold_steps"] <= 30:
            raise ValueError("Invalid hold")
        return cmd, None
    if cmd["hold_steps"] != 0:
        raise ValueError("Move has hold steps")
    s = state(obs)
    actual = np.array(s["tcp_world_m"])
    xyz = actual.copy()
    if cmd["target_static_pixel_uv"] is not None:
        if cmd["target_xyz_m"] is not None or type(cmd["target_z_m"]) not in [
            float,
            int,
        ]:
            raise ValueError("Pixel target needs only a finite Z")
        if not np.isfinite(cmd["target_z_m"]):
            raise ValueError("Nonfinite plane")
        xyz = pixel_plane(
            next(c for c in env.cameras if c.name == "static"),
            vector(cmd["target_static_pixel_uv"], 2),
            cmd["target_z_m"],
        )
    elif cmd["target_z_m"] is not None:
        raise ValueError("Z without pixel")
    elif cmd["target_xyz_m"] is not None:
        xyz = vector(cmd["target_xyz_m"], 3)
    if np.linalg.norm(xyz - actual) > 0.20 + 1e-9:
        raise ValueError("Translation exceeds 0.20 m")
    before = Rotation.from_euler("xyz", s["tcp_rpy_rad"])
    target = before
    if cmd["target_rpy_rad"] is not None:
        if cmd["world_rotation_vector_rad"] is not None:
            raise ValueError("Conflicting rotations")
        target = Rotation.from_euler("xyz", vector(cmd["target_rpy_rad"], 3))
    elif cmd["world_rotation_vector_rad"] is not None:
        delta = vector(cmd["world_rotation_vector_rad"], 3)
        if np.linalg.norm(delta) > 1.6 + 1e-9:
            raise ValueError("Rotation exceeds 1.6 rad")
        target = Rotation.from_rotvec(delta) * before
    if (target * before.inv()).magnitude() > 1.6 + 1e-9:
        raise ValueError("Rotation exceeds 1.6 rad")
    return cmd, {
        "xyz": xyz.tolist(),
        "quaternion_xyzw": target.as_quat().tolist(),
        "gripper": s["last_gripper_command"]
        if cmd["gripper"] is None
        else cmd["gripper"],
    }


def error(obs, target):
    s = state(obs)
    return (
        float(np.linalg.norm(np.array(target["xyz"]) - s["tcp_world_m"])),
        float(
            (
                Rotation.from_quat(target["quaternion_xyzw"])
                * Rotation.from_euler("xyz", s["tcp_rpy_rad"]).inv()
            ).magnitude()
        ),
    )


def servo_action(obs, target, gripper):
    s = state(obs)
    current = np.array(s["tcp_world_m"])
    d = np.array(target["xyz"]) - current
    xyz = current + d * min(1.0, 0.02 / max(np.linalg.norm(d), 1e-12))
    r = Rotation.from_euler("xyz", s["tcp_rpy_rad"])
    delta = (Rotation.from_quat(target["quaternion_xyzw"]) * r.inv()).as_rotvec()
    q = (
        Rotation.from_rotvec(delta * min(1.0, 0.05 / max(np.linalg.norm(delta), 1e-12)))
        * r
    ).as_quat()
    return (xyz.tolist(), q.tolist(), int(gripper))


def execute(cmd, target, env, obs, remaining, step):
    """step is the only env.step owner and counts/evidences every native transition."""
    before = state(obs)
    used = 0
    status = "accepted"
    reached = False
    settled = False
    if cmd["command"] == "hold":
        r = Rotation.from_euler("xyz", before["tcp_rpy_rad"])
        target = {
            "xyz": before["tcp_world_m"],
            "quaternion_xyzw": r.as_quat().tolist(),
            "gripper": before["last_gripper_command"],
        }
        for _ in range(min(remaining, cmd["hold_steps"])):
            obs, done = step(servo_action(obs, target, target["gripper"]))
            used += 1
            if done:
                break
        reached = True
    else:
        progress = []
        stable = 0
        for _ in range(min(48, remaining)):
            obs, done = step(servo_action(obs, target, before["last_gripper_command"]))
            used += 1
            pe, re = error(obs, target)
            progress.append((pe, re))
            stable = stable + 1 if pe < 0.004 and re < 0.06 else 0
            if stable >= 3:
                reached = True
            if done or reached:
                break
            if (
                len(progress) >= 12
                and progress[-12][0] - pe < 0.0005
                and progress[-12][1] - re < 0.005
            ):
                status = "servo_stalled"
                break
        if not reached and status == "accepted":
            status = "servo_timeout"
        widths = []
        if reached and cmd["gripper"] is not None and not done:
            for _ in range(min(20, remaining - used)):
                obs, done = step(servo_action(obs, target, target["gripper"]))
                used += 1
                widths.append(state(obs)["gripper_width_m"])
                settled = (
                    len(widths) >= 10 and max(widths[-6:]) - min(widths[-6:]) < 0.0003
                )
                if done or settled:
                    break
    after = state(obs)
    pe, re = error(obs, target)
    return obs, {
        "status": status,
        "native_steps": used,
        "pose_reached": reached,
        "position_error_m": pe,
        "orientation_error_rad": re,
        "gripper_settled": settled,
        "grasp_verified": False,
        "requested_target": target,
        "before": before,
        "after": after,
        "actual_displacement_m": (
            np.array(after["tcp_world_m"]) - before["tcp_world_m"]
        ).tolist(),
    }

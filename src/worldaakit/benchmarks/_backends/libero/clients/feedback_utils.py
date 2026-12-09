"""Measured Panda state, native LIBERO OSC action conversion, and measured command outcomes."""

import numpy as np
from worldaakit.harness.geometry import (
    arm_state, matrix_to_rot6, quat_matrix, rot6_to_matrix, matrix_quat, vector,
)


def robot_state(obs):
    q = np.asarray(obs["robot0_gripper_qpos"]).reshape(2)
    return {
        "arm": {
            "position": np.asarray(obs["robot0_eef_pos"]).tolist(),
            "rotation6d": matrix_to_rot6(quat_matrix(obs["robot0_eef_quat"])),
            "gripper": float(np.clip((q[0] - q[1]) / 0.08, 0, 1)),
        }
    }


def pose_action(target, obs, scales):
    current = robot_state(obs)["arm"]
    target = target["arm"]
    delta = np.asarray(target["position"]) - np.asarray(current["position"])
    rotation = (
        rot6_to_matrix(target["rotation6d"]) @ quat_matrix(obs["robot0_eef_quat"]).T
    )
    q = matrix_quat(rotation)
    norm = np.linalg.norm(q[:3])
    rv = np.zeros(3) if norm < 1e-8 else q[:3] * (2 * np.arctan2(norm, q[3]) / norm)
    opening_error = current["gripper"] - target["gripper"]
    grip = (
        0.0 if abs(opening_error) < 0.02 else float(np.clip(opening_error * 10, -1, 1))
    )
    return np.r_[np.clip(np.r_[delta, rv] / scales, -1, 1), grip]


def pose_report(before, after, command, *, planner_status, steps, settle=None,
                position_tolerance_m=0.015, rotation_tolerance_rad=float(np.deg2rad(8)),
                gripper_tolerance=0.08):
    """Measured outcomes only; never infer task success or object grasp."""
    before, after = arm_state(before), arm_state(after)
    report = {
        "command_id": command["command_id"],
        "kind": command["kind"],
        "planner_status": planner_status,
        "native_steps": int(steps),
        "arms": {},
        "gripper_settle": settle or {},
    }
    if command.get("validation_error"):
        report.update(
            planner_status="validation_rejected",
            validation_error=command["validation_error"],
            requested_program=command.get("requested_program"),
            fallback="one_native_hold",
        )
    for arm, target in command.get("targets", {}).items():
        actual, prior = after[arm], before[arm]
        r = (
            rot6_to_matrix(target["rotation6d"])
            @ rot6_to_matrix(actual["rotation6d"]).T
        )
        angle = float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
        error = float(
            np.linalg.norm(vector(target["position"]) - vector(actual["position"]))
        )
        moved = float(
            np.linalg.norm(vector(actual["position"]) - vector(prior["position"]))
        )
        actual_rotation = (
            rot6_to_matrix(actual["rotation6d"]) @ rot6_to_matrix(prior["rotation6d"]).T
        )
        turned = float(np.arccos(np.clip((np.trace(actual_rotation) - 1) / 2, -1, 1)))
        requested_pose = target.get("pose_requested", False)
        requested_gripper = target.get("gripper_requested", False)
        gripper_error = abs(float(target["gripper"]) - float(actual["gripper"]))
        gripper_moved = abs(float(prior["gripper"]) - float(actual["gripper"]))
        pose_reached = error <= position_tolerance_m and angle <= rotation_tolerance_rad
        gripper_reached = gripper_error <= gripper_tolerance
        reached = (planner_status == "accepted" and (not requested_pose or pose_reached)
                   and (not requested_gripper or gripper_reached))
        grip_settled_off_target = (requested_gripper and not gripper_reached
                                   and report["gripper_settle"].get(arm, {}).get("status") == "settled")
        report["arms"][arm] = {
            "pose_requested": bool(requested_pose),
            "gripper_requested": bool(requested_gripper),
            "pose_reached": bool(pose_reached) if requested_pose else None,
            "gripper_reached": bool(gripper_reached) if requested_gripper else None,
            "position_error_m": error,
            "position_error_vector_m": (vector(target["position"]) - vector(actual["position"])).tolist(),
            "orientation_error_rad": angle,
            "gripper_error": gripper_error if requested_gripper else None,
            "gripper_moved": gripper_moved,
            "moved_m": moved,
            "turned_rad": turned,
            "measured_position": actual["position"],
            "measured_gripper": actual["gripper"],
            "target_reached": bool(reached),
            "motion_outcome": "reached"
            if reached
            else "gripper_settled_off_target"
            if grip_settled_off_target
            else "not_moved"
            if moved < 0.005 and turned < np.deg2rad(2) and gripper_moved < 0.002
            else "partial_motion",
        }
    return report

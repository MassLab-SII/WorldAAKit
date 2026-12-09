"""Rigid-body geometry shared by harness clients and controllers (numpy only).

Rotations as 6D (first two matrix columns), roll-pitch-yaw and xyzw quaternions; flange and
tool-center-point poses; joint paths sampled within per-step limits.
"""
import math

import numpy as np


def rot6_to_matrix(value):
    a, b = np.asarray(value, dtype=float).reshape(2, 3)
    if np.linalg.norm(a) < 1e-8:
        raise ValueError("degenerate first rotation axis")
    a = a / np.linalg.norm(a)
    b = b - a * np.dot(a, b)
    if np.linalg.norm(b) < 1e-8:
        raise ValueError("degenerate second rotation axis")
    b = b / np.linalg.norm(b)
    return np.stack((a, b, np.cross(a, b)), axis=1)


def matrix_to_rot6(matrix):
    return np.concatenate((matrix[:, 0], matrix[:, 1])).tolist()


def rpy_matrix(value):
    r, p, y = vector(value)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def matrix_rpy(m):
    p = math.asin(float(np.clip(-m[2, 0], -1, 1)))
    if abs(math.cos(p)) > 1e-7:
        r, y = math.atan2(m[2, 1], m[2, 2]), math.atan2(m[1, 0], m[0, 0])
    else:
        r, y = math.atan2(-m[1, 2], m[1, 1]), 0
    return [r, p, y]


def quat_matrix(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("invalid xyzw quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quat(m):
    # Symmetric eigenproblem avoids loss of precision near a pi rotation.
    q = (
        np.array(
            [
                [
                    m[0, 0] - m[1, 1] - m[2, 2],
                    m[1, 0] + m[0, 1],
                    m[2, 0] + m[0, 2],
                    m[2, 1] - m[1, 2],
                ],
                [
                    m[1, 0] + m[0, 1],
                    m[1, 1] - m[0, 0] - m[2, 2],
                    m[2, 1] + m[1, 2],
                    m[0, 2] - m[2, 0],
                ],
                [
                    m[2, 0] + m[0, 2],
                    m[2, 1] + m[1, 2],
                    m[2, 2] - m[0, 0] - m[1, 1],
                    m[1, 0] - m[0, 1],
                ],
                [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)],
            ]
        )
        / 3
    )
    _, v = np.linalg.eigh(q)
    result = v[:, -1]
    return result if result[3] >= 0 else -result


def scalar(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("expected three literal numbers")
    return np.array([scalar(v) for v in value])


def flange_to_tcp(pose, offset):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("expected finite xyz+wxyz flange pose")
    rotation = quat_matrix(pose[[4, 5, 6, 3]])
    return {
        "position": (pose[:3] + rotation[:, 0] * offset).tolist(),
        "rotation6d": matrix_to_rot6(rotation),
    }


def tcp_to_flange(target, offset):
    rotation = rot6_to_matrix(target["rotation6d"])
    q = matrix_quat(rotation)
    return np.r_[vector(target["position"]) - rotation[:, 0] * offset, q[3], q[:3]]


def bounded_joint_path(path, current, *, limit=0.05, max_steps=250):
    """Sample the planned polyline without exceeding any joint's step limit.

    Arc length uses max normalized joint travel on each segment; unlike average
    total travel or uniform source-index sampling it also bounds local jumps.
    """
    current = np.asarray(current, dtype=float)
    path = np.asarray(path, dtype=float)
    if (
        current.ndim != 1
        or path.ndim != 2
        or path.shape[1] != len(current)
        or not len(path)
    ):
        raise ValueError("native planner returned an invalid joint path")
    if not np.isfinite(path).all() or not np.isfinite(current).all():
        raise ValueError("non-finite planner output")
    limits = np.broadcast_to(np.asarray(limit, dtype=float), current.shape)
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError("invalid joint step limits")
    path = np.vstack([current, path])
    distance = np.max(np.abs(np.diff(path, axis=0)) / limits, axis=1)
    keep = np.r_[True, distance > 1e-10]
    path = path[keep]
    if len(path) == 1:
        return path.copy()
    distance = np.max(np.abs(np.diff(path, axis=0)) / limits, axis=1)
    arc = np.r_[0, np.cumsum(distance)]
    steps = max(1, int(np.ceil(arc[-1])))
    if steps > max_steps:
        raise ValueError("planned motion exceeds bounded execution duration")
    ticks = np.linspace(0, arc[-1], steps + 1)[1:]
    result = np.stack(
        [np.interp(ticks, arc, path[:, j]) for j in range(path.shape[1])], axis=1
    )
    if np.any(np.abs(np.diff(np.vstack([current, result]), axis=0)) > limits + 1e-7):
        raise ValueError("sampled joint path violates step limits")
    return result


def arm_state(state, arms=("arm", "left", "right")):
    """A measured end-effector state ``{arm: {position, rotation6d, gripper}}``, validated and
    normalized: float positions within 5 m, an orthonormal 6D rotation, the gripper in [0, 1]."""
    if not state or set(state) - set(arms):
        raise ValueError("invalid arm names")
    out = {}
    for arm, value in state.items():
        xyz = vector(value["position"])
        matrix = rot6_to_matrix(value["rotation6d"])
        gripper = scalar(value["gripper"])
        if np.max(np.abs(xyz)) > 5 or not -0.01 <= gripper <= 1.01:
            raise ValueError("invalid native proprioception")
        out[arm] = {
            "position": xyz.tolist(),
            "rotation6d": matrix_to_rot6(matrix),
            "gripper": min(1.0, max(0.0, gripper)),
        }
    return out

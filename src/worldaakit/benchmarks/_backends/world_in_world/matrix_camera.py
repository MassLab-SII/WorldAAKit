"""Benchmark-owned Matrix 3.5 camera geometry.

Ported from the Matrix 3.5 AR and IGNav/A-EQA camera runners. This module never imports a model.
Habitat uses right/up/back camera axes; Matrix uses right/down/forward.
"""

from __future__ import annotations

import copy

NATIVE_POSES = 85
SOLVER_FRAMES = 14
HABITAT_TO_MATRIX_DIAGONAL = (1.0, -1.0, -1.0)


def quaternion_rotation(wxyz):
    import numpy as np

    q = np.asarray(wxyz, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError("rotation must be a finite nonzero [w,x,y,z] quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def habitat_sensor_c2w(position, rotation_wxyz):
    import numpy as np

    position = np.asarray(position, dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("sensor position must be finite XYZ meters")
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = quaternion_rotation(rotation_wxyz) @ np.diag(HABITAT_TO_MATRIX_DIAGONAL)
    pose[:3, 3] = position
    return pose


def solver_sample_indices(native_count=NATIVE_POSES, solver_count=SOLVER_FRAMES):
    import numpy as np

    if native_count < solver_count or solver_count < 2:
        raise ValueError("invalid Matrix frame counts")
    return np.rint(np.linspace(0, native_count - 1, solver_count)).astype(np.int64)


def interpolate_action_poses(action_poses, native_count=NATIVE_POSES):
    """Interpolate 14 Habitat action endpoints to the historical 85 camera poses."""
    import numpy as np

    poses = np.asarray(action_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError("expected finite (N,4,4) camera-to-world poses")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1]):
        raise ValueError("invalid homogeneous pose row")
    relative = np.linalg.inv(poses[0]) @ poses
    indices = solver_sample_indices(native_count, len(poses))
    dense = np.repeat(np.eye(4, dtype=np.float64)[None], native_count, axis=0)
    # Each Habitat step is at most a small turn. Rodrigues interpolation is the
    # same geodesic as the historical SciPy Slerp, without a new CPU dependency.
    for segment, (start, end) in enumerate(zip(indices[:-1], indices[1:])):
        first, last = relative[segment, :3, :3], relative[segment + 1, :3, :3]
        delta = first.T @ last
        angle = np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))
        if angle < 1e-10:
            axis_cross = np.zeros((3, 3))
        else:
            axis_cross = (delta - delta.T) / (2 * np.sin(angle))
        for frame in range(int(start), int(end) + 1):
            theta = angle * (frame - start) / (end - start)
            dense[frame, :3, :3] = first @ (
                np.eye(3) + np.sin(theta) * axis_cross
                + (1 - np.cos(theta)) * (axis_cross @ axis_cross)
            )
    for axis in range(3):
        dense[:, axis, 3] = np.interp(np.arange(native_count), indices, relative[:, axis, 3])
    dense = dense.astype(np.float32)
    if not np.allclose(dense[indices], relative, atol=1e-5):
        raise ValueError("Matrix interpolation moved an action endpoint")
    return dense, indices


def habitat_intrinsics(width, height, hfov_degrees):
    import numpy as np

    if min(width, height) <= 0 or not 0 < hfov_degrees < 180:
        raise ValueError("invalid Habitat RGB calibration")
    fx = width / (2 * np.tan(np.deg2rad(hfov_degrees) / 2))
    return np.array([fx, fx, width / 2, height / 2], dtype=np.float32)


def candidate_actions(origin_action_ids, remaining_action_ids, *, task):
    """Preserve the historical AR/IGNav forward pad and A-EQA stop pad."""
    if task not in ("ar", "ignav", "aeqa"):
        raise ValueError(f"Matrix has no historical {task!r} candidate protocol")
    origin = [int(value) for value in origin_action_ids]
    remaining = [int(value) for value in remaining_action_ids]
    if task in ("ignav", "aeqa"):
        origin = origin[:origin.index(4)] if 4 in origin else origin
        remaining = remaining[:remaining.index(4)] if 4 in remaining else remaining
    if remaining and (len(remaining) > len(origin) or origin[-len(remaining):] != remaining):
        raise ValueError("remaining actions are not an origin suffix")
    if len(remaining) > SOLVER_FRAMES - 1:
        raise ValueError("candidate exceeds Matrix 14-frame control horizon")
    initial = origin[:-len(remaining)] if remaining else origin
    return initial, remaining + [4 if task == "aeqa" else 1] * (SOLVER_FRAMES - 1 - len(remaining))


def candidate_camera(sim, origin_action_ids, remaining_action_ids, *, anchor_image,
                     hfov_degrees, task):
    """Replay the candidate in Habitat, then restore the agent before solver execution."""
    import numpy as np

    initial, future = candidate_actions(origin_action_ids, remaining_action_ids, task=task)
    agent = sim.get_agent(0)
    saved = copy.deepcopy(agent.get_state())

    def sensor_pose():
        sensors = agent.get_state().sensor_states
        key = next((name for name in ("rgb_sensor", "rgb_front") if name in sensors), None)
        if key is None:
            raise KeyError("Matrix needs a front Habitat RGB sensor")
        state = sensors[key]
        return habitat_sensor_c2w(state.position, state.rotation.components)

    mapping = {1: "move_forward", 2: "turn_left", 3: "turn_right"}
    try:
        for action in initial:
            sim.step(mapping[action])
        endpoints = [sensor_pose()]
        for action in future:
            if action != 4:
                sim.step(mapping[action])
            endpoints.append(sensor_pose())
    finally:
        agent.set_state(saved, reset_sensors=False)
    camera, indices = interpolate_action_poses(endpoints)
    anchor = np.asarray(anchor_image)
    if anchor.ndim != 3 or anchor.shape[2] != 3 or anchor.dtype != np.uint8:
        raise ValueError("Matrix anchor must be uint8 RGB")
    height, width = anchor.shape[:2]
    intrinsics = np.repeat(habitat_intrinsics(width, height, hfov_degrees)[None],
                           NATIVE_POSES, axis=0)
    trace = {"initial_action_ids": initial, "future_action_ids": future,
             "solver_sample_indices": indices.tolist(),
             "coordinate_convention": "relative c2w; Matrix +X right,+Y down,+Z forward",
             "anchor_habitat_sensor_c2w": endpoints[0].tolist(),
             "action_endpoint_c2w": np.asarray(endpoints).tolist()}
    return camera, intrinsics, trace

"""Unified LIBERO chat-feedback worker: non-learned OSC pose servo driven by a CHAT model."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from worldaakit.api.channel import connect
from worldaakit.harness.audit import checkpoint
from worldaakit.benchmarks._backends.libero import unified as protocol
from worldaakit.benchmarks._backends.libero.clients.feedback_utils import pose_action, pose_report, robot_state
from worldaakit.benchmarks._backends.libero.clients.motion import GripperMonitor, PoseProgressMonitor
from worldaakit.benchmarks._backends.libero.feedback_scaffold import (
    ACTION_TYPE,
    ChatFeedbackController,
    ROBOT,
    scaffold_hash,
)

_CAMS = (("agentview", "agentview"), ("wrist", "robot0_eye_in_hand"))

SERVO_POSITION_TOLERANCE_M = 0.005
SERVO_ROTATION_TOLERANCE_RAD = float(np.deg2rad(3))


def camera_geometry(env):
    """Pinhole model of each displayed (true-view) 256x256 image."""
    from robosuite.utils import camera_utils as cu

    out = {}
    for disp, cam in _CAMS:
        K = cu.get_camera_intrinsic_matrix(env.sim, cam, 256, 256)
        E = cu.get_camera_extrinsic_matrix(env.sim, cam)
        out[disp] = {
            "K": np.round(K, 4).tolist(),
            "camera_position_m": np.round(E[:3, 3], 4).tolist(),
            "world_from_camera_rotation": np.round(E[:3, :3], 5).tolist(),
        }
    return out


def locate(env, obs, points):
    """World xyz of the visible surface at displayed pixels, from rendered metric depth."""
    from robosuite.utils import camera_utils as cu

    far = 0.99 * float(env.sim.model.stat.extent * env.sim.model.vis.map.zfar)
    results = []
    for p in points:
        cam = dict(_CAMS)[p["camera"]]
        depth = cu.get_real_depth_map(env.sim, obs[cam + "_depth"])[..., 0][::-1]
        T = cu.get_camera_transform_matrix(env.sim, cam, 256, 256)
        z = float(depth[p["v"], p["u"]])
        if not np.isfinite(z) or z >= far:
            results.append({**p, "world_xyz_m": None})
            continue
        xyz = np.linalg.inv(T) @ np.array([p["u"] * z, p["v"] * z, z, 1.0])
        results.append({**p, "world_xyz_m": [round(float(x), 4) for x in xyz[:3]]})
    return results


def images(obs):
    return {
        # True camera view (robosuite OpenCV convention, flipped vertically).
        k: obs[name][::-1]
        for k, name in (
            ("agentview", "agentview_image"),
            ("wrist", "robot0_eye_in_hand_image"),
        )
    }


def _step_env(env, action, domain=None):
    step_fn = env.step
    obs, _, done, _ = domain.call(step_fn, action) if domain is not None else step_fn(action)
    if hasattr(env, "check_success"):
        succeeded = bool(domain.call(env.check_success) if domain is not None else env.check_success())
    else:
        succeeded = bool(done)
    return obs, succeeded


def execute(env, obs, command, scales, remaining, *, domain=None):
    before = robot_state(obs)
    steps = 0
    done = False
    status = "accepted"
    settle = {}
    detail = {}
    if command["kind"] == "locate":
        return obs, 0, False, {
            "command_id": command["command_id"],
            "kind": "locate",
            "planner_status": "accepted",
            "native_steps": 0,
            "arms": {},
            "gripper_settle": {},
            "locate_results": locate(env, obs, command["points"]),
        }
    if command["kind"] == "give_up":
        if remaining > 0:
            obs, done = _step_env(env, pose_action(before, obs, scales).tolist(), domain)
            steps += 1
        status = "policy_stop"
    elif command["kind"] == "hold":
        for _ in range(min(command["steps"], remaining)):
            obs, done = _step_env(env, pose_action(before, obs, scales).tolist(), domain)
            steps += 1
            if done:
                break
    else:
        target = command["targets"]["arm"]
        pose_target = {"arm": dict(target)}
        pose_target["arm"]["gripper"] = before["arm"]["gripper"]
        reached = not target.get("pose_requested")
        stable = 0
        if target.get("pose_requested"):
            initial = pose_report(before, before, command, planner_status="accepted", steps=0)["arms"]["arm"]
            progress = PoseProgressMonitor(
                initial["position_error_m"],
                initial["orientation_error_rad"],
                hz=float(env.env.control_freq),
            )
            for _ in range(min(100, remaining)):
                obs, done = _step_env(env, pose_action(pose_target, obs, scales).tolist(), domain)
                steps += 1
                report = pose_report(
                    before,
                    robot_state(obs),
                    command,
                    planner_status="accepted",
                    steps=steps,
                    position_tolerance_m=SERVO_POSITION_TOLERANCE_M,
                    rotation_tolerance_rad=SERVO_ROTATION_TOLERANCE_RAD,
                )
                measured = report["arms"]["arm"]
                arrived = (
                    measured["position_error_m"] <= SERVO_POSITION_TOLERANCE_M
                    and measured["orientation_error_rad"] <= SERVO_ROTATION_TOLERANCE_RAD
                )
                stable = stable + 1 if arrived else 0
                if stable >= 3:
                    reached = True
                if reached or done:
                    break
                stalled = progress.update(measured["position_error_m"], measured["orientation_error_rad"])
                if stalled and not arrived:
                    status = "servo_stalled"
                    break
            detail["pose_progress"] = progress.report()
            if not reached and not done and status == "accepted":
                status = "servo_timeout"
        detail.update(
            arm_target_reached_before_gripper=bool(reached),
            servo_position_tolerance_m=SERVO_POSITION_TOLERANCE_M,
            servo_rotation_tolerance_rad=SERVO_ROTATION_TOLERANCE_RAD,
        )
        if target.get("gripper_requested") and reached and not done and steps < remaining:
            current = robot_state(obs)
            current["arm"]["gripper"] = target["gripper"]
            hz = float(env.env.control_freq)
            monitor = GripperMonitor(
                {"arm": robot_state(obs)["arm"]["gripper"]},
                {"arm": target["gripper"]},
                hz=hz,
            )
            for _ in range(min(monitor.maximum, remaining - steps)):
                obs, done = _step_env(env, pose_action(current, obs, scales).tolist(), domain)
                steps += 1
                settled = monitor.update({"arm": robot_state(obs)["arm"]["gripper"]})
                if settled or done:
                    break
            settle = monitor.report()
        if steps == 0 and remaining > 0:
            obs, done = _step_env(env, pose_action(before, obs, scales).tolist(), domain)
            steps += 1
    feedback = pose_report(
        before,
        robot_state(obs),
        command,
        planner_status=status,
        steps=steps,
        settle=settle,
        position_tolerance_m=SERVO_POSITION_TOLERANCE_M,
        rotation_tolerance_rad=SERVO_ROTATION_TOLERANCE_RAD,
    )
    feedback["execution_detail"] = detail
    return obs, steps, bool(done), feedback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    definition = request["definition"]
    scaffold_config = request["scaffold"]
    task_id = request["task"]
    episode_index = args.episode
    wait_steps = definition["num_steps_wait"]
    max_steps = definition["max_steps"]
    root_seed = definition["seed"]
    out = Path(request["output"])
    output = out / f"episode-{episode_index:03d}.json"
    attempt_prefix = out / f"episode-{episode_index:03d}-attempt-{args.attempt:02d}"
    trace_dir = attempt_prefix.with_name(attempt_prefix.name + "-traces")
    execution_log = attempt_prefix.with_suffix(".execution.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint("client_start")
    runtime = protocol.check_runtime()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[definition["suite"]]()
    task = suite.get_task(definition["task_index"])
    states = suite.get_task_init_states(definition["task_index"])
    if task.name != definition["task_name"] or not 0 <= episode_index < len(states):
        raise ValueError("official LIBERO task/state population differs")

    ep_seed = protocol.episode_seed(task_id, episode_index, root_seed=root_seed)
    domain = protocol.EnvironmentRNG(ep_seed)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    horizon = max(1000, wait_steps + max_steps + 50)
    env = domain.call(
        OffScreenRenderEnv,
        bddl_file_name=str(bddl),
        camera_heights=256,
        camera_widths=256,
        camera_depths=True,
        control_freq=20,
        horizon=horizon,
    )
    started = time.monotonic()
    steps = 0
    done = False
    feedback = None
    decisions = 0
    termination = "native_horizon"
    with connect(request["policy"]) as policy:
        if policy.model != request["identity"]["policy"]:
            raise ValueError("policy channel identity changed")
        controller_client = ChatFeedbackController(policy, trace_dir, scaffold_config)
        try:
            arm_controller = env.env.robots[0].controller
            assert (
                arm_controller.use_delta
                and np.allclose(arm_controller.input_min, -1)
                and np.allclose(arm_controller.input_max, 1)
            )
            scales = np.asarray(arm_controller.output_max, dtype=float)
            assert (
                scales.shape == (6,)
                and np.all(scales > 0)
                and np.allclose(arm_controller.output_min, -scales)
            )
            domain.call(env.seed, ep_seed)
            domain.call(env.reset)
            obs = domain.call(env.set_init_state, states[episode_index])
            for _ in range(wait_steps):
                obs, _ = _step_env(env, list(protocol.SETTINGS["settle_action"]), domain)
            while steps < max_steps:
                command = controller_client.decide(
                    str(task.language),
                    robot_state(obs),
                    images(obs),
                    feedback,
                    {
                        "remaining_native_steps": max(0, int(max_steps - steps)),
                        "camera_geometry": camera_geometry(env),
                    },
                )
                obs, used, done, feedback = execute(
                    env, obs, command, scales, max_steps - steps, domain=domain
                )
                steps += used
                decisions += 1
                with execution_log.open("a") as log:
                    log.write(json.dumps({"command": command, "feedback": feedback}, allow_nan=False) + "\n")
                print(
                    json.dumps({
                        "completed": steps,
                        "total": max_steps,
                        "phase": "feedback_native_steps",
                        "decisions": decisions,
                    }),
                    flush=True,
                )
                if done:
                    termination = "native_success"
                    break
                if command["kind"] == "give_up":
                    termination = command.get("reason", "model_give_up")
                    break
            row = {
                "episode_index": episode_index,
                "init_state_index": episode_index,
                "suite": definition["suite"],
                "task_index": definition["task_index"],
                "task_name": task.name,
                "seed": ep_seed,
                "root_seed": root_seed,
                "success": done,
                "steps": steps,
                "env_steps": steps + wait_steps,
                "decisions": decisions,
                "termination_reason": termination,
                "init_state_sha256": hashlib.sha256(np.asarray(states[episode_index]).tobytes()).hexdigest(),
            }
            provenance = policy.provenance or {
                "model": policy.model["id"],
            }
            value = {
                "status": "completed",
                "episode_records": [row],
                "policy": provenance,
                "scaffold": {
                    "controller": scaffold_config["version"],
                    "scaffold_sha256": scaffold_hash(),
                    "action_type": ACTION_TYPE,
                    "configuration": scaffold_config,
                    "robot_spec": ROBOT,
                },
                "runtime": runtime,
                "identity": request["identity"],
                "elapsed_seconds": time.monotonic() - started,
                "protocol": {
                    "seed": root_seed,
                    "environment_rng": protocol.SETTINGS["environment_rng"],
                    "num_steps_wait": wait_steps,
                    "settle_action": list(protocol.SETTINGS["settle_action"]),
                    "max_steps": max_steps,
                    "image_resolution": 256,
                    "rotate_images": False,
                    "image_orientation": "diag_true_view_vertical_flip_only",
                    "feedback_protocol": scaffold_config["feedback_protocol"],
                    "action_transform": "feedback_pose_to_native_osc_v1",
                    "motion_completion": "measured_pose_or_bounded_native_steps",
                    "success": protocol.SETTINGS["success"],
                    "osc_output_max": scales.tolist(),
                    "servo_position_tolerance_m": SERVO_POSITION_TOLERANCE_M,
                    "servo_rotation_tolerance_rad": SERVO_ROTATION_TOLERANCE_RAD,
                },
            }
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(value, indent=2))
            tmp.replace(output)
            checkpoint("episode_complete")
        finally:
            env.close()


if __name__ == "__main__":
    main()

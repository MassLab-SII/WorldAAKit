"""The unified LIBERO simulator loop, independent of policy implementations.

Actions entering this loop use the environment's native seven-dimensional OSC_POSE convention.
Hyperparameters (seed, wait_steps, max_steps) are resolved once per run and threaded through
execution, trace validation and comparison keys.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import random
import re
import sys
from pathlib import Path

from worldaakit.io import digest_file, stable_hash

# Canonical default environment semantics of unified LIBERO.
SETTINGS = {
    "seed": 0,
    "episodes": 50,
    "initial_states": "first_50_in_official_order",
    "max_steps": 600,
    "num_steps_wait": 5,
    "settle_action": [0.0] * 7,
    "control_freq": 20,
    "image_resolution": 256,
    "num_envs": 1,
    "render_backend": "egl",
    "cameras": ["agentview", "robot0_eye_in_hand"],
    "observation": "rgb_proprioception",
    "controller": "OSC_POSE",
    "environment_rng": "sha256(root_seed,suite,task,episode)_uint32",
    "budget_unit": "env.step_after_settle",
    "success": "native_check_success",
    "aggregation": "equal_task_mean_then_equal_four_suite_mean",
    "python": [3, 10],
    "packages": {"robosuite": "1.4.0", "mujoco": "2.3.7", "numpy": "1.22.4", "torch": "2.5.1"},
    "infrastructure_failure": "error",
    "automatic_task_attempts": 1,
}


ACTION_PACKAGES = {"scipy": "1.10.1"}


def effective_settings(definition=None):
    """Protocol settings reflecting the run's actual seed, wait_steps, max_steps and episodes."""
    if not definition:
        return dict(SETTINGS)
    episodes = definition.get("total_episodes", definition.get("episodes", SETTINGS["episodes"]))
    return {
        **SETTINGS,
        "seed": definition["seed"],
        "episodes": episodes,
        "initial_states": f"first_{episodes}_in_official_order",
        "num_steps_wait": definition["num_steps_wait"],
        "max_steps": definition["max_steps"],
    }


def episode_seed(task, episode, root_seed=None):
    seed = SETTINGS["seed"] if root_seed is None else root_seed
    return int.from_bytes(hashlib.sha256(f"{seed}:{task}:{episode}".encode()).digest()[:4], "big")


def check_runtime():
    """Reject a different physics stack before importing the simulator."""
    actual = {name: importlib.metadata.version(name).split("+")[0] for name in SETTINGS["packages"]}
    if list(sys.version_info[:2]) != SETTINGS["python"] or actual != SETTINGS["packages"]:
        raise ValueError(f"unified LIBERO runtime differs: Python {sys.version_info[:2]}, packages {actual}")
    action_packages = {name: importlib.metadata.version(name) for name in ACTION_PACKAGES}
    if action_packages != ACTION_PACKAGES:
        raise ValueError(f"unified LIBERO action runtime differs: {action_packages}")
    return {"python": list(sys.version_info[:3]), "packages": actual, "action_packages": action_packages}


def array_hash(value):
    import numpy as np

    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


class EnvironmentRNG:
    """Keep simulator randomness independent of policy sampling and preprocessing."""

    def __init__(self, seed):
        import numpy as np

        self.numpy = np.random.RandomState(seed).get_state()
        self.python = random.Random(seed).getstate()

    def call(self, function, *args, **kwargs):
        import numpy as np

        outer_numpy, outer_python = np.random.get_state(), random.getstate()
        np.random.set_state(self.numpy)
        random.setstate(self.python)
        try:
            return function(*args, **kwargs)
        finally:
            self.numpy, self.python = np.random.get_state(), random.getstate()
            np.random.set_state(outer_numpy)
            random.setstate(outer_python)


def run_episode(env, act, state, prompt, seed, trace_path, *, wait_steps=None, max_steps=None, settle_action=None):
    """Execute ``wait_steps`` settle steps and up to ``max_steps`` policy steps; propagate all errors.

    ``act(observation, prompt)`` returns one native action. Its caller owns the per-episode action
    queue and the model's separately recorded sampling state. ``done`` is not LIBERO's success
    signal; only ``check_success`` determines it.
    """
    import numpy as np

    wait = SETTINGS["num_steps_wait"] if wait_steps is None else wait_steps
    limit = SETTINGS["max_steps"] if max_steps is None else max_steps
    settle = list(SETTINGS["settle_action"] if settle_action is None else settle_action)
    domain = EnvironmentRNG(seed)
    domain.call(env.seed, seed)
    domain.call(env.reset)
    obs = domain.call(env.set_init_state, state)
    env_steps, success = 0, False
    with Path(trace_path).open("x") as trace:

        def step(action):
            nonlocal obs, env_steps, success
            array = np.asarray(action, dtype=float)
            if array.shape != (7,) or not np.isfinite(array).all():
                raise ValueError("unified LIBERO requires a finite native 7D action")
            observation = stable_hash({key: array_hash(obs[key]) for key in sorted(obs)
                                       if key.endswith("_image") or key.startswith("robot0_")})
            obs, _, _, _ = domain.call(env.step, array.tolist())
            success = bool(domain.call(env.check_success))
            trace.write(json.dumps({"step": env_steps, "observation_sha256": observation,
                                    "action": array.tolist(), "success": success}, allow_nan=False) + "\n")
            env_steps += 1

        for _ in range(wait):
            step(settle)
        for steps in range(1, limit + 1):
            step(act(obs, prompt))
            if success:
                break
    return {
        "policy_steps": steps,
        "env_steps": env_steps,
        "success": success,
        "error": None,
        "trace": str(Path(trace_path).resolve()),
        "trace_sha256": digest_file(trace_path),
    }


def validate_episode(record, *, wait_steps=None, max_steps=None, settle_action=None):
    """Verify physical budget, native success and the complete sealed step trace."""
    wait = SETTINGS["num_steps_wait"] if wait_steps is None else wait_steps
    limit = SETTINGS["max_steps"] if max_steps is None else max_steps
    settle = list(SETTINGS["settle_action"] if settle_action is None else settle_action)
    steps, total = record.get("policy_steps"), record.get("env_steps")
    if (record.get("error") is not None or type(record.get("success")) is not bool
            or type(steps) is not int or not 1 <= steps <= limit
            or type(total) is not int or total != steps + wait):
        raise ValueError("invalid unified LIBERO episode or physical step budget")
    if not record["success"] and steps != limit:
        raise ValueError("unsuccessful episode did not exhaust the policy step budget")
    path = Path(record["trace"])
    if digest_file(path) != record.get("trace_sha256"):
        raise ValueError("unified LIBERO trace changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != total:
        raise ValueError("unified LIBERO trace length differs from physical steps")
    for index, row in enumerate(rows):
        action = row["action"]
        if (type(row.get("step")) is not int or row["step"] != index
                or type(row.get("success")) is not bool
                or re.fullmatch(r"[0-9a-f]{64}", str(row.get("observation_sha256"))) is None
                or not isinstance(action, list) or len(action) != 7
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in action)):
            raise ValueError("invalid unified LIBERO step trace")
        if index < wait:
            if action != settle:
                raise ValueError("unified LIBERO settle action changed")
        elif index < total - 1 and row["success"]:
            raise ValueError("unified LIBERO continued after native success")
    if rows[-1]["success"] != record["success"]:
        raise ValueError("unified LIBERO result differs from native success")

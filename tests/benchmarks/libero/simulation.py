import random
from typing import ClassVar

import numpy as np

from worldaakit.protocols.robot import LIBERO_OBSERVATION


class Environment:
    def __init__(self, success_at=None):
        self.success_at = success_at
        self.actions = []

    def seed(self, seed):
        np.random.seed(seed)
        random.seed(seed)

    def observation(self):
        return {"agentview_image": np.random.randint(0, 256, (2, 2, 3), dtype=np.uint8),
                "robot0_eef_pos": [random.random(), 0, 0]}

    def reset(self):
        return self.observation()

    def set_init_state(self, state):
        self.state = state
        return self.observation()

    def step(self, action):
        self.actions.append(action)
        # Deliberately disagree with native success to exercise the stop boundary.
        return self.observation(), 1.0, True, {"success": True}

    def check_success(self):
        return self.success_at is not None and len(self.actions) >= self.success_at


class Observations(Environment):
    def observation(self):
        value = super().observation()
        return {**value, "robot0_eef_pos": np.asarray(value["robot0_eef_pos"]),
                "robot0_eye_in_hand_image": value["agentview_image"] + 1,
                "robot0_eef_quat": np.array([0, 0, 0, 1]), "robot0_gripper_qpos": np.zeros(2),
                "robot0_joint_pos": np.arange(7.0)}


class Policy:
    model: ClassVar = {"id": "fixture", "version": "v", "content": {"weights": "verified"}}
    endpoint: ClassVar = {"constraints": {"policy_rng": "per_call_seed"}}
    provenance: ClassVar = {"model": "fixture", "version": "v", "identity": {"weights": "verified"}}
    info: ClassVar = {"inputs": dict.fromkeys(LIBERO_OBSERVATION)}

    def __init__(self, interface="osc"):
        self.interface = interface
        self.requests = []

    def invoke(self, inputs):
        self.requests.append(inputs)
        if self.interface == "osc":
            return {"actions": [[i / 10, 0, 0, 0, 0, 0, 1] for i in range(10)]}
        action = [0.1, 0.2, 0.3, 1, 0, 0, 0, 1, 0, 0.25]
        return {"action": action} if self.interface == "rot6d-step" else {"actions": [action] * 16}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

"""Pure pieces of the Cosmos 3 policies: the RoboDojo joint layout, seed streams, RNG wire formats
and the RoboTwin chunk queue. They import numpy only (torch on use)."""

import base64
from collections import deque
from copy import deepcopy

import numpy as np

# XPolicyLab's dual-arm joint layout (utils/process_data.py, pack/unpack_robot_state with
# action_type "joint", source_type "obs"): each arm's six joints, then its gripper.
JOINTS = (("left_arm_joint_state", 6), ("left_ee_joint_state", 1),
          ("right_arm_joint_state", 6), ("right_ee_joint_state", 1))
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CHUNK, DIM = 32, 14


def pack_joints(state):
    """The 14-D absolute joint state of one RoboDojo observation, float32."""
    parts = []
    for key, size in JOINTS:
        value = np.asarray(state[key])
        if value.shape[-1] != size:
            raise ValueError(f"{key} must have {size} values, got {value.shape}")
        parts.append(value)
    packed = np.concatenate(parts, axis=-1).astype(np.float32)
    if packed.shape != (DIM,) or not np.isfinite(packed).all():
        raise ValueError(f"RoboDojo joint state must be 14 finite values, got {packed.shape}")
    return packed


def unpack_joints(chunk):
    """A (32, 14) absolute joint chunk as RoboDojo's per-step joint targets, unchanged: no
    clipping, gripper flip or limit change."""
    chunk = np.asarray(chunk, dtype=np.float32)
    if chunk.shape != (CHUNK, DIM) or not np.isfinite(chunk).all():
        raise ValueError(f"expected a finite (32, 14) joint chunk, got {chunk.shape}")
    steps = []
    for row in chunk:
        step, offset = {}, 0
        for key, size in JOINTS:
            step[key] = row[offset:offset + size]
            offset += size
        steps.append(step)
    return steps


def plain(value):
    """An action chunk as JSON values."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value.tolist() if hasattr(value, "tolist") else value


def twin_seed(rng):
    """The seed of a RoboTwin chunk (the policies' ``rng.integers(0, 2**31 - 1)``)."""
    return int(rng.integers(0, 2**31 - 1))


def dojo_seed(rng):
    """The seed of a RoboDojo chunk (native robolab ``_next_seed``: ``rng.integers(0, 2**31)``)."""
    return int(rng.integers(0, 2**31))


def pcg64_state(rng, restore=None):
    """The ``numpy_pcg64_v1`` sampling state of ``rng`` after restoring ``restore``."""
    if restore is not None:
        if restore.get("format") != "numpy_pcg64_v1":
            raise ValueError("expected a numpy_pcg64_v1 sampling state")
        rng.bit_generator.state = deepcopy(restore["state"])
    return {"format": "numpy_pcg64_v1", "state": deepcopy(rng.bit_generator.state)}


def torch_rng_state(restore=None):
    """The process's torch CPU and CUDA generators as ``torch_rng_v1`` (base64 states)."""
    import torch

    if restore is not None:
        if restore.get("format") != "torch_rng_v1" or len(restore["cuda"]) != torch.cuda.device_count():
            raise ValueError("expected a torch_rng_v1 sampling state for this process's GPUs")

        def decode(text):
            return torch.from_numpy(np.frombuffer(base64.b64decode(text), dtype=np.uint8).copy())

        torch.set_rng_state(decode(restore["cpu"]))
        torch.cuda.set_rng_state_all([decode(item) for item in restore["cuda"]])

    def encode(tensor):
        return base64.b64encode(tensor.cpu().numpy().tobytes()).decode()

    return {"format": "torch_rng_v1", "cpu": encode(torch.get_rng_state()),
            "cuda": [encode(item) for item in torch.cuda.get_rng_state_all()]}


def twin_observation(inputs):
    """The RoboTwin request a policy consumes: the 14-D joint state and three uint8 RGB views."""
    joints = np.asarray(inputs["joint_state"], dtype=np.float32)
    if joints.shape != (DIM,) or not np.isfinite(joints).all():
        raise ValueError(f"RoboTwin joint_state must be 14 finite values, got {joints.shape}")
    if not isinstance(inputs["prompt"], str) or not inputs["prompt"].strip():
        raise ValueError("RoboTwin requires a nonempty instruction")
    images = []
    for name in ("head_image", "left_wrist_image", "right_wrist_image"):
        rgb = np.asarray(inputs[name])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 1:
            raise ValueError(f"{name} must be an HxWx3 uint8 image")
        images.append(rgb)
    return joints, images


class ChunkQueue:
    """One absolute joint step per RoboTwin call: a 32-step chunk is generated when none is
    pending and executed step by step. A new instruction or ``reset`` drops what is pending;
    the sampling stream continues across episodes."""

    def __init__(self, generate):
        self.generate, self.pending, self.prompt = generate, deque(), None

    def reset(self):
        self.pending.clear()
        self.prompt = None

    def step(self, inputs):
        twin_observation(inputs)
        if self.prompt != inputs["prompt"]:
            self.reset()
            self.prompt = inputs["prompt"]
        if not self.pending:
            actions = np.asarray(self.generate(inputs), dtype=np.float32)
            if actions.shape != (CHUNK, DIM) or not np.isfinite(actions).all():
                raise ValueError(f"expected a finite (32, 14) joint chunk, got {actions.shape}")
            self.pending.extend(actions.copy())
        return self.pending.popleft().copy()

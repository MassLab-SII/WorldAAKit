"""pi0.5's LIBERO policy in the model's own session (the OpenPI runtime).

The preprocessing is OpenPI's (examples/libero/main.py at the pinned revision): both frames
padded and resized to 224 pixels, the state as end effector position, axis-angle rotation and
finger joints.
"""
import hashlib
import math
from pathlib import Path

import numpy as np

CONFIG, DENOISE_STEPS, RESOLUTION = "pi05_libero", 10, 224


class Policy:
    def __init__(self, checkpoint, config_name=CONFIG):
        from openpi.policies import policy_config
        from openpi.training import config

        root = Path(checkpoint).resolve()
        train = config.get_config(config_name)
        self.policy = policy_config.create_trained_policy(train, root, sample_kwargs={"num_steps": DENOISE_STEPS})
        self.initial_rng = self.policy._rng
        stats = root / "assets" / train.data.create(train.assets_dirs, train.model).asset_id / "norm_stats.json"
        self.identity = {"checkpoint": str(root), "policy_config": config_name, "denoise_steps": DENOISE_STEPS,
                         "normalization_sha256": hashlib.sha256(stats.read_bytes()).hexdigest()}

    def reset(self):
        """Restart the sampling RNG, as a freshly launched OpenPI server would."""
        self.policy._rng = self.initial_rng

    def rng_state(self, restore=None):
        """Snapshot or restore OpenPI's sampling key without drawing another sample."""
        import jax
        import jax.numpy as jnp

        key = self.policy._rng
        implementation = jax.random.key_impl(key)
        typed = jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
        data = np.asarray(jax.random.key_data(key))
        if restore is not None:
            if (restore.get("format") != "jax_key_v1"
                    or restore.get("implementation") != str(implementation)
                    or restore.get("typed") is not bool(typed)):
                raise ValueError("OpenPI sampling key format differs")
            values = restore.get("key")
            if (not isinstance(values, list) or np.shape(values) != data.shape
                    or any(type(x) is not int or not 0 <= x < 2**32 for x in values)):
                raise ValueError("invalid OpenPI sampling key")
            key_data = jnp.asarray(values, dtype=jnp.uint32)
            self.policy._rng = jax.random.wrap_key_data(key_data, impl=implementation) if typed else key_data
            data = np.asarray(jax.random.key_data(self.policy._rng))
        return {"format": "jax_key_v1", "implementation": str(implementation),
                "typed": bool(typed), "key": data.tolist()}

    def infer(self, inputs):
        from openpi_client import image_tools
        from PIL import Image

        def frame(artifact):
            image = np.asarray(Image.open(artifact.uri).convert("RGB"))
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(image, RESOLUTION, RESOLUTION))

        state = np.concatenate((inputs["eef_pos"].data, quat2axisangle(np.asarray(inputs["eef_quat"].data)),
                                inputs["gripper_qpos"].data))
        answer = self.policy.infer({"observation/image": frame(inputs["image"]),
                                    "observation/wrist_image": frame(inputs["wrist_image"]),
                                    "observation/state": state, "prompt": inputs["prompt"].data})
        return np.asarray(answer["actions"]).tolist()


def quat2axisangle(quat):
    """robosuite's (x, y, z, w) quaternion as an axis-angle vector, as OpenPI's example converts it."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

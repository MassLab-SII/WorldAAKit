"""Absolute TCP targets, pixel-plane goals and measured execution feedback in CALVIN."""

from .base import Protocol


def nullable_vector(n):
    return {
        "anyOf": [
            {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": {"type": "number"},
            },
            {"type": "null"},
        ]
    }


SCHEMA = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "enum": ["move", "hold"]},
        "target_xyz_m": nullable_vector(3),
        "target_static_pixel_uv": nullable_vector(2),
        "target_z_m": {"type": ["number", "null"]},
        "target_rpy_rad": nullable_vector(3),
        "world_rotation_vector_rad": nullable_vector(3),
        "gripper": {"type": ["integer", "null"], "enum": [-1, 1, None]},
        "hold_steps": {"type": "integer"},
        "memory": {"type": "string"},
    },
    "additionalProperties": False,
}
SCHEMA["required"] = list(SCHEMA["properties"])


ROBOT_CALVIN_FEEDBACK = Protocol(
    "robot.calvin.feedback",
    {
        "image": "core.image",
        "wrist_image": "core.image",
        "grid": "core.image",
        "observation": "core.json",
        "prompt": "core.text",
    },
    {"command": "core.text"},
    stateful=True,
)

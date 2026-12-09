"""Observation and action contracts at the native environment step boundary."""

from ..contracts import Port
from .base import Protocol


def vector(size):
    return {"type": "array", "minItems": size, "maxItems": size, "items": {"type": "number"}}


# What the harness observes before each decision, as robosuite reports it: 256-pixel RGB frames
# of both cameras rotated by 180 degrees (upright, as LIBERO's datasets store them), the end
# effector in the MuJoCo world frame, the two finger joints and the instruction. A policy binds
# the ports it consumes.
LIBERO_OBSERVATION = {
    "image": Port(
        "core.image", constraints={"camera": "agentview", "transform": "rotate_180", "resolution": 256}
    ),
    "wrist_image": Port(
        "core.image",
        constraints={"camera": "robot0_eye_in_hand", "transform": "rotate_180", "resolution": 256},
    ),
    "eef_pos": Port("core.state", schema=vector(3), constraints={"frame": "world", "units": "m"}),
    "eef_quat": Port(
        "core.state", schema=vector(4), constraints={"frame": "world", "rotation": "quaternion_xyzw"}
    ),
    "gripper_qpos": Port("core.state", schema=vector(2), constraints={"units": "m"}),
    "prompt": "core.text",
}
# What LIBERO's OSC_POSE controller executes at 20 Hz: position and axis-angle rotation deltas,
# scaled to [-1, 1] by the controller's limits, then the gripper. A policy answers a chunk.
OSC_ACTIONS = Port(
    "core.action",
    schema={"type": "array", "minItems": 1, "items": vector(7)},
    constraints={
        "space": "eef_pose",
        "reference": "delta",
        "controller": "robosuite.osc_pose",
        "components": {"position": 3, "rotation": 3, "gripper": 1},
        "rotation": "axis_angle",
        "gripper": "-1=open,+1=close",
        "rate_hz": 20,
    },
)


ROBOT_LIBERO_OSC_POSE = Protocol(
    "robot.libero.osc_pose", LIBERO_OBSERVATION, {"actions": OSC_ACTIONS}, stateful=True
)
# The same decision for a policy trained on the arm joints as well: the observation adds the
# seven joint angles robosuite reports (``robot0_joint_pos``).
ROBOT_LIBERO_OSC_POSE_JOINTS = Protocol(
    "robot.libero.osc_pose_joints",
    {**LIBERO_OBSERVATION, "joint_pos": Port("core.state", schema=vector(7), constraints={"units": "rad"})},
    {"actions": OSC_ACTIONS},
    stateful=True,
)

ARMS = {"left_arm": 6, "left_gripper": 1, "right_arm": 6, "right_gripper": 1}
# What RoboTwin observes for the aloha-agilex arms at each step: the head and both wrist cameras
# (RGB as rendered), the joint vector, the end-effector poses (xyz and xyzw quaternion per arm,
# with the gripper openings) and the instruction. A policy binds the ports it consumes.
ROBOTWIN_OBSERVATION = {
    "head_image": Port("core.image", constraints={"camera": "head_camera"}),
    "left_wrist_image": Port("core.image", constraints={"camera": "left_camera"}),
    "right_wrist_image": Port("core.image", constraints={"camera": "right_camera"}),
    "joint_state": Port(
        "core.state", schema=vector(14), constraints={"space": "joint_position", "components": ARMS}
    ),
    "endpose": Port(
        "core.state",
        constraints={"space": "eef_pose", "rotation": "quaternion_xyzw"},
        schema={
            "type": "object",
            "required": ["left_endpose", "right_endpose", "left_gripper", "right_gripper"],
            "properties": {
                "left_endpose": vector(7),
                "right_endpose": vector(7),
                "left_gripper": {"type": "number"},
                "right_gripper": {"type": "number"},
            },
        },
    ),
    "prompt": "core.text",
}
ROBOT_ROBOTWIN_JOINT = Protocol(
    "robot.robotwin.joint",
    ROBOTWIN_OBSERVATION,
    {
        "joint_action": Port(
            "core.action",
            schema=vector(14),
            constraints={"space": "joint_position", "reference": "absolute", "components": ARMS},
        )
    },
    stateful=True,
)
ROBOT_ROBOTWIN_EEF = Protocol(
    "robot.robotwin.eef",
    ROBOTWIN_OBSERVATION,
    {
        "eef_action": Port(
            "core.action",
            schema=vector(16),
            constraints={
                "space": "eef_pose",
                "reference": "absolute",
                "rotation": "quaternion_xyzw",
                "components": {
                    "left_position": 3,
                    "left_rotation": 4,
                    "left_gripper": 1,
                    "right_position": 3,
                    "right_rotation": 4,
                    "right_gripper": 1,
                },
            },
        )
    },
    stateful=True,
)

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ARX_FRAME = {
    "entity": "arx_x5",
    "frame": "env_relative_world",
    "rotation": "quaternion_wxyz",
    "dtype": "float32",
}


def sequence(items):
    return {"type": "array", "minItems": 1, "items": items}


class RoboDojoPolicy(Protocol):
    """One call per action request. A model whose endpoint constraint ``observations`` is
    ``every_step`` acknowledges every executed action with the observation after it (a history
    or memory of the episode): a call then carries every observation each environment reported
    since its last action request, in order, and ``steps`` counts them per environment."""

    def validate_call(self, request):
        slots = request.inputs["env_idx"].data
        steps = request.inputs["steps"].data if "steps" in request.inputs else [1] * len(slots)
        count = sum(steps)
        if len(steps) != len(slots) or any(len(request.inputs[camera]) != count for camera in CAMERAS) or any(
            len(request.inputs[k].data) != count for k in ("state", "instruction")
        ):
            raise ValueError("RoboDojo requires the reported observations of each environment slot")

    def validate_reply(self, request, bundle):
        chunks = bundle.outputs[next(iter(self.outputs))].data
        if len(chunks) != len(request.inputs["env_idx"].data) or len({len(chunk) for chunk in chunks}) != 1:
            raise ValueError("RoboDojo requires one equal-length action chunk per input slot")


def robodojo(track, arm_key, width, output, space):
    fields = {
        f"{side}_{key}": vector(size)
        for side in ("left", "right")
        for key, size in ((arm_key, width), ("ee_joint_state", 1))
    }
    step = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    state = {
        f"{side}_{key}": vector(size)
        for side in ("left", "right")
        for key, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
    }
    inputs = {
        **{c: Port("core.image", many=True, constraints={"camera": c}) for c in CAMERAS},
        "state": Port(
            "core.state",
            schema=sequence({"type": "object", "properties": state, "required": list(state)}),
            constraints=ARX_FRAME,
        ),
        "instruction": Port("core.json", schema=sequence({"type": "string"})),
        "env_idx": Port(
            "core.json", schema={**sequence({"type": "integer", "minimum": 0}), "uniqueItems": True}
        ),
        "steps": Port("core.json", required=False, schema=sequence({"type": "integer", "minimum": 1})),
    }
    return RoboDojoPolicy(
        "robot.robodojo." + track,
        inputs,
        {
            output: Port(
                "core.action",
                schema=sequence(sequence(step)),
                constraints={**ARX_FRAME, "space": space, "reference": "absolute"},
            )
        },
        stateful=True,
    )


ROBOT_ROBODOJO_JOINT = robodojo("joint", "arm_joint_state", 6, "joint_actions", "joint_position")
ROBOT_ROBODOJO_EEF = robodojo("eef", "ee_pose", 7, "ee_actions", "eef_pose")


ROBOT_DROID_JOINT_POSITION = Protocol(
    "robot.droid.joint_position",
    inputs={
        "external_image": Port("core.image", constraints={"camera": "external_cam"}),
        "external_image_2": Port("core.image", constraints={"camera": "external_cam_2"}),
        "wrist_image": Port("core.image", constraints={"camera": "wrist_cam"}),
        "joint_position": Port("core.state", schema=vector(7), constraints={"units": "rad"}),
        "gripper_position": Port("core.state", schema=vector(1), constraints={"gripper": "0=open,1=closed"}),
        "prompt": "core.text",
    },
    outputs={
        "action": Port(
            "core.action",
            schema=vector(8),
            constraints={
                "space": "joint_position",
                "entity": "panda",
                "reference": "absolute",
                "units": "rad",
                "components": {"joints": 7, "gripper": 1},
                "gripper": "0=open,1=closed",
                "rate_hz": 15,
            },
        )
    },
    parameters={"type": "object", "additionalProperties": False},
    stateful=True,
)

ROBOT_CALVIN_REL_EEF = Protocol(
    "robot.calvin.rel_eef",
    {
        "image": Port("core.image", constraints={"camera": "rgb_static"}),
        "wrist_image": Port("core.image", constraints={"camera": "rgb_gripper"}),
        "robot_obs": Port(
            "core.state",
            schema=vector(15),
            constraints={"space": "calvin.robot_obs", "rotation": "euler_xyz"},
        ),
        "prompt": "core.text",
    },
    {
        "action": Port(
            "core.action",
            schema=vector(7),
            constraints={
                "space": "eef_pose",
                "reference": "delta",
                "rotation": "euler_xyz",
                "controller": "calvin.relative_cartesian",
                "rate_hz": 30,
                "components": {"position": 3, "rotation": 3, "gripper": 1},
                "gripper": "-1=close,+1=open",
                "replan_steps": 1,
            },
        )
    },
    stateful=True,
)

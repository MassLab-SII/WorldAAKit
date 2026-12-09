"""Measured-feedback chat scaffold for LIBERO: prompt, AST program compiler, memory and channel driver.

Model-agnostic: any CHAT model supporting multi-image interleaved inputs can drive LIBERO's
non-learned OSC pose servo through this scaffold. Importable without numpy.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time

import jsonschema


def _schema(properties, required=None):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties if required is None else required),
    }


def _feedback_wire():
    number, boolean, text = {"type": "number"}, {"type": "boolean"}, {"type": "string"}
    xyz = {"type": "array", "items": number, "minItems": 3, "maxItems": 3}
    arm = {"enum": ["arm", "left", "right"]}
    kind = {"enum": ["move_eef", "hold", "locate", "give_up"]}
    pixel = {
        "camera": {"enum": ["agentview", "wrist"]},
        "u": {"type": "integer", "minimum": 0, "maximum": 255},
        "v": {"type": "integer", "minimum": 0, "maximum": 255},
    }
    pose = _schema({
        "position": xyz,
        "rotation6d": {"type": "array", "items": number, "minItems": 6, "maxItems": 6},
        "gripper": {"type": "number", "minimum": 0, "maximum": 1},
        "pose_requested": boolean,
        "gripper_requested": boolean,
    })
    outcome = _schema({
        "pose_requested": boolean,
        "gripper_requested": boolean,
        "target_reached": boolean,
        "pose_reached": {"type": ["boolean", "null"]},
        "gripper_reached": {"type": ["boolean", "null"]},
        "motion_outcome": {
            "enum": ["reached", "gripper_settled_off_target", "not_moved", "partial_motion"]
        },
        "position_error_m": number,
        "position_error_vector_m": xyz,
        "orientation_error_rad": number,
        "gripper_error": {"type": ["number", "null"]},
        "gripper_moved": number,
        "moved_m": number,
        "turned_rad": number,
        "measured_position": xyz,
        "measured_gripper": number,
    })
    settle = _schema({
        "status": {"enum": ["settled", "timeout", "pending"]},
        "measured_opening": number,
        "target": number,
        "target_error": number,
        "moved": boolean,
        "elapsed_seconds": number,
        "grasp_verified": {"const": False},
    })
    robot = _schema({
        "embodiment": {"type": "string", "minLength": 1},
        "geometry_contract": {"const": "embodiment_axes_v2"},
        "coordinate_frame": {"const": "native_world"},
        "position_unit": {"const": "metre"},
        "orientation": {"const": "extrinsic_xyz_rpy_radians"},
        "gripper_open": {"const": "0=closed,1=open"},
        "arms": {"type": "array", "items": arm, "minItems": 1, "uniqueItems": True},
        "approach_axis_local": xyz,
        "finger_axis_local": xyz,
        "pose_frame": text,
        "control_point": text,
        "tcp_offset_m": {"type": "number", "minimum": 0},
    })
    command = {
        **_schema(
            {
                "command_id": {"type": "integer", "minimum": 0},
                "kind": kind,
                "targets": {"type": "object", "propertyNames": arm, "additionalProperties": pose},
                "steps": {"type": "integer", "minimum": 1, "maximum": 50},
                "points": {"type": "array", "items": _schema(pixel), "minItems": 1, "maxItems": 8},
                "reason": text,
                "validation_error": text,
                "requested_program": {"type": ["string", "null"]},
            },
            required=["command_id", "kind", "targets"],
        ),
        "allOf": [
            {
                "if": {"properties": {"kind": {"const": "move_eef"}}},
                "then": {"properties": {"targets": {"minProperties": 1}}},
                "else": {"properties": {"targets": {"maxProperties": 0}}},
            },
            {
                "if": {"properties": {"kind": {"const": "hold"}}},
                "then": {"required": ["steps"]},
                "else": {"not": {"required": ["steps"]}},
            },
            {
                "if": {"properties": {"kind": {"const": "locate"}}},
                "then": {"required": ["points"]},
                "else": {"not": {"required": ["points"]}},
            },
        ],
    }
    report = _schema(
        {
            "command_id": {"type": "integer", "minimum": 0},
            "kind": kind,
            "planner_status": {
                "enum": ["accepted", "policy_stop", "servo_stalled", "servo_timeout", "validation_rejected"]
            },
            "native_steps": {"type": "integer", "minimum": 0},
            "arms": {"type": "object", "propertyNames": arm, "additionalProperties": outcome},
            "gripper_settle": {"type": "object", "propertyNames": arm, "additionalProperties": settle},
            "execution_detail": {
                "type": "object",
                "properties": {
                    "pose_progress": {
                        "type": "object",
                        "properties": {
                            "error_samples": {
                                "type": "array",
                                "items": {"type": "array", "items": number, "minItems": 3, "maxItems": 3},
                            }
                        },
                    },
                    "arm_target_reached_before_gripper": boolean,
                    "servo_position_tolerance_m": number,
                    "servo_rotation_tolerance_rad": number,
                },
            },
            "locate_results": {
                "type": "array",
                "items": _schema({**pixel, "world_xyz_m": {"anyOf": [xyz, {"type": "null"}]}}),
            },
            "validation_error": text,
            "requested_program": {"type": ["string", "null"]},
            "fallback": {"const": "one_native_hold"},
        },
        required=["command_id", "kind", "planner_status", "native_steps", "arms", "gripper_settle"],
    )
    return {"robot": robot, "command": command, "report": report}


FEEDBACK_WIRE = _feedback_wire()

ROBOT = {
    "embodiment": "libero-panda",
    "geometry_contract": "embodiment_axes_v2",
    "coordinate_frame": "native_world",
    "position_unit": "metre",
    "orientation": "extrinsic_xyz_rpy_radians",
    "gripper_open": "0=closed,1=open",
    "arms": ["arm"],
    "approach_axis_local": [0.0, 0.0, 1.0],
    "finger_axis_local": [0.0, 1.0, 0.0],
    "pose_frame": "native_panda_hand",
    "control_point": "native_grip_site",
    "tcp_offset_m": 0.0,
}

VERSION = "libero-feedback-v4.1"
# A1 accepts a decision as the whole reply, else as one fenced or embedded JSON object;
# A accepts only a whole-JSON reply.
VERSIONS = {"A1": VERSION, "A": "libero-feedback-v4"}
ACTION_TYPE = "grasp_point_targets_with_execution_feedback"

KNOBS = {
    "memory": False,
    "max_calls": 100,
    "max_tokens": 4096,
    "reasoning_effort": None,
    "image_history_turns": 1,
    "feedback_protocol": "A1",
}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "program": {"type": "string"},
        "memory": {"type": "string"},
    },
    "required": ["program", "memory"],
    "additionalProperties": False,
}

SYSTEM = """You control a simulated robot from RGB camera images, measured robot state, the task instruction, and the measured result of your previous command. Infer object geometry from the images. No object coordinates, expert policy, reward state, task recipe, or success oracle is available.
Return a JSON object with program and memory. program is exactly one Python call from the interface below. Native non-learned planning or pose servo executes the whole motion before the next observation. A rejected plan does not move the robot. A plan accepted is NOT evidence that the target was reached: inspect execution_feedback and current measured state. If only part of a motion happened, start the next move from the measured pose. A settled partially closed gripper does not prove that an object was grasped; inspect the images.
The control points in robot_state are grasp points (TCP), not the wrist/flange. The fixed embodiment transform is handled by the executor. Positions are metres in the displayed native world frame. rpy is extrinsic XYZ radians (Rz Ry Rx); use the displayed approach and finger_axis directions to interpret orientation. Omitted coordinates/orientation/gripper preserve the measured value. A gripper target, if supplied with a pose, executes after the arm motion.
Allowed calls (use only arm names present in robot_state):
move_eef(left_xyz=[0.2, 0.1, 0.5], left_rpy=[0.0, 0.0, 0.0], left_gripper=0.0)
move_eef(right_xyz=[0.2, -0.1, 0.5])
move_eef(left_xyz=[0.2, 0.1, 0.5], right_xyz=[0.2, -0.1, 0.5])
move_eef(arm_xyz=[0.2, 0.1, 0.5], arm_gripper=1.0)
hold(steps=25)
give_up()
Gripper 0 means close and 1 means open. hold allows 1..50 native steps and is useful for watching a changing scene. Use small corrections near contact. Motions farther than 0.25 metre from the measured grasp point are rejected, not silently clipped. Native step and model-call budgets are finite and shown in the observation. There are no pick/place macros or learned motor skills.
memory is a short scratchpad describing observed progress, observed failures, and the next intended action. It may be retained only when the memory setting is enabled; it is reset between episodes. Do not state that an action succeeded before observing its measured feedback."""
SYSTEM += """\nDistinguish pose_reached, gripper_reached, and target_reached. A stable jaw away from its requested opening is not command completion. servo_stalled means sustained lack of measured progress; its physical cause is unknown. After repeated planning failures or no progress, reconsider the approach direction and orientation, use smaller separate position/orientation changes, or retreat to a previously reached pose instead of spending the remaining budget on nearby failed targets. replan_context contains only this episode's measured failures, not a success oracle. When multiple image sets are present, their call numbers identify time; compare them before assuming an object moved or stayed grasped."""
SYSTEM += """\nCamera geometry (diagnostic setting): observation.camera_geometry gives, for each displayed 256x256 camera image, the intrinsic matrix K, the camera position in the native world frame (metres) and world_from_camera_rotation, whose columns are the camera x (image right), y (image down) and z (viewing direction) axes in world coordinates; it is refreshed every call (the wrist camera moves). Pixel u is the column from the left and v the row from the top of the displayed image. A pixel back-projects along the world ray world_from_camera_rotation @ inverse(K) @ [u, v, 1] from the camera position. An additional read-only call is allowed:\nlocate(points=[{"camera": "agentview", "u": 128, "v": 96}])\nIt takes 1..8 integer pixels (camera agentview or wrist, 0 <= u, v <= 255) and returns, in execution_feedback.locate_results, the native-world xyz in metres of the visible surface at each pixel of the current observation (null if nothing is visible there). locate does not move the robot or use native steps, but it uses one model call. It reports surface points only, not object identities or poses."""

FENCED_JSON = re.compile(r"```(?:json)?[ \t]*\n?(.*?)```", re.S)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def scaffold_hash(path=Path(__file__)):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wire(kind, value):
    try:
        jsonschema.validate(value, FEEDBACK_WIRE[kind])
    except jsonschema.ValidationError as error:
        raise ValueError(f"feedback {kind} violates the wire protocol: {error.message}") from None
    return value


def configuration(*, robot=None, **knobs):
    """Frozen scaffold configuration for ``robot`` and the chosen settings."""
    if robot is None:
        robot = ROBOT
    if set(knobs) - set(KNOBS):
        raise TypeError(f"unknown feedback scaffold settings: {sorted(set(knobs) - set(KNOBS))}")
    knobs = {**KNOBS, **knobs}
    wire("robot", robot)
    if type(knobs["image_history_turns"]) is not int or knobs["image_history_turns"] not in (1, 2):
        raise ValueError("image_history_turns must be 1 or 2")
    if type(knobs["memory"]) is not bool:
        raise ValueError("memory must be a boolean")
    if type(knobs["max_calls"]) is not int or not 1 <= knobs["max_calls"] <= 200:
        raise ValueError("max_calls must be an integer in 1..200")
    if type(knobs["max_tokens"]) is not int or not 256 <= knobs["max_tokens"] <= 8192:
        raise ValueError("max_tokens must be an integer in 256..8192")
    if knobs["reasoning_effort"] is not None and knobs["reasoning_effort"] not in {"low", "medium", "high", "xhigh"}:
        raise ValueError("reasoning_effort must be low, medium, high, or xhigh")
    if knobs["feedback_protocol"] not in VERSIONS:
        raise ValueError("feedback_protocol must be A1 or A")
    return {
        "version": VERSIONS[knobs["feedback_protocol"]],
        "feedback_protocol": knobs["feedback_protocol"],
        "embodiment": robot["embodiment"],
        "robot_spec": copy.deepcopy(robot),
        "memory": knobs["memory"],
        "reasoning_effort": knobs["reasoning_effort"],
        "max_calls": knobs["max_calls"],
        "max_tokens": knobs["max_tokens"],
        "history_turns": 12,
        "image_history_turns": knobs["image_history_turns"],
        "failure_history_size": 6,
        "scratchpad_chars": 1800,
        "temperature": 0,
        "seed": 0,
        "max_translation_m": 0.25,
        "position_tolerance_m": 0.015,
        "rotation_tolerance_rad": math.radians(8),
        "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "cross_episode_memory": False,
        "motion_completion": "native_planner_or_measured_pose_servo",
    }


def extract_decision(raw):
    """The reply's decision object and how it was found (ValueError when there is none)."""
    try:
        return _extract_decision(raw)
    except RecursionError:
        raise ValueError("response nesting too deep") from None


def _extract_decision(raw):
    try:
        return json.loads(raw), "direct"
    except ValueError:
        pass
    fenced = FENCED_JSON.findall(raw)
    if len(fenced) > 1:
        raise ValueError("ambiguous response: several fenced blocks")
    if fenced:
        return json.loads(fenced[0]), "fenced"
    decoder, found, i = json.JSONDecoder(), [], raw.find("{")
    while i != -1:
        try:
            value, end = decoder.raw_decode(raw, i)
        except ValueError:
            i = raw.find("{", i + 1)
            continue
        found.append(value)
        i = raw.find("{", end)
    if len(found) != 1:
        raise ValueError("response contains no unique JSON object")
    return found[0], "embedded"


def parse_program(program, state):
    """Parse one literal robot call. It is data, never executed Python."""
    import numpy as np
    from worldaakit.harness.geometry import arm_state, matrix_to_rot6, rpy_matrix, vector

    state = arm_state(state)
    if not isinstance(program, str) or len(program) > 2000:
        raise ValueError("program must be a bounded string")
    tree = ast.parse(program.strip(), mode="exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        raise ValueError("exactly one robot call is required")
    call = tree.body[0].value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
        raise ValueError("only literal keyword robot calls are permitted")
    args = {}
    for kw in call.keywords:
        if kw.arg is None or kw.arg in args:
            raise ValueError("duplicate or expanded keyword")
        args[kw.arg] = ast.literal_eval(kw.value)
    kind = call.func.id
    if kind == "give_up":
        if args:
            raise ValueError("give_up takes no arguments")
        return {"kind": kind, "targets": {}}
    if kind == "hold":
        steps = args.get("steps", 1)
        if set(args) - {"steps"} or type(steps) is not int or not 1 <= steps <= 50:
            raise ValueError("hold steps must be 1..50")
        return {"kind": kind, "steps": steps, "targets": {}}
    if kind == "locate":
        points = args.get("points")
        if set(args) != {"points"} or not isinstance(points, list) or not 1 <= len(points) <= 8:
            raise ValueError("locate takes points=[...] with 1..8 entries")
        clean = []
        for p in points:
            if (not isinstance(p, dict) or set(p) != {"camera", "u", "v"} or p["camera"] not in ("agentview", "wrist")
                    or type(p["u"]) is not int or type(p["v"]) is not int or not 0 <= p["u"] <= 255 or not 0 <= p["v"] <= 255):
                raise ValueError("each locate point is {camera: agentview|wrist, u: 0..255, v: 0..255}")
            clean.append({"camera": p["camera"], "u": p["u"], "v": p["v"]})
        return {"kind": kind, "points": clean, "targets": {}}
    if kind != "move_eef" or not args:
        raise ValueError("unknown or empty motion call")
    targets = {}
    for key, value in args.items():
        arm, sep, field = key.rpartition("_")
        if not sep or arm not in state or field not in {"xyz", "rpy", "gripper"}:
            raise ValueError("unknown arm or target dimension")
        if arm not in targets:
            targets[arm] = {**copy.deepcopy(state[arm]), "pose_requested": False, "gripper_requested": False}
        if field == "gripper":
            if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("gripper must be in [0,1]")
            targets[arm].update(gripper=float(value), gripper_requested=True)
        elif field == "xyz":
            xyz = vector(value)
            if np.linalg.norm(xyz - vector(state[arm]["position"])) > 0.25 + 1e-9:
                raise ValueError("target exceeds 0.25m translation limit")
            targets[arm].update(position=xyz.tolist(), pose_requested=True)
        else:
            angles = vector(value)
            if np.any(np.abs(angles) > np.pi + 1e-8):
                raise ValueError("absolute rpy must be within [-pi,pi]")
            targets[arm].update(rotation6d=matrix_to_rot6(rpy_matrix(angles.tolist())), pose_requested=True)
    return {"kind": kind, "targets": targets}


def world_axes(rotation, robot):
    """The robot's approach and finger axes in the native world frame, at a measured orientation."""
    import numpy as np

    rotation = np.asarray(rotation, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)):
        raise ValueError("invalid measured orientation")
    return {
        "approach": (rotation @ robot["approach_axis_local"]).tolist(),
        "finger_axis": (rotation @ robot["finger_axis_local"]).tolist(),
    }


def model_view(state, robot):
    from worldaakit.harness.geometry import arm_state, matrix_rpy, rot6_to_matrix

    state = arm_state(state)
    if set(state) - set(robot["arms"]):
        raise ValueError("robot state arms do not match the declared embodiment")
    return {
        arm: {
            "position": row["position"],
            "rpy": matrix_rpy(rot6_to_matrix(row["rotation6d"])),
            **world_axes(rot6_to_matrix(row["rotation6d"]), robot),
            "gripper": row["gripper"],
        }
        for arm, row in state.items()
    }


def feedback_view(value):
    if value is None:
        return None
    allowed = {
        "command_id", "kind", "planner_status", "native_steps", "arms", "gripper_settle",
        "execution_detail", "validation_error", "requested_program", "fallback", "locate_results",
    }
    result = {k: copy.deepcopy(v) for k, v in value.items() if k in allowed}
    progress = result.get("execution_detail", {}).get("pose_progress")
    if progress is not None:
        samples = progress.pop("error_samples", [])
        if samples:
            progress.update(samples_count=len(samples), first_error=samples[0][1:], last_error=samples[-1][1:])
    return result


def rgb_png(value):
    import numpy as np
    from PIL import Image

    if isinstance(value, str):
        value = Image.open(io.BytesIO(base64.b64decode(value, validate=True))).convert("RGB")
    if not isinstance(value, Image.Image):
        arr = np.asarray(value)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError("camera must contain uint8 RGB")
        value = Image.fromarray(arr)
    value = value.convert("RGB")
    value.thumbnail((512, 512))
    stream = io.BytesIO()
    value.save(stream, format="PNG")
    return stream.getvalue()


class EpisodeMemory:
    def __init__(self, config):
        self.config = config
        self.calls = 0
        self.scratchpad = ""
        self.history = []
        self.pending = None
        self.failures = []
        self.no_progress_streak = 0
        self.image_history = []

    def feedback(self, value):
        if value is None:
            if self.pending is not None:
                raise ValueError("execution feedback missing before replanning")
            return
        if self.pending is None or value.get("command_id") != self.pending["command_id"]:
            raise ValueError("execution feedback does not match pending motion")
        if self.config["memory"]:
            arms = value.get("arms", {})
            failed = (value.get("planner_status") not in ("accepted", "policy_stop")
                      or any(x.get("target_reached") is False for x in arms.values()))
            no_progress = failed and all(
                x.get("moved_m", 0) < 0.005
                and x.get("turned_rad", 0) < math.radians(2)
                and x.get("gripper_moved", 0) < 0.002
                for x in arms.values()
            )
            self.no_progress_streak = self.no_progress_streak + 1 if no_progress else 0
            if failed:
                self.failures.append({
                    "command_id": value["command_id"],
                    "program": self.pending["program"],
                    "planner_status": value.get("planner_status"),
                    "native_steps": value.get("native_steps"),
                    "arms": {
                        a: {k: r.get(k) for k in ("pose_reached", "gripper_reached", "position_error_vector_m",
                                                  "orientation_error_rad", "gripper_error", "motion_outcome")}
                        for a, r in arms.items()
                    },
                })
                self.failures = self.failures[-self.config["failure_history_size"]:]
            self.history.append({"program": self.pending["program"], "feedback": feedback_view(value)})
            self.history = self.history[-self.config["history_turns"]:]
            self.scratchpad = self.pending["memory"][: self.config["scratchpad_chars"]]
        self.pending = None

    def snapshot(self):
        return copy.deepcopy({
            "config": self.config,
            "calls": self.calls,
            "scratchpad": self.scratchpad,
            "history": self.history,
            "pending": self.pending,
            "failures": self.failures,
            "no_progress_streak": self.no_progress_streak,
            "image_history": self.image_history,
        })

    def restore(self, state):
        if state["config"] != self.config:
            raise ValueError("memory/reasoning configuration changed across restore")
        if not self.config["memory"] and (state["history"] or state["scratchpad"] or state.get("failures")):
            raise ValueError("memory-off state cannot retain history")
        if type(state["calls"]) is not int or not 0 <= state["calls"] <= self.config["max_calls"]:
            raise ValueError("invalid model-call cursor")
        if len(state.get("image_history", [])) > self.config["image_history_turns"] - 1:
            raise ValueError("visual history exceeds configured bound")
        for key in ("calls", "scratchpad", "history", "pending", "failures", "no_progress_streak", "image_history"):
            setattr(self, key, copy.deepcopy(state[key]))


class ChatFeedbackController:
    """Episode-local scaffold driving any CHAT model over a framework channel."""

    def __init__(self, channel, trace_dir, config):
        self.channel = channel
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir = self.trace_dir / "images"
        self.image_dir.mkdir(exist_ok=True)
        self.config = config
        self.memory = EpisodeMemory(config)
        self.responder = None
        (self.trace_dir / "contract.json").write_text(json.dumps({
            **config,
            "system": SYSTEM,
            "response_schema": RESPONSE_SCHEMA,
            "last_feedback_always_present": True,
        }, indent=2))

    def _parameters(self):
        params = {
            "temperature": self.config["temperature"],
            "seed": self.config["seed"],
            "max_tokens": self.config["max_tokens"],
        }
        if self.config.get("reasoning_effort") is not None:
            params["reasoning_effort"] = self.config["reasoning_effort"]
        return params

    def _build_request(self, instruction, state, views, feedback, budget):
        call = self.memory.calls
        observation = {
            "instruction": str(instruction),
            "robot_state": model_view(state, self.config["robot_spec"]),
            "robot_spec": copy.deepcopy(self.config["robot_spec"]),
            "execution_feedback": feedback,
            "budget": {
                **{k: v for k, v in budget.items() if k != "camera_geometry"},
                "remaining_model_calls": self.config["max_calls"] - call,
            },
        }
        if "camera_geometry" in budget:
            observation["camera_geometry"] = budget["camera_geometry"]
        if self.config["memory"]:
            observation["episode_memory"] = {
                "notes": self.memory.scratchpad,
                "recent_turns": self.memory.history,
            }
            observation["replan_context"] = {
                "recent_failures": self.memory.failures,
                "consecutive_no_progress": self.memory.no_progress_streak,
            }
        content = [{"type": "text", "text": canonical(observation)}]
        image_paths = []
        for previous in self.memory.image_history:
            content.append({"type": "text", "text": f"Previous observation, call {previous['call']}"})
            for name, path_str in previous["images"].items():
                idx = len(image_paths)
                image_paths.append(Path(path_str))
                content.extend([
                    {"type": "text", "text": "Camera: " + name},
                    {"type": "image_url", "image_url": {"url": f"image:{idx}"}},
                ])
        content.append({"type": "text", "text": f"Current observation, call {call}"})
        hashes = {}
        current_paths = {}
        for name, img in views.items():
            data = rgb_png(img)
            digest_hex = hashlib.sha256(data).hexdigest()
            hashes[name] = digest_hex
            path = self.image_dir / f"{call:04d}-{name}-{digest_hex[:12]}.png"
            if not path.exists():
                path.write_bytes(data)
            if call == 0:
                (self.trace_dir / f"first-{name}.png").write_bytes(data)
            idx = len(image_paths)
            image_paths.append(path)
            current_paths[name] = str(path)
            content.extend([
                {"type": "text", "text": "Camera: " + name},
                {"type": "image_url", "image_url": {"url": f"image:{idx}"}},
            ])
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": content},
        ]
        return messages, image_paths, current_paths, observation, hashes

    def decide(self, instruction, state, views, feedback, budget):
        feedback = feedback_view(feedback)
        self.memory.feedback(feedback)
        call = self.memory.calls
        if call >= self.config["max_calls"]:
            self.memory.pending = {
                "command_id": call,
                "program": "give_up()",
                "memory": self.memory.scratchpad,
            }
            return wire("command", {
                "kind": "give_up",
                "targets": {},
                "command_id": call,
                "reason": "model_call_budget",
            })
        messages, image_paths, current_paths, observation, hashes = self._build_request(
            instruction, state, views, feedback, budget
        )
        parameters = self._parameters()
        request_record = {
            "messages": messages,
            "images": [path.name for path in image_paths],
            "parameters": parameters,
        }
        request_dir = self.trace_dir / "requests"
        request_dir.mkdir(exist_ok=True)
        with (request_dir / f"{call:04d}.json").open("x") as out:
            out.write(canonical(request_record))
        started = time.monotonic()
        answer = self.channel.invoke({"messages": messages, "images": image_paths}, parameters=parameters)
        provenance = dict(getattr(self.channel, "provenance", {}) or {})
        responder = (
            provenance.get("model"),
            provenance.get("response_model"),
            provenance.get("system_fingerprint"),
        )
        if self.responder is not None and responder != self.responder:
            raise ValueError("model response identity changed")
        self.responder = responder
        message = answer["message"]
        raw = message.get("content") or ""
        finish_reason = provenance.get("finish_reason")
        notes = ""
        status = "compiled"
        error = None
        requested_program = None
        parse_mode = None
        try:
            if finish_reason is not None and finish_reason != "stop":
                raise ValueError("model output did not finish normally")
            value, parse_mode = extract_decision(raw)
            if parse_mode != "direct" and self.config["feedback_protocol"] == "A":
                raise ValueError("protocol A accepts only a reply that is one JSON object")
            if not isinstance(value, dict) or set(value) != {"program", "memory"} or not isinstance(value["memory"], str):
                raise ValueError("invalid response object")
            program, notes = value["program"], value["memory"]
            requested_program = program
            command = parse_program(program, state)
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            program = "hold(steps=1)"
            command = parse_program(program, state)
            status, error = "invalid_program_hold", str(exc)
            notes = self.memory.scratchpad
            command.update(
                validation_error=error,
                requested_program=requested_program if isinstance(requested_program, str) else None,
            )
        command["command_id"] = call
        wire("command", command)
        self.memory.pending = {
            "command_id": call,
            "program": requested_program if isinstance(requested_program, str) else program,
            "memory": notes[: self.config["scratchpad_chars"]],
        }
        self.memory.calls += 1
        if self.config["image_history_turns"] == 2:
            self.memory.image_history = [{"call": call, "images": current_paths}]
        trace = {
            "call": call,
            "at": time.time(),
            "status": status,
            "error": error,
            "observation": observation,
            "image_sha256": hashes,
            "raw_response": raw,
            "response_parse": parse_mode,
            "program": program,
            "command": command,
            "reasoning": message.get("reasoning", message.get("reasoning_content")),
            "finish_reason": finish_reason,
            "usage": answer.get("usage"),
            "latency_seconds": time.monotonic() - started,
            "request_sha256": hashlib.sha256(canonical(request_record).encode()).hexdigest(),
        }
        with (self.trace_dir / "decisions.jsonl").open("a") as out:
            out.write(json.dumps(trace, allow_nan=False) + "\n")
        return command

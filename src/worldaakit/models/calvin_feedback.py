"""Responses API policy for CALVIN measured-feedback commands."""

import json
from typing import ClassVar

from worldaakit import ModelAdapter, Option
from worldaakit.api.http import HttpClient, image_data_uri
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.protocols.calvin_feedback import ROBOT_CALVIN_FEEDBACK, SCHEMA

SYSTEM = """You control a simulated Franka arm using two RGB cameras and measured robot state.
Complete the task with deliberate physical actions. No object poses, depth, task recipe,
reward or success oracle is supplied. Infer objects and contact from the images.
The first image is the static view, the second the wrist view. Image pixel coordinates
always refer to ORIGINAL sizes (200x200 static, 84x84 wrist), even when displayed enlarged.
An extra static coordinate grid is just the same RGB image with ticks and measured TCP.
WORLD xyz is in metres, +Z upward. Positive world Z rotation is counterclockwise viewed
from above. Orientations are of the TCP, not the camera or robot flange.

Return the required JSON describing ONE command, never a sequence of low-level deltas.
move: set EITHER target_xyz_m OR target_static_pixel_uv plus target_z_m. Pixel mode
intersects that static-camera ray with the horizontal plane at YOUR chosen world Z.
It uses camera calibration, NOT depth or an object detector: choose the height carefully.
Use the measured TCP pixel and image grid to identify where the fingers actually are.
For example, keep current Z to move sideways; infer a contact height visually rather than
assuming a pixel gives depth. A surface pixel and its desired TCP contact point may differ.
Omit position (all position fields null) for a pure orientation/gripper command.
Set EITHER target_rpy_rad (absolute XYZ Euler, Rz Ry Rx) OR world_rotation_vector_rad
(axis-angle rotation vector, applied to the MEASURED orientation in world coordinates).
Leave both null to preserve measured orientation. Set gripper to +1 open, -1 close,
or null to preserve the last command. hold uses hold_steps 1..30.
Only the benchmark ends the subtask at native success or the 360-native-step limit.
There is no give_up, done or model-declared success command. Continue acting or holding
until the benchmark stops. A visibly small movement may not satisfy the task.
All fields must appear; unused numeric/vector fields are null, unused hold_steps is 0.

The non-learned servo executes bounded smooth absolute TCP targets then returns images.
It has no grasp, pick, place, collision-avoidance or task-solving skills. Max translation
per command is 0.20 m, max rotation 1.6 rad; large targets are REJECTED, not clipped.
Every native step, including settling and gripper motion, consumes the 360-step budget.
It preserves the old gripper during arm movement, then applies the requested gripper
only when the arm reaches its target. Separate approach, close, lift, move and release
when appropriate; use visual feedback to verify progress. Gripper closing alone is not
proof of grasp. For tasks that manipulate an object on a surface, consider whether it
must be released and supported before the task is actually complete.

Inspect execution_feedback: pose_reached, position/orientation error, gripper state,
actual displacement and servo_stalled/servo_timeout. An accepted command is NOT proof
of reaching the target. A stall has no inferred cause; reconsider geometry, approach or
orientation instead of repeatedly commanding an unreachable pose. Near contact use small
changes. Your memory and recent measured feedback are episode-local. Never claim task
success without visual evidence; scoring is performed separately by the simulator.
"""
SYSTEM += """\nEXACT JSON FORMAT: use key command, not action. Include memory even when empty.
Example of a valid hold (replace values/command deliberately for your chosen action):
{"command":"hold","target_xyz_m":null,"target_static_pixel_uv":null,"target_z_m":null,"target_rpy_rad":null,"world_rotation_vector_rad":null,"gripper":null,"hold_steps":1,"memory":""}
Use only these nine keys. For move, hold_steps=0; every unused motion field is null.
memory contains your concise observed progress and next intention, not an action list.
"""


class CalvinFeedbackResponses(ModelAdapter):
    id = "calvin-feedback-responses"
    name = "CALVIN measured-feedback controller (Responses API)"
    protocol = ROBOT_CALVIN_FEEDBACK
    options: ClassVar = {
        "base_url": Option(str),
        "served_model": Option(str),
        "reasoning_effort": Option(str, default="high"),
        "max_output_tokens": Option(int, default=32768),
    }

    def start(self, context):
        super().start(context)
        self.client = HttpClient(
            self.option("base_url"),
            api_key_env=self.options.get("api_key_env", "CALVIN_API_KEY"),
            timeout=self.options.get("request_timeout_seconds", 900),
            use_proxy=False,
        )
        self.previous = []

    def reset(self, session_id):
        self.previous = []

    def predict(self, request):
        inputs = request.inputs
        observation = json.dumps(inputs["observation"].data, allow_nan=False)
        content = [
            {
                "type": "input_text",
                "text": "Task: "
                + inputs["prompt"].data
                + "\nObservation: "
                + observation,
            }
        ]
        if self.previous:
            content.append(
                {
                    "type": "input_text",
                    "text": "PREVIOUS decision RGB images (before your last command):",
                }
            )
            content.extend(self.previous)
        content.append(
            {
                "type": "input_text",
                "text": "CURRENT static RGB, wrist RGB, then static coordinate-grid copy:",
            }
        )
        images = [
            {
                "type": "input_image",
                "image_url": image_data_uri(inputs[key].uri),
                "detail": "high",
            }
            for key in ("image", "wrist_image", "grid")
        ]
        content.extend(images)
        model = self.option("served_model")
        response = self.client.json(
            "POST",
            "/responses",
            {
                "model": model,
                "instructions": SYSTEM,
                "input": [{"role": "user", "content": content}],
                "reasoning": {"effort": self.option("reasoning_effort")},
                "max_output_tokens": self.option("max_output_tokens"),
                "store": False,
                "stream": False,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "calvin_command",
                        "strict": True,
                        "schema": SCHEMA,
                    }
                },
            },
        )
        if response.get("model") != model or response.get("status") != "completed":
            raise ValueError(
                "CALVIN policy needs a completed response from the configured model"
            )
        command = "".join(
            part["text"]
            for item in response["output"]
            if item.get("type") == "message" and item.get("role") == "assistant"
            for part in item["content"]
            if part.get("type") == "output_text"
        )
        if not command.strip():
            raise ValueError("CALVIN policy returned no command text")
        self.previous = images[:2]
        return ArtifactBundle(
            request.case_id,
            {"command": Artifact.value("core.text", command)},
            request_id=request.id,
            usage=response.get("usage") or {},
            provenance={"model": model, "response_id": response.get("id")},
        )

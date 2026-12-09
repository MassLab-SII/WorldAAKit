from dataclasses import replace

from ..contracts import Port
from .base import Protocol

GENERATION_TEXT_TO_IMAGE = Protocol(
    "generation.text_to_image", {"prompt": "core.text"}, {"image": "core.image"}
)
GENERATION_TEXT_TO_VIDEO = Protocol(
    "generation.text_to_video", {"prompt": "core.text"}, {"video": "core.video"}
)
GENERATION_IMAGE_TEXT_TO_VIDEO = Protocol(
    "generation.image_text_to_video",
    {"prompt": "core.text", "image": "core.image"},
    {"video": "core.video"},
)

# A named action space supplies the units and component order of each step.
_TRAJECTORY = {
    "type": "object",
    "required": ["space", "steps"],
    "properties": {
        "space": {"type": "string", "minLength": 1},
        "steps": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "array", "minItems": 1, "items": {"type": "number"}},
        },
    },
}

GENERATION_ACTION_TO_VIDEO = Protocol(
    "generation.action_to_video",
    {
        "image": "core.image",
        "prompt": "core.text?",
        "actions": Port("control.action_trajectory", schema=_TRAJECTORY),
    },
    {"video": "core.video"},
    description="A first frame and a named action space with one vector per step. Providers limited to a "
    "particular control convention publish a separate named contract.",
)
_VEC4 = {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}}
_C2W = {"type": "array", "minItems": 4, "maxItems": 4, "items": _VEC4}


class CameraToVideo(Protocol):
    def inputs_for_frames(self, frames: int):
        """Ports of a benchmark that supplies exactly this many camera poses."""
        if type(frames) is not int or frames < 1:
            raise ValueError("camera frame count must be a positive integer")
        camera = self.inputs["camera"]
        return {**self.inputs, "camera": replace(camera, constraints={**camera.constraints, "frames": frames})}

    @staticmethod
    def frame_count_error(frames, layout):
        first, step = layout.get("first"), layout.get("step")
        if type(first) is not int or first < 1 or type(step) is not int or step < 1:
            raise ValueError("camera_frame_counts requires positive integers for first and step")
        if type(frames) is not int or frames < first or (frames - first) % step:
            return f"camera trajectory has {frames} frames; endpoint accepts {first} + {step}*n frames"
        return None

    def binding_error(self, endpoint, benchmark):
        camera = benchmark.inputs.get("camera")
        frames = camera.constraints.get("frames") if camera is not None else None
        layout = endpoint.constraints.get("camera_frame_counts")
        if frames is not None and layout is not None:
            return self.frame_count_error(frames, layout)
        return None

    def validate_call(self, request):
        camera = request.inputs["camera"].data
        if not isinstance(camera, dict):
            raise ValueError("camera must carry inline extrinsics_c2w and intrinsics")
        poses, intrinsics = camera["extrinsics_c2w"], camera["intrinsics"]
        if len(poses) != len(intrinsics):
            raise ValueError("each camera pose needs one set of intrinsics")
        if any(
            abs(value - int(i == j)) > 1e-5 for i, row in enumerate(poses[0]) for j, value in enumerate(row)
        ):
            raise ValueError("the initial relative camera pose must be the identity")
        if any(pose[3] != [0, 0, 0, 1] for pose in poses):
            raise ValueError("camera extrinsics must be homogeneous camera-to-world matrices")
        if any(fx <= 0 or fy <= 0 for fx, fy, _, _ in intrinsics):
            raise ValueError("camera focal lengths must be positive")


GENERATION_CAMERA_TO_VIDEO = CameraToVideo(
    "generation.camera_to_video",
    {
        "image": "core.image",
        "prompt": "core.text?",
        "camera": Port(
            "control.camera_trajectory",
            schema={
                "type": "object",
                "required": ["extrinsics_c2w", "intrinsics"],
                "properties": {
                    "extrinsics_c2w": {"type": "array", "minItems": 1, "items": _C2W},
                    "intrinsics": {"type": "array", "minItems": 1, "items": _VEC4},
                },
            },
        ),
    },
    {"video": "core.video"},
    description="One relative camera-to-world matrix and [fx, fy, cx, cy] in source pixels per frame, "
    "one pose per frame at the requested playback FPS, starting at the identity pose. Camera axes are right, down, forward.",
)

GENERATION_IMAGE_TEXT_TO_IMAGE = Protocol(
    "generation.image_text_to_image",
    {"image": "core.image", "instruction": "core.text", "references": "core.image[]?"},
    {"image": "core.image"},
    description="Edit an image as instructed, optionally conditioned on reference images.",
)

GENERATION_VIDEO_TEXT_TO_VIDEO = Protocol(
    "generation.video_text_to_video",
    {"video": "core.video", "instruction": "core.text"},
    {"video": "core.video"},
    description="Edit a source video as instructed.",
)


GENERATION_VIDEO_TEXT_REFERENCE_TO_VIDEO = Protocol(
    "generation.video_text_reference_to_video",
    {"video": "core.video", "instruction": "core.text", "references": "core.image[]"},
    {"video": "core.video"},
    description="Edit a video using the supplied reference images and instruction.",
)

GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT = Protocol(
    "generation.worldolympiad.chunked_rollout",
    {
        "chunks": Port(
            "core.json",
            schema={
                "type": "object",
                "required": ["chunks"],
                "properties": {
                    "chunks": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["chunk_index", "prompt", "action", "start_sec", "end_sec"],
                            "properties": {
                                "chunk_index": {"type": "integer"},
                                "prompt": {"type": "string"},
                                "start_sec": {"type": ["number", "null"], "minimum": 0},
                                "end_sec": {"type": ["number", "null"], "minimum": 0},
                            },
                        },
                    },
                },
            },
        )
    },
    {
        "video": "core.video",
        "timestamps": Port(
            "core.json",
            schema={
                "type": "object",
                "required": ["chunks"],
                "properties": {
                    "chunks": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["chunk_index", "generated_start_sec", "generated_end_sec"],
                            "properties": {
                                "chunk_index": {"type": "integer"},
                                "generated_start_sec": {"type": "number", "minimum": 0},
                                "generated_end_sec": {"type": "number", "exclusiveMinimum": 0},
                            },
                        },
                    },
                },
            },
        ),
    },
)

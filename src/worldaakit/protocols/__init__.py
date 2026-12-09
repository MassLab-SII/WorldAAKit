"""Shared call and service contracts. Plugins can publish their own Protocol objects."""

from typing import Any

from .base import Protocol
from .calvin_feedback import ROBOT_CALVIN_FEEDBACK
from .chat import CHAT, CHAT_MESSAGES
from .generation import (
    GENERATION_ACTION_TO_VIDEO,
    GENERATION_CAMERA_TO_VIDEO,
    GENERATION_IMAGE_TEXT_TO_IMAGE,
    GENERATION_IMAGE_TEXT_TO_VIDEO,
    GENERATION_TEXT_TO_IMAGE,
    GENERATION_TEXT_TO_VIDEO,
    GENERATION_VIDEO_TEXT_REFERENCE_TO_VIDEO,
    GENERATION_VIDEO_TEXT_TO_VIDEO,
    GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT,
)
from .robot import (
    ROBOT_CALVIN_REL_EEF,
    ROBOT_DROID_JOINT_POSITION,
    ROBOT_LIBERO_OSC_POSE,
    ROBOT_LIBERO_OSC_POSE_JOINTS,
    ROBOT_ROBODOJO_EEF,
    ROBOT_ROBODOJO_JOINT,
    ROBOT_ROBOTWIN_EEF,
    ROBOT_ROBOTWIN_JOINT,
)

TEXT_TO_IMAGE = GENERATION_TEXT_TO_IMAGE
TEXT_TO_VIDEO = GENERATION_TEXT_TO_VIDEO
IMAGE_TEXT_TO_VIDEO = GENERATION_IMAGE_TEXT_TO_VIDEO
CAMERA_TO_VIDEO = GENERATION_CAMERA_TO_VIDEO
ACTION_TO_VIDEO = GENERATION_ACTION_TO_VIDEO
IMAGE_EDIT = GENERATION_IMAGE_TEXT_TO_IMAGE
VIDEO_EDIT = GENERATION_VIDEO_TEXT_TO_VIDEO

SERVICE_OPENAI_CHAT_COMPLETIONS = Protocol(
    "service.openai_chat_completions",
    kind="service",
    constraints={"type": "object", "additionalProperties": False},
    description="An OpenAI-compatible chat completions API that an agent harness calls itself. "
    "The service spec is an `endpoint` (the API root, e.g. .../v1), the "
    "`served_model` to request and, unless the API is keyless, the `api_key_env` "
    "variable holding its credential. The harness sends its own prompts and "
    "sampling settings.",
)


def service(protocol: str, **constraints: Any) -> dict[str, Any]:
    """A service endpoint: an external service, speaking the API named ``protocol``, that an
    official harness calls itself (``ModelAdapter.service_spec`` says where), with the static
    values that harness checks as ``constraints``."""
    return {"protocol": protocol, "kind": "service", "constraints": dict(constraints)}


OPENAI_ENDPOINT = SERVICE_OPENAI_CHAT_COMPLETIONS

DEMO_ECHO = Protocol("demo.echo", {"prompt": "core.text"}, {"answer": "core.text"})

__all__ = [
    "ACTION_TO_VIDEO",
    "CAMERA_TO_VIDEO",
    "CHAT",
    "CHAT_MESSAGES",
    "DEMO_ECHO",
    "GENERATION_ACTION_TO_VIDEO",
    "GENERATION_CAMERA_TO_VIDEO",
    "GENERATION_IMAGE_TEXT_TO_IMAGE",
    "GENERATION_IMAGE_TEXT_TO_VIDEO",
    "GENERATION_TEXT_TO_IMAGE",
    "GENERATION_TEXT_TO_VIDEO",
    "GENERATION_VIDEO_TEXT_REFERENCE_TO_VIDEO",
    "GENERATION_VIDEO_TEXT_TO_VIDEO",
    "GENERATION_WORLDOLYMPIAD_CHUNKED_ROLLOUT",
    "IMAGE_EDIT",
    "IMAGE_TEXT_TO_VIDEO",
    "OPENAI_ENDPOINT",
    "ROBOT_CALVIN_FEEDBACK",
    "ROBOT_CALVIN_REL_EEF",
    "ROBOT_DROID_JOINT_POSITION",
    "ROBOT_LIBERO_OSC_POSE",
    "ROBOT_LIBERO_OSC_POSE_JOINTS",
    "ROBOT_ROBODOJO_EEF",
    "ROBOT_ROBODOJO_JOINT",
    "ROBOT_ROBOTWIN_EEF",
    "ROBOT_ROBOTWIN_JOINT",
    "SERVICE_OPENAI_CHAT_COMPLETIONS",
    "TEXT_TO_IMAGE",
    "TEXT_TO_VIDEO",
    "VIDEO_EDIT",
    "Protocol",
    "service",
]

from __future__ import annotations
from worldaakit.contracts import Port
from worldaakit.protocols.base import Protocol

VISION_CHAT = Protocol(
    "understanding.vision_chat",
    {"prompt": "core.text", "system": "core.text?", "images": "core.image[]?", "video": "core.video?"},
    {"text": "core.text",
     "scores": Port("core.scores", required=False,
                    schema={"type": "object", "additionalProperties": {"type": "number"}})},
    parameters={
        "type": "object", "additionalProperties": False,
        "properties": {
            "temperature": {"type": "number", "minimum": 0},
            "max_tokens": {"type": "integer", "minimum": 1},
            "seed": {"type": "integer", "minimum": 0},
            # The reply's first token is scored against each candidate: scores = {candidate: log-probability}.
            "candidates": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        },
    },
    description="One user turn (text, images and/or a video) to a text reply; the media precede the "
                "prompt in the turn (images, then the video). With `candidates`, also the log-probability "
                "of each candidate as the first token of the reply.",
)

INTERLEAVED_VISION_CHAT = Protocol(
    "understanding.interleaved_vision_chat",
    {
        "content": Port(
            "core.json",
            schema={
                "type": "array",
                "minItems": 1,
                "items": {
                    "oneOf": [
                        {
                            "type": "object",
                            "required": ["type", "text"],
                            "properties": {
                                "type": {"const": "text"},
                                "text": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                        {
                            "type": "object",
                            "required": ["type", "index"],
                            "properties": {
                                "type": {"enum": ["image", "video"]},
                                "index": {"type": "integer", "minimum": 0},
                                "frame_labels": {"type": "boolean"},
                            },
                            "additionalProperties": False,
                        },
                    ]
                },
            },
        ),
        "images": "core.image[]?",
        "videos": "core.video[]?",
    },
    {"text": "core.text", "raw_text": "core.text?", "trace": "core.json?"},
    parameters=VISION_CHAT.parameters,
    description="Ordered text and zero-based image/video references; preprocessing belongs to the model.",
)

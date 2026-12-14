from dataclasses import replace

from ..contracts import Port
from .base import Protocol

# A conversation in the OpenAI chat-completions message format, kept as the caller wrote it: tool
# call ids, argument strings and tool results pass unchanged. An image part refers to an entry of
# ``images`` by its url ``image:<index>``; the entry is the encoded image, sent byte for byte.
CHAT_MESSAGES = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "required": ["role"],
        "properties": {"role": {"enum": ["system", "developer", "user", "assistant", "tool"]}},
    },
}


class Chat(Protocol):
    def flags(self, *names):
        selected = super().flags(*names)
        usage = replace(self.outputs["usage"], required="usage" in names)
        return replace(selected, outputs={**self.outputs, "usage": usage})

    def validate_call(self, request):
        messages = request.inputs["messages"].data
        required = set()
        if "tools" in request.inputs or any(m["role"] == "tool" or m.get("tool_calls") for m in messages):
            required.add("tools")
        if sum(m["role"] == "user" for m in messages) > 1 or any(m["role"] == "assistant" for m in messages):
            required.add("multi_turn")
        image_parts = 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            seen_text = False
            for part in content:
                kind = part["type"]
                if kind == "text":
                    seen_text = True
                elif kind in ("image_url", "video_url"):
                    media = kind[:-4]
                    required.add(media)
                    if media == "image":
                        image_parts += 1
                    url = part[kind]["url"]
                    if url.startswith(media + ":"):
                        index = url[len(media) + 1 :]
                        if not index.isdecimal() or int(index) >= len(request.inputs.get(media + "s", ())):
                            raise ValueError(f"chat: invalid {kind} artifact reference {url!r}")
                    if seen_text:
                        required.add("interleaved")
                    if part.get("frame_labels"):
                        required.add("frame_labels")
                else:
                    raise ValueError(f"chat: unsupported content type {kind!r}")
        if image_parts > 1:
            required.add("multi_image")
        missing = required - self.features
        if missing:
            raise ValueError(f"chat: unsupported flags {', '.join(sorted(missing))}")

    def validate_reply(self, request, bundle):
        if "usage" in self.features and "usage" in request.outputs:
            if "usage" not in bundle.outputs or not bundle.outputs["usage"].data:
                raise ValueError("chat: expected nonempty provider usage")


CHAT = Chat(
    "chat",
    {
        "messages": Port("core.json", schema=CHAT_MESSAGES),
        "images": "core.image[]?",
        "videos": "core.video[]?",
        "tools": Port("core.json", required=False, schema={"type": "array", "items": {"type": "object"}}),
    },
    {
        "message": Port(
            "core.json",
            schema={
                "type": "object",
                "required": ["role"],
                "properties": {"role": {"const": "assistant"}},
                "anyOf": [
                    {"required": ["content"], "properties": {"content": {"type": "string"}}},
                    {
                        "required": ["tool_calls"],
                        "properties": {"tool_calls": {"type": "array", "minItems": 1}},
                    },
                ],
            },
        ),
        "usage": Port("core.json", required=False, schema={"type": "object"}),
    },
    parameters={
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "temperature": {"type": "number", "minimum": 0},
            "max_tokens": {"type": "integer", "minimum": 1},
            "seed": {"type": "integer", "minimum": 0},
            "reasoning_effort": {"type": "string"},
            "tool_choice": {"type": ["string", "object"]},
            "parallel_tool_calls": {"type": "boolean"},
        },
    },
    available_flags=(
        "image",
        "multi_image",
        "video",
        "interleaved",
        "frame_labels",
        "multi_turn",
        "tools",
        "usage",
    ),
    description="A multi-turn, multimodal conversation with optional tools to the next assistant "
    "message. `messages` and `tools` follow the OpenAI chat-completions format; an image "
    "part's url `image:<i>` names the i-th of `images`, sent with its encoded bytes. The "
    "answer is the assistant message as the model produced it (content, reasoning, "
    "tool_calls with their ids and argument strings) and the provider's `usage`; the "
    "answer's provenance records the response model, id, finish_reason and "
    "system_fingerprint.",
)


def user_message(parts):
    """Encode ordered text and media indices as one user turn."""
    content = []
    for part in parts:
        kind = part["type"]
        if kind == "text":
            content.append(part)
        else:
            tag = kind + "_url"
            content.append(
                {
                    "type": tag,
                    tag: {"url": f"{kind}:{part['index']}"},
                    **({"frame_labels": True} if kind == "video" and part.get("frame_labels") else {}),
                }
            )
    return [{"role": "user", "content": content}]


def ordered_parts(message):
    """Decode one chat turn, preserving media positions and requested frame labels."""
    content = message["content"]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    parts = []
    for part in content:
        kind = part["type"]
        if kind == "text":
            parts.append(part)
            continue
        media = {"image_url": "image", "video_url": "video"}[kind]
        prefix, index = part[kind]["url"].split(":", 1)
        if prefix != media or not index.isdecimal():
            raise ValueError(f"expected a {media} artifact reference")
        parts.append(
            {
                "type": media,
                "index": int(index),
                **({"frame_labels": True} if part.get("frame_labels") else {}),
            }
        )
    return parts

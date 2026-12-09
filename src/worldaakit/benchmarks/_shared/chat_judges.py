"""Private chat scorers and their single-turn inputs."""
from pathlib import Path
import time
from typing import Any

from worldaakit.api.chat import ParallelChat
from worldaakit.api.openai_chat import OpenAIConnection
from worldaakit.contracts import Artifact, ArtifactBundle, Request
from worldaakit.protocols import CHAT
from .judge_formats import VISION_CHAT


def _text(artifact: Artifact) -> str:
    if artifact.data is not None:
        return str(artifact.data)
    return Path(artifact.uri).read_text(encoding="utf-8")


def _file(artifact: Artifact, kind: str) -> Path:
    if not artifact.uri:
        raise ValueError(f"chat {kind} inputs must be files, not inline data")
    path = Path(artifact.uri)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"chat {kind} input missing or empty: {path}")
    return path


def conversation(request: Request) -> list[dict[str, Any]]:
    """The request as messages: ``[{"role", "content": [{"type": "text"|"image"|"video", ...}]}]``."""
    messages = []
    system = request.inputs.get("system")
    if system is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": _text(system)}]})
    content: list[dict[str, Any]] = []
    for image in request.inputs.get("images", ()):
        content.append({"type": "image", "path": _file(image, "image")})
    video = request.inputs.get("video")
    if video is not None:
        content.append({"type": "video", "path": _file(video, "video")})
    content.append({"type": "text", "text": _text(request.inputs["prompt"])})
    messages.append({"role": "user", "content": content})
    return messages


class ChatJudge(ParallelChat):
    """Turn a private scoring request into messages and preserve its requested scores."""

    protocol = VISION_CHAT

    def predict(self, request: Request) -> ArtifactBundle:
        if self.context is None:
            raise RuntimeError("judge must be started before prediction")
        started = time.monotonic()
        messages = conversation(request)
        reply = self.complete(messages, dict(request.parameters), request)
        outputs = {"text": Artifact.value("core.text", str(reply.text))}
        if "scores" in request.outputs and reply.scores is not None:
            outputs["scores"] = Artifact.value("core.scores", {str(key): float(value)
                                                               for key, value in reply.scores.items()})
        return ArtifactBundle(request.case_id, outputs=outputs, request_id=request.id,
                              timings={"inference_seconds": time.monotonic() - started},
                              usage=dict(reply.usage),
                              provenance={"model": self.id, **reply.provenance})


class OpenAIChat(OpenAIConnection, ChatJudge):
    id = "openai-chat"
    endpoints = {"default": VISION_CHAT, "chat": CHAT.flags(*CHAT.available_flags)}

    def predict(self, request):
        if request.endpoint == "chat":
            return super().predict(request)
        return ChatJudge.predict(self, request)

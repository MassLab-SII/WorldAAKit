"""Project a single-turn local backend's reply onto the public chat contract."""

from pathlib import Path
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.protocols import CHAT
from worldaakit.protocols.chat import ordered_parts


class ChatAnswer:
    protocol = CHAT.flags("image", "multi_image", "video", "interleaved")
    endpoints = {}

    def predict(self, request):
        messages = []
        for message in request.inputs["messages"].data:
            parts = []
            for part in ordered_parts(message):
                kind = part["type"]
                if kind == "text":
                    parts.append(part)
                else:
                    media = request.inputs[kind + "s"][part["index"]]
                    parts.append({"type": kind, "path": Path(media.uri)})
            messages.append({"role": message["role"], "content": parts})
        reply = self.complete(messages, dict(request.parameters), request)
        outputs = {"message": Artifact.value("core.json", {"role": "assistant", "content": reply.text})}
        if "usage" in request.outputs:
            outputs["usage"] = Artifact.value("core.json", dict(reply.usage))
        return ArtifactBundle(
            request.case_id,
            outputs=outputs,
            request_id=request.id,
            usage=dict(reply.usage),
            provenance={"model": self.id, **reply.provenance},
        )

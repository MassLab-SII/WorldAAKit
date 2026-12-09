"""DreamGen Qwen scoring with ordered RGB frames and resumable sampling state."""
import base64
from dataclasses import replace

from worldaakit.adapter import ModelAdapter
from worldaakit.api.qwen25_vl import Qwen25Weights, generate, media_inputs, media_parts, seed_generator
from ..._shared.judge_formats import INTERLEAVED_VISION_CHAT


class DreamGenQwenJudge(Qwen25Weights, ModelAdapter):
    id = "qwen2.5-vl-7b"
    endpoints = {
        "default": INTERLEAVED_VISION_CHAT.endpoint(
            inputs={**INTERLEAVED_VISION_CHAT.inputs,
                    "content": replace(INTERLEAVED_VISION_CHAT.inputs["content"],
                                       constraints={"frame_labels": False, "supports_images": True, "supports_video": True}, schema={
                        **INTERLEAVED_VISION_CHAT.inputs["content"].schema,
                        "items": {"allOf": [INTERLEAVED_VISION_CHAT.inputs["content"].schema["items"],
                                            {"properties": {"frame_labels": {"const": False}}}]},
                    }), "sampling_state": "core.json?"},
            outputs={"text": "core.text", "sampling_state": "core.json"}, parameters={
            "type": "object", "additionalProperties": False,
            "properties": {"max_tokens": {"type": "integer", "minimum": 1},
                           "seed": {"type": "integer", "minimum": 0}},
        }),
    }

    def predict(self, request):
        import torch

        state = request.inputs.get("sampling_state")
        if state is not None and state.data:
            if request.parameters.get("seed") is not None and torch.cuda.is_available():
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            restore_state(torch, state.data)
        else:
            seed_generator(torch, request.parameters.get("seed"))
        content = media_parts(request.inputs["content"].data, request.inputs)
        messages = [{"role": "user", "content": content}]
        images, videos = media_inputs(messages, has_video=bool(request.inputs.get("videos")))
        reply = generate(self.processor, self.model, messages, images, videos, request.parameters.get("max_tokens", 4))
        result = {"text": reply.text}
        if "sampling_state" in request.outputs:
            result["sampling_state"] = sampling_state(torch)
        return result


def sampling_state(torch):
    def encode(value):
        return base64.b64encode(bytes(value.cpu().tolist())).decode("ascii")
    return {"cpu": encode(torch.get_rng_state()),
            "cuda": [encode(state) for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}


def restore_state(torch, state):
    def decode(value):
        return torch.tensor(list(base64.b64decode(value)), dtype=torch.uint8)
    torch.set_rng_state(decode(state["cpu"]))
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("sampling state requires the same number of GPUs per replica")
        torch.cuda.set_rng_state_all([decode(value) for value in state["cuda"]])

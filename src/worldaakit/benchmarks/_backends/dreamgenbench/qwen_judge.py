"""DreamGen Qwen scoring with ordered RGB frames and resumable sampling state."""
import base64
from dataclasses import replace

from worldaakit.adapter import ModelAdapter
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime
from ..._shared.judge_formats import INTERLEAVED_VISION_CHAT


class DreamGenQwenJudge(ModelAdapter):
    id = "qwen2.5-vl-7b"
    name = "Qwen2.5-VL-7B-Instruct"
    version = "Qwen/Qwen2.5-VL-7B-Instruct+worldaakit3"
    options = {
        "checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/Qwen/Qwen2.5-VL-7B-Instruct"),
        "dtype": Option(str, default="auto"),
    }
    runtime = Runtime(
        environment="worldaakit-qwen25-vl", shard=True,
        imports=("torch", "transformers", "accelerate", "qwen_vl_utils", "torchvision", "decord", "PIL"),
        checks=("from transformers import Qwen2_5_VLForConditionalGeneration",),
        assets=("{checkpoint}",), variables=OFFLINE,
    )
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

    def start(self, context):
        super().start(context)
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        checkpoint = str(self.path("checkpoint"))
        dtype = self.option("dtype")
        if dtype not in {"auto", "bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be auto, bfloat16, float16 or float32")
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=dtype if dtype == "auto" else getattr(torch, dtype),
            device_map="auto", local_files_only=True, trust_remote_code=True).eval()

    def close(self):
        self.processor = self.model = None
        super().close()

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
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images, videos=videos, padding=True,
                                return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=int(request.parameters.get("max_tokens", 4)))
        tokens = [out[len(inp):] for inp, out in zip(inputs.input_ids, output, strict=True)]
        text = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
        result = {"text": text}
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


def media_parts(parts, inputs):
    content = []
    for part in parts:
        kind = part["type"]
        if kind == "text":
            content.append(dict(part))
        else:
            if part.get("frame_labels"):
                raise ValueError("Qwen2.5-VL does not implement frame_labels")
            artifact = inputs[kind + "s"][part["index"]]
            content.append({"type": kind, kind: str(artifact.uri)})
    return content


def media_inputs(messages, *, has_video):
    if has_video:
        from qwen_vl_utils import process_vision_info
        images, videos = process_vision_info(messages)
    else:
        import numpy as np
        from PIL import Image
        # Send the original RGB pixels to AutoProcessor without an extra resize.
        images = [np.array(Image.open(part["image"]).convert("RGB"))
                  for part in messages[-1]["content"] if part["type"] == "image"] or None
        videos = None
    return images, videos


def seed_generator(torch, seed):
    if seed is not None:
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

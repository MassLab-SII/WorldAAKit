"""Native Qwen2.5-VL processor and generation used with both chat and benchmark inputs."""
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime
from .chat import Reply, generation_finish_reason


class Qwen25Weights:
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

    def start(self, context):
        super().start(context)
        self.processor, self.model = load(str(self.path("checkpoint")), self.option("dtype"))

    def close(self):
        self.processor = self.model = None
        super().close()


def load(checkpoint, dtype):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if dtype not in {"auto", "bfloat16", "float16", "float32"}:
        raise ValueError("dtype must be auto, bfloat16, float16 or float32")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=dtype if dtype == "auto" else getattr(torch, dtype),
        device_map="auto", local_files_only=True, trust_remote_code=True).eval()
    return processor, model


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


def generate(processor, model, messages, images, videos, max_tokens, **video_kwargs):
    import torch

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, videos=videos, padding=True,
                       return_tensors="pt", **video_kwargs).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=int(max_tokens))
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, output, strict=True)]
    text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
    return Reply(text, provenance={"finish_reason": generation_finish_reason(trimmed[0], int(max_tokens), model)})

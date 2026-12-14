"""EWMBench caption scoring with the released frame-folder reader."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

from worldaakit.adapter import ModelAdapter
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime

SOURCE = {"id": "qwen25-frame-reader", "url": "https://github.com/AgibotTech/EWMBench.git",
          "revision": "3a5531c0e6b6be51431251ed5617b9e48c852098"}


class EWMCaptionJudge(ModelAdapter):
    id = "qwen2.5-vl-7b"
    name = "Qwen2.5-VL-7B-Instruct"
    version = "Qwen/Qwen2.5-VL-7B-Instruct+worldaakit3"
    options = {
        "checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/Qwen/Qwen2.5-VL-7B-Instruct"),
        "dtype": Option(str, default="auto"),
    }
    runtime = Runtime(
        environment="worldaakit-qwen25-vl", shard=True, sources=(SOURCE,),
        imports=("torch", "transformers", "accelerate", "qwen_vl_utils", "torchvision", "decord", "PIL"),
        checks=("from transformers import Qwen2_5_VLForConditionalGeneration",),
        assets=("{checkpoint}",), variables=OFFLINE,
    )
    endpoints = {
        "frames": {
            "protocol": "understanding.video_frames_chat",
            "inputs": {"frames": "core.image[]", "prompt": "core.text", "system": "core.text"},
            "outputs": {"text": "core.text"},
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "max_tokens": {"type": "integer", "minimum": 1, "default": 2048},
                "total_pixels": {"type": "integer", "minimum": 1, "default": 16056320},
                "min_pixels": {"type": "integer", "minimum": 1, "default": 12544},
            }},
        },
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

        reader_path = self.source_path(SOURCE["id"]) / "submodel/qwen_vl_utils/vision_process.py"
        parameters = request.parameters
        work_dir = self.context.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="qwen-frames-", dir=work_dir) as directory:
            # Keep the released reader's 30 FPS, frame selection, resizing and
            # fps metadata. File ports make the role cache hash every frame.
            for index, frame in enumerate(request.inputs["frames"]):
                Path(directory, f"{index:08d}{Path(frame.uri).suffix}").symlink_to(Path(frame.uri).resolve())
            spec = importlib.util.spec_from_file_location("_qwen_frame_reader", reader_path)
            reader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reader)
            messages = [
                {"role": "system", "content": request.inputs["system"].data},
                {"role": "user", "content": [
                    {"type": "text", "text": request.inputs["prompt"].data},
                    {"video": directory, "total_pixels": parameters["total_pixels"],
                     "min_pixels": parameters["min_pixels"]},
                ]},
            ]
            images, videos, kwargs = reader.process_vision_info([messages], return_video_kwargs=True)
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], images=images, videos=videos, padding=True,
                                    return_tensors="pt", **kwargs).to(self.model.device)
            with torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=int(parameters["max_tokens"]))
            tokens = [out[len(inp):] for inp, out in zip(inputs.input_ids, output, strict=True)]
            text = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
        return {"text": text}

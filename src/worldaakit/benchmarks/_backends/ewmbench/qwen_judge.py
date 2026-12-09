"""EWMBench caption scoring with the released frame-folder reader."""
import importlib.util
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from worldaakit.adapter import ModelAdapter
from worldaakit.api.qwen25_vl import Qwen25Weights, generate

SOURCE = {"id": "qwen25-frame-reader", "url": "https://github.com/AgibotTech/EWMBench.git",
          "revision": "3a5531c0e6b6be51431251ed5617b9e48c852098"}


class EWMCaptionJudge(Qwen25Weights, ModelAdapter):
    id = "qwen2.5-vl-7b"
    runtime = replace(Qwen25Weights.runtime, sources=(SOURCE,))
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

    def predict(self, request):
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
            reply = generate(self.processor, self.model, messages, images, videos, parameters["max_tokens"], **kwargs)
        return {"text": reply.text}

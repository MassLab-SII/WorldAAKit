"""Offline H3-Base generation: conditioner on GPU 1, denoiser/VAEs on GPU 0."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path

from worldaakit.adapter import AsyncModelAdapter
from worldaakit.api.http import HttpStatusError, HttpTransportError
from worldaakit.models._shared.video_api import VideoTaskClient, i2v_endpoints
from worldaakit.models._shared.video_evidence import checkpoint_identity
from worldaakit.models._shared.media import MediaModel, artifact_data, valid_file
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_VIDEO


class TextToVideo:
    protocol = TEXT_TO_VIDEO
    workflow = "t2va"

    @staticmethod
    def conditioning(request, prompt, parameters):
        return {"prompt": prompt}


class ImageToVideo:
    protocol = IMAGE_TEXT_TO_VIDEO
    workflow = "fl2va"

    @staticmethod
    def conditioning(request, prompt, parameters):
        from PIL import Image

        dimensions = {key: parameters[key] for key in ("height", "width", "num_frames") if key in parameters}
        with Image.open(artifact_data(request, "image")) as source:
            return {"prompt": prompt, **dimensions, "image": source.convert("RGB")}


_ROUTES = {"t2v": TextToVideo, "i2v": ImageToVideo}


def generation_kwargs(request):
    mode = request.endpoint
    if mode not in _ROUTES:
        raise ValueError(f"unsupported MiniMax-H3 endpoint: {mode}")
    if ("image" in request.inputs) != ("image" in _ROUTES[mode].protocol.inputs):
        raise ValueError(f"incompatible image input for MiniMax-H3 {mode}")
    p = request.parameters
    frames = int(p.get("frames", 124))
    if float(p.get("fps", 24)) != 24:
        raise ValueError("MiniMax-H3 generates at 24 FPS")
    if frames % 17 != 5 or not 5 <= frames / 24 <= 15:
        raise ValueError("MiniMax-H3 frames must be 17*n+5 and span 5 to 15 seconds")
    if p.get("negative_prompt") or any(
        p.get(key) is not None for key in ("guidance", "guidance_2")
    ):
        raise ValueError(
            "MiniMax-H3 is guidance-distilled; guidance and negative_prompt are unsupported"
        )
    kwargs = {
        "prompt": artifact_data(request, "prompt"),
        "num_frames": frames,
        "num_inference_steps": int(p.get("steps", 30)),
    }
    if kwargs["num_inference_steps"] < 2:
        raise ValueError("MiniMax-H3 steps must be at least 2")
    if (p.get("height") is None) != (p.get("width") is None):
        raise ValueError("MiniMax-H3 height and width must be provided together")
    for key in ("height", "width"):
        if p.get(key) is not None:
            value = int(p[key])
            if value <= 0 or value % 32:
                raise ValueError(
                    "MiniMax-H3 dimensions must be positive multiples of 32"
                )
            kwargs[key] = value
    return kwargs


def load_pipelines(checkpoint, mode, *, cpu_offload=True):
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    workflow = _ROUTES[mode].workflow
    blocks = ModularPipeline.from_pretrained(
        checkpoint,
        workflow=workflow,
        local_files_only=True,
    ).blocks
    # Keep keyframe resizing with the conditioner. Splitting out only the text
    # encoder would omit the normalized keyframes from FL2VA's vision prompt.
    frontend = deepcopy(blocks)
    names = list(blocks.sub_blocks)
    split = names.index("text_encoder") + 1
    for name in names[split:]:
        frontend.sub_blocks.pop(name)
    for name in names[:split]:
        blocks.sub_blocks.pop(name)

    pipelines = []
    for chain, device in ((frontend, "cuda:1"), (blocks, "cuda:0")):
        manager = ComponentsManager()
        pipe = chain.init_pipeline(checkpoint, components_manager=manager)
        pipe.load_components(
            dtype=torch.bfloat16,
            local_files_only=True,
            pretrained_model_name_or_path=checkpoint,
        )
        if cpu_offload:
            manager.enable_auto_cpu_offload(device=device, memory_reserve_margin="12GB")
        else:
            pipe.to(device)
        pipelines.append(pipe)
    return tuple(pipelines)


class MiniMaxH3(MediaModel):
    """Local H3-Base FL2VA weights, using Diffusers' T2VA/FL2VA workflows."""

    id = "minimax-h3"
    name = "MiniMax-H3 Base"
    default_checkpoint_repo = "MiniMaxAI/MiniMax-H3"
    endpoints = {
        name: route.protocol.endpoint(
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "seed": {"type": "integer"},
                    "frames": {"enum": list(range(124, 346, 17)), "default": 124},
                    "fps": {"const": 24, "default": 24},
                    "steps": {"type": "integer", "minimum": 2, "default": 30},
                    "guidance": {"type": "null", "default": None},
                    "guidance_2": {"type": "null", "default": None},
                    "negative_prompt": {"const": "", "default": ""},
                    **{
                        key: {
                            "type": ["integer", "null"],
                            "minimum": 32,
                            "multipleOf": 32,
                            "default": None,
                        }
                        for key in ("height", "width")
                    },
                },
                "allOf": [
                    {
                        "if": {
                            "required": [key],
                            "properties": {key: {"type": "integer"}},
                        },
                        "then": {
                            "required": [other],
                            "properties": {other: {"type": "integer"}},
                        },
                    }
                    for key, other in (("height", "width"), ("width", "height"))
                ],
            },
        )
        for name, route in _ROUTES.items()
    }
    options = {'cpu_offload': Option()}
    runtime = replace(
        MediaModel.runtime, gpus_per_replica=2,
        checks=("import torch, accelerate, cv2, imageio, imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()",
                "import torch; from diffusers import ComponentsManager, ModularPipeline, MiniMaxH3ModularPipeline; "
                "from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor; "
                "assert torch.cuda.is_available(), 'CUDA unavailable'"),
        assets=("{checkpoint}", *(f"{{checkpoint}}/{name}" for name in (
            "modular_model_index.json", "text_encoder", "tokenizer", "processor", "vae", "audio_vae",
            "transformer", "scheduler", "audio_scheduler"))),
    )
    output_name = "video"
    output_type = "core.video"
    output_suffix = ".mp4"
    output_mime = "video/mp4"
    tags = ("video-generation", "audio-generation")
    metadata = {
        "backend": "diffusers",
        "pipeline": "MiniMaxH3ModularPipeline",
        "workflow": {key: route.workflow for key, route in _ROUTES.items()},
    }

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("gpus_per_worker", 2)
        self.options.setdefault("cpu_offload", True)
        if self.options["gpus_per_worker"] != 2:
            raise ValueError("MiniMax-H3 requires gpus_per_worker=2")

    def _load_generator(self, request):
        generation_kwargs(request)
        import torch
        from diffusers.utils import export_to_video
        route = _ROUTES[request.endpoint]

        if torch.cuda.device_count() != 2:
            raise ValueError("MiniMax-H3 worker requires exactly two visible GPUs")
        torch.cuda.set_device(0)
        options = self.options
        conditioner, generator = load_pipelines(
            str(self.path("checkpoint")),
            request.endpoint,
            cpu_offload=options.get("cpu_offload", True),
        )

        def generate(request, output):
            if valid_file(output):
                return
            output.parent.mkdir(parents=True, exist_ok=True)
            kwargs = generation_kwargs(request)
            prompt = kwargs.pop("prompt")
            state = conditioner(**route.conditioning(request, prompt, kwargs))
            state.set("prompt_embeds", state.get("prompt_embeds").to("cuda:0"))
            kwargs["generator"] = torch.Generator().manual_seed(
                int(request.parameters.get("seed", 42))
            )
            frames = generator(state=state, **kwargs, output=["videos"])["videos"][0]
            if len(frames) != kwargs["num_frames"]:
                raise RuntimeError("MiniMax-H3 returned an unexpected frame count")
            # These benchmarks score video only. Joint audio latents are still
            # generated by H3; the exported evaluation artifact has no audio track.
            temporary = output.with_suffix(".part.mp4")
            export_to_video(frames, str(temporary), fps=24, macro_block_size=1)
            os.replace(temporary, output)

        return generate


class MiniMaxH3FL2VA(VideoTaskClient, AsyncModelAdapter):
    id = "minimax-h3-fl2va"
    name = "MiniMax H3 FL2VA (resident SGLang service)"
    checkpoint_revision = "42ed227ee7df40d41602854ae760620d6eb651fe"
    endpoints = i2v_endpoints()
    options = {
        'checkpoint': Option(),
        'ffmpeg': Option(),
    }
    default_base_url = "http://127.0.0.1:30010"
    task_path = "/v1/videos"

    def runtime_for_run(self):
        if not self.options.get("base_url"):
            raise ValueError("base_url of an existing resident MiniMax H3 service is required")
        # `environment` names the resident service's environment: checked, never used to isolate this client.
        runtime = replace(super().runtime_for_run(), isolate=False,
                          imports=("torch", "transformers", "diffusers", "sglang", "safetensors", "PIL"),
                          binaries=(str(self.options.get("ffmpeg", "ffmpeg")), str(self.options.get("ffprobe", "ffprobe"))))
        if self.options.get("checkpoint"):
            runtime = replace(runtime, assets=tuple(f"{{checkpoint}}/{name}" for name in (
                "FL2VA/model_index.json", "FL2VA/transformer/model.safetensors.index.json",
                "FL2VA/text_encoder/model.safetensors.index.json", "FL2VA/video_vae",
                "FL2VA/audio_vae", "FL2VA/tokenizer", "FL2VA/processor")))
        return runtime

    def _before_submit(self):
        try:
            self._http.send("GET", "/health", timeout=10)
            info = self._http.json("GET", "/model_info", timeout=10)
            server = self._http.json("GET", "/server_info", timeout=10)
        except (HttpStatusError, HttpTransportError, ValueError) as error:
            raise RuntimeError(
                "MiniMax H3 service is unavailable; start the resident FL2VA service first"
            ) from error
        if "MiniMaxH3Pipeline" not in (info.get("architectures") or []):
            raise ValueError("MiniMax service is not serving the expected H3 pipeline")
        if server.get("version") != "0.5.20":
            raise ValueError(
                "MiniMax service version must match the verified SGLang 0.5.20 stack"
            )
        if self.options.get("checkpoint"):
            expected = Path(self.options["checkpoint"]).resolve()
            actual = Path(info.get("model_path", "")).resolve()
            if actual not in {expected, expected / "FL2VA"}:
                raise ValueError(
                    "MiniMax service checkpoint differs from the declared checkpoint"
                )
            weights = checkpoint_identity(expected, self.checkpoint_revision)
        else:
            weights = {
                "verification": "service-reported path only; checkpoint revision not verified"
            }
        self.service_evidence = {
            "model_path": info.get("model_path"),
            "architectures": info.get("architectures"),
            "weights": weights,
            "sglang_version": server["version"],
        }

    def payload(self, request):
        return {
            "task": "fl2va",
            "prompt": request.inputs["prompt"].data,
            "conditions": [
                {
                    "type": "image",
                    "uri": Path(request.inputs["image"].uri).resolve().as_uri(),
                    "role": "keyframe",
                    "frame_index": 0,
                }
            ],
            "target": {
                "short_edge": 768,
                "aspect_ratio": "auto",
                "duration_seconds": int(request.parameters.get("seconds", 5)),
            },
            "seed": int(request.parameters.get("seed", 42)),
        }


__all__ = ["MiniMaxH3", "MiniMaxH3FL2VA"]

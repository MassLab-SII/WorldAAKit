"""Cosmos3 Nano, Super and Edge unified adapters (chat via Transformers, generation via Diffusers)."""

from __future__ import annotations

from dataclasses import replace
import os

from worldaakit.models._shared.local_chat import LocalChatModel
from worldaakit.models._shared.media import MediaModel, artifact_data, valid_file
from worldaakit.options import Option
from ._backends.cosmos3.routes import ROUTES


def generation_kwargs(request):
    p = request.parameters
    mode = request.endpoint
    if mode not in ROUTES:
        raise ValueError(f"unsupported Cosmos3 endpoint: {mode}")
    if ("image" in request.inputs) != ROUTES[mode].requires_image:
        raise ValueError(f"incompatible image input for {mode}")
    kwargs = {
        "prompt": artifact_data(request, "prompt"),
        "negative_prompt": str(p.get("negative_prompt", "")),
        "num_frames": ROUTES[mode].frame_count(p),
        "height": int(p.get("height", 704)),
        "width": int(p.get("width", 1280)),
        "fps": float(p.get("fps", 16)),
        "num_inference_steps": int(p.get("steps", 35)),
        "guidance_scale": float(p.get("guidance", 6.0)),
        "output_type": "pil",
    }
    for key in ("add_resolution_template", "add_duration_template"):
        if key in p:
            if not isinstance(p[key], bool):
                raise TypeError(f"{key} must be a boolean")
            kwargs[key] = p[key]
    return kwargs


_CHAT_OPTIONS = {name: opt for name, opt in LocalChatModel.options.items() if name != "checkpoint"}
_GENERATION_OPTIONS = {
    "cpu_offload": Option(),
    "enable_safety_checker": Option(),
    "flow_shift": Option(),
    "sequential_cpu_offload": Option(),
}
_OMNI_ENDPOINTS = {
    "chat": LocalChatModel.shared_protocol,
    **{name: route.protocol for name, route in ROUTES.items()},
}


class Cosmos3Nano(MediaModel):
    """Cosmos3-Nano unified Omni adapter (chat via Transformers; T2I/T2V/I2V via Diffusers)."""

    id = "cosmos3-nano"
    name = "Cosmos3-Nano"
    default_checkpoint_repo = "nvidia/Cosmos3-Nano"
    endpoints = _OMNI_ENDPOINTS
    endpoint_aliases = {"interleaved": "chat", "default": "chat"}
    options = {**_GENERATION_OPTIONS, **_CHAT_OPTIONS}
    runtime = replace(MediaModel.runtime, environment="worldaakit-cosmos3", checks=(
        "import torch, accelerate, imageio, imageio_ffmpeg; "
        "from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; imageio_ffmpeg.get_ffmpeg_exe()",
    ))

    @classmethod
    def implementation_for(cls, protocol):
        if protocol == "chat":
            return _Cosmos3NanoChat
        return cls

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("enable_safety_checker", False)
        if not isinstance(self.options["enable_safety_checker"], bool):
            raise TypeError("enable_safety_checker must be a boolean")

    def runtime_for_run(self):
        runtime = self.runtime
        if self.options["enable_safety_checker"]:
            runtime = replace(runtime, checks=(*runtime.checks, "import cosmos_guardrail"))
        return runtime

    def _load_generator(self, request):
        generation_kwargs(request)
        route = ROUTES[request.endpoint]
        self.output_name, self.output_type, self.output_suffix, self.output_mime = route.output
        import torch
        from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler

        torch.cuda.set_device(0)
        options = self.options
        pipe = Cosmos3OmniPipeline.from_pretrained(
            str(self.path("checkpoint")),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            enable_safety_checker=options.get("enable_safety_checker", False),
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config,
            flow_shift=float(options.get("flow_shift", 10.0)),
            use_karras_sigmas=False,
        )
        if options.get("sequential_cpu_offload", False):
            pipe.enable_sequential_cpu_offload(gpu_id=0)
        elif options.get("cpu_offload", True):
            pipe.enable_model_cpu_offload(gpu_id=0)
        else:
            pipe.to("cuda:0")

        def generate(request, output):
            if valid_file(output):
                return
            output.parent.mkdir(parents=True, exist_ok=True)
            kwargs = generation_kwargs(request)
            kwargs["generator"] = torch.Generator(device="cuda:0").manual_seed(
                int(request.parameters.get("seed", 42))
            )
            result = pipe(**kwargs, **route.condition(request))
            if result.video is None or len(result.video) != kwargs["num_frames"]:
                raise RuntimeError("Cosmos3 returned no media or an unexpected frame count")
            temporary = output.with_suffix(".part" + self.output_suffix)
            route.save(result.video, temporary, kwargs["fps"])
            os.replace(temporary, output)

        return generate


class _Cosmos3Chat(LocalChatModel):
    """Transformers-based chat runtime for Cosmos3 Omni checkpoints."""

    def __init__(self, options=None):
        from worldaakit.adapter import ModelAdapter

        ModelAdapter.__init__(self, options)

    def runtime_for_run(self):
        return self.runtime


class _Cosmos3NanoChat(_Cosmos3Chat, Cosmos3Nano):
    kind = "omni"


class Cosmos3Super(Cosmos3Nano):
    """Cosmos3-Super unified Omni adapter (chat via Transformers; T2I/T2V/I2V via Diffusers)."""

    id = "cosmos3-super"
    name = "Cosmos3-Super"
    default_checkpoint_repo = "nvidia/Cosmos3-Super"

    @classmethod
    def implementation_for(cls, protocol):
        if protocol == "chat":
            return _Cosmos3SuperChat
        return cls

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("gpus_per_worker", 1)
        self.options.setdefault("cpu_offload", False)
        self.options.setdefault("sequential_cpu_offload", False)


class _Cosmos3SuperChat(_Cosmos3Chat, Cosmos3Super):
    kind = "omni"


class Cosmos3Edge(Cosmos3Nano):
    """Cosmos3-Edge unified Omni adapter (chat via Transformers; T2I/T2V/I2V via Diffusers)."""

    id = "cosmos3-edge"
    name = "Cosmos3-Edge"
    default_checkpoint_repo = "nvidia/Cosmos3-Edge"

    @classmethod
    def implementation_for(cls, protocol):
        if protocol == "chat":
            return _Cosmos3EdgeChat
        return cls

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("flow_shift", 12.0)

    def runtime_for_run(self):
        runtime = super().runtime_for_run()
        return replace(runtime, checks=(*runtime.checks,
            "from diffusers.models.transformers.transformer_cosmos3 import Cosmos3NemotronRMSNorm; "
            "import inspect; from diffusers import Cosmos3OmniPipeline; "
            "assert 'use_native_flow_schedule' in inspect.signature(Cosmos3OmniPipeline.__init__).parameters, "
            "'upgrade Diffusers for Cosmos3-Edge'"))


class _Cosmos3EdgeChat(_Cosmos3Chat, Cosmos3Edge):
    kind = "auto"
    native_video = True


class Cosmos3SuperImage2Video(Cosmos3Super):
    """Post-trained Super I2V checkpoint through the local Diffusers worker."""

    id = "cosmos3-super-image2video"
    name = "Cosmos3-Super-Image2Video"
    default_checkpoint_repo = "nvidia/Cosmos3-Super-Image2Video"
    endpoints = {"i2v": ROUTES["i2v"].protocol}
    endpoint_aliases = {}
    options = _GENERATION_OPTIONS

    @classmethod
    def implementation_for(cls, protocol):
        return cls

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("flow_shift", 5.0)


__all__ = ["Cosmos3Edge", "Cosmos3Nano", "Cosmos3Super", "Cosmos3SuperImage2Video"]

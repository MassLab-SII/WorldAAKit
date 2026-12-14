"""Wan2.2: through Diffusers (TI2V-5B, I2V-A14B, T2V-A14B) and through its bundled official backend (TI2V-5B, I2V-A14B)."""

from __future__ import annotations
from dataclasses import replace
import gc
import math
import os
import random
import sys

from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import stable_hash
from worldaakit.models._shared.media import MediaModel, artifact_data, valid_file
from worldaakit.models._shared.video_evidence import checkpoint_identity
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, gpu_ids as _gpu_ids

from ._backends.wan2p2.routes import BUCKETS as BUCKETS, ROUTES, _output_size as _output_size


def _wan_random_seed(seed, rank, dist):
    """Match Wan's random-seed handling, synchronizing ranks for one sample."""
    if seed >= 0:
        return seed
    values = [random.randint(0, sys.maxsize) if rank == 0 else None]
    if dist.is_initialized():
        dist.broadcast_object_list(values, src=0)
    return values[0]


def scheduler_options(parameters):
    """Translate the native Wan flow-UniPC settings to Diffusers."""
    if not {"solver", "shift"}.intersection(parameters):
        return None
    if parameters.get("solver", "unipc") != "unipc":
        raise ValueError("Wan2.2 worker supports solver=unipc")
    options = {"prediction_type": "flow_prediction", "use_flow_sigmas": True}
    if "shift" in parameters:
        shift = float(parameters["shift"])
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError("Wan2.2 shift must be finite and positive")
        options["flow_shift"] = shift
    return options


def _diffusers_checks(routes):
    pipelines = ", ".join(route.pipeline for route in routes)
    return (
        "import torch, accelerate, cv2, imageio, imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()",
        "from diffusers import AutoencoderKLWan, " + pipelines,
        *(check for route in routes for check in route.checks),
    )


class Wan2p2TI2V5B(MediaModel):
    id = "wan2.2-ti2v-5b"
    name = "Wan2.2-TI2V-5B"
    default_checkpoint_repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    endpoints = {name: route.protocol for name, route in ROUTES.items()}
    options = {
        'cpu_offload': Option(),
        'flow_shift': Option(),
        'local_files_only': Option(),
    }
    tags = ("video-generation", "physics")
    output_name = "video"
    output_type = "core.video"
    output_suffix = ".mp4"
    output_mime = "video/mp4"
    runtime = replace(MediaModel.runtime, checks=_diffusers_checks(ROUTES.values()))
    metadata = {"backend": "diffusers", "pipelines": {name: route.pipeline for name, route in ROUTES.items()}}

    def runtime_for_run(self):
        routes = [ROUTES[key] for key, contract in self.endpoints.items()
                  if not self.bound_protocol or self.bound_protocol == contract.name]
        return replace(self.runtime, checks=_diffusers_checks(routes))

    def _load_generator(self, request):
        options = self.options
        route = ROUTES[request.endpoint]
        import torch
        import diffusers
        from diffusers import AutoencoderKLWan
        from diffusers.utils import export_to_video

        torch.cuda.set_device(0)
        checkpoint = str(self.path("checkpoint"))
        local_files_only = bool(options.get("local_files_only", True))
        vae = AutoencoderKLWan.from_pretrained(
            checkpoint,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=local_files_only,
        )
        pipeline_class = getattr(diffusers, route.pipeline)
        pipeline = pipeline_class.from_pretrained(
            checkpoint,
            vae=vae,
            torch_dtype=torch.bfloat16,
            local_files_only=local_files_only,
        )
        if options.get("cpu_offload"):
            pipeline.enable_model_cpu_offload(gpu_id=0)
        else:
            pipeline.to("cuda:0")
        pipeline.vae.enable_tiling()
        native_scheduler = pipeline.scheduler

        def generate(request, output):
            if valid_file(output):
                return
            output.parent.mkdir(parents=True, exist_ok=True)
            parameters = request.parameters
            schedule = scheduler_options(parameters)
            if schedule is not None:
                from diffusers import UniPCMultistepScheduler

                pipeline.scheduler = UniPCMultistepScheduler.from_config(
                    native_scheduler.config, **schedule
                )
            else:
                pipeline.scheduler = native_scheduler
            kwargs = {
                "prompt": artifact_data(request, "prompt"),
                "negative_prompt": str(parameters.get("negative_prompt", "")),
                "num_frames": int(parameters.get("frames", 121)),
                "num_inference_steps": int(parameters.get("steps", 50)),
                "guidance_scale": float(parameters.get("guidance", 5.0)),
                "generator": torch.Generator(device="cuda:0").manual_seed(
                    int(parameters.get("seed", 42))
                ),
            }
            if parameters.get("guidance_2") is not None:
                kwargs["guidance_scale_2"] = float(parameters["guidance_2"])
            kwargs.update(route.diffusers_inputs(request, pipeline))
            frames = pipeline(**kwargs).frames[0]
            temporary = output.with_suffix(".part.mp4")
            export_to_video(frames, str(temporary), fps=int(parameters.get("fps", 24)))
            os.replace(temporary, output)

        return generate


class Wan2p2I2VA14B(Wan2p2TI2V5B):
    """Wan2.2's two-expert I2V checkpoint through the shared Diffusers worker."""

    id = "wan2.2-i2v-a14b"
    name = "Wan2.2-I2V-A14B"
    default_checkpoint_repo = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    endpoints = {"i2v": Wan2p2TI2V5B.endpoints["i2v"]}
    metadata = {"backend": "diffusers", "pipelines": {"i2v": "WanImageToVideoPipeline"}}


class Wan2p2T2VA14B(Wan2p2TI2V5B):
    """Wan2.2's two-expert T2V checkpoint through the shared Diffusers worker."""

    id = "wan2.2-t2v-a14b"
    name = "Wan2.2-T2V-A14B"
    default_checkpoint_repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    endpoints = {"t2v": Wan2p2TI2V5B.endpoints["t2v"]}
    metadata = {"backend": "diffusers", "pipelines": {"t2v": "WanPipeline"}}


__all__ = ['Wan2p2I2VA14B', 'Wan2p2T2VA14B', 'Wan2p2TI2V5B']


class Wan2p2TI2V5BOfficial(Wan2p2TI2V5B):
    """Wan2.2's native backend for strict reproduction and distributed inference."""

    id = "wan2.2-ti2v-5b-official"
    name = "Wan2.2-TI2V-5B (official backend)"
    options = {'repo': Option(), 'convert_model_dtype': Option()}
    runtime = replace(MediaModel.runtime, environment="worldaakit-wan", checks=(
        "import torch, torchvision, diffusers, transformers, accelerate, easydict, ftfy, imageio, einops",
        "try:\n    import flash_attn_interface\nexcept ModuleNotFoundError:\n    import flash_attn",
    ))
    metadata = {"backend": "official-wan"}

    def runtime_for_run(self):
        """Both native routes use the same bundled Wan runtime."""
        return self.runtime

    def __init__(self, options=None):
        super().__init__(options)
        if "repo" in self.options:
            raise ValueError("Wan2.2 bundles its official backend; remove options.repo")

    def _load_generator(self, request):
        options = self.options
        route = ROUTES[request.endpoint]
        import torch

        from ._backends.wan2p2._vendor import WanTI2V
        from ._backends.wan2p2._vendor.configs import WAN_CONFIGS
        from ._backends.wan2p2._vendor.utils.utils import save_video

        torch.cuda.set_device(0)
        pipeline = WanTI2V(
            config=WAN_CONFIGS["ti2v-5B"],
            checkpoint_dir=self.options["checkpoint"],
            device_id=0,
            rank=0,
            t5_fsdp=False,
            dit_fsdp=False,
            use_sp=False,
            t5_cpu=False,
            convert_model_dtype=bool(options.get("convert_model_dtype", False)),
        )

        def generate(request, output):
            if valid_file(output):
                return
            output.parent.mkdir(parents=True, exist_ok=True)
            parameters = request.parameters
            generation = dict(
                **route.native_inputs(request),
                frame_num=int(parameters.get("frames", 81)),
                shift=float(parameters.get("shift", 5.0)),
                sample_solver=str(parameters.get("solver", "unipc")),
                sampling_steps=int(parameters.get("steps", 50)),
                guide_scale=float(parameters.get("guidance", 5.5)),
                n_prompt=str(parameters.get("negative_prompt", "")),
                seed=int(parameters.get("seed", 42)),
                offload_model=bool(options.get("cpu_offload", False)),
            )
            video = pipeline.generate(artifact_data(request, "prompt"), **generation)
            temporary = output.with_suffix(".part.mp4")
            save_video(
                tensor=video[None],
                save_file=str(temporary),
                fps=int(parameters.get("fps", 16)),
                nrow=1,
                normalize=True,
                value_range=(-1, 1),
            )
            os.replace(temporary, output)

        return generate


class Wan2p2I2VA14BOfficial(MediaModel):
    """The official Wan2.2 I2V-A14B implementation (bundled backend).

    The worker is launched once per evaluation and keeps the FSDP pipeline
    alive for the complete request batch.  This matches the existing verified
    Wan A14B setup and avoids loading T5/VAE/DiT for every case.
    """

    id = "wan2.2-i2v-a14b-official"
    name = "Wan2.2 I2V A14B (official backend)"
    checkpoint_revision = "206a9ee1b7bfaaf8f7e4d81335650533490646a3"
    code_revision = "42bf4cfaa384bc21833865abc2f9e6c0e67233dc"
    endpoints = {"i2v": IMAGE_TEXT_TO_VIDEO}
    options = {
        'offload_model': Option(),
        'repo': Option(),
        # A-EQA 在 reset 之后要做 cubemap 全景渲染（llvmpipe 约 13 分钟）才发下一条命令，
        # 默认 600s 的会话空闲超时会先把它判死。
        'timeout_seconds': Option(),
    }
    runtime = replace(
        MediaModel.runtime, environment=None, launcher="torchrun", fail_fast=True, gpus="0,1,2,3", shard=False,
        imports=("torch", "torchvision", "transformers", "diffusers", "accelerate", "numpy", "safetensors",
                 "einops", "PIL", "easydict", "ftfy", "imageio"),
        checks=("import torch, torchvision, diffusers, transformers, accelerate, easydict, ftfy, imageio, einops",
                "try:\n    import flash_attn_interface\nexcept ModuleNotFoundError:\n    import flash_attn"),
        variables={**OFFLINE, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )
    tags = ("video-generation", "official", "wan2.2", "a14b")
    output_name = "video"
    output_suffix = ".mp4"

    def __init__(self, options=None):
        super().__init__(options)
        if "repo" in self.options:
            raise ValueError("Wan2.2 bundles its official backend; remove options.repo")

    def runtime_for_run(self):
        if not self.options.get("checkpoint") or not self.options.get("environment"):
            raise ValueError("Wan A14B requires checkpoint and environment")
        gpus = _gpu_ids(self.options.get("gpus", "0,1,2,3"))
        if any(value is None for value in gpus):
            raise ValueError("Wan A14B requires explicit GPU ids")
        return replace(self.runtime, gpus_per_replica=len(gpus))

    def start(self, context):
        super().start(context)
        self.source_evidence = {
            "repository": "https://github.com/Wan-Video/Wan2.2",
            "revision": self.code_revision,
            "bundled": True,
        }
        self.weight_evidence = checkpoint_identity(
            self.options["checkpoint"], self.checkpoint_revision
        )

    def _batch_directory(self):
        return self.context.run_dir / "model" / self.id

    def _output_path(self, root, request):
        return root / f"{stable_hash(request.to_dict())[:16]}.mp4"

    def _load_generator(self, request):
        import torch
        import torch.distributed as dist
        from PIL import Image

        options = self.options
        from ._backends.wan2p2._vendor import WanI2V
        from ._backends.wan2p2._vendor.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
        from ._backends.wan2p2._vendor.distributed.util import init_distributed_group
        from ._backends.wan2p2._vendor.utils.utils import save_video

        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        if world_size > 1:
            dist.init_process_group("nccl", init_method="env://")
            init_distributed_group()
        cfg = WAN_CONFIGS["i2v-A14B"]
        pipeline = WanI2V(
            config=cfg, checkpoint_dir=str(self.options["checkpoint"]),
            device_id=local_rank, rank=rank,
            t5_fsdp=world_size > 1, dit_fsdp=world_size > 1,
            use_sp=world_size > 1, convert_model_dtype=False,
        )
        if dist.is_initialized():
            dist.barrier(device_ids=[local_rank])

        def generate(request, output):
            exists = valid_file(output) if rank == 0 else False
            flag = [exists]
            if dist.is_initialized():
                dist.broadcast_object_list(flag, src=0)
            if flag[0]:
                if dist.is_initialized():
                    dist.barrier(device_ids=[local_rank])
                return
            image = Image.open(artifact_data(request, "image")).convert("RGB")
            parameters = request.parameters
            size = str(parameters.get("size", "480*832"))
            offload_model = bool(
                parameters.get("offload_model", options.get("offload_model", False))
            )
            guidance = parameters.get("guidance", cfg.sample_guide_scale)
            if isinstance(guidance, (int, float)):
                guidance = (float(guidance), float(guidance))
            else:
                guidance = tuple(guidance)
            video = pipeline.generate(
                artifact_data(request, "prompt"), image,
                max_area=int(parameters.get("max_area", MAX_AREA_CONFIGS[size])),
                frame_num=int(parameters.get("frames", 81)),
                shift=float(parameters.get("shift", cfg.sample_shift)),
                sample_solver=str(parameters.get("solver", "unipc")),
                sampling_steps=int(parameters.get("steps", 40)),
                guide_scale=guidance,
                seed=_wan_random_seed(int(parameters.get("seed", 42)), rank, dist),
                offload_model=offload_model,
            )
            image.close()
            if rank == 0:
                output.parent.mkdir(parents=True, exist_ok=True)
                temporary = output.with_suffix(".part.mp4")
                save_video(video[None], str(temporary), fps=cfg.sample_fps, nrow=1,
                           normalize=True, value_range=(-1, 1))
                os.replace(temporary, output)
            del video
            gc.collect()
            if dist.is_initialized():
                dist.barrier(device_ids=[local_rank])

        return generate

    def _artifact_bundle(self, request, output, duration):
        if output.stat().st_size <= 1024:
            raise ValueError(f"invalid video: {output}")
        return ArtifactBundle(
            request_id=request.id, case_id=request.case_id,
            outputs={"video": Artifact("core.video", uri=str(output.resolve()),
                                       mime_type="video/mp4")},
            timings={"inference_seconds": duration},
            provenance={"model": self.id, "checkpoint": str(self.options["checkpoint"]),
                        "source": self.source_evidence,
                        "weights": self.weight_evidence},
        )

    def close(self):
        super().close()
        import torch.distributed as dist

        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception as error:
                print(f"WARNING: NCCL teardown failed after generation: {error}", file=sys.stderr)


__all__ = ['Wan2p2I2VA14BOfficial', 'Wan2p2TI2V5BOfficial']

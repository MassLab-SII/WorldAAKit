"""Official LingBot-World 2.0 adapters (Causal Pretrain and causal-fast).

Both adapters run against a user-prepared upstream checkout of ``robbyant/lingbot-world-v2``
passed via ``options.repo`` (CC BY-NC-SA 4.0 upstream code is not bundled in WorldAAKit).
``LingBotWorldV2CausalPretrain`` runs the Pretrain I2V backend with FSDP/Ulysses.
``LingBotWorldV2CausalFast`` runs the official eight-GPU causal-fast backend for static I2V and camera trajectories.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import read_json, stable_hash, write_json
from worldaakit.models._shared.media import MediaModel, artifact_data, valid_file
from worldaakit.models._shared.video_evidence import (
    check_input_cache,
    checkpoint_identity,
    generation_evidence,
    source_identity,
)
from worldaakit.options import Option
from worldaakit.protocols import CAMERA_TO_VIDEO, IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime, gpu_ids as _gpu_ids

from ._backends.lingbot_world_v2 import HERE

CAMERA_FRAME_COUNTS = {"first": 13, "step": 16}

CHUNK_SIZE = 4
SOURCE_REVISION = "1895d300d8ac936401689b26389f51cbd36530eb"
BACKEND_VERSION = f"{SOURCE_REVISION[:12]}-external-pretrain-v1"


def generation_kwargs(request):
    if request.endpoint != "i2v" or "image" not in request.inputs:
        raise ValueError(
            "LingBot-World Pretrain requires an i2v request with a first-frame image"
        )
    p = request.parameters
    frames = p.get("frames", 77)
    # Official generate.py uses four latent frames per chunk. Reject values
    # that the pipeline would silently shorten (e.g. 81 -> 77).
    if (
        isinstance(frames, bool)
        or not isinstance(frames, int)
        or frames < 13
        or (frames + 3) % 16
    ):
        raise ValueError(
            "LingBot Pretrain frames must be 16*n-3 (e.g. 77), with chunk_size=4"
        )
    if p.get("steps", 40) != 40 or p.get("fps", 16) != 16:
        raise ValueError("LingBot Pretrain uses 40 denoising steps and 16 FPS")
    if p.get("guidance", 5.0) != 5.0 or p.get("negative_prompt") is not None:
        raise ValueError(
            "LingBot Pretrain fixes guidance=5.0 and uses the upstream default negative prompt"
        )
    if "camera_mode" in p or "action_path" in p:
        raise ValueError(
            "the LingBot Pretrain i2v endpoint does not supply camera conditioning"
        )
    area = p.get("max_area", 399360)
    if isinstance(area, bool) or not isinstance(area, int) or area < 256:
        raise ValueError("LingBot max_area must be an integer >= 256")
    shift = float(p.get("shift", 10.0))
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("LingBot shift must be finite and positive")
    seed = p.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("LingBot seed must be a non-negative integer")
    return {
        "input_prompt": artifact_data(request, "prompt"),
        "frame_num": frames,
        "max_area": area,
        "chunk_size": CHUNK_SIZE,
        "action_path": None,
        "shift": shift,
        "seed": seed,
        "offload_model": False,
    }


def shared_asset_paths(checkpoint, assets_dir=None):
    """Match the native loader: checkpoint-local assets take precedence."""
    root = Path(checkpoint)
    fallback = Path(assets_dir) if assets_dir else root
    return tuple(
        root / name if (root / name).exists() else fallback / name
        for name in (
            "models_t5_umt5-xxl-enc-bf16.pth",
            "Wan2.1_VAE.pth",
            "google/umt5-xxl",
        )
    )


def check_checkpoint(checkpoint, assets_dir=None):
    """Check every DiT shard, not just the containing directory."""
    root = Path(checkpoint)
    required = list(shared_asset_paths(root, assets_dir)[:2])
    # The released Pretrain repo stores DiT shards at its root, without config.json.
    transformer = root / "transformer_causal"
    if not transformer.is_dir():
        transformer = root
    indices = [
        transformer / name
        for name in (
            "model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors.index.json",
        )
    ]
    index = next((path for path in indices if path.is_file()), None)
    if index:
        names = set(json.loads(index.read_text())["weight_map"].values())
        if not names:
            raise ValueError(f"empty DiT weight index: {index}")
        for name in names:
            if not (transformer / name).resolve().is_relative_to(transformer.resolve()):
                raise ValueError(f"DiT shard path escapes checkpoint: {name}")
        required.extend(transformer / name for name in names)
    else:
        candidates = [
            transformer / name
            for name in ("model.safetensors", "diffusion_pytorch_model.safetensors")
        ]
        required.append(
            next((path for path in candidates if path.is_file()), candidates[0])
        )
    missing = [str(path) for path in required if not valid_file(path)]
    if missing:
        raise FileNotFoundError(
            "missing or empty LingBot checkpoint files: " + ", ".join(missing)
        )


def load_backend(repo):
    from types import SimpleNamespace

    repo_path = Path(repo).resolve()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    import wan
    from wan.configs import WAN_CONFIGS
    from wan.distributed.util import init_distributed_group
    from wan.image2video import WanI2VCausal
    from wan.utils.utils import save_video

    wan_file = getattr(wan, "__file__", None)
    if not wan_file or not Path(wan_file).resolve().is_relative_to(repo_path):
        raise RuntimeError(
            f"imported 'wan' from {wan_file!r}, outside configured LingBot repo {repo_path}"
        )
    return SimpleNamespace(
        WAN_CONFIGS=WAN_CONFIGS,
        WanI2VCausal=WanI2VCausal,
        init_distributed_group=init_distributed_group,
        save_video=save_video,
    )


def check_runtime(checkpoint, assets_dir=None, repo=None):
    """CPU-safe preflight; defer importing upstream ``wan`` (which probes CUDA at class definition) until GPU is visible."""
    import torch
    import imageio_ffmpeg
    from flash_attn import flash_attn_func
    from transformers import AutoTokenizer

    if not repo:
        raise ValueError(
            "LingBot requires repo (clone robbyant/lingbot-world-v2; see docs/en/models/lingbot-world-v2.md)"
        )
    repo_path = Path(repo).resolve()
    if not (repo_path / "wan" / "image2video.py").is_file():
        raise FileNotFoundError(
            f"LingBot upstream checkout missing wan/image2video.py: {repo_path}"
        )
    source_identity(str(repo_path), SOURCE_REVISION)
    check_checkpoint(checkpoint, assets_dir)
    AutoTokenizer.from_pretrained(
        str(shared_asset_paths(checkpoint, assets_dir)[2]), local_files_only=True
    )
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-version"],
        check=True,
        capture_output=True,
        timeout=15,
    )
    if torch.cuda.is_available():
        backend = load_backend(repo_path)
        if (
            not callable(getattr(backend, "WanI2VCausal", None))
            or backend.WAN_CONFIGS["i2v-A14B"].num_heads != 40
        ):
            raise RuntimeError("incompatible LingBot backend")
        q = torch.zeros((1, 8, 4, 64), device="cuda", dtype=torch.bfloat16)
        flash_attn_func(q, q, q)
        torch.cuda.synchronize()


class LingBotWorldV2CausalPretrain(MediaModel):
    id = "lingbot-world-v2-14b-causal-pretrain"
    name = "LingBot-World 2.0 14B Causal Pretrain"
    endpoints = {
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "seed": {"type": "integer", "minimum": 0},
                    "frames": {"type": "integer", "minimum": 13, "default": 77},
                    "fps": {"const": 16, "default": 16},
                    "steps": {"const": 40, "default": 40},
                    "guidance": {"const": 5.0, "default": 5.0},
                    "negative_prompt": {
                        "const": None,
                        "default": None,
                    },
                    "max_area": {"type": "integer", "minimum": 256, "default": 399360},
                    "shift": {"type": "number", "exclusiveMinimum": 0, "default": 10.0},
                },
            },
        )
    }
    options = {
        'assets_dir': Option(),
        'cpu_offload': Option(),
        'repo': Option(),
    }
    runtime = replace(
        MediaModel.runtime, environment="worldaakit-lingbot",
        environment_file=str(HERE / "environment.yaml"),
        python_paths=("{repo}",),
        launcher="torchrun", fail_fast=True, variables={**OFFLINE, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    output_name = "video"
    output_type = "core.video"
    output_suffix = ".mp4"
    output_mime = "video/mp4"
    tags = ("video-generation", "i2v", "causal", "official")
    metadata = {
        "backend_version": BACKEND_VERSION,
        "source_revision": SOURCE_REVISION,
        "infer_mode": "causal_pretrain",
        "camera_conditioning": None,
        "chunk_size": 4,
        "scheduler": "FlowUniPCMultistepScheduler",
    }

    def __init__(self, options=None):
        super().__init__(options)
        size = self.options.get("gpus_per_worker", 1)
        if isinstance(size, str) and size.isdecimal():
            size = int(size)
        if isinstance(size, bool) or not isinstance(size, int) or size < 1 or 40 % size:
            raise ValueError("LingBot gpus_per_worker must be a positive divisor of 40")
        self.options["gpus_per_worker"] = size
        if self.options.get("cpu_offload"):
            raise ValueError("LingBot batch inference requires cpu_offload=false")
        for name in ("checkpoint", "assets_dir", "repo"):
            if self.options.get(name):
                self.options[name] = str(
                    Path(os.path.expandvars(str(self.options[name])))
                    .expanduser()
                    .resolve()
                )

    def runtime_for_run(self):
        checkpoint, assets_dir = self.options["checkpoint"], self.options.get("assets_dir")
        repo = self.options.get("repo")
        if not repo:
            raise ValueError(
                "LingBot requires repo (clone robbyant/lingbot-world-v2; see docs/en/models/lingbot-world-v2.md)"
            )
        return replace(
            self.runtime, launcher="torchrun" if self.options["gpus_per_worker"] > 1 else "python",
            assets=("{checkpoint}", "{repo}", *(str(path) for path in shared_asset_paths(checkpoint, assets_dir))),
            checks=(f"from {__name__} import check_runtime; check_runtime({checkpoint!r}, {assets_dir!r}, {repo!r})",),
        )

    def validate_generation_request(self, request):
        super().validate_generation_request(request)
        generation_kwargs(request)

    def _load_generator(self, request):
        import torch
        import torch.distributed as dist
        from PIL import Image

        options = self.options
        generation_kwargs(request)
        rank = int(os.environ.get("RANK", 0))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        if world_size != options["gpus_per_worker"] or 40 % world_size:
            raise ValueError("LingBot world size must match gpus_per_worker and divide 40")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "LingBot generation requires CUDA; run setup on CPU and evaluation on GPU"
            )
        torch.cuda.set_device(local_rank)
        repo = options.get("repo")
        if not repo:
            raise ValueError(
                "LingBot requires repo (clone robbyant/lingbot-world-v2; see docs/en/models/lingbot-world-v2.md)"
            )
        code_identity = source_identity(repo, SOURCE_REVISION)
        backend = load_backend(repo)

        if world_size > 1:
            dist.init_process_group("nccl", init_method="env://")
            backend.init_distributed_group()
        pipeline = backend.WanI2VCausal(
            config=backend.WAN_CONFIGS["i2v-A14B"],
            checkpoint_dir=self.options["checkpoint"],
            device_id=local_rank,
            rank=rank,
            t5_fsdp=world_size > 1,
            dit_fsdp=world_size > 1,
            use_sp=world_size > 1,
            convert_model_dtype=True,
            infer_mode="causal_pretrain",
            assets_dir=options.get("assets_dir"),
        )

        def generate(request, output):
            record = output.with_suffix(".json")
            cached = [valid_file(output) and valid_file(record) if rank == 0 else None]
            if world_size > 1:
                dist.broadcast_object_list(cached, src=0)
            if not cached[0]:
                kwargs = generation_kwargs(request)
                with Image.open(artifact_data(request, "image")) as source:
                    image = source.convert("RGB")
                # Match native aspect-ratio sizing and detect degenerate inputs early.
                ratio = image.height / image.width
                if (
                    min(
                        math.sqrt(kwargs["max_area"] * ratio),
                        math.sqrt(kwargs["max_area"] / ratio),
                    )
                    < 16
                ):
                    raise ValueError(
                        "image aspect ratio is too extreme for the requested max_area"
                    )
                try:
                    video = pipeline.generate(img=image, **kwargs)
                finally:
                    image.close()
                if rank == 0:
                    if (
                        video.ndim != 4
                        or video.shape[0] != 3
                        or video.shape[1] != kwargs["frame_num"]
                    ):
                        raise RuntimeError(
                            f"unexpected LingBot video shape: {video.shape}"
                        )
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temporary = output.with_suffix(".part.mp4")
                    backend.save_video(
                        tensor=video[None],
                        save_file=str(temporary),
                        fps=16,
                        nrow=1,
                        normalize=True,
                        value_range=(-1, 1),
                    )
                    if not valid_file(temporary):
                        raise RuntimeError(
                            "LingBot video export did not produce an MP4"
                        )
                    os.replace(temporary, output)
                    write_json(
                        record,
                        {
                            "source_revision": SOURCE_REVISION,
                            "source_identity": code_identity,
                            "backend_version": BACKEND_VERSION,
                            "infer_mode": "causal_pretrain",
                            "shared_assets": [
                                str(path)
                                for path in shared_asset_paths(
                                    self.options["checkpoint"],
                                    options.get("assets_dir"),
                                )
                            ],
                            "generation": {
                                **kwargs,
                                "steps": 40,
                                "guidance": 5.0,
                                "negative_prompt": "upstream_default",
                                "scheduler": "FlowUniPCMultistepScheduler",
                                "fps": 16,
                                "width": video.shape[3],
                                "height": video.shape[2],
                            },
                            "gpus_per_worker": world_size,
                        },
                    )
                del video
            if world_size > 1:
                dist.barrier()

        return generate

    def _artifact_bundle(self, request, output, duration):
        bundle = super()._artifact_bundle(request, output, duration)
        return replace(
            bundle,
            provenance={
                **bundle.provenance,
                **read_json(Path(bundle.outputs["video"].uri).with_suffix(".json")),
            },
        )

    def close(self):
        super().close()
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


def camera_arrays(request):
    """Translate source-pixel camera intrinsics to the native 832x480 reference."""
    import numpy as np
    from PIL import Image

    CAMERA_TO_VIDEO.validate_call(request)
    data = request.inputs["camera"].data
    poses = np.asarray(data["extrinsics_c2w"], dtype=np.float32)
    intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
    frames = request.parameters.get("frames", len(poses))
    error = CAMERA_TO_VIDEO.frame_count_error(frames, CAMERA_FRAME_COUNTS)
    if error:
        raise ValueError(error)
    if poses.shape != (frames, 4, 4) or intrinsics.shape != (frames, 4):
        raise ValueError("LingBot requires one camera pose and intrinsics row per output frame")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("LingBot camera contains non-finite numbers")
    if not np.allclose(intrinsics, intrinsics[0]):
        raise ValueError("LingBot native camera requires constant intrinsics")
    with Image.open(request.inputs["image"].uri) as image:
        width, height = image.size
    intrinsics *= np.array([832 / width, 480 / height, 832 / width, 480 / height])
    return poses, intrinsics.astype(np.float32)


class LingBotWorldV2CausalFast(MediaModel):
    id = "lingbot-world-v2-causal-fast"
    name = "LingBot World 2.0 14B causal-fast"
    checkpoint_revision = "5c33dd40b213598c418fd25bff30fdbd23fd38a7"
    code_revision = "1895d300d8ac936401689b26389f51cbd36530eb"
    endpoints = {
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(parameters={
            "type": "object",
            "properties": {
                "seconds": {"type": "integer", "const": 5},
                "seed": {"type": "integer"},
                "frames": {"type": "integer", "const": 81},
                "fps": {"type": "integer", "const": 16},
                "prompt_setting": {"type": "string"},
            },
            "additionalProperties": False,
        }),
        "camera": CAMERA_TO_VIDEO.endpoint(constraints={"camera_frame_counts": CAMERA_FRAME_COUNTS}, parameters={
            "type": "object", "additionalProperties": False,
            "properties": {
                "seed": {"type": "integer", "default": 42},
                "frames": {"type": "integer", "minimum": CAMERA_FRAME_COUNTS["first"], "default": 253},
                "fps": {"type": "integer", "const": 16, "default": 16},
            },
        }),
    }
    options = {
        "ffmpeg": Option(),
        "generation_dir": Option(),
        "repo": Option(),
    }
    runtime = Runtime(
        imports=("torch", "transformers", "numpy", "safetensors", "einops", "PIL", "wan"),
        python_paths=("{repo}",), import_roots={"wan": "{repo}"}, cwd="{repo}",
        assets=("{checkpoint}", "{repo}", "{checkpoint}/models_t5_umt5-xxl-enc-bf16.pth",
                "{checkpoint}/Wan2.1_VAE.pth", "{checkpoint}/transformers"),
        binaries=("{ffmpeg}",), launcher="torchrun", gpus="0,1,2,3,4,5,6,7", gpus_per_replica=8, fail_fast=True,
    )

    def runtime_for_run(self):
        for key in ("checkpoint", "repo", "environment", "ffmpeg"):
            if not self.options.get(key):
                raise ValueError("LingBot requires " + key)
        if len(_gpu_ids(self.options.get("gpus", "0,1,2,3,4,5,6,7"))) != 8:
            raise ValueError("LingBot causal-fast requires exactly eight GPUs")
        return self.runtime

    def start(self, context):
        super().start(context)
        self.source_evidence = {
            "code": source_identity(self.options["repo"], self.code_revision),
            "weights": checkpoint_identity(self.options["checkpoint"], self.checkpoint_revision),
        }

    def _generation_evidence(self, request):
        if request.endpoint == "camera" and "prompt" not in request.inputs:
            request = replace(request, inputs={**request.inputs, "prompt": Artifact.value("core.text", "")})
        evidence = generation_evidence(request, self.id, self.source_evidence)
        if request.endpoint == "camera":
            evidence["camera_sha256"] = stable_hash(request.inputs["camera"].data)
        return evidence

    def sample(self, request, index=0):
        del index
        self.spec().endpoint(request.endpoint).validate_request(request)
        evidence = self._generation_evidence(request)
        frames = len(camera_arrays(request)[0]) if request.endpoint == "camera" else 93
        return {
            "name": stable_hash({"request": request.to_dict(), "generation": evidence})[:16],
            "case_id": request.case_id,
            "prompt": request.inputs["prompt"].data if "prompt" in request.inputs else "",
            "image": request.inputs["image"].uri,
            "seed": int(request.parameters.get("seed", 42)),
            "frame_num": frames,
            "chunk_size": 4,
            "camera_condition": "trajectory" if request.endpoint == "camera" else "static_identity",
            "evaluation_frames": frames if request.endpoint == "camera" else 80,
            "fps": 16,
            "size": "480*832",
            "local_attn_size": 18,
            "sink_size": 6,
        }

    def _batch_directory(self):
        return Path(self.options.get("generation_dir", self.context.run_dir / "model" / self.id)).resolve()

    def _output_path(self, root, request):
        return root / self.sample(request)["name"] / "vision.mp4"

    def predict(self, request):
        if getattr(self.context, "rank", 0) == 0:
            video = self._output_path(self._batch_directory(), request)
            check_input_cache(
                video.parent,
                self._generation_evidence(request),
                has_video=video.is_file(),
            )
        return super().predict(request)

    def _artifact_bundle(self, request, output, duration):
        row = self.sample(request)
        evidence = self._generation_evidence(request)
        return ArtifactBundle(
            request_id=request.id, case_id=request.case_id,
            outputs={"video": Artifact.file("core.video", output)},
            provenance={"model": self.id,
                        "source_identity": self.source_evidence,
                        "input_image_sha256": evidence["image_sha256"],
                        "raw_video": str(output.parent / "raw.mp4"),
                        "camera_condition": row["camera_condition"],
                        "evaluation_frames": row["evaluation_frames"],
                        "generation_inputs": evidence},
        )

    def close(self):
        super().close()
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()

    def _load_generator(self, request):
        sys.path.insert(0, str(Path(self.options["repo"]).resolve()))
        import numpy as np
        import torch
        import torch.distributed as dist
        import wan
        from PIL import Image
        from wan.configs import WAN_CONFIGS, MAX_AREA_CONFIGS
        from wan.distributed.util import init_distributed_group
        from wan.utils.utils import save_video

        rank = int(os.environ["RANK"])
        device = int(os.environ["LOCAL_RANK"])
        if int(os.environ["WORLD_SIZE"]) != 8:
            raise ValueError("Eight ranks required")
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", init_method="env://")
        init_distributed_group()
        cfg = WAN_CONFIGS["i2v-A14B"]
        pipeline = None

        def generate(request, video):
            nonlocal pipeline
            row = self.sample(request)
            directory = video.parent
            record = directory / "sample_args.json"
            ready = False
            if rank == 0 and video.is_file() and record.is_file():
                saved = json.loads(record.read_text())
                if saved != row:
                    raise ValueError("Cached LingBot request mismatch")
                ready = video.stat().st_size > 0
            cached = [ready]
            dist.broadcast_object_list(cached, src=0)
            if cached[0]:
                return
            if pipeline is None:
                pipeline = wan.WanI2VCausal(
                    config=cfg,
                    checkpoint_dir=self.options["checkpoint"],
                    device_id=device,
                    rank=rank,
                    t5_fsdp=True,
                    dit_fsdp=True,
                    use_sp=True,
                    t5_cpu=False,
                    convert_model_dtype=False,
                    local_attn_size=18,
                    sink_size=6,
                    infer_mode="causal_fast",
                    assets_dir=None,
                )
            camera = directory / ("camera_condition" if request.endpoint == "camera" else "static_camera_condition")
            if rank == 0:
                camera.mkdir(parents=True, exist_ok=True)
                if request.endpoint == "camera":
                    poses, intrinsics = camera_arrays(request)
                else:
                    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 93, axis=0)
                    intrinsics = np.repeat(
                        np.array([[415.5, 415.5, 415.5, 239.5]], dtype=np.float32), 93, axis=0)
                np.save(camera / "poses.npy", poses)
                np.save(camera / "intrinsics.npy", intrinsics)
            dist.barrier(device_ids=[device])
            with Image.open(row["image"]) as image:
                result = pipeline.generate(
                    row["prompt"],
                    image.convert("RGB"),
                    action_path=str(camera),
                    chunk_size=4,
                    max_area=MAX_AREA_CONFIGS["480*832"],
                    frame_num=row["frame_num"],
                    shift=cfg.sample_shift,
                    seed=row["seed"],
                    offload_model=False,
                    max_attention_size=None,
                )
            if rank == 0:
                if request.endpoint == "camera" and result.shape[1] != row["frame_num"]:
                    raise ValueError("LingBot camera output frame count differs from the request")
                raw = directory / "raw.mp4"
                save_video(
                    result[None],
                    str(raw),
                    fps=cfg.sample_fps,
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                temporary = directory / "vision.part.mp4"
                # Reproduce the existing standalone staging exactly; retain raw output.
                subprocess.run(
                    [
                        self.options["ffmpeg"],
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(raw),
                        "-frames:v",
                        str(row["evaluation_frames"]),
                        "-r",
                        "16",
                        "-an",
                        "-c:v",
                        "libopenh264",
                        "-pix_fmt",
                        "yuv420p",
                        str(temporary),
                    ],
                    check=True,
                )
                temporary.replace(video)
                record.write_text(json.dumps(row, indent=2))
            del result
            dist.barrier(device_ids=[device])

        return generate


__all__ = ["LingBotWorldV2CausalPretrain", "LingBotWorldV2CausalFast"]

"""Cosmos3 Super and Edge image-to-video through the official cosmos-framework CLI."""

from __future__ import annotations

import importlib
import os
import runpy
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import stable_hash
from worldaakit.models._shared.video_evidence import (
    check_input_cache, checkpoint_identity, generation_evidence, input_evidence, source_identity,
)
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.runtime import Runtime, gpu_ids as _gpu_ids

from ._backends.cosmos3_official import scoring_video

def stage_vision_input(uri, directory):
    """Preserve bytes while giving content-addressed images a native suffix."""
    source = Path(uri)
    if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        return str(source)
    from PIL import Image

    with Image.open(source) as image:
        extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
    if extension is None:
        raise ValueError("Unsupported Cosmos first-frame image format")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("first_frame" + extension)
    shutil.copyfile(source, target)
    return str(target)


class Cosmos3SuperI2V(ModelAdapter):
    """Official resident Cosmos3 pipeline."""

    id = "cosmos3-super-i2v-official"
    name = "Cosmos3 Super Image2Video (official backend)"
    checkpoint_revision = "580f3f28e33ba93c8d464768876da8c322619aad"
    code_revision = "cf5d68c00d97ccd2480a2320ed652b92dec63102"
    endpoints = {
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(
            parameters={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "seed": {"type": "integer"},
                    "frames": {"type": "integer", "minimum": 1},
                    "fps": {"type": "integer", "minimum": 1},
                    "seconds": {"type": "integer", "const": 5},
                    "resolution": {"type": "string", "enum": ["480", "720"]},
                    "aspect_ratio": {"type": "string", "enum": ["16,9"]},
                    "prompt_setting": {"type": "string"},
                    "steps": {"type": "integer", "minimum": 1},
                    "guidance": {"type": "number", "minimum": 0},
                    "shift": {"type": "number", "exclusiveMinimum": 0},
                    "sigma_max": {"type": "number", "exclusiveMinimum": 0},
                    "guidance_interval": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "negative_prompt": {"type": "string"},
                    "discard_first_frame": {"type": "boolean"},
                },
            },
        )
    }
    options = {
        'audio_tokenizer': Option(),
        'checkpoint': Option(),
        'generation_dir': Option(),
        'repo': Option(),
        'wan_vae': Option(),
        'ffmpeg': Option(),
        'ffprobe': Option(),
        'parallelism_preset': Option(type=str, default="throughput"),
        'context_parallel_size': Option(type=int, default=1),
    }
    # The official pipeline runs through context.call in this environment; predict stays in the core process.
    runtime = Runtime(
        isolate=False,
        imports=("torch", "transformers", "diffusers", "hydra", "numpy", "safetensors", "PIL", "cosmos_framework"),
        python_paths=("{repo}",), import_roots={"cosmos_framework": "{repo}"},
        assets=("{checkpoint}", "{repo}", "{wan_vae}", "{audio_tokenizer}/avae_48k_noncausal_25hz_64ch.ckpt",
                "{audio_tokenizer}/avae_48k_noncausal_25hz_64ch.json"),
    )

    def runtime_for_run(self):
        required = ("checkpoint", "repo", "environment", "wan_vae", "audio_tokenizer")
        if any(not self.options.get(key) for key in required):
            raise ValueError("Cosmos3 requires " + ", ".join(required))
        self._parallelism(_gpu_ids(self.options.get("gpus", "0,1,2,3,4,5,6,7")))
        return replace(self.runtime, binaries=tuple(str(self.options[key]) for key in ("ffmpeg", "ffprobe")
                                                   if self.options.get(key)))

    def _parallelism(self, devices):
        cp = self.options.get("context_parallel_size", 1)
        if cp < 1 or len(devices) % cp:
            raise ValueError("context_parallel_size must be positive and divide the GPU count")
        return cp, len(devices) // cp
    tags = ("cosmos3", "official", "video-generation")

    def start(self, context):
        super().start(context)
        self.source_evidence = {
            "code": source_identity(self.options["repo"], self.code_revision),
            "weights": checkpoint_identity(self.options["checkpoint"], self.checkpoint_revision),
        }

    @staticmethod
    def sample(request, name):
        p = request.parameters
        # Parameter names are shared typed request controls, not benchmark IDs.
        sample = {
            "name": name,
            "model_mode": "image2video",
            "prompt": request.inputs["prompt"].data,
            "vision_path": request.inputs["image"].uri,
            "fps": int(p.get("fps", 16)),
            "num_frames": int(p.get("frames", 81)),
            "resolution": str(p.get("resolution", "480")),
            "aspect_ratio": str(p.get("aspect_ratio", "16,9")),
            "enable_sound": False,
            "seed": int(p.get("seed", 42)),
            "native_prompt_upsampling": False,
        }
        for key, target in (("steps", "num_steps"), ("guidance", "guidance"),
                            ("shift", "shift"), ("sigma_max", "sigma_max"),
                            ("negative_prompt", "negative_prompt"), ("guidance_interval", "guidance_interval")):
            if key in p:
                sample[target] = p[key]
        return sample

    def predict(self, request):
        return self.predict_many((request,))[0]

    def predict_many(self, requests):
        if self.context is None:
            raise RuntimeError("model must be started")
        requests = tuple(requests)
        if not requests:
            return ()
        from worldaakit.io import write_jsonl

        devices = _gpu_ids(self.options.get("gpus", "0,1,2,3,4,5,6,7"))
        if None in devices:
            raise ValueError("Cosmos3 requires explicit GPUs")
        cp, dp = self._parallelism(devices)
        root = Path(
            self.options.get("generation_dir", self.context.run_dir / "model" / self.id)
        ).resolve()
        root.mkdir(parents=True, exist_ok=True)
        evidence = [
            generation_evidence(r, self.id, self.source_evidence)
            for r in requests
        ]
        samples = [
            self.sample(r, stable_hash({"request": r.to_dict(), "generation": e})[:16])
            for r, e in zip(requests, evidence, strict=True)
        ]
        for sample in samples:
            sample["vision_path"] = stage_vision_input(
                sample["vision_path"], root / "inputs" / sample["name"]
            )
        if hasattr(self.context, "report_progress"):
            self.context.report_progress(
                0, len(requests), description="检查视频缓存", unit="样本"
            )
        pending = []
        for request, sample, expected in zip(requests, samples, evidence, strict=True):
            video = root / sample["name"] / "vision.mp4"
            check_input_cache(
                video.parent, expected, has_video=video.is_file()
            )
            record = root / sample["name"] / "sample_outputs.json"
            if not video.is_file() or not record.is_file():
                pending.append(sample)
            else:
                from worldaakit.io import read_json

                saved = read_json(root / sample["name"] / "sample_args.json")
                if any(
                    saved.get(key) != sample[key]
                    for key in sample
                ):
                    raise ValueError("Cached Cosmos3 inputs mismatch")
                if (
                    read_json(record).get("status") != "success"
                    or video.stat().st_size == 0
                ):
                    pending.append(sample)
        if pending:
            inputs = root / "inputs.jsonl"
            write_jsonl(inputs, pending)
            env = str(self.options["environment"])
            repo = str(self.options["repo"])
            self.context.call(
                generate_batch,
                {"arguments": [
                    "--parallelism-preset=" + self.options.get("parallelism_preset", "throughput"),
                    f"--dp-shard-size={dp}",
                    "--dp-replicate-size=1",
                    f"--cp-size={cp}",
                    "--cfgp-size=1",
                    "--no-guardrails",
                    "--keep-going",
                    "-i",
                    str(inputs),
                    "-o",
                    str(root),
                    "--checkpoint-path",
                    str(self.options["checkpoint"]),
                ]},
                runtime=self.runtime_id,
                launcher="torchrun",
                nproc_per_node=len(devices),
                name="cosmos3-official-batch",
                cwd=repo,
                environment={
                    "CUDA_VISIBLE_DEVICES": ",".join(devices),
                    "PATH": str(Path(env) / "bin")
                    + os.pathsep
                    + os.environ.get("PATH", ""),
                    "PYTHONPATH": repo + os.pathsep + os.environ.get("PYTHONPATH", ""),
                    "COSMOS_WAN_VAE_PATH": str(self.options["wan_vae"]),
                    "COSMOS_AVAE_DIR": str(self.options["audio_tokenizer"]),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "HF_HOME": str(
                        Path(self.options["checkpoint"]).resolve().parent.parent
                        / "hf_cache"
                    ),
                    "OMP_NUM_THREADS": "4",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "LD_LIBRARY_PATH": "",
                    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
                },
                timeout_seconds=self.options.get("timeout_seconds"),
            )
        from worldaakit.io import read_json

        bundles = []
        for request, sample in zip(requests, samples, strict=True):
            directory = root / sample["name"]
            output = directory / "vision.mp4"
            record = read_json(directory / "sample_outputs.json")
            if (
                record.get("status") != "success"
                or not output.is_file()
                or output.stat().st_size == 0
            ):
                raise RuntimeError(f"Cosmos3 failed: {request.case_id}")
            raw_output = output
            if request.parameters.get("discard_first_frame", False):
                output = scoring_video(output, sample["num_frames"], sample["fps"],
                                       self.options.get("ffmpeg", "ffmpeg"),
                                       self.options.get("ffprobe", "ffprobe"))
            bundles.append(
                ArtifactBundle(
                    request_id=request.id,
                    case_id=request.case_id,
                    outputs={
                        "video": Artifact(
                            "core.video",
                            uri=str(output.resolve()),
                            mime_type="video/mp4",
                        )
                    },
                    provenance={
                        "model": self.id,
                        "checkpoint": str(self.options["checkpoint"]),
                        "source_identity": getattr(self, "source_evidence", {}),
                        "input_image_sha256": input_evidence(request)["image_sha256"],
                        "backend": "cosmos_framework.scripts.inference",
                        "raw_video": str(raw_output.resolve()),
                        "discard_first_frame": bool(request.parameters.get("discard_first_frame", False)),
                    },
                )
            )
            if hasattr(self.context, "report_progress"):
                self.context.report_progress(
                    len(bundles),
                    len(requests),
                    description="视频已生成并校验",
                    unit="样本",
                )
        return tuple(bundles)


# Bootstrap the official Cosmos CLI with explicit offline tokenizer locations (runs in the
# torchrun workers). Only asset resolution is adapted. The official parser, resident pipeline,
# sampler, batching, and video export remain in cosmos_framework.scripts.inference.


def install_local_assets(checkpoint_db, wan_vae, audio_tokenizer):
    # HF snapshot links point to extensionless blobs. The official loader
    # selects its format from the pathname, so preserve the .pth link name.
    wan_vae = Path(os.path.abspath(wan_vae))
    audio = Path(audio_tokenizer).resolve()
    required = [
        wan_vae,
        audio / "avae_48k_noncausal_25hz_64ch.ckpt",
        audio / "avae_48k_noncausal_25hz_64ch.json",
    ]
    if any(not path.is_file() for path in required):
        raise ValueError(
            "Cosmos requires the complete local Wan VAE and AVAE tokenizer"
        )
    original_download = checkpoint_db.CheckpointConfig.download
    original_v2 = checkpoint_db.download_checkpoint_v2

    def download(config):
        if config.name == "Wan2.2/vae":
            return str(wan_vae)
        if config.name == "AVAE":
            return str(audio)
        return original_download(config)

    def download_v2(uri, **kwargs):
        if str(uri).replace("\\", "/").endswith("Wan2.2_VAE.pth"):
            return str(wan_vae)
        return original_v2(uri, **kwargs)

    checkpoint_db.CheckpointConfig.download = download
    checkpoint_db.download_checkpoint_v2 = download_v2


def generate_batch(payload):
    checkpoint_db = importlib.import_module("cosmos_framework.utils.checkpoint_db")
    install_local_assets(
        checkpoint_db, os.environ["COSMOS_WAN_VAE_PATH"], os.environ["COSMOS_AVAE_DIR"]
    )
    previous = sys.argv
    try:
        sys.argv = ["cosmos_framework.scripts.inference", *payload["arguments"]]
        try:
            runpy.run_module("cosmos_framework.scripts.inference", run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
    finally:
        sys.argv = previous


class Cosmos3EdgeI2V(Cosmos3SuperI2V):
    """Official Edge checkpoint; shared native CLI orchestration, not Super weights."""

    id = "cosmos3-edge-i2v-official"
    name = "Cosmos3 Edge Image2Video (official backend)"
    checkpoint_revision = "344d602b128d1bbdacb43b08d0a3626f46343e29"


class Cosmos3NanoI2V(Cosmos3SuperI2V):
    """Official Nano checkpoint; shared native CLI orchestration, not Super weights."""

    id = "cosmos3-nano-i2v-official"
    name = "Cosmos3 Nano Image2Video (official backend)"
    checkpoint_revision = "e59a53c25979a090fa8706c9acc0c254a6e89b92"


__all__ = ["Cosmos3EdgeI2V", "Cosmos3NanoI2V", "Cosmos3SuperI2V"]

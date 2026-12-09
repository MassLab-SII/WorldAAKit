"""Explicit local assets for the upstream VBench2 scorers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch


# Published Instance detector inference settings for VBench2 fd18b3d.
# Taken from the official checkpoint's args.json (Drive 1gDiDgeIk1y4BrQW1UO5isIemcmzU0eMc).
# Keep the benchmark's judge configuration here, rather than requiring training metadata.
INSTANCE_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
INSTANCE_MODEL_TYPE = "qwen2_5_vl"
INSTANCE_TEMPLATE = "qwen2_5_vl"
INSTANCE_SYSTEM = "You are a helpful and harmless assistant."


def local_file(value, label):
    if not value:
        raise ValueError(f"VBench2 requires a local {label} path")
    path = Path(os.path.expandvars(str(value))).expanduser().resolve()
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"VBench2 {label} missing or empty: {path}")
    return path


def local_model(value, label):
    if not value:
        raise ValueError(f"VBench2 requires a local {label} directory")
    root = Path(os.path.expandvars(str(value))).expanduser().resolve()
    local_file(root / "config.json", label + " config")
    indices = [
        *root.glob("*.safetensors.index.json"),
        *root.glob("pytorch_model*.bin.index.json"),
    ]
    if indices:
        weights = {
            name
            for index in indices
            for name in json.loads(index.read_text())["weight_map"].values()
        }
    else:
        weights = {
            path.name
            for pattern in ("*.safetensors", "pytorch_model*.bin")
            for path in root.glob(pattern)
        }
    if not weights:
        raise FileNotFoundError(f"VBench2 {label} weights missing: {root}")
    for name in weights:
        local_file(root / name, label + " weights")
    return root


def load_llava_video(assets, *, device_map="cuda:0"):
    judge = local_model(assets.get("llava"), "LLaVA-Video")
    vision = local_model(assets.get("vision_tower"), "SigLIP")
    from llava.model import llava_arch
    from llava.model.builder import load_pretrained_model
    from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower

    # Upstream selects CLIP for any existing filesystem path before testing
    # for SigLIP. Select its original SigLIP class explicitly for our local
    # tower; the class, weights and image preprocessing remain unchanged.
    def build_local_vision(config, **kwargs):
        return SigLipVisionTower(str(vision), vision_tower_cfg=config, **kwargs)

    with patch.object(llava_arch, "build_vision_tower", build_local_vision):
        return load_pretrained_model(
            str(judge),
            None,
            "llava_qwen",
            torch_dtype="bfloat16",
            device_map=device_map,
            local_files_only=True,
            overwrite_config={"mm_vision_tower": str(vision)},
        )


def load_cotracker2(assets):
    checkpoint = local_file(assets.get("cotracker_checkpoint"), "CoTracker2 checkpoint")
    from cotracker.predictor import CoTrackerPredictor

    # Match the official hubconf.cotracker2 entry point, without Torch Hub.
    return CoTrackerPredictor(
        checkpoint=str(checkpoint), offline=True, v2=True, window_len=8
    )


def load_qwen(assets):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = str(local_model(assets.get("qwen"), "Qwen2.5-7B-Instruct"))
    model = AutoModelForCausalLM.from_pretrained(
        root, torch_dtype="auto", device_map="cuda:0", local_files_only=True
    ).eval()
    return model, AutoTokenizer.from_pretrained(root, local_files_only=True)


def instance_assets(assets):
    """Resolve the fixed official judge using local weights, without args.json."""
    value = assets.get("instance_adapter")
    if not value:
        raise ValueError("VBench2 requires a local instance adapter directory")
    adapter = Path(os.path.expandvars(str(value))).expanduser().resolve()
    weights = [
        *adapter.rglob("adapter_model.safetensors"),
        *adapter.rglob("adapter_model.bin"),
    ]
    if not weights:
        raise FileNotFoundError(f"VBench2 instance adapter weights missing: {adapter}")
    for path in weights:
        local_file(path, "instance adapter weights")
        local_file(path.parent / "adapter_config.json", "instance adapter config")
    value = assets.get("instance_base")
    if not value:
        root = assets.get("instance_model_root")
        if not root:
            raise ValueError("VBench2 requires a local instance model root")
        value = Path(os.path.expandvars(str(root))).expanduser() / INSTANCE_MODEL_ID
    return adapter, local_model(value, "instance detector base model")

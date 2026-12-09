"""Local asset and import requirements; safe to inspect in the core environment."""

from ._models import instance_assets, local_file, local_model

LLAVA = ("judge", "vision_tower")
REASONING_DIMENSIONS = (
    "Complex_Plot",
    "Complex_Landscape",
    "Human_Interaction",
    "Motion_Order_Understanding",
)
DIMENSION_ASSETS = {
    **{
        d: LLAVA
        for d in (
            "Human_Clothes",
            "Composition",
            "Dynamic_Spatial_Relationship",
            "Dynamic_Attribute",
            "Motion_Rationality",
            "Mechanics",
            "Thermotics",
            "Material",
        )
    },
    **{d: (*LLAVA, "qwen") for d in REASONING_DIMENSIONS},
    "Camera_Motion": ("cotracker_checkpoint",),
    "Human_Identity": ("arcface_checkpoint", "retinaface_checkpoint"),
    "Multi-View_Consistency": ("cotracker_checkpoint", "raft_checkpoint"),
    "Human_Anatomy": (
        "anatomy_data_root",
        "clip",
        "yolo_checkpoint",
        "anatomy_human_checkpoint",
        "anatomy_face_checkpoint",
        "anatomy_hand_checkpoint",
    ),
    "Instance_Preservation": ("instance_adapter", "instance_model_root"),
    "Diversity": ("vgg19_checkpoint",),
}
ASSET_OPTIONS = tuple(
    sorted(
        {key for keys in DIMENSION_ASSETS.values() for key in keys} | {"instance_base"}
    )
)


def asset_keys(dimensions, options=None):
    """Match the instance loader's explicit-base precedence during preflight."""
    keys = {key for dimension in dimensions for key in DIMENSION_ASSETS[dimension]}
    if "instance_model_root" in keys and (options or {}).get("instance_base"):
        keys.remove("instance_model_root")
        keys.add("instance_base")
    return sorted(keys)


def check_ffmpeg():
    """Exercise the same video encoder used by Instance Preservation."""
    import shutil
    import subprocess

    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("ffmpeg is required for Instance Preservation")
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=16x16:rate=1",
            "-frames:v",
            "1",
            "-c:v",
            "libx264",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode:
        raise RuntimeError(
            f"VBench2 ffmpeg/libx264 check failed: {result.stderr.strip()}"
        )


def check_detection_ops(*, include_mmcv):
    """Check the compiled operators rather than just their Python wrappers."""
    import torch
    from torchvision.ops import nms as torchvision_nms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    boxes = torch.tensor(
        [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]], device=device
    )
    scores = torch.tensor([0.9, 0.8], device=device)
    if include_mmcv:
        from mmcv.ops import nms

        assert nms(boxes, scores, 0.5)[1].tolist() == [0], "MMCV NMS check failed"
    assert torchvision_nms(boxes, scores, 0.5).tolist() == [0], (
        "Torchvision NMS check failed"
    )


def check_assets(dimensions, options):
    """Run inside the scoring environment; no downloads or model initialization."""
    import importlib
    import inspect

    for key in asset_keys(dimensions, options):
        if key in {
            "instance_adapter", "instance_base", "instance_model_root", "anatomy_data_root"
        }:
            continue
        check = (
            local_model
            if key in {"judge", "vision_tower", "qwen", "clip"}
            else local_file
        )
        check(options.get(key), key)
    if "Instance_Preservation" in dimensions:
        _, base = instance_assets(options)
        from qwen_vl_utils import vision_process  # noqa: F401
        from swift.llm import (  # noqa: F401
            InferRequest,
            PtEngine,
            RequestConfig,
            get_model_tokenizer,
            get_template,
        )
        from swift.tuners import Swift
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # noqa: F401

        importlib.import_module("av")

        assert hasattr(PtEngine, "from_model_template"), (
            "install VBench2's published Instance_detector Swift runtime"
        )
        assert callable(Swift.from_pretrained), "Swift LoRA loader unavailable"
        AutoProcessor.from_pretrained(str(base), local_files_only=True)
        check_ffmpeg()
    if any(d in dimensions for d in ("Camera_Motion", "Multi-View_Consistency")):
        from cotracker.predictor import CoTrackerPredictor

        assert "v2" in inspect.signature(CoTrackerPredictor).parameters, (
            "install a CoTracker version supporting v2"
        )
    if "Human_Anatomy" in dimensions:
        from importlib.metadata import version

        importlib.import_module("lvis")
        assert version("lvis") == "0.5.3", "install VBench2's published lvis==0.5.3"
        importlib.import_module("._anatomy.detect", __package__)
        from .human_anatomy import check_detector_dataset

        check_detector_dataset(options)
        check_detection_ops(include_mmcv=True)
    elif "Human_Identity" in dimensions:
        check_detection_ops(include_mmcv=False)
    if "judge" in asset_keys(dimensions):
        from llava.model.builder import load_pretrained_model  # noqa: F401
        from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower  # noqa: F401
        from transformers import AutoImageProcessor, AutoTokenizer

        AutoTokenizer.from_pretrained(
            options["judge"], use_fast=False, local_files_only=True
        )
        AutoImageProcessor.from_pretrained(
            options["vision_tower"], local_files_only=True
        )
    if "qwen" in asset_keys(dimensions):
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(options["qwen"], local_files_only=True)
    for dimension in dimensions:
        module = dimension.lower().replace("-", "_")
        importlib.import_module(f".{module}", __package__)

"""STEVO five-criterion protocol with an explicitly substituted Qwen judge."""

from pathlib import Path

from .qwen_judge import QwenNativeVideo as QwenNativeVideo

VENDOR_ROOT = Path(__file__).parent / "_vendor"
CAMERA_PROFILES = Path(__file__).parent / "camera_profiles"

REVISION = "fea2da8405c9983326ad4b029bd3079312f5a73a"

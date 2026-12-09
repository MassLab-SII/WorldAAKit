"""STEVO five-criterion protocol with an explicitly substituted Qwen judge."""

from pathlib import Path

from worldaakit.api.qwen_video import QwenVideoService
from ..._shared.chat_judges import ChatJudge

VENDOR_ROOT = Path(__file__).parent / "_vendor"
CAMERA_PROFILES = Path(__file__).parent / "camera_profiles"

REVISION = "fea2da8405c9983326ad4b029bd3079312f5a73a"


class QwenNativeVideo(QwenVideoService, ChatJudge):
    id = "qwen-native-video-api"

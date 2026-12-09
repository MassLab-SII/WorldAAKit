"""Qwen3.5 chat models served by vLLM: Qwen3.5-35B-A3B and PhyJudge-9B (Qwen3.5-9B with the
released PhyJudge LoRA merged), a video judge that scores general quality and physical laws."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from worldaakit.api.vllm import VllmChat
from ..._shared.chat_judges import ChatJudge
from worldaakit.options import Option
from ..._shared.judge_formats import VISION_CHAT


PHYJUDGE_REVISION = "222c77403e30f7fa1b663834379cac1d5122fc42"  # the released LoRA and its merge recipe
PHYJUDGE_PARAMETERS = {
    **VISION_CHAT.parameters,
    "properties": {**VISION_CHAT.parameters["properties"],
                   "temperature": {"type": "number", "minimum": 0, "default": 1.0},
                   "max_tokens": {"type": "integer", "minimum": 1, "default": 1024}},
}


class PhyJudge9B(VllmChat, ChatJudge):
    """PhyJudge-9B: Qwen3.5-9B with the released PhyJudge LoRA merged (the official FP32 merge,
    cached below ``merged``), served with its released sampling and reasoning parser; a video is
    sent whole, downscaled to ``video_max_height`` rows with ffmpeg."""

    id = "phyjudge-9b"
    name = "PhyJudge-9B"
    endpoints = {"default": VISION_CHAT.endpoint(parameters=PHYJUDGE_PARAMETERS)}
    options = {
        "checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/Qwen/Qwen3.5-9B", description="the base model"),
        "lora": Option(path=True, default="$WORLDAAKIT_MODELS/NU-World-Model-Embodied-AI/phyjudge-9B"),
        "merged": Option(path=True, scope="runtime", description="writable cache of the merged weights"),
        "enable_thinking": Option(bool, default=False),
        "video_max_height": Option(int, default=360, description="rows the video is downscaled to"),
    }
    runtime = replace(VllmChat.runtime, assets=("{checkpoint}", "{lora}"),
                      checks=(*VllmChat.runtime.checks, "import torch; from safetensors.torch import load_file, save_file",
                              "import subprocess; subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', "
                              "'color=s=16x16', '-frames:v', '1', '-c:v', 'libx264', '-f', 'null', '-'], check=True)"))
    served_name = "phyjudge"
    video_input = "video_url"
    sampling = {"top_p": 0.95, "presence_penalty": 1.5, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}

    def __init__(self, options=None):
        super().__init__(options)
        self.video_max_height = int(self.option("video_max_height"))
        if self.video_max_height < 16:
            raise ValueError(f"{self.id}: video_max_height must be at least 16")

    def checkpoint_dir(self) -> Path:
        from .merge import ensure_merged_judge

        return ensure_merged_judge(self.path("checkpoint"), self.path("lora"), self.path("merged", required=False),
                                   revision=PHYJUDGE_REVISION)

    def server_arguments(self) -> list[str]:
        return ["--enforce-eager", "--limit-mm-per-prompt", '{"video": 1}', "--reasoning-parser", "deepseek_r1"]



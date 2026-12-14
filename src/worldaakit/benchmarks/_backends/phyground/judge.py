"""PhyJudge-9B inference, official prompts, parse retries and per-video scores."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re

from worldaakit.api.vllm import VllmChat
from worldaakit.options import Option
from ..._shared.chat_judges import ChatJudge, OpenAIChat
from ..._shared.judge_formats import VISION_CHAT
from ._vendor import REVISION
from ._vendor.eval_types import LawScore, PhysicalSummary
from ._vendor.physics_criteria import CRITERIA
from ._vendor.prompts import PromptConfig
from ._vendor.vlm_common import parse_single_general_score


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


SCORERS = {
    "judge": (
        (PhyJudge9B, "default", ('text',)),
        (OpenAIChat, "default", ('text',)),
    ),
}
JUDGE_ATTEMPTS = 3


def recover_general_score(row: dict, metric: str) -> float | None:
    raw = row.get("raw_response_general")
    if not isinstance(raw, str):
        return None
    try:
        responses = json.loads(raw)
    except json.JSONDecodeError:
        return None
    response = responses.get(metric) if isinstance(responses, dict) else None
    if not isinstance(response, str):
        return None
    match = re.fullmatch(
        rf"\s*{re.escape(metric)}\s*[.:=]?\s*([1-5])\s*",
        response,
        flags=re.IGNORECASE,
    )
    return float(match.group(1)) if match else None


def evaluate(judge, pairs, entries, *, max_tokens, prompt_config):
    if max_tokens < 1:
        raise ValueError("PhyGround requires positive max_tokens")
    cfg = PromptConfig.load(prompt_config)
    # One judge request per (video, general metric) and per (video, physical law).
    items = []  # (case index, "general" | "law", key, prompt)
    for index, (case, _) in enumerate(pairs):
        text = entries[case.id]["prompt"]
        for metric in cfg.general_keys:
            items.append((index, "general", metric, cfg.build_eval_prompt(text, metric)))
        for law in entries[case.id]["physical_laws"]:
            items.append((index, "law", law, cfg.build_physical_prompt(text, law, CRITERIA[law])))
    answers: dict[int, tuple] = {}  # item index -> (score, raw text, rationale, usage)
    pending = list(range(len(items)))
    for attempt in range(JUDGE_ATTEMPTS):
        if not pending:
            break
        replies = judge.invoke_many(
            [{"system": cfg.system_prompt, "prompt": items[i][3],
              "video": pairs[items[i][0]][1].outputs["video"]} for i in pending],
            parameters=[{"max_tokens": max_tokens, **({"seed": attempt} if attempt else {})} for _ in pending])
        retry = []
        for i, reply in zip(pending, replies, strict=True):
            raw = reply.outputs["text"].data
            score, rationale = parse_single_general_score(raw, items[i][2])
            answers[i] = (score, raw, rationale, dict(reply.usage))
            if score is None:
                retry.append(i)
        pending = retry
    results = []
    for index, (case, _) in enumerate(pairs):
        mine = [(i, kind, key) for i, (owner, kind, key, _) in enumerate(items) if owner == index]
        general = {key: answers[i][0] for i, kind, key in mine if kind == "general"}
        if all(value is None for value in general.values()):
            raise RuntimeError(f"PhyJudge gave no parseable general score for {case.id}")
        law_scores = {}
        for i, kind, law in mine:
            if kind != "law":
                continue
            score = answers[i][0]
            law_scores[law] = (LawScore.failed(law) if score is None
                               else LawScore.not_observed(law) if score == "na"
                               else LawScore.scored(law, int(score)))
        physical = PhysicalSummary.from_law_scores(law_scores, len(entries[case.id]["physical_laws"]))
        values = [value for value in general.values() if isinstance(value, (int, float))]
        usage = {"general": {}, "physical": {}}
        for i, kind, key in mine:
            if answers[i][3]:
                usage["general" if kind == "general" else "physical"][key] = answers[i][3]
        results.append({
            **general, "general_avg": sum(values) / len(values) if values else None,
            "physical": physical.to_dict(),
            "raw_response_general": json.dumps({key: answers[i][1] for i, kind, key in mine if kind == "general"}),
            "raw_response_physical": json.dumps({key: answers[i][1] for i, kind, key in mine if kind == "law"}),
            "rationale_general": json.dumps({key: answers[i][2] for i, kind, key in mine if kind == "general"}),
            "rationale_physical": json.dumps({key: answers[i][2] for i, kind, key in mine if kind == "law"}),
            "usage": usage,
            "video": case.id, "prompt": entries[case.id]["prompt"],
            "physical_laws": entries[case.id]["physical_laws"],
        })
    return {
        "results": results,
        "expected_laws": {stem: entry["physical_laws"] for stem, entry in entries.items()},
        "inference_config": {
            "max_tokens": max_tokens,
            "prompt_config": prompt_config,
            "prompt_revision": REVISION,
            "attempts": JUDGE_ATTEMPTS,
        },
    }

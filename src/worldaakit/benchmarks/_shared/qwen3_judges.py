"""Qwen3-VL scoring operations, including first-token scores."""
from dataclasses import replace
from worldaakit.adapter import ModelAdapter
from worldaakit.api.qwen_vl import NativeQwenChat, Qwen3Weights
from worldaakit.protocols import CHAT
from .chat_judges import ChatJudge


class Qwen3VL8BInstruct(Qwen3Weights, ChatJudge):
    id = "qwen3-vl-8b"

    def complete(self, messages, parameters, request):
        candidates = parameters.get("candidates")
        reply, logits = self.generate(messages, parameters, scores=bool(candidates))
        scores = None
        if candidates:
            import torch

            logprobs = torch.log_softmax(logits.float(), dim=-1)
            scores = {candidate: logprobs[self._processor.tokenizer.encode(candidate)[0]].item()
                      for candidate in candidates}
        return replace(reply, scores=scores)


class Qwen3VLNative(NativeQwenChat, ModelAdapter):
    id = "qwen3-vl-8b-native"
    endpoints = {
        "default": CHAT.flags(*CHAT.available_flags).endpoint(
            inputs={"messages": CHAT.inputs["messages"]},
            parameters={"type": "object", "additionalProperties": False},
        )
    }

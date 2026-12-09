"""VILA-EWM (Qwen2 1.5B), a video judge fine-tuned to answer instruction-following,
common-sense and physics questions about a generated video, through the VILA package (its own
environment).

Answers text only (no candidate scores). A system message is prepended to the prompt text,
since ``generate_content`` takes one sequence of media and text.
"""
from __future__ import annotations

from worldaakit.api.chat import Reply
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime
from ..._shared.chat_judges import ChatJudge


class VilaEWM(ChatJudge):
    id = "vila-ewm-qwen2-1.5b"
    name = "VILA-EWM Qwen2 1.5B"
    outputs = {"text": "core.text"}
    options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/Efficient-Large-Model/vila-ewm-qwen2-1.5b")}
    runtime = Runtime(environment="worldaakit-worldmodelbench", shard=True, variables=OFFLINE,
                      assets=("{checkpoint}", "{checkpoint}/llm/config.json", "{checkpoint}/vision_tower/config.json",
                              "{checkpoint}/mm_projector/config.json"),
                      checks=("import cv2, decord, llava; from llava.model.builder import load_pretrained_model",))
    tags = ("vision-language", "judge")

    def start(self, context):
        super().start(context)
        self._judge = None

    def complete(self, messages, parameters, request):
        import llava

        if self._judge is None:
            self._judge = llava.load(str(self.path("checkpoint")))
        system = [part["text"] for message in messages if message["role"] == "system" for part in message["content"]]
        content = []
        for message in messages:
            if message["role"] != "user":
                continue
            for part in message["content"]:
                if part["type"] == "image":
                    content.append(llava.Image(str(part["path"])))
                elif part["type"] == "video":
                    content.append(llava.Video(str(part["path"])))
                else:
                    content.append("\n".join([*system, part["text"]]) if system else part["text"])
        generation = None
        if parameters.get("max_tokens") is not None or parameters.get("temperature") is not None:
            from transformers import GenerationConfig

            temperature = float(parameters.get("temperature", 0))
            generation = GenerationConfig(max_new_tokens=parameters.get("max_tokens"), do_sample=temperature > 0,
                                          **({"temperature": temperature} if temperature > 0 else {}))
        response = self._judge.generate_content(content, generation_config=generation)
        return Reply(str(response))

    def close(self):
        self._judge = None
        super().close()


__all__ = ["VilaEWM"]

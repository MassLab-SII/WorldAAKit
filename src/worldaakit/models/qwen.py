"""Qwen via managed vLLM or an existing Chat Completions service."""
from worldaakit import Option
from worldaakit.api.vllm import VllmServer
from worldaakit.io import read_json
from worldaakit.protocols import CHAT
from ._shared.hosted_chat import HostedChat


class _Qwen(HostedChat):
    endpoints = {"chat": CHAT.flags("image", "multi_image", "video", "interleaved", "frame_labels")}
    endpoint_aliases = {"default": "chat", "interleaved": "chat"}
    tags = ("vision-language", "api", "vllm")
    key_env = "QWEN_API_KEY"
    backends = ("vllm", "api")
    options = {
        **VllmServer.options,
        "backend": Option(str, default="vllm", description="vllm starts local workers, api connects to base_url"),
        "checkpoint": Option(path=True, description="Local Qwen checkpoint for backend=vllm"),
        "server_args": Option(list, description="Extra vLLM arguments, e.g. a chat template or quantization mode"),
        "tensor_parallel_size": Option(int, scope="runtime", description="Same as gpus_per_worker, default 1"),
        "base_url": Option(str, description="Existing Chat Completions API root for backend=api"),
        "enable_thinking": Option(bool, description="Template switch for vLLM-compatible deployments"),
        "frame_count": Option(int, default=32),
    }

    def __init__(self, options=None):
        super().__init__(options)
        thinking = self.options.get("enable_thinking", False if self.backend == "vllm" else None)
        if thinking is not None:
            extra = dict(self.option("extra_body") or {})
            template = dict(extra.get("chat_template_kwargs", {}))
            if "enable_thinking" in self.options and template.get("enable_thinking", thinking) != thinking:
                raise ValueError("Conflicting enable_thinking and extra_body.chat_template_kwargs values")
            template.setdefault("enable_thinking", thinking)
            self.options["extra_body"] = {**extra, "chat_template_kwargs": template}

    def configuration(self, p):
        config = read_json(p / "config.json")
        text = config.get("text_config", {})
        if (config.get("model_type"), text.get("hidden_size"), text.get("num_hidden_layers")) != self.layout:
            raise ValueError(f"{self.id}: incompatible checkpoint architecture in {p}")
        return {}


class Qwen3p8_27B(_Qwen):
    id = "qwen3.8-27b"
    name = "Qwen3.8-27B"
    options = {"model": Option(str, default=id)}
    layout = ("qwen3_5", 5120, 64)


class Qwen3p5_9B(_Qwen):
    id = "qwen3.5-9b"
    name = "Qwen3.5-9B"
    options = {"model": Option(str, default=id)}
    layout = ("qwen3_5", 4096, 32)

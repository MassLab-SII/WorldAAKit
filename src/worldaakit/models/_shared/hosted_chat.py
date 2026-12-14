"""Named models share media encoding and chat calls across managed and external servers."""
from dataclasses import replace

from worldaakit import Option, Runtime
from worldaakit.api.chat import ChatCompletions
from worldaakit.api.http import base_url
from worldaakit.api.openai_chat import OpenAIConnection
from worldaakit.api.vllm import VllmServer
from worldaakit.protocols import CHAT
from worldaakit.runtime import gpu_ids
from .chat_media import sample_video
from .local_chat import checkpoint_content


def _parallel_size(options):
    tp = options.get("tensor_parallel_size")
    size = options.get("gpus_per_worker", tp if tp is not None else 1)
    if type(size) is not int or size < 1 or (tp is not None and (type(tp) is not int or tp != size)):
        raise ValueError("tensor_parallel_size and gpus_per_worker must agree and be positive")
    return size


class HostedClient(ChatCompletions):
    def expand_videos(self, messages, videos):
        """Preserve text/media order and the optional frame labels required by chat benchmarks."""
        def parts(content):
            for item in content:
                if item["type"] != "video_url":
                    yield item
                    continue
                url = item["video_url"]["url"]
                if not url.startswith("video:"):
                    raise ValueError("Expected a video artifact reference")
                video = videos[int(url[6:])]
                for index, seconds, data in sample_video(video.uri, self.frame_count, 768):
                    if item.get("frame_labels"):
                        label = f"Video frame {index}" + (f", time {seconds:.3f}s" if seconds is not None else "")
                        yield {"type": "text", "text": label + ":"}
                    yield {"type": "image_url", "image_url": {"url": data}}

        return [{**m, "content": list(parts(m["content"]))} if isinstance(m.get("content"), list) else m
                for m in messages]


class HostedChat(OpenAIConnection):
    chat = CHAT.flags("image", "multi_image", "video", "interleaved", "frame_labels", "usage")
    endpoint_aliases = {"default": "chat"}
    options = {
        "backend": Option(str, default="api", description="Connect to an existing service"),
        "api_format": Option(str, default="chat_completions"),
        "reasoning_effort": Option(str, default="high", description="Default reasoning effort for API requests"),
    }
    clients = {"chat_completions": HostedClient}
    backends = ("api",)
    server = None

    def __init__(self, options=None):
        super().__init__(options)
        self.backend = self.option("backend")
        self.api_format = self.option("api_format")
        if self.backend not in self.backends:
            raise ValueError(f"{self.id}: backend must be one of {self.backends}")
        if self.api_format not in self.clients:
            raise ValueError(f"{self.id}: api_format must be one of {tuple(self.clients)}")
        self.client_type = self.clients[self.api_format]
        if self.backend == "vllm":
            self.parallel_size = self._configure_vllm()
            self.server = VllmServer()
        else:
            local = (set(VllmServer.options) | {"checkpoint"}) & self.options.keys()
            if local:
                raise ValueError(f"{self.id}: local options {sorted(local)} require backend=vllm")
            url = self.option("base_url")
            if not url:
                raise ValueError(f"{self.id}: backend=api requires base_url")
            base_url(url, allow_http=self.options.get("allow_http", False))
        if self.api_format != "chat_completions" and (self.option("request_profile") or self.option("extra_body")):
            raise ValueError("request_profile and extra_body require api_format=chat_completions")
        if self.option("request_profile") == "claude":
            raise ValueError("Use api_format=messages for native Claude requests")
        reserved = {"model", "messages", "stream"} & (self.option("extra_body") or {}).keys()
        if reserved:
            raise ValueError(f"extra_body cannot replace {sorted(reserved)}")
        model = self.option("model")
        if not model or not model.strip():
            raise ValueError("model must be a nonempty deployment name")
        self.options["model"] = model

    def _configure_vllm(self):
        if not self.options.get("checkpoint"):
            raise ValueError(f"{self.id}: backend=vllm requires checkpoint")
        if self.api_format != "chat_completions" or any(
                self.options.get(k) for k in ("base_url", "api_key_env", "request_profile")):
            raise ValueError("Local vLLM manages its own Chat Completions endpoint. Use backend=api for a URL.")
        group = _parallel_size(self.options)
        if group > 1 and self.options.get("gpus") is None:
            raise ValueError("Set gpus explicitly when using multiple GPUs per vLLM worker")
        if len(gpu_ids(self.options.get("gpus"))) % group:
            raise ValueError("gpus must form complete vLLM worker groups")
        if not 0 < (self.option("gpu_memory_utilization") or 0) <= 1 or (self.option("max_model_len") or 0) < 1:
            raise ValueError("Invalid gpu_memory_utilization or max_model_len for vLLM")
        for argument in self.option("server_args") or ():
            flag = str(argument).split("=", 1)[0].replace("_", "-")
            if flag in {"--host", "--port", "--model", "--served-model-name", "--api-key",
                        "--tensor-parallel-size", "-tp", "--config", "--gpu-memory-utilization", "--max-model-len"}:
                raise ValueError(f"server_args cannot override managed option {flag}")
        return group

    def lane_options(self, overrides):
        options = super().lane_options(overrides)
        if self.backend == "vllm" and {"gpus_per_worker", "tensor_parallel_size"}.intersection(overrides):
            options.pop("tensor_parallel_size", None)
            options["gpus_per_worker"] = _parallel_size(overrides)
        return options

    def server_command(self, checkpoint, port):
        return VllmServer.command(self, checkpoint, port, self.options["model"], parallel_size=self.parallel_size)

    def runtime_for_run(self):
        if self.backend == "vllm":
            return replace(VllmServer.runtime, gpus_per_replica=self.parallel_size)
        key = self._api_key_env(self.option("base_url"))
        return Runtime(secrets=(key,) if key else ())

    def connect(self, context):
        if self.backend == "api":
            return super().connect(context)
        checkpoint = self.path("checkpoint")
        self.configuration(checkpoint)
        return self.server.start(self, context, checkpoint)

    def start(self, context):
        super().start(context)
        extra = self.client.extra_body
        if self.backend == "api" and not (extra.get("chat_template_kwargs") or {}).get("reasoning_effort"):
            extra["reasoning_effort"] = extra.get("reasoning_effort") or self.option("reasoning_effort") or "high"

    def configuration(self, checkpoint):
        """Models may validate their checkpoint layout before launching a local server."""

    def content_identity(self):
        if self.backend == "vllm":
            return checkpoint_content(self.path("checkpoint"))
        return super().content_identity()

    def _bundle(self, request, result):
        """Record the deployment on the final result, independently of the selected protocol."""
        answer = super()._bundle(request, result)
        provenance = {**answer.provenance, "backend": self.backend, "api_format": self.api_format,
                      "served_model": self.options["model"]}
        if self.backend == "vllm":
            provenance["checkpoint"] = str(self.path("checkpoint"))
        return replace(answer, provenance=provenance)

    def close(self):
        if self.server is not None:
            self.server.close()
        super().close()

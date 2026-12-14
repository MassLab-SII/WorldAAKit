"""Connection settings and request execution shared by OpenAI-compatible clients."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
from urllib.parse import urlsplit

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.options import Option
from . import providers
from .chat import ChatCompletions
from .http import LOOPBACK, HttpClient

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAIConnection(ModelAdapter):
    client_type = ChatCompletions
    key_env = "OPENAI_API_KEY"
    name = "OpenAI-compatible chat completions"
    options = {
        "model": Option(str, required=True, description="model name sent in each request"),
        # Which deployment answers: the same model name on another server may be other weights.
        "base_url": Option(str, default=DEFAULT_BASE_URL, description="API root, e.g. a vLLM server's /v1"),
        "frame_count": Option(int, default=8, description="frames sampled from a video input"),
        "extra_body": Option(dict, description="extra request fields, e.g. {chat_template_kwargs: {enable_thinking: false}}"),
        "record_exchange": Option(bool, default=False, description="retain request/response JSON in prediction provenance; no headers"),
        "top_logprobs": Option(int, default=20, description="alternatives inspected for candidate scores"),
        "max_retries": Option(int, default=2, scope="runtime", description="retries of a transient failure"),
        "request_profile": Option(str, description="rewrite each request for a hosted provider as our published "
                                                   "runs sent it: deepseek, kimi, minimax or claude (api.providers)"),
    }
    tags = ("vision-language", "api")

    def __init__(self, options=None):
        super().__init__(options)
        for name, minimum in (("frame_count", 1), ("top_logprobs", 1), ("max_retries", 0)):
            value = self.option(name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{self.id}: {name} must be an integer >= {minimum}")
        providers.check(self.options.get("request_profile"))

    def _api_key_env(self, url):
        """Use the provider's default credential for remote services unless explicitly configured."""
        return self.options.get("api_key_env", None if urlsplit(url).hostname in LOOPBACK else self.key_env)

    def connect(self, context):
        url = str(self.option("base_url"))
        return HttpClient(url, api_key_env=self._api_key_env(url),
                          allow_http=self.options.get("allow_http", False),
                          timeout=self.options.get("request_timeout_seconds", 300))

    def start(self, context):
        self.client = self.client_type(
            self.connect(context),
            model=str(self.options["model"]), frames_dir=context.work_dir / "frames" / self.id,
            frame_count=self.option("frame_count"), max_retries=self.option("max_retries"),
            top_logprobs=self.option("top_logprobs"), extra_body=self.option("extra_body"),
            record_exchange=self.option("record_exchange"), request_profile=self.options.get("request_profile"))
        super().start(context)

    def complete(self, messages, parameters, request):
        return self.client.complete(messages, parameters)

    def converse(self, messages, images, tools, parameters, request):
        return self.client.chat(messages, images, tools, parameters)

    def predict(self, request):
        if self.context is None:
            raise RuntimeError("model must be started before prediction")
        started = time.monotonic()
        inputs = request.inputs
        tools = inputs["tools"].data if "tools" in inputs else None
        messages = inputs["messages"].data
        if inputs.get("videos"):
            messages = self.client.expand_videos(messages, inputs["videos"])
        turn = self.converse(messages, [Path(image.uri) for image in inputs.get("images", ())],
                             tools, dict(request.parameters), request)
        outputs = {"message": Artifact.value("core.json", turn.message),
                   "usage": Artifact.value("core.json", dict(turn.usage))}
        return ArtifactBundle(request.case_id, outputs={name: outputs[name] for name in request.outputs},
                              request_id=request.id, timings={"inference_seconds": time.monotonic() - started},
                              usage=dict(turn.usage),
                              provenance={"model": self.id, **turn.provenance})

    def predict_many(self, requests):
        workers = self.options.get("concurrency", 4)
        if type(workers) is not int or workers < 1:
            raise ValueError(f"{self.id}: concurrency must be a positive integer")
        record = getattr(self.context, "record_prediction", None)
        results, failures = {}, []
        with ThreadPoolExecutor(max_workers=min(workers, max(len(requests), 1))) as pool:
            futures = {pool.submit(self.predict, request): index for index, request in enumerate(requests)}
            for future in as_completed(futures):
                index = futures[future]
                try:
                    results[index] = future.result()
                except Exception as error:
                    failures.append(error)
                else:
                    if record is not None:
                        record(requests[index], results[index])
        if failures:
            raise failures[0]
        return tuple(results[index] for index in range(len(requests)))

    def close(self):
        self.client = None
        super().close()

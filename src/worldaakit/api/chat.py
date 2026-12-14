"""Chat Completions requests, media encoding and provider replies."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
import subprocess
import tempfile
import time
import warnings
from typing import Any, Mapping, Sequence

from worldaakit.adapter import ModelAdapter
from worldaakit.io import digest_file


def generation_finish_reason(tokens, max_new_tokens, model):
    """Classify one unpadded completion from Transformers generate()."""
    if len(tokens) < max_new_tokens:
        return "stop"
    config = model.generation_config
    # Forced EOS at the last allowed position is itself a length constraint.
    if config.forced_eos_token_id is not None:
        return "length"
    eos = config.eos_token_id
    eos_ids = (eos,) if isinstance(eos, int) else eos
    return "stop" if eos_ids is not None and int(tokens[-1]) in eos_ids else "length"


@dataclass(frozen=True)
class Reply:
    """A model's answer: the text, ``{candidate: log-probability}`` when candidates were scored,
    and the provider's usage and identifiers."""

    text: str
    scores: Mapping[str, float] | None = None
    usage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Turn:
    """A ``CHAT`` answer: the assistant message and usage as the provider returned them, and the
    response's identifiers."""

    message: Mapping[str, Any]
    usage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)


class ParallelChat(ModelAdapter):
    """Opt in to concurrent requests for thread-safe chat backends."""

    concurrency: int | None = None

    def predict_many(self, requests):
        if self.concurrency is None:
            return super().predict_many(requests)
        workers = self.options.get("concurrency", self.concurrency)
        if type(workers) is not int or workers < 1:
            raise ValueError(f"{self.id}: concurrency must be a positive integer")
        with ThreadPoolExecutor(max_workers=min(workers, max(len(requests), 1))) as pool:
            return tuple(pool.map(self.predict, requests))


def data_uri(path: Path, mime_type: str) -> str:
    return f"data:{mime_type};base64," + base64.b64encode(path.read_bytes()).decode()


def image_uri(path: Path) -> str:
    import mimetypes

    return data_uri(path, mimetypes.guess_type(path.name)[0] or "image/png")


def sample_frames(video: Path, count: int, directory: Path) -> list[Path]:
    """``count`` frames spread evenly over the video (first and last included), as JPEG files."""
    if type(count) is not int or count < 1:
        raise ValueError("frame_count must be a positive integer")
    target = Path(directory) / f"{digest_file(video)[:16]}-{count}"
    existing = sorted(target.glob("frame-*.jpg"))
    if len(existing) == count or (existing and len(existing) < count and (target / "complete").is_file()):
        return existing
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError(f"cannot read frames of {video}")
        picks = sorted({round(index * (total - 1) / max(min(count, total) - 1, 1)) for index in range(min(count, total))})
        target.mkdir(parents=True, exist_ok=True)
        frames = []
        for position, index in enumerate(picks):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"cannot decode frame {index} of {video}")
            path = target / f"frame-{position:03d}.jpg"
            cv2.imwrite(str(path), frame)
            frames.append(path)
    finally:
        capture.release()
    (target / "complete").write_text(str(len(frames)))
    return frames


def video_uri(video: Path, *, max_height: int | None = None) -> str:
    """The video as a ``data:video/mp4`` URI, downscaled with ffmpeg to ``max_height`` rows."""
    if max_height is None:
        return data_uri(video, "video/mp4")
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        subprocess.run(["ffmpeg", "-y", "-i", str(video), "-vf", f"scale=-2:{max_height}", "-an",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "28", str(temporary)],
                       capture_output=True, check=True)
        return data_uri(temporary, "video/mp4")
    finally:
        temporary.unlink(missing_ok=True)


# --- the chat completions wire format ----------------------------------------------------------

def candidate_scores(candidates: Sequence[str], top_logprobs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Each candidate that appears as a first token of the reply, with its log-probability."""
    tokens = {str(item["token"]): float(item["logprob"]) for item in top_logprobs}
    return {candidate: tokens[candidate] for candidate in candidates if candidate in tokens}


class ChatCompletions:
    """One chat completions endpoint: builds the request body, retries transient failures and
    turns the response into a ``Reply``. A video is sent as ``frame_count`` sampled frames or, with
    ``video_input="video_url"``, as a base64 MP4 (downscaled to ``video_max_height``)."""

    RETRYABLE = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
    route = "/chat/completions"
    omitted_parameters: tuple[str, ...] = ()

    def __init__(self, http, *, model: str, frames_dir: Path, frame_count: int = 8, max_retries: int = 2,
                 top_logprobs: int = 20, extra_body: Mapping[str, Any] | None = None,
                 video_input: str = "frames", video_max_height: int | None = None,
                 record_exchange: bool = False, request_profile: str | None = None):
        self.http, self.model, self.frames_dir = http, model, Path(frames_dir)
        self.frame_count, self.max_retries, self.top_logprobs = frame_count, max_retries, top_logprobs
        self.extra_body = dict(extra_body or {})
        self.record_exchange = record_exchange
        self.request_profile = request_profile
        if video_input not in {"frames", "video_url"}:
            raise ValueError("video_input must be frames or video_url")
        self.video_input, self.video_max_height = video_input, video_max_height

    def messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for message in messages:
            parts = []
            for part in message["content"]:
                if part["type"] == "text":
                    parts.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image":
                    parts.append({"type": "image_url", "image_url": {"url": image_uri(part["path"])}})
                elif self.video_input == "video_url":
                    parts.append({"type": "video_url", "video_url": {
                        "url": video_uri(part["path"], max_height=self.video_max_height)}})
                else:
                    parts.extend({"type": "image_url", "image_url": {"url": image_uri(frame)}}
                                 for frame in sample_frames(part["path"], self.frame_count, self.frames_dir))
            if message["role"] == "system" and len(parts) == 1:
                result.append({"role": "system", "content": parts[0]["text"]})
            else:
                result.append({"role": message["role"], "content": parts})
        return result

    def expand_videos(self, messages, videos):
        def parts(content):
            for item in content:
                if item.get("type") == "video_url" and item["video_url"]["url"].startswith("video:"):
                    index = int(item["video_url"]["url"][6:])
                    converted = self.messages([{"role": "user", "content": [
                        {"type": "video", "path": Path(videos[index].uri)}]}])
                    yield from converted[0]["content"]
                else:
                    yield item
        return [{**m, "content": list(parts(m["content"]))} if isinstance(m.get("content"), list) else m
                for m in messages]

    def body(self, messages: list[dict[str, Any]], parameters: Mapping[str, Any]) -> dict[str, Any]:
        body = {**self.extra_body, "model": self.model, "messages": self.messages(messages)}
        for name in ("temperature", "max_tokens", "seed", "reasoning_effort"):
            if parameters.get(name) is not None:
                body[name] = parameters[name]
        if parameters.get("candidates"):
            body.update(logprobs=True, top_logprobs=self.top_logprobs)
        return body

    def complete(self, messages: list[dict[str, Any]], parameters: Mapping[str, Any]) -> Reply:
        response, info = self._exchange(self.body(messages, parameters))
        reply = self.reply(response, parameters, attempts=info["attempts"])
        return replace(reply, provenance={**reply.provenance, **info})

    def chat(self, messages: list[dict[str, Any]], images: Sequence[Path], tools: list[dict[str, Any]] | None,
             parameters: Mapping[str, Any]) -> Turn:
        """A ``CHAT`` request: the messages as given with each ``image:<i>`` url replaced by the
        i-th image as a data URI, the tools and the parameters set."""
        def inline(part):
            url = (part.get("image_url") or {}).get("url", "") if part.get("type") == "image_url" else ""
            if not url.startswith("image:"):
                return part
            return {**part, "image_url": {**part["image_url"], "url": image_uri(images[int(url[len("image:"):])])}}

        body = {**self.extra_body, "model": self.model, "messages": [
            {**message, "content": [inline(part) for part in message["content"]]}
            if isinstance(message.get("content"), list) else message for message in messages]}
        if tools:
            body["tools"] = tools
        body.update({name: value for name, value in parameters.items() if value is not None})
        response, info = self._exchange(body)
        try:
            choice = response["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"chat completion without a choice: {str(response)[:200]}") from error
        return Turn(message, dict(response.get("usage") or {}), provenance={
            "response_model": response.get("model"), "response_id": response.get("id"),
            "finish_reason": choice.get("finish_reason"), "system_fingerprint": response.get("system_fingerprint"),
            **info})

    def encode_request(self, body):
        return body

    def decode_response(self, response):
        return response

    def send(self, payload):
        return self.http.json("POST", self.route, payload)

    def _exchange(self, body):
        """Keep the wire JSON local to this call, including during concurrent predictions."""
        # Profiles drop template arguments. Keep a template-only effort in its original
        # location otherwise, and never mutate the shared defaults on a request override.
        template = body.get("chat_template_kwargs") or {}
        if "reasoning_effort" in template and (self.request_profile or "reasoning_effort" in body):
            remaining = dict(template)
            body.setdefault("reasoning_effort", remaining.pop("reasoning_effort"))
            if remaining:
                body["chat_template_kwargs"] = remaining
            else:
                del body["chat_template_kwargs"]
        omitted = {name: body.pop(name) for name in self.omitted_parameters if name in body}
        if omitted:
            warnings.warn(f"{self.model} {self.route} omits parameters: {', '.join(omitted)}", stacklevel=2)
        payload = self.encode_request(body)
        raw, attempts = self.post(payload)
        info: dict[str, Any] = {"attempts": attempts}
        effort = body.get("reasoning_effort", template.get("reasoning_effort"))
        if effort is not None:
            info["reasoning_effort"] = effort
        if omitted:
            info["omitted_parameters"] = omitted
        if self.record_exchange:
            info["exchange"] = {"request": payload, "response": raw}
        return self.decode_response(raw), info

    def post(self, body: Mapping[str, Any]) -> tuple[Mapping[str, Any], int]:
        """POST ``body``, retrying transient failures; the response and attempts.
        A ``request_profile`` rewrites the body in place first (``api.providers``)."""
        from worldaakit.api import providers
        from worldaakit.api.http import HttpStatusError, HttpTransportError

        if self.request_profile:
            if self.request_profile == "claude":
                raise ValueError("the claude request profile applies to clients that send their own requests "
                                 "(an agent harness through the service endpoint or LIBERO's chat-feedback client)")
            rewritten = providers.rewrite(self.request_profile, body)
            if "reasoning_effort" in body:
                rewritten["reasoning_effort"] = body["reasoning_effort"]
            body.clear()
            body.update(rewritten)

        attempt = 0
        while True:
            try:
                return self.send(body), attempt + 1
            except HttpStatusError as error:
                if error.status not in self.RETRYABLE or attempt >= self.max_retries:
                    raise
            except (HttpTransportError, providers.StreamOverloaded, providers.IncompleteStream):
                if attempt >= self.max_retries:
                    raise
            attempt += 1
            time.sleep(min(2 ** attempt, 10))

    def reply(self, response: Mapping[str, Any], parameters: Mapping[str, Any], *, attempts: int = 1) -> Reply:
        try:
            choice = response["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"chat completion without a choice: {str(response)[:200]}") from error
        text = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning:
            text = f"<think>{reasoning}</think>\n{text}"
        scores = None
        candidates = parameters.get("candidates")
        if candidates:
            content = ((choice.get("logprobs") or {}).get("content") or [])
            if not content:
                raise ValueError("the server returned no logprobs for the candidates")
            top = [*content[0].get("top_logprobs", ()), {"token": content[0]["token"], "logprob": content[0]["logprob"]}]
            scores = candidate_scores(candidates, top)
        return Reply(text, scores, usage=dict(response.get("usage") or {}),
                     provenance={"response_model": response.get("model"), "response_id": response.get("id"),
                                 "finish_reason": choice.get("finish_reason"), "attempts": attempts})

"""Muse Video adapter for explicitly configured compatible gateways.

Meta introduces Muse Video in its official model announcement. The public
Meta Model API catalog does not currently document a Muse Video endpoint.
"""

from __future__ import annotations

import base64
from dataclasses import replace
import io
import math
import os
from pathlib import Path
import time
from urllib.parse import quote, urljoin, urlsplit

from worldaakit.adapter import AsyncModelAdapter, Deferred
from worldaakit.api.driver import GenerationPending, SubmissionOutcomeUnknown
from worldaakit.api.http import HttpClient, HttpStatusError, HttpTransportError
from worldaakit.contracts import Artifact, ArtifactBundle, Operation, Request
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_VIDEO
from worldaakit.runtime import Runtime

OFFICIAL_DOC_URL = "https://dev.meta.ai/docs/models"
OFFICIAL_MODEL_URL = "https://ai.meta.com/blog/introducing-muse-image-muse-video-msl/"
PARAMETERS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "seconds": {"type": "integer", "minimum": 4, "maximum": 30, "default": 4},
        "size": {"enum": ["1280x720", "720x1280"], "default": "1280x720"},
    },
}


def _image_reference(artifact):
    from PIL import Image

    value = artifact.uri if artifact.uri is not None else artifact.data
    if not isinstance(value, str):
        raise ValueError("Muse input_reference requires a file, HTTPS URL or image data URL")
    if value.startswith("https://"):
        parts = urlsplit(value)
        if not parts.hostname or parts.username or parts.password:
            raise ValueError("Muse reference URL must have a host and no credentials")
        return value
    if value.startswith("data:"):
        header, separator, encoded = value.partition(",")
        if not separator or header not in {
            "data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64",
        }:
            raise ValueError("Muse reference must be a base64 PNG, JPEG or WebP image")
        content = base64.b64decode(encoded, validate=True)
    else:
        content = Path(value).expanduser().read_bytes()
    with Image.open(io.BytesIO(content)) as image:
        mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(image.format)
        if mime is None:
            raise ValueError("Muse reference supports only PNG, JPEG and WebP")
        image.verify()
    if value.startswith("data:") and header != f"data:{mime};base64":
        raise ValueError("Muse reference MIME type does not match its image bytes")
    return f"data:{mime};base64," + base64.b64encode(content).decode("ascii")


def _inspect_video(path):
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Muse download contains no video stream")
        stream = container.streams.video[0]
        media = {
            "width": stream.width,
            "height": stream.height,
            "fps": float(stream.average_rate) if stream.average_rate else None,
            "duration_seconds": float(stream.duration * stream.time_base)
            if stream.duration is not None else None,
            "video_codec": stream.codec_context.name,
            "audio_codecs": [s.codec_context.name for s in container.streams.audio],
            "declared_frames": stream.frames,
            "decoded_frames": sum(1 for _ in container.decode(video=0)),
            "size_bytes": Path(path).stat().st_size,
        }
    if not media["decoded_frames"] or (
        media["declared_frames"] and media["declared_frames"] != media["decoded_frames"]
    ):
        raise ValueError("Muse download contains no complete decodable video")
    return media


class MuseVideo(AsyncModelAdapter):
    id = "muse-video"
    name = "Muse Video (compatible gateway)"
    version = "muse-video-compatible-v1"
    endpoints = {
        "t2v": TEXT_TO_VIDEO.endpoint(parameters=PARAMETERS),
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(parameters=PARAMETERS),
    }
    options = {
        "base_url": Option(str, description="API root of an explicitly configured compatible gateway"),
        "max_retries": Option(int, scope="runtime", description="retries of transient GET failures; never retries POST"),
        "retry_interval_seconds": Option((int, float), scope="runtime", description="delay between GET retries"),
        "retry_failed_samples": Option(bool, scope="runtime", description="resubmit failed tasks once on a later run"),
        "retry_unknown_submissions": Option(bool, scope="runtime", description="resubmit unknown outcomes on a later run; may duplicate charges"),
    }
    runtime = Runtime(imports=("av", "PIL"), secrets=("{api_key_env}",))
    tags = ("video-generation", "audio-generation", "api")
    metadata = {
        "backend": "compatible-video-api",
        "reference": OFFICIAL_DOC_URL,
        "model_announcement": OFFICIAL_MODEL_URL,
        "official_api": False,
    }

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("api_key_env", "MUSE_VIDEO_API_KEY")
        self.options.setdefault("base_url", os.environ.get("MUSE_VIDEO_BASE_URL") or None)
        self.options.setdefault("max_polls", 180)
        retries = self.options.setdefault("max_retries", 3)
        if type(retries) is not int or retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        for key, default in (("request_timeout_seconds", 120), ("poll_interval_seconds", 10),
                             ("retry_interval_seconds", 10)):
            value = self.options.setdefault(key, default)
            allow_zero = key != "request_timeout_seconds"
            if isinstance(value, bool) or not math.isfinite(float(value)) or (
                float(value) < 0 if allow_zero else float(value) <= 0
            ):
                raise ValueError(f"{key} must be finite and {'nonnegative' if allow_zero else 'positive'}")
            self.options[key] = float(value)
        self._http = None
        self._next_poll = {}

    def start(self, context):
        if not self.options["base_url"] or not self.options["base_url"].strip():
            raise ValueError(
                "Set MUSE_VIDEO_BASE_URL or the base_url option to an explicitly chosen "
                "compatible gateway. The public Meta Model API catalog does not list "
                f"a Muse Video generation endpoint: {OFFICIAL_DOC_URL}"
            )
        super().start(context)
        self._http = HttpClient(
            self.options["base_url"], api_key_env=self.options["api_key_env"],
            timeout=self.options["request_timeout_seconds"],
        )
        self._next_poll.clear()

    def payload(self, request):
        endpoint = self.spec().endpoint(request.endpoint)
        endpoint.validate_request(request)
        parameters = endpoint.resolve_parameters(overrides=request.parameters)
        prompt = request.inputs["prompt"].data
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ValueError("Muse prompt must contain 1–4000 characters")
        body = {"model": self.id, "prompt": prompt, **parameters}
        # The compatible gateway request encodes seconds as a string.
        body["seconds"] = str(parameters["seconds"])
        if request.endpoint == "i2v":
            body["input_reference"] = _image_reference(request.inputs["image"])
        return body

    def validate_generation_request(self, request):
        self.payload(request)

    @classmethod
    def classify(cls, error, *, options=None):
        if isinstance(error, SubmissionOutcomeUnknown) or (
            isinstance(error, HttpTransportError) and error.method == "POST"
        ) or (
            isinstance(error, HttpStatusError) and error.method == "POST"
            and error.status in {408, 504}
        ):
            return Deferred(str(error), code="submission_outcome_unknown")
        return super().classify(error, options=options)

    @staticmethod
    def _state(task):
        states = {"queued": "submitted", "in_progress": "running",
                  "completed": "completed", "failed": "failed"}
        try:
            return states[task["status"]]
        except (KeyError, TypeError):
            raise RuntimeError(f"Muse returned an unknown task status: {task.get('status')!r}") from None

    @staticmethod
    def _task_path(task_id):
        return "/videos/" + quote(task_id, safe="")

    def _get(self, path, *, destination=None):
        for attempt in range(self.options["max_retries"] + 1):
            try:
                if destination is not None:
                    return self._http.download(path, destination)
                return self._http.json("GET", path)
            except (HttpTransportError, HttpStatusError) as error:
                transient = isinstance(error, HttpTransportError) or error.status in {
                    408, 429, 500, 502, 503, 504,
                }
                if not transient:
                    raise
                if attempt == self.options["max_retries"]:
                    raise GenerationPending(
                        f"Muse GET {path}: {error}; GET retries exhausted; "
                        "accepted task saved for the next run"
                    ) from error
                delay = self.options["retry_interval_seconds"]
                self.context.log(
                    f"Muse GET {path}: {error}; retry {attempt + 1}/{self.options['max_retries']} "
                    f"in {delay:g}s (same accepted task)"
                )
                self.submission_policy.delay(delay)

    def _download(self, path, output):
        # The API returns a signed storage URL through Location. Follow it
        # explicitly; HttpClient.download strips credentials on a different host.
        for _ in range(4):
            try:
                return self._get(path, destination=output)
            except HttpStatusError as error:
                if error.status not in {301, 302, 303, 307, 308} or not error.location:
                    raise
                target = urljoin(self._http.url(path), error.location)
                parts = urlsplit(target)
                if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
                    raise ValueError("Muse download redirect must use HTTPS without URL credentials") from None
                path = target
        raise RuntimeError("Muse download exceeded the redirect limit")

    def submit(self, request):
        body = self.payload(request)
        # The shared driver persists intent before this single paid POST. An
        # ambiguous response is not retried here; later-run retries are explicit.
        task = self._http.json("POST", "/videos", body)
        if not isinstance(task.get("id"), str) or not task["id"].strip():
            raise RuntimeError("Muse submission returned no task ID; inspect the provider before retrying")
        return Operation(task["id"], state=self._state(task), metadata={
            "request": request.to_dict(), "task": task,
            "parameters": self.spec().endpoint(request.endpoint).resolve_parameters(overrides=request.parameters),
        })

    def poll(self, operation):
        delay = max(0, self._next_poll.get(operation.id, 0) - time.monotonic())
        if delay:
            self.submission_policy.delay(delay)
        task = self._get(self._task_path(operation.id))
        if task.get("id") != operation.id:
            raise RuntimeError("Muse query returned a different task ID")
        self._next_poll[operation.id] = time.monotonic() + self.options["poll_interval_seconds"]
        return replace(operation, state=self._state(task),
                       metadata={**operation.metadata, "task": task})

    def collect(self, operation):
        task = operation.metadata["task"]
        if operation.state == "failed":
            # This accepted job failed, not the batch. Retain its receipt and
            # incomplete coverage while allowing other samples to proceed.
            raise GenerationPending(f"Muse task {operation.id} failed: {task.get('error', 'failed')}")
        if operation.state != "completed":
            raise RuntimeError(f"Muse task {operation.id} {operation.state}: {task.get('error', operation.state)}")
        request = Request.from_dict(operation.metadata["request"])
        output = self.context.output_path(request, "video.mp4")
        self._download(self._task_path(operation.id) + "/content", output)
        media = _inspect_video(output)
        return ArtifactBundle(
            request.case_id, {"video": Artifact.file("core.video", output, mime_type="video/mp4")},
            request_id=request.id,
            provenance={"model": self.id, "version": self.version,
                        "base_url": self._http.base_url, "task_id": operation.id,
                        "parameters": operation.metadata["parameters"],
                        "reported_parameters": {key: task[key] for key in ("model", "seconds", "size") if key in task},
                        "media": media},
        )

    def close(self):
        self._http = None
        self._next_poll.clear()
        super().close()

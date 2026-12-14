"""Seedance 2.5 through the official Volcengine Ark task API or a compatible gateway.

Parameter reference: https://docs.volcengine.com/docs/ark/seedance-2-5
A base URL ending in /api/v3 speaks Ark's native task API; any other base URL,
such as a /v1 gateway, speaks the New API-compatible video protocol.
Duration uses the service default because gateways reject native -1.
No local diffusion sampler settings are translated into API parameters.
"""

from __future__ import annotations

import errno
import fcntl
import json
import math
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from urllib import error, parse
from uuid import uuid4

from worldaakit.adapter import AsyncModelAdapter, Deferred, Excluded
from worldaakit.api.driver import (
    GenerationPending,
    GenerationRejected,
    SubmissionPolicy,
    SubmissionStopped,
)
from worldaakit.api.http import (
    HttpClient,
    HttpStatusError,
    HttpTransportError,
)
from worldaakit.contracts import Artifact, ArtifactBundle, Operation
from worldaakit.io import read_json, stable_hash, write_json
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO, TEXT_TO_VIDEO

from ._backends.seedance2p5.first_frame import image_url
from worldaakit.options import Option
from worldaakit.runtime import Runtime

MODEL_ID = "doubao-seedance-2-5-260628"
# Official Ark endpoint; the base_url option or SEEDANCE_BASE_URL selects another.
BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
BASE_URL_ENV = "SEEDANCE_BASE_URL"
# Structured moderation errors relevant to text/image-to-video generation.
# https://docs.volcengine.com/docs/ark/error-codes?lang=zh
CONTENT_REJECTION_CODES = frozenset(
    {
        "SensitiveContentDetected",
        "SensitiveContentDetected.SevereViolation",
        "SensitiveContentDetected.Violence",
        "InputTextSensitiveContentDetected",
        "InputTextSensitiveContentDetected.PolicyViolation",
        "InputImageSensitiveContentDetected",
        "InputImageSensitiveContentDetected.PolicyViolation",
        "InputImageSensitiveContentDetected.PrivacyInformation",
        "OutputVideoSensitiveContentDetected",
        "OutputVideoSensitiveContentDetected.PolicyViolation",
        "OutputAudioSensitiveContentDetected",
        "OutputAudioSensitiveContentDetected.PolicyViolation",
    }
)
DEFAULTS = {
    "resolution": "720p",
    "ratio": "adaptive",
    "duration": None,  # Service default; gateways reject explicit native -1.
    "seed": -1,
    "generate_audio": True,
    "watermark": False,
}


def _parameters(ratios):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "resolution": {"enum": ["480p", "720p", "1080p"], "default": "720p"},
            "ratio": {
                "enum": ratios,
                "default": "adaptive",
            },
            "duration": {
                "type": ["integer", "null"],
                "enum": [None, *range(4, 31)],
                "default": None,
                "description": "null uses the service default; native -1 is not supported by gateways",
            },
            "seed": {
                "type": "integer",
                "minimum": -1,
                "maximum": 2147483647,
                "default": -1,
            },
            "generate_audio": {"type": "boolean", "default": True},
            "watermark": {"type": "boolean", "default": False},
        },
    }


class _APIError(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class _GatewayOverloaded(GenerationPending):
    """The gateway rejected the request before forwarding it upstream."""


def _gateway_overload_code(detail):
    # New API's performance middleware aborts before task creation.
    # https://github.com/QuantumNous/new-api/blob/main/middleware/performance.go
    try:
        body = json.loads(detail)
    except ValueError:
        return None
    if not isinstance(body, dict) or body.get("task_id") or body.get("id") or body.get("data"):
        return None
    failure = body.get("error")
    if not isinstance(failure, dict) or failure.get("type") != "new_api_error":
        return None
    code = failure.get("code")
    if isinstance(code, str) and code in {
        "system_memory_overloaded", "system_cpu_overloaded", "system_disk_overloaded",
    }:
        return code
    return None


def _content_rejection_code(value, depth=0):
    """Recognize documented moderation codes, including JSON inside message.

    Match structured error codes only. An arbitrary message mentioning privacy
    must not relax the submission circuit breaker.
    """
    if depth > 6:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    if not isinstance(value, dict):
        return None
    code = value.get("code")
    if isinstance(code, str) and code in CONTENT_REJECTION_CODES:
        return code
    for name in ("error", "message", "data"):
        code = _content_rejection_code(value.get(name), depth + 1)
        if code:
            return code
    return None


def _failed_task_rejection_code(reason):
    """Recover moderation codes stripped by the gateway from terminal failures."""
    code = _content_rejection_code(reason)
    if code or not isinstance(reason, str):
        return code
    match = re.fullmatch(
        r"The request failed because the (input text|input image|output video|output audio) "
        r"may (contain sensitive information|be related to copyright restrictions|contain real person)"
        r"\s*\.\s*Request [Ii][Dd]:\s*[A-Za-z0-9_-]+\.?",
        " ".join(reason.split()),
    )
    if not match:
        return None
    suffix = {
        "contain sensitive information": "",
        "be related to copyright restrictions": ".PolicyViolation",
        "contain real person": ".PrivacyInformation",
    }[match[2]]
    code = match[1].title().replace(" ", "") + "SensitiveContentDetected" + suffix
    return code if code in CONTENT_REJECTION_CODES else None


def _saved_rejection_code(message):
    prefix = "Seedance POST HTTP 400: "
    if message.startswith(prefix):
        return _content_rejection_code(message[len(prefix):])
    match = re.fullmatch(
        r"Seedance task [A-Za-z0-9_-]+ failed: (.+)", message, flags=re.DOTALL
    )
    return _failed_task_rejection_code(match[1]) if match else None


def _is_timeout(failure):
    if isinstance(failure, str):
        # Saved errors have lost their exception types. Only known provider
        # formats are accepted; a user prompt mentioning a timeout is not one.
        detail = failure.split("; timeout=", 1)[0]
        return bool((
            re.match(r"Seedance (?:POST|GET) transport error: |Seedance download failed: ", detail)
            and re.search(r"\btimed out\b", detail)
        ) or re.fullmatch(
            r"Seedance task [A-Za-z0-9_-]+ timed out; (?:rerun to resume polling|skipping this sample)", failure
        ) or re.match(
            r"Seedance (?:(?:POST|GET) HTTP |download failed: (?:GET HTTP |HTTP Error ))(?:408|504): ",
            failure,
        ))
    seen = set()
    while isinstance(failure, BaseException) and id(failure) not in seen:
        seen.add(id(failure))
        reason = failure.reason if isinstance(failure, error.URLError) else failure
        if isinstance(reason, TimeoutError) or (
            isinstance(failure, (_APIError, HttpStatusError)) and failure.status in {408, 504}
        ) or (
            isinstance(failure, error.HTTPError) and failure.code in {408, 504}
        ):
            return True
        failure = failure.__cause__ or failure.__context__
    return False


def _ark_native(base_url):
    """Ark serves its own task API under /api/v3; New API gateways use /v1."""
    return parse.urlsplit(str(base_url)).path.rstrip("/").endswith("/api/v3")


def _video_url(operation):
    """Where a completed task's video can be downloaded."""
    task = operation.metadata.get("task", {})
    inner = task.get("data") or {}
    url = (
        (task.get("metadata") or {}).get("url")
        or task.get("result_url")
        or (inner.get("content") or {}).get("video_url")
        or (task.get("content") or {}).get("video_url")
        or task.get("url")
        or inner.get("url")
    )
    if not url:
        raise RuntimeError(f"Seedance task {operation.id} completed without a video URL")
    return url


def _task(response):
    if not isinstance(response, dict):
        raise RuntimeError("Seedance returned a non-object response")
    if "task_id" in response or "status" in response:
        return response
    data = response.get("data")
    if isinstance(data, dict):
        return data
    if "id" in response:
        # Ark acknowledges a new task with its ID alone.
        return response
    raise RuntimeError("Seedance response contains no task")


def inspect_video(path):
    """Decode the downloaded file; record actual media, not requested values."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Seedance download contains no video stream")
        stream = container.streams.video[0]
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None
            else None
        )
        media = {
            "width": stream.width,
            "height": stream.height,
            "fps": float(stream.average_rate) if stream.average_rate else None,
            "duration_seconds": duration,
            "video_codec": stream.codec_context.name,
            "audio_codecs": [s.codec_context.name for s in container.streams.audio],
            "size_bytes": Path(path).stat().st_size,
            "declared_frames": stream.frames,
            "decoded_frames": sum(1 for _ in container.decode(video=0)),
        }
    if media["decoded_frames"] == 0:
        raise ValueError("Seedance download contains no decodable video frames")
    if media["declared_frames"] and media["decoded_frames"] != media["declared_frames"]:
        raise ValueError("Seedance download has incomplete video frames")
    return media


class Seedance2p5(AsyncModelAdapter):
    manages_submission_policy = True
    id = "seedance2.5"
    name = "Doubao Seedance 2.5"
    endpoints = {
        "t2v": TEXT_TO_VIDEO.endpoint(parameters=_parameters(["adaptive", "16:9", "4:3", "1:1", "3:4", "9:16", "21:9"])),
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(parameters=_parameters(["adaptive"])),
    }
    options = {
        'base_url': Option(),
    }
    runtime = Runtime(imports=("av", "PIL"), secrets=("{api_key_env}",))
    tags = ("video-generation", "audio-generation", "api")
    metadata = {
        "backend": "volcengine-ark-video-api",
        "model_id": MODEL_ID,
        "defaults_source": "https://docs.volcengine.com/docs/ark/seedance-2-5",
        "defaults_checked_at": "2026-10-08",
        "default_exceptions": {
            "duration": "omitted; gateway rejects native automatic duration -1"
        },
    }

    def __init__(self, options=None):
        super().__init__(options)
        self.options.setdefault("api_key_env", "SEEDANCE_API_KEY")
        for key, default in (
            ("request_timeout_seconds", 120),
            ("poll_interval_seconds", 10),
            ("poll_timeout_seconds", 1800),
            ("retry_interval_seconds", 30),
        ):
            value = self.options.setdefault(key, default)
            if (
                isinstance(value, bool)
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{key} must be a finite positive number")
            self.options[key] = float(value)
        retries = self.options.setdefault("max_retries", 5)
        if isinstance(retries, bool) or not str(retries).isdigit():
            raise ValueError("max_retries must be a nonnegative integer")
        self.options["max_retries"] = int(retries)
        for key in (
            "retry_unknown_submissions", "continue_on_submission_timeout",
            "skip_timeouts", "retry_failed_samples",
        ):
            if type(self.options.setdefault(key, False)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        self.options.setdefault("base_url", os.environ.get(BASE_URL_ENV) or BASE_URL)
        self._native = _ark_native(self.options["base_url"])
        self._tasks = "/contents/generations/tasks" if self._native else "/video/generations"
        self._http = None
        self._deadlines = {}
        self._completed = 0
        self.submission_policy = SubmissionPolicy(
            self.options.setdefault("submit_interval_seconds", 5),
            self.options.get("max_new_tasks"),
        )

    def validate_generation_request(self, request):
        super().validate_generation_request(request)
        self.payload(request)

    @classmethod
    def classify(cls, failure, *, options=None):
        """Classify without credentials, filesystem access, or provider calls."""
        message = str(failure)
        baseline = super().classify(failure, options=options)
        if isinstance(failure, SubmissionStopped):
            return baseline
        if isinstance(failure, GenerationRejected):
            return Excluded(
                failure.code, message,
                allow_scoring=failure.code in CONTENT_REJECTION_CODES,
            )
        code = _saved_rejection_code(message)
        if code:
            return Excluded(code, message)
        policy = options or {}
        if policy.get("retry_failed_samples") is True:
            # Configuration/contract errors need correction, not another paid run.
            # Malformed provider JSON and media remain ordinary sample failures.
            invalid = isinstance(failure, (
                ValueError, TypeError, AssertionError, KeyError, AttributeError,
                FileNotFoundError, PermissionError,
            )) or (
                isinstance(failure, OSError)
                and failure.errno in {errno.ENOSPC, errno.EROFS, errno.EDQUOT}
            )
            remote_response = (
                isinstance(failure, json.JSONDecodeError)
                or type(failure).__module__.startswith("av.")
                or message.startswith((
                    "Seedance download contains no ",
                    "Seedance download has incomplete video frames",
                ))
            )
            if isinstance(failure, str) or (
                isinstance(failure, Exception) and (not invalid or remote_response)
            ):
                return Deferred(message)
        if policy.get("skip_timeouts") is True and _is_timeout(failure):
            return Excluded("timeout", message, permanent=False)
        return baseline

    def start(self, context):
        super().start(context)
        self._http = HttpClient(self.options["base_url"], api_key_env=self.options["api_key_env"])
        self._base = self._http.base_url
        root = self.options.get("cache_dir") or context.state_dir("seedance25")
        if not getattr(context, "reuse_results", True):
            root = Path(context.run_dir) / "seedance25"
        self._root = Path(root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._deadlines.clear()
        self._completed = 0

    def _redact(self, text):
        return self._http.redact(text) if self._http is not None else text

    def _json(self, method, path, body=None):
        for attempt in range(self.options["max_retries"] + 1):
            if method == "POST":
                self.submission_policy.before_post()
            elif self.submission_policy.cancelled.is_set():
                raise SubmissionStopped("Inference cancelled; rerun to resume")
            try:
                detail = self._http.send(method, path, body, timeout=self.options["request_timeout_seconds"])
            except HttpStatusError as response:
                overload = _gateway_overload_code(response.detail) if response.status == 503 else None
                if overload:
                    if attempt < self.options["max_retries"]:
                        delay = self.options["retry_interval_seconds"]
                        self.context.log(
                            f"网关过载 {overload}；{delay:g}s 后重试 "
                            f"{method}（{attempt + 1}/{self.options['max_retries']}）")
                        self.submission_policy.delay(delay)
                        continue
                    raise _GatewayOverloaded(
                        f"Seedance {response}; "
                        "gateway overload retries exhausted; saved for next run, continuing other samples"
                    )
                code = _content_rejection_code(response.detail) if response.status == 400 else None
                if code:
                    raise GenerationRejected(f"Seedance {response}", code=code)
                # An ambiguous POST must not create another paid task.
                retryable = response.status == 429 or (method == "GET" and response.status >= 500)
                if retryable and attempt < self.options["max_retries"]:
                    time.sleep(self.options["retry_interval_seconds"])
                    continue
                raise _APIError(response.status, f"Seedance {response}")
            except HttpTransportError as exc:
                if method == "GET" and attempt < self.options["max_retries"]:
                    time.sleep(self.options["retry_interval_seconds"])
                    continue
                reason = exc.reason.reason if isinstance(exc.reason, error.URLError) else exc.reason
                if (
                    method == "POST" and isinstance(reason, TimeoutError)
                    and self.options["continue_on_submission_timeout"]
                ):
                    action = "skipping this sample" if self.options["skip_timeouts"] else "saved for next run"
                    raise GenerationPending(
                        f"Seedance {exc}; {action}, continuing other samples"
                    ) from None
                raise RuntimeError(f"Seedance {exc}") from None
            result = json.loads(detail)
            # A failed Ark task reports its error inside a successful poll;
            # collect() classifies it like a gateway fail_reason.
            if (
                not isinstance(result, dict)
                or (result.get("error") and not (self._native and "status" in result))
                or result.get("code") not in (None, 0, "success")
            ):
                code = _content_rejection_code(result)
                if code:
                    raise GenerationRejected(
                        f"Seedance API error: {self._redact(str(result))[:1500]}",
                        code=code,
                    )
                raise RuntimeError(
                    f"Seedance API error: {self._redact(str(result))[:1500]}"
                )
            return result

    _image_url = staticmethod(image_url)

    def payload(self, request):
        return self._payload(request)[0]

    def _payload(self, request, *, resize_image=True):
        endpoint = self.spec().endpoint(request.endpoint)
        endpoint.validate_request(request)
        parameters = endpoint.resolve_parameters(overrides=request.parameters)
        forwarded = dict(parameters)
        if forwarded["seed"] == -1:
            # Omission preserves the service's random seed default.
            del forwarded["seed"]
        if forwarded["duration"] is None:
            del forwarded["duration"]
        prompt = request.inputs["prompt"].data
        if self._native:
            body = {"model": MODEL_ID, "content": [{"type": "text", "text": prompt}], **forwarded}
        else:
            body = {"model": MODEL_ID, "prompt": prompt, "metadata": forwarded}
            if parameters["duration"] is not None:
                body["duration"] = parameters["duration"]
        if request.endpoint == "i2v":
            return self._first_frame_payload(body, request.inputs["image"], resize=resize_image)
        return body, {}

    def _first_frame_payload(self, body, image, *, resize):
        url, info = self._image_url(image, resize=resize)
        if self._native:
            body["content"].append({"type": "image_url", "image_url": {"url": url}, "role": "first_frame"})
        else:
            body["images"] = [url]
        return body, info

    def _save(self, operation):
        write_json(operation.metadata["checkpoint"], {"operation": operation.to_dict()})
        return operation

    def submit(self, request):
        body, image_info = self._payload(request)
        # Include case identity so random-seed diversity repeats remain distinct.
        digest = stable_hash(
            [MODEL_ID, self._base, request.case_id, request.id, body]
        )
        checkpoint = self._root / digest / "operation.json"
        if not checkpoint.is_file() and image_info.get("resampling"):
            # Preserve accepted/ambiguous receipts created before image resizing.
            legacy_body, _ = self._payload(request, resize_image=False)
            legacy = self._root / stable_hash(
                [MODEL_ID, self._base, request.case_id, request.id, legacy_body]
            ) / "operation.json"
            if legacy.is_file():
                checkpoint = legacy
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        # A pending receipt may belong to a live POST from another process.
        with checkpoint.with_name("submission.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    f"Another submission owns receipt {checkpoint}; rerun to resume"
                ) from None
            return self._submit(request, body, image_info, checkpoint)

    def _submit(self, request, body, image_info, checkpoint):
        run_id = str(self.context.run_dir)
        saved = None
        backup = None
        retry_kind = "unknown"
        if checkpoint.is_file():
            saved = read_json(checkpoint)
            if saved.get("operation"):
                operation = Operation.from_dict(saved["operation"])
                task = operation.metadata.get("task", {})
                reason = task.get("fail_reason") or task.get("error") or operation.state
                if not (
                    self.options["retry_failed_samples"]
                    and operation.state == "failed"
                    and not _failed_task_rejection_code(reason)
                    and operation.metadata.get("failure_run_id") != run_id
                    and operation.metadata.get("request_id") == request.id
                ):
                    return operation
                retry_kind = "failed"
            elif not (
                self.options["retry_unknown_submissions"]
                and saved.get("submission_pending") is True
                and saved.get("request_id") == request.id
                and saved.get("submission_run_id") != run_id
            ):
                raise RuntimeError(
                    f"Submission outcome unknown; check the provider before retrying. Receipt: {checkpoint}"
                )
        self.submission_policy.authorize()
        pending = {
            "submission_pending": True,
            "request_id": request.id,
            "case_id": request.case_id,
            "submission_run_id": run_id,
            "created_epoch": time.time(),
        }
        if saved is not None:
            backup = checkpoint.with_name(f"operation.{retry_kind}-{uuid4().hex}.json")
            # Keep the original inode before atomically replacing the active receipt.
            os.link(checkpoint, backup)
            write_json(checkpoint, pending)
            reason = "上次任务已失败" if retry_kind == "failed" else "上次提交没有任务 ID"
            self.context.log(f"{request.case_id}: {reason}，本轮重新提交，可能再次计费；旧回执：{backup}")
        else:
            try:
                with checkpoint.open("x", encoding="utf-8") as handle:
                    json.dump(pending, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
            except FileExistsError:
                raise RuntimeError(
                    f"Another submission owns receipt {checkpoint}; rerun to resume"
                ) from None
        try:
            task = _task(self._json("POST", self._tasks, body))
        except GenerationRejected:
            # A definitive rejection created no usable task. The phase executor
            # persists this per-case outcome separately, without resubmitting it.
            checkpoint.unlink(missing_ok=True)
            raise
        except (SubmissionStopped, _GatewayOverloaded):
            # No new task was accepted. Preserve any earlier unknown outcome.
            if saved is not None:
                write_json(checkpoint, saved)
            else:
                checkpoint.unlink(missing_ok=True)
            raise
        except _APIError as exc:
            if 400 <= exc.status < 500 and exc.status != 408:
                # Explicitly rejected requests can safely be corrected/retried.
                checkpoint.unlink(missing_ok=True)
            raise
        task_id = task.get("task_id") or task.get("id")
        if not task_id:
            raise RuntimeError(
                f"Seedance submission returned no task ID; inspect {checkpoint}"
            )
        return self._save(
            Operation(
                str(task_id),
                metadata={
                    "case_id": request.case_id,
                    "request_id": request.id,
                    "parameters": self.spec()
                    .endpoint(request.endpoint)
                    .resolve_parameters(overrides=request.parameters),
                    "forwarded_parameters": body.get(
                        "metadata", {k: v for k, v in body.items() if k in DEFAULTS}
                    ),
                    "reference_image": image_info,
                    "endpoint": request.endpoint,
                    "checkpoint": str(checkpoint),
                    **({f"previous_{retry_kind}_receipt": str(backup)} if backup else {}),
                    "submitted_epoch": time.time(),
                    "last_poll_epoch": 0,
                },
            )
        )

    def poll(self, operation):
        deadline = self._deadlines.setdefault(
            operation.id, time.monotonic() + self.options["poll_timeout_seconds"]
        )
        if time.monotonic() >= deadline:
            action = "skipping this sample" if self.options["skip_timeouts"] else "rerun to resume polling"
            raise TimeoutError(
                f"Seedance task {operation.id} timed out; {action}"
            )
        delay = self.options["poll_interval_seconds"] - (
            time.time() - operation.metadata.get("last_poll_epoch", 0)
        )
        if delay > 0:
            time.sleep(delay)
        task = self._fetch(operation.id)
        raw_state = str(task.get("status", "")).upper()
        if raw_state in {"SUCCESS", "SUCCEED", "SUCCEEDED", "COMPLETED"}:
            state = "completed"
        elif raw_state in {
            "FAILURE",
            "FAILED",
            "ERROR",
            "CANCELLED",
            "CANCELED",
            "EXPIRED",
        }:
            state = "failed"
        elif raw_state in {
            "NOT_START",
            "QUEUED",
            "SUBMITTED",
            "PENDING",
            "RUNNING",
            "IN_PROGRESS",
            "PROCESSING",
        }:
            state = "running"
        else:
            raise RuntimeError(
                f"Seedance task {operation.id} has unknown status {raw_state!r}"
            )
        self.context.report_progress(
            self._completed,
            description=f"{raw_state}: {operation.id}",
            source=self.id,
            unit="视频",
        )
        return self._save(
            replace(
                operation,
                state=state,
                metadata={
                    **operation.metadata,
                    "task": task,
                    "last_poll_epoch": time.time(),
                    **({"failure_run_id": str(self.context.run_dir)} if state == "failed" else {}),
                },
            )
        )

    def _fetch(self, task_id):
        """The provider's current record of an accepted task."""
        task = _task(self._json("GET", f"{self._tasks}/" + parse.quote(task_id, safe="")))
        reported = task.get("task_id") or (task.get("id") if self._native else None)
        if reported and str(reported) != task_id:
            raise RuntimeError("Seedance polling response has a different task ID")
        return task

    def _download(self, url, destination):
        parsed = parse.urlsplit(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("Seedance video URL must use HTTPS")
        partial = destination.with_suffix(".part")
        for attempt in range(self.options["max_retries"] + 1):
            try:
                # Signed upstream URLs never receive the gateway credential.
                self._http.download(url, partial, timeout=self.options["request_timeout_seconds"])
                media = inspect_video(partial)
                partial.replace(destination)
                return media
            except (HttpStatusError, HttpTransportError) as exc:
                retryable = not isinstance(exc, HttpStatusError) or exc.status == 429 or exc.status >= 500
                if not retryable or attempt == self.options["max_retries"]:
                    raise RuntimeError(f"Seedance download failed: {exc}") from None
                time.sleep(self.options["retry_interval_seconds"])
            finally:
                partial.unlink(missing_ok=True)

    def collect(self, operation):
        task = operation.metadata.get("task", {})
        if operation.state != "completed":
            reason = task.get("fail_reason") or task.get("error") or operation.state
            code = (
                _failed_task_rejection_code(reason)
                if operation.state == "failed"
                else _content_rejection_code(reason)
            )
            if code:
                raise GenerationRejected(
                    f"Seedance task {operation.id} failed: {self._redact(str(reason))}",
                    code=code,
                )
            raise RuntimeError(
                f"Seedance task {operation.id} failed: {self._redact(str(reason))}"
            )
        output = Path(operation.metadata["checkpoint"]).with_name("video.mp4")
        if output.is_file():
            media = inspect_video(output)
        else:
            try:
                media = self._download(_video_url(operation), output)
            except RuntimeError:
                # Signed video URLs expire. Ask the provider for the accepted task again (no
                # new submission) and keep the fresh URL in the receipt.
                task = self._fetch(operation.id)
                operation = self._save(replace(operation, metadata={**operation.metadata, "task": task}))
                media = self._download(_video_url(operation), output)
        inner = task.get("data") or {}
        actual = inner if inner.get("model") else task
        requested = operation.metadata["parameters"]
        mismatches = {}
        for key in ("resolution", "ratio", "duration", "seed", "generate_audio"):
            if (
                requested[key] not in (None, -1, "adaptive")
                and key in actual
                and actual[key] != requested[key]
            ):
                mismatches[key] = {"requested": requested[key], "reported": actual[key]}
        provenance = {
            "model": self.id,
            "api_model": MODEL_ID,
            "base_url": self._base,
            "task_id": operation.id,
            "requested_parameters": requested,
            "forwarded_parameters": operation.metadata.get(
                "forwarded_parameters", requested
            ),
            "reported_parameters": {
                key: actual[key]
                for key in (
                    "model",
                    "duration",
                    "resolution",
                    "ratio",
                    "seed",
                    "framespersecond",
                    "generate_audio",
                    "output_format",
                )
                if key in actual
            },
            "parameter_mismatches": mismatches,
            "media": media,
        }
        if operation.metadata.get("reference_image"):
            provenance["reference_image"] = operation.metadata["reference_image"]
        if mismatches:
            self.context.report_progress(
                self._completed,
                source=self.id,
                unit="视频",
                description=f"{operation.id}: parameter mismatch {mismatches}",
            )
        write_json(output.with_suffix(".json"), provenance)
        self._completed += 1
        return ArtifactBundle(
            case_id=operation.metadata["case_id"],
            request_id=operation.metadata["request_id"],
            outputs={
                "video": Artifact(
                    "core.video", uri=str(output), mime_type="video/mp4", metadata=media
                )
            },
            timings={
                "inference_seconds": max(
                    0,
                    operation.metadata["last_poll_epoch"]
                    - operation.metadata["submitted_epoch"],
                )
            },
            usage=actual.get("usage") or {},
            provenance=provenance,
        )

    def close(self):
        self._http = None
        self._deadlines.clear()
        super().close()


__all__ = ['Seedance2p5']

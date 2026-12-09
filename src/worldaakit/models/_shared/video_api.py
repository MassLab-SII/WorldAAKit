"""Video task services: POST a task, poll its status, download the MP4.

Receipts and duplicate-submission protection belong to the shared driver
(``api.driver``); this mixin only speaks the task protocol.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from abc import abstractmethod
from dataclasses import replace
from typing import ClassVar

from worldaakit.api.http import HttpClient, HttpStatusError, HttpTransportError
from worldaakit.contracts import Artifact, ArtifactBundle, Operation, Request
from worldaakit.io import write_json

from worldaakit.models._shared.video_evidence import image_digest
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO
from worldaakit.options import Option
from worldaakit.runtime import Runtime


def i2v_endpoints(*, fixed_seed=False):
    """Accept only supported controls; frames/fps are not API output overrides."""
    properties = {
        "seconds": {"type": "integer", "const": 5},
        "seed": {"type": "integer", **({"const": 42} if fixed_seed else {})},
        "frames": {"type": "integer", "const": 81},
        "fps": {"type": "integer", "const": 16},
        "prompt_setting": {"type": "string"},
    }
    return {
        "i2v": IMAGE_TEXT_TO_VIDEO.endpoint(
            parameters={
                "type": "object",
                "properties": properties,
                "additionalProperties": False,
            },
        )
    }


def unwrap(response):
    if not isinstance(response, dict):
        raise ValueError("Video API response must be a JSON object")
    return (
        response
        if any(key in response for key in ("status", "task_id", "id"))
        else response.get("data", {})
    )


class VideoTaskClient:
    """Task-protocol mixin for an ``AsyncModelAdapter``.

    Talks to an unauthenticated service, typically local and over plain HTTP.
    """

    default_base_url: ClassVar[str] = ""
    task_path: ClassVar[str] = ""
    options = {
        'poll_timeout': Option(scope='runtime'),
        'poll_interval': Option(scope='runtime'),
        'base_url': Option(),
        'ffprobe': Option(),
    }

    def runtime_for_run(self):
        self._check_options()
        return Runtime(binaries=(str(self.options.get("ffprobe", "ffprobe")),))

    @abstractmethod
    def payload(self, request):
        """Build a model-specific upstream request without private targets."""

    def _check_options(self):
        for key, default in (("poll_timeout", 3600), ("poll_interval", 10)):
            value = self.options.get(key, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
                or (key == "poll_timeout" and value == 0)
            ):
                raise ValueError(
                    f"{key} must be a {'positive' if key == 'poll_timeout' else 'nonnegative'} number"
                )

    def start(self, context):
        super().start(context)
        self._check_options()
        self._http = HttpClient(self.options.get("base_url", self.default_base_url), allow_http=True)
        self._poll_started = {}
        self._collected = set()
        self._report("等待视频任务")

    def close(self):
        self._http = None
        self._poll_started = {}
        self._collected = set()
        super().close()

    def _report(self, description):
        if self.context is not None and hasattr(self.context, "report_progress"):
            self.context.report_progress(
                len(self._collected), None, description=description, unit="样本"
            )

    def _before_submit(self):
        """Local services override to check health without issuing generation."""

    def submit(self, request):
        self.spec().endpoint(request.endpoint).validate_request(request)
        if not shutil.which(str(self.options.get("ffprobe", "ffprobe"))):
            raise ValueError("ffprobe executable is required before submitting video tasks")
        self._before_submit()
        state = unwrap(self._http.json("POST", self.task_path, self.payload(request)))
        identifier = state.get("task_id") or state.get("id")
        if not identifier:
            raise RuntimeError("Video submission returned no task ID")
        return Operation(
            str(identifier),
            state="submitted",
            metadata={
                "request": request.to_dict(),
                "model": self.id,
                "base_url": self._http.base_url,
            },
        )

    @staticmethod
    def _read(call):
        """``call()``, a status read or download of an accepted task, retried on transient
        failures (429, 5xx, transport). Submissions are never retried."""
        for attempt in range(4):
            try:
                return call()
            except HttpStatusError as error:
                if error.status not in {429, 500, 502, 503, 504} or attempt == 3:
                    raise
            except HttpTransportError:
                if attempt == 3:
                    raise
            time.sleep(min(2 ** attempt, 8))

    def _request(self, operation):
        identity = tuple(operation.metadata.get(key) for key in ("model", "base_url"))
        if identity != (self.id, self._http.base_url):
            raise ValueError("Saved operation belongs to a different model/service")
        return Request.from_dict(operation.metadata["request"])

    def poll(self, operation):
        self._request(operation)
        started = self._poll_started.setdefault(operation.id, time.monotonic())
        if time.monotonic() - started > float(self.options.get("poll_timeout", 3600)):
            raise TimeoutError(
                "Video task timed out; saved task can be resumed without resubmitting"
            )
        state = unwrap(self._read(lambda: self._http.json("GET", self.task_path + "/" + operation.id)))
        self._report("查询视频任务")
        status = str(state.get("status", "")).lower()
        if status in {"failed", "failure", "error", "cancelled", "canceled"}:
            normalized = "failed"
        elif status in {"success", "succeed", "succeeded", "completed"}:
            normalized = "completed"
        else:
            normalized = "running"
            interval = float(self.options.get("poll_interval", 10))
            if interval:
                time.sleep(interval)
        return replace(operation, state=normalized, metadata={**operation.metadata, "status": state})

    def collect(self, operation):
        request = self._request(operation)
        if operation.state != "completed":
            raise RuntimeError(
                f"Video task {operation.id} failed or incomplete: {operation.metadata.get('status')}"
            )
        video = self.context.output_path(request, "vision.mp4")
        self._read(lambda: self._http.download(self.task_path + "/" + operation.id + "/content", video, timeout=900))
        if not video.stat().st_size:
            raise RuntimeError("Empty video download")
        info = json.loads(subprocess.check_output(
            [str(self.options.get("ffprobe", "ffprobe")), "-v", "error", "-show_entries",
             "format=duration:stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(video)],
            text=True,
        ))
        if abs(float(info["format"]["duration"]) - float(request.parameters.get("seconds", 5))) > 0.2:
            raise ValueError("Raw video fails requested duration tolerance; no automatic retiming")
        write_json(video.with_name("video_validation.json"), info)
        inputs = video.with_name("request.json")
        write_json(inputs, {
            "payload": {k: v for k, v in self.payload(request).items() if k != "images"},
            "image_sha256": image_digest(request.inputs["image"].uri),
        })
        self._collected.add(request.case_id)
        self._report("视频已下载并校验")
        return ArtifactBundle(
            request_id=request.id,
            case_id=request.case_id,
            outputs={"video": Artifact.file("core.video", video)},
            provenance={
                "model": self.id,
                "source_inputs": str(inputs),
                "service": self._http.base_url,
                "task_id": operation.id,
                "native_video": True,
                "service_identity": getattr(self, "service_evidence", {}),
            },
        )

    def predict(self, request):
        """Direct ``invoke`` outside a runner: the same receipts as a full evaluation."""
        from worldaakit.api.driver import SubmissionPolicy, operation_scope, predict_async

        if self.context is None:
            raise RuntimeError("model must be started")
        scope = operation_scope(self)
        directory = (self.context.state_dir(f"operations/{scope}")
                     if getattr(self.context, "reuse_results", True)
                     else self.context.run_dir / ".operations" / scope)
        policy = getattr(self, "submission_policy", None) or SubmissionPolicy(
            self.options.get("submit_interval_seconds", 0), self.options.get("max_new_tasks"),
        )
        return predict_async(self, request, directory=directory, policy=policy)

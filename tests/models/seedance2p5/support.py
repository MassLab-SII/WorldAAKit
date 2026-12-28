from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from PIL import Image

from worldaakit.cli import load_env
from worldaakit.context import state_dir
from worldaakit.contracts import Artifact, Request
from worldaakit.models.seedance2p5 import MODEL_ID, Seedance2p5

GATEWAY = "https://gateway.example/v1"


def response(value):
    return io.BytesIO(json.dumps(value).encode())


def gateway_overload(code="system_memory_overloaded"):
    return HTTPError("https://api.example", 503, "overloaded", {}, response({
        "error": {"type": "new_api_error", "code": code, "message": "system overloaded"},
    }))


class SeedanceCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "frame.png"
        Image.new("RGB", (640, 360), "red").save(self.image)
        self.env = self.root / ".env"
        self.env.write_text("SEEDANCE_API_KEY=file-secret\n")
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.context = SimpleNamespace(
            run_dir=self.root / "run",
            reuse_results=True,
            report_progress=Mock(),
            log=Mock(),
            state_dir=lambda name: state_dir(self.root / ".state", name),
        )
        load_env(self.env)
        # Most cases exercise the gateway protocol; started() alone uses the official API.
        self.model = self.started({"base_url": GATEWAY})

    def started(self, options=None):
        model = Seedance2p5({"max_retries": 1, "submit_interval_seconds": 0, **(options or {})})
        model.start(self.context)
        model._http.opener = Mock()
        self.addCleanup(model.close)
        return model

    def request(self, endpoint="t2v", *, case="cat", **parameters):
        inputs = {"prompt": Artifact("core.text", data="A cat turns its head.")}
        if endpoint == "i2v":
            inputs["image"] = Artifact.file("core.image", self.image)
        return Request(
            id=f"req-{case}",
            case_id=case,
            endpoint=endpoint,
            inputs=inputs,
            outputs=("video",),
            parameters=parameters,
        )

    def operation(self, *, case="cat", **parameters):
        self.model._http.opener.open.return_value = response(
            {"task_id": "task-test", "status": "queued"}
        )
        return self.model.submit(self.request(case=case, **parameters))

    def completed(self, operation, *, nested=True):
        task = {
            "task_id": operation.id,
            "status": "SUCCESS",
            "data": {
                "model": MODEL_ID,
                "duration": 10,
                "resolution": "720p",
                "ratio": "16:9",
                "generate_audio": True,
                "content": {"video_url": "https://media.example/video.mp4"},
                "usage": {"completion_tokens": 100},
            },
        }
        self.model._http.opener.open.return_value = response(
            {"data": task} if nested else task
        )
        return self.model.poll(operation)

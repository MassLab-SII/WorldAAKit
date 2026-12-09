"""Videos generated elsewhere, answered as image-to-video predictions without generating.

``source`` is either a directory with ``<case_id>/vision.mp4`` and the inputs it was generated
from (``input.json``: ``prompt`` and ``image``), or a manifest file: a JSON list of
``{case_id, prompt, image, video}`` rows, such as a benchmark's export manifest. A video answers a
case only when its recorded prompt equals the case's and its recorded image has the same bytes;
``source_model`` names the model that generated the videos.
"""
from __future__ import annotations

import json
from pathlib import Path

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import digest_file
from worldaakit.options import Option
from worldaakit.protocols import IMAGE_TEXT_TO_VIDEO


class RecordedI2V(ModelAdapter):
    id = "recorded-i2v"
    name = "Recorded I2V videos (no generation)"
    endpoints = {"i2v": IMAGE_TEXT_TO_VIDEO}
    options = {
        'source': Option(path=True, description="a directory of <case_id>/vision.mp4 + input.json, or a manifest"),
        'source_model': Option(description="the model that generated the videos"),
    }
    tags = ("recorded", "video-generation")

    def start(self, context):
        super().start(context)
        if not str(self.options.get("source_model") or "").strip():
            raise ValueError(f"{self.id}: name the generating model in source_model")
        source = self.path("source")
        if source.is_file():
            rows = json.loads(source.read_text())
            self.records = {row["case_id"]: row for row in rows}
            if len(self.records) != len(rows):
                raise ValueError(f"{source}: duplicate case IDs")
        else:
            self.records = None

    def record(self, case_id):
        """The video and the inputs it was generated from."""
        if self.records is not None:
            row = self.records.get(case_id)
            if row is None:
                raise FileNotFoundError(f"{self.path('source')}: no video for {case_id}")
            return Path(row["video"]), row
        directory = self.path("source") / case_id
        record = directory / "input.json"
        if not record.is_file():
            raise FileNotFoundError(f"{directory}: no input.json for the recorded video")
        return directory / "vision.mp4", json.loads(record.read_text())

    def predict(self, request):
        video, inputs = self.record(request.case_id)
        if not video.is_file() or not video.stat().st_size:
            raise FileNotFoundError(f"recorded video missing or empty: {video}")
        if inputs.get("prompt") != request.inputs["prompt"].data:
            raise ValueError(f"{request.case_id}: the recorded video was generated from another prompt")
        image = digest_file(request.inputs["image"].uri)
        if not inputs.get("image") or digest_file(inputs["image"]) != image:
            raise ValueError(f"{request.case_id}: the recorded video was generated from another image")
        return ArtifactBundle(
            request_id=request.id, case_id=request.case_id,
            outputs={"video": Artifact("core.video", uri=str(video.resolve()), mime_type="video/mp4")},
            provenance={"model": self.id, "source_model": self.options["source_model"],
                        "video_sha256": digest_file(video), "input_image_sha256": image})

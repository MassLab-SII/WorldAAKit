"""VideoCon-Physics native entailment batches in its declared Python environment."""
from __future__ import annotations

import csv
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from worldaakit.adapter import ModelAdapter
from worldaakit.io import digest_file, link_or_copy, stable_hash
from worldaakit.options import Option
from worldaakit.runtime import OFFLINE, Runtime, gpu_ids

SOURCE = {"id": "videocon-physics-source", "url": "https://github.com/Hritikbansal/videophy.git",
          "revision": "01d366c979e4a82875852adbf427ccc036e7373a"}


class VideoConPhysics(ModelAdapter):
    id = "videocon-physics"
    name = "VideoCon-Physics"
    protocol = "understanding.video_entailment_batch"
    inputs = {"videos": "core.video[]", "captions": "core.json"}
    outputs = {"probabilities": "core.json", "tables": "core.csv[]"}
    options = {
        "checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/videophysics/videocon_physics"),
        "batch_size": Option(int, default=4),
    }
    runtime = Runtime(
        environment="worldaakit-videophy", isolate=False, sources=(SOURCE,),
        imports=("torch", "pandas", "transformers", "peft", "decord"),
        checks=("import transformers; assert transformers.__version__ == '4.28.1'",),
        assets=("{checkpoint}",),
    )

    @staticmethod
    def probabilities(path: Path, expected: list[str]) -> list[float]:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        if len(rows) != len(expected) or any(len(row) != 3 for row in rows):
            raise ValueError(f"VideoCon-Physics incomplete CSV: {path}")
        if [row[0] for row in rows] != expected:
            raise ValueError(f"VideoCon-Physics video order differs from the input: {path}")
        values = [float(row[-1]) for row in rows]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError(f"VideoCon-Physics returned invalid probabilities: {path}")
        return values

    def _batch(self, request, indices, gpu):
        videos = [Path(request.inputs["videos"][i].uri) for i in indices]
        captions = [request.inputs["captions"].data[i] for i in indices]
        batch_size = self.option("batch_size")
        if batch_size < 1:
            raise ValueError("VideoCon-Physics batch_size must be positive")
        identity = stable_hash({
            "checkpoint": str(self.path("checkpoint")),
            "batch_size": batch_size,
            "inputs": [(digest_file(video), caption) for video, caption in zip(videos, captions, strict=True)],
        })
        base = (self.context.state_dir(f"videocon-physics/{identity}")
                if self.context.reuse_results else self.context.work_dir / "videocon-physics" / identity)
        base.mkdir(parents=True, exist_ok=True)
        staged = [base / "videos" / f"{i:05d}.mp4" for i in range(len(videos))]
        for source, destination in zip(videos, staged, strict=True):
            link_or_copy(source, destination)
        expected = [str(path) for path in staged]
        completed = base / "scores.csv"
        if self.context.reuse_results and completed.is_file():
            try:
                return self.probabilities(completed, expected), completed
            except (OSError, ValueError):
                pass
        # Upstream appends to CSV. Every unfinished batch gets a new attempt;
        # publish a reusable table only after all rows have passed validation.
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=base))
        source = attempt / "input.csv"
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("videopath", "caption"))
            writer.writerows(zip(expected, captions, strict=True))
        repo = self.source_path(SOURCE["id"])
        pipeline = repo / "videocon" / "training" / "pipeline_video"
        environment = {**OFFLINE, **({"CUDA_VISIBLE_DEVICES": gpu} if gpu is not None else {})}
        common = dict(runtime=self.runtime_id, environment=environment, python=True,
                      timeout_seconds=self.options.get("timeout_seconds"))
        self.context.command(
            [str(repo / "utils" / "prepare_data.py"), "--input_csv", str(source),
             "--output_folder", str(attempt)], name=f"videocon-prepare-{identity[:12]}", **common)
        table = attempt / "physics_scores.csv"
        self.context.command(
            [str(pipeline / "entailment_inference.py"), "--input_csv", str(attempt / "physics_testing.csv"),
             "--output_csv", str(table), "--checkpoint", str(self.path("checkpoint")) + "/",
             "--batch_size", str(batch_size)],
            cwd=pipeline, name=f"videocon-entailment-{identity[:12]}", **common)
        values = self.probabilities(table, expected)
        table.replace(completed)
        return values, completed

    def predict(self, request):
        count = len(request.inputs["videos"])
        captions = request.inputs["captions"].data
        if not count or not isinstance(captions, list) or len(captions) != count:
            raise ValueError("VideoCon-Physics requires one caption per video")
        allocation = self.options.get("gpus")
        if allocation is None and self.options.get("gpu") is not None:
            allocation = str(self.options["gpu"])
        devices = gpu_ids(allocation)
        groups = [(list(range(rank, count, len(devices))), gpu) for rank, gpu in enumerate(devices)]
        groups = [(indices, gpu) for indices, gpu in groups if indices]
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futures = [pool.submit(self._batch, request, indices, gpu) for indices, gpu in groups]
            values, tables = [None] * count, []
            for (indices, _), future in zip(groups, futures, strict=True):
                probabilities, table = future.result()
                for index, value in zip(indices, probabilities, strict=True):
                    values[index] = value
                tables.append(table)
        return {"probabilities": values, "tables": tables}

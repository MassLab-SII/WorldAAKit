"""Base of local media generators: one lazily loaded generator per endpoint, one output file per
request, validated before it is returned."""
from __future__ import annotations

import time
from abc import abstractmethod
from pathlib import Path

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import slugify, stable_hash
from worldaakit.options import Option
from worldaakit.paths import default_checkpoint
from worldaakit.runtime import OFFLINE, Runtime


class MediaModel(ModelAdapter):
    """Shared media batching: lazy generator loading and output validation.

    Subclasses declare `runtime = replace(MediaModel.runtime, checks=...)`.
    """
    options = {'checkpoint': Option(path=True)}
    # Diffusers-style models run in the main environment; `environment` overrides it.
    runtime = Runtime(environment="worldaakit-core", assets=("{checkpoint}",), shard=True, variables=OFFLINE)

    output_name = "media"
    output_type = "core.binary"
    output_suffix = ".bin"
    output_mime = "application/octet-stream"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        default_checkpoint(cls)

    @abstractmethod
    def _load_generator(self, request):
        raise NotImplementedError

    def start(self, context):
        super().start(context)
        self._generator = None
        self._mode = None

    def close(self):
        self._generator = None
        super().close()

    def predict(self, request):
        if self.context is None:
            raise RuntimeError("model must be started before prediction")
        if self._mode is not None and self._mode != request.endpoint:
            raise ValueError(f"{self.id} requires one endpoint per model instance")
        if self._generator is None:
            self._generator = self._load_generator(request)
            self._mode = request.endpoint
        output = self._output_path(self._batch_directory(), request)
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        self._generator(request, output)
        if not output.is_file() or output.stat().st_size == 0:
            raise ValueError(f"invalid output for {request.case_id}: {output}")
        return self._artifact_bundle(request, output, time.monotonic() - started)

    def _artifact_bundle(self, request, output, duration):
        return ArtifactBundle(
            request_id=request.id, case_id=request.case_id,
            outputs={self.output_name: Artifact(self.output_type, uri=str(output.resolve()),
                                               mime_type=self.output_mime)},
            timings={"inference_seconds": duration},
            provenance={"model": self.id, "checkpoint": str(self.path("checkpoint"))},
        )

    def _batch_directory(self):
        return Path(getattr(self.context, "work_dir",
                            self.context.run_dir / "model" / self.id / "shard-00"))

    def _output_path(self, root, request):
        return root / "outputs" / (
            f"{slugify(request.case_id, 72)}-{stable_hash(request.to_dict())[:10]}{self.output_suffix}")


def artifact_data(request, name):
    artifact = request.inputs[name]
    return artifact.data if artifact.uri is None else artifact.uri


def valid_file(path):
    target = Path(path)
    return target.is_file() and target.stat().st_size > 0

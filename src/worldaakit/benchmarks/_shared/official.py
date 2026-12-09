"""Helpers for benchmarks that score predictions with an official evaluator: the local file of a
prediction output, staged where the evaluator expects it, and file artifacts of its results."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlparse

from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import link_or_copy


def local_artifact(bundle: ArtifactBundle, name: str) -> Path:
    value = bundle.outputs[name]
    if isinstance(value, tuple):
        raise TypeError(f"prediction output {name!r} must be singular")
    if value.uri is None:
        raise ValueError(f"prediction output {name!r} must be a file artifact")
    parsed = urlparse(value.uri)
    if parsed.scheme not in {"", "file"}:
        raise ValueError(f"prediction output {name!r} is not local: {value.uri}")
    path = Path(unquote(parsed.path) if parsed.scheme else value.uri).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"prediction output not found: {path}")
    return path


def stage_prediction(bundle: ArtifactBundle, name: str, destination: Path) -> Path:
    link_or_copy(local_artifact(bundle, name), destination)
    return destination.resolve()


def file_artifact(type_id: str, path: Path) -> Artifact:
    return Artifact(type_id, uri=str(path.resolve()))


__all__ = ["file_artifact", "local_artifact", "stage_prediction"]

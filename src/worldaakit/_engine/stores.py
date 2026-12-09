from __future__ import annotations

import json
import os
import shutil
from uuid import uuid4
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import unquote, urlparse

from ..contracts import Artifact, ArtifactBundle, Case, artifact_value_to_dict
from ..io import digest_file, read_json, read_jsonl, stable_hash, write_json, write_jsonl


def object_suffix(path: Path) -> str:
    """Keep a simple file extension, so tools that dispatch on it still work."""
    suffix = path.suffix.lower()
    return suffix if 1 < len(suffix) <= 16 and suffix[1:].isalnum() else ""


class ArtifactStore:
    """Immutable content-addressed files and canonical run indexes."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.cases_path = self.root / "cases.jsonl"
        self.predictions_path = self.root / "predictions.jsonl"
        self.index_path = self.root / "index.jsonl"


    def put_file(
        self,
        source: str | Path,
        *,
        type_id: str,
        mime_type: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        schema: Mapping[str, Any] | None = None,
    ) -> Artifact:
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"artifact source not found: {source_path}")
        digest = digest_file(source_path)
        destination = self.objects / digest[:2] / (digest + object_suffix(source_path))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            temporary = destination.with_name(destination.name + "." + uuid4().hex + ".tmp")
            shutil.copyfile(source_path, temporary)
            if digest_file(temporary) != digest:
                temporary.unlink(missing_ok=True)
                raise IOError(f"artifact changed while copying: {source_path}")
            os.replace(temporary, destination)
        elif digest_file(destination) != digest:
            raise IOError(f"content-address collision at {destination}")
        return Artifact(
            type_id=type_id,
            uri=str(destination),
            mime_type=mime_type,
            sha256=digest,
            size_bytes=destination.stat().st_size,
            metadata=dict(metadata or {}),
            schema=dict(schema or {}),
            source={"uri": str(source_path), **dict(provenance or {})},
        )

    def _ingest(self, value):
        if isinstance(value, tuple):
            return tuple(self._ingest(item) for item in value)
        if not value.uri:
            return value
        parsed = urlparse(value.uri)
        path = (Path(unquote(parsed.path)) if parsed.scheme == "file"
                else Path(value.uri) if not parsed.scheme else None)
        if path is None or not path.is_file():
            return value
        stored = self.put_file(path, type_id=value.type_id, mime_type=value.mime_type,
                               metadata=value.metadata, provenance=value.source, schema=value.schema)
        if value.sha256 and value.sha256 != stored.sha256:
            raise ValueError(f"checksum mismatch for {value.uri}")
        return stored

    def ingest_bundle(self, bundle: ArtifactBundle) -> ArtifactBundle:
        return replace(bundle, outputs={name: self._ingest(value) for name, value in bundle.outputs.items()})

    def ingest_case(self, case: Case) -> Case:
        """Copy a case's files into the run, so the run directory is self-contained."""
        return replace(
            case,
            inputs={name: self._ingest(value) for name, value in case.inputs.items()},
            targets={name: self._ingest(value) for name, value in case.targets.items()},
        )

    @staticmethod
    def _write_immutable(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
        normalized = [dict(row) for row in rows]
        if path.is_file():
            if stable_hash(read_jsonl(path)) != stable_hash(normalized):
                raise RuntimeError(f"immutable run record differs: {path}")
            return
        write_jsonl(path, normalized)

    def write_cases(self, cases: Iterable[Any]) -> Path:
        rows = [item.to_dict() for item in cases]
        self._write_immutable(self.cases_path, rows)
        return self.cases_path

    def write_predictions(self, predictions: Iterable[ArtifactBundle]) -> Path:
        values = tuple(predictions)
        self._write_immutable(
            self.predictions_path, (item.to_dict() for item in values)
        )
        index = []
        for bundle in values:
            for name, artifact in sorted(bundle.outputs.items()):
                index.append(
                    {
                        "case_id": bundle.case_id,
                        "request_id": bundle.request_id,
                        "name": name,
                        "artifact": artifact_value_to_dict(artifact),
                        "status": bundle.status,
                    }
                )
        self._write_immutable(self.index_path, index)
        return self.predictions_path


@dataclass(frozen=True)
class EvidenceEvent:
    event: str
    run_id: str
    stage_id: str | None = None
    status: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    data: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceStore:
    """Append-only events plus resumable stage snapshots."""

    def __init__(self, root: str | Path, run_id: str):
        self.root = Path(root).expanduser().resolve()
        self.run_id = run_id
        self.events_path = self.root / "events.jsonl"
        self.stages_dir = self.root / "stages"
        self.stages_dir.mkdir(parents=True, exist_ok=True)

    def append(self, event: EvidenceEvent) -> None:
        if event.run_id != self.run_id:
            raise ValueError(f"evidence run mismatch: {event.run_id} != {self.run_id}")
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True)
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

    def stage_path(self, stage_id: str) -> Path:
        return self.stages_dir / f"{stage_id}.json"

    def read_stage(self, stage_id: str) -> dict[str, Any] | None:
        path = self.stage_path(stage_id)
        return read_json(path) if path.is_file() else None

    def write_stage(self, stage_id: str, value: Mapping[str, Any]) -> Path:
        path = self.stage_path(stage_id)
        write_json(path, dict(value))
        return path


__all__ = ["ArtifactStore", "EvidenceEvent", "EvidenceStore"]

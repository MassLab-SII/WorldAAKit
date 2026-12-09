"""Incremental, benchmark-local evidence for a VidMan/CALVIN shard.

The JSONL sidecar remains readable during execution. Closing the archive adds
that same event stream alongside lossless, content-addressed NumPy arrays.
This trace records observations and operations; it never determines scores.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

SCHEMA = "worldaakit.vidman-calvin.trace/v1"


def note_error(error, secondary, operation):
    """Retain an operation's original exception if evidence/cleanup also fails."""
    note = f"{operation} also failed: {type(secondary).__name__}"
    if hasattr(error, "add_note"):
        error.add_note(note)
    else:  # Python 3.10 has no BaseException.add_note.
        import logging

        logging.getLogger(__name__).error(note)


class Trace:
    """One exclusive attempt archive and its append-only ``events.jsonl``.

    ``emit(kind, payload, **ids)`` flushes one versioned record at a time.
    Arrays are written immediately as ``arrays/<sha256>.npy`` and referenced
    by digest, size, dtype and shape. No pickle, image resizing or lossy codec
    is used. Only a single array's encoded bytes are held in memory at a time.
    """

    def __init__(self, path):
        import numpy as np

        self.path = Path(path)
        self.events_path = self.path.parent / "events.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path == self.events_path:
            raise ValueError("trace archive and event stream must be separate files")
        self._np = np
        self._sequence = 0
        self._arrays = set()
        self._closed = False
        self._events = self.events_path.open("x", encoding="utf-8")
        try:
            self._archive = ZipFile(
                self.path, "x", compression=ZIP_DEFLATED, compresslevel=1
            )
        except BaseException:
            self._events.close()
            raise

    def _encode(self, value):
        if isinstance(value, self._np.ndarray):
            if value.dtype.hasobject:
                raise ValueError("trace arrays must not contain Python objects")
            buffer = io.BytesIO()
            self._np.save(buffer, value, allow_pickle=False)
            data = buffer.getvalue()
            digest = hashlib.sha256(data).hexdigest()
            member = f"arrays/{digest}.npy"
            if digest not in self._arrays:
                self._archive.writestr(member, data)
                self._arrays.add(digest)
            return {
                "$array": {
                    "path": member,
                    "sha256": digest,
                    "size_bytes": len(data),
                    "media_type": "application/x-npy",
                    "dtype": value.dtype.descr
                    if value.dtype.fields
                    else value.dtype.str,
                    "shape": list(value.shape),
                }
            }
        if isinstance(value, self._np.generic):
            return self._encode(value.item())
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            if math.isfinite(value):
                return value
            return {"$float": "nan" if math.isnan(value) else str(value)}
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("trace mapping keys must be strings")
            return {key: self._encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._encode(item) for item in value]
        if isinstance(value, (set, frozenset)):
            items = [self._encode(item) for item in value]
            return {
                "$set": sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
            }
        raise TypeError(f"unsupported trace value: {type(value).__name__}")

    def emit(self, kind, payload, **ids):
        if self._closed:
            raise ValueError("trace is closed")
        if not isinstance(kind, str) or not kind:
            raise ValueError("trace event kind must be nonempty")
        event = {
            "schema_version": SCHEMA,
            "sequence_number": self._sequence,
            "kind": kind,
            "ids": self._encode(ids),
            "payload": self._encode(payload),
        }
        self._events.write(
            json.dumps(
                event, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            + "\n"
        )
        self._events.flush()
        self._sequence += 1

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._events.flush()
            self._archive.write(self.events_path, "events.jsonl")
        finally:
            try:
                self._archive.close()
            finally:
                self._events.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            try:
                self.emit("trace.failed", {"error_type": type(error).__name__})
            except BaseException as recording_error:  # noqa: BLE001 -- preserve primary failure
                note_error(error, recording_error, "recording the failure")
        try:
            self.close()
        except BaseException as close_error:
            if error is None:
                raise
            note_error(error, close_error, "closing the trace")
        return False

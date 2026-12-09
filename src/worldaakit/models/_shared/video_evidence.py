"""Lightweight source and input identities; never rehash huge weights on run."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from worldaakit.io import read_json, write_json


def image_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity(repo, expected_revision):
    repo = Path(repo).resolve()
    command = ["git", "-C", str(repo)]
    revision = subprocess.check_output(
        command + ["rev-parse", "HEAD"], text=True
    ).strip()
    if revision != expected_revision:
        raise ValueError(f"Source revision mismatch: {revision} != {expected_revision}")
    diff = subprocess.check_output(command + ["diff", "HEAD", "--binary"])
    return {
        "repository": str(repo),
        "revision": revision,
        "patch_sha256": hashlib.sha256(diff).hexdigest(),
        "has_local_patch": bool(diff),
    }


def checkpoint_identity(checkpoint, expected_revision):
    root = Path(checkpoint).resolve()
    metadata_root = root / ".cache/huggingface/download"
    if (
        not metadata_root.is_dir()
        and (root.parent / ".cache/huggingface/download").is_dir()
    ):
        metadata_root = root.parent / ".cache/huggingface/download" / root.name
    records = []
    for file in sorted(metadata_root.rglob("*.metadata")):
        if not any(
            marker in file.name for marker in (".safetensors.", ".pth.", ".distcp.")
        ):
            continue
        lines = file.read_text().splitlines()
        if len(lines) < 2 or lines[0] != expected_revision:
            raise ValueError(f"Checkpoint revision mismatch: {file}")
        target = root / file.relative_to(metadata_root).with_suffix("")
        if not target.is_file() or not target.stat().st_size:
            raise ValueError(f"Missing checkpoint file: {target}")
        records.append(
            {
                "file": str(file.relative_to(metadata_root)),
                "etag": lines[1],
                "size": target.stat().st_size,
            }
        )
    if not records:
        raise ValueError(
            "Checkpoint requires local Hugging Face download revision metadata"
        )
    return {"checkpoint": str(root), "revision": expected_revision, "files": records}


def input_evidence(request):
    return {
        "prompt": request.inputs["prompt"].data,
        "image_sha256": image_digest(request.inputs["image"].uri),
        "parameters": dict(request.parameters),
    }


def generation_evidence(request, model, source):
    return {
        **input_evidence(request),
        "model": model,
        "source_identity": source,
    }


def check_input_cache(directory, evidence, *, has_video):
    """Fail closed for old partial caches without an immutable image checksum."""
    file = Path(directory) / "input_evidence.json"
    if file.exists():
        if read_json(file) != evidence:
            raise ValueError(
                "Cached input image/parameters changed; use a new generation_dir"
            )
    elif has_video:
        raise ValueError(
            "Cached input evidence missing; import explicitly or use a new generation_dir"
        )
    write_json(file, evidence)

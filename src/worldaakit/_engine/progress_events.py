"""Dependency-free progress transport for external Python workers."""

import json
import os


def report_progress(completed, total=None, *, description="", unit="items"):
    target = os.environ.get("WORLDAAKIT_PROGRESS_FILE")
    if not target:
        return
    record = {
        "completed": completed,
        "total": total,
        "description": description,
        "unit": unit,
    }
    payload = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    # One file per command. Keep events small and write each as one append.
    if len(payload) > 4096:
        raise ValueError("progress event exceeds 4096 bytes")
    fd = os.open(target, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)

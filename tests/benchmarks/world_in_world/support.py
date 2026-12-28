"""World-in-World runtime settings and tiny video fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

from worldaakit.benchmarks._backends.world_in_world import bridge

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - the CPU suite normally has both
    cv2 = np = None

RUNTIME = {"environment": sys.executable, "vllm_hosts": ["localhost:8000"]}
ENTRY = Path(bridge.__file__).with_name("evaluator_entry.py")


def write_video(path, frames=5, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, size)
    try:
        for index in range(frames):
            writer.write(np.full((size[1], size[0], 3), min(255, 20 + 40 * index), dtype=np.uint8))
    finally:
        writer.release()

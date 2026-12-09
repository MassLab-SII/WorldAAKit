"""Official rollout video I/O executed in the benchmark Runtime."""
from pathlib import Path
import runpy


def extract_last_frame(payload):
    native = runpy.run_path(str(Path(payload["repo"]) / "src/models/base.py"))["BaseVideoModel"]
    return native._extract_last_frame(payload["video"])


def concat_segments(payload):
    native = runpy.run_path(str(Path(payload["repo"]) / "src/models/base.py"))["BaseVideoModel"]
    return native._concat_segments(payload["clips"], payload["output"])

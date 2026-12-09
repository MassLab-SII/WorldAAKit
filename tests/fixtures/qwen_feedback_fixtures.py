"""Shared fixtures of the Qwen feedback controller tests: the robots a harness describes and a
verified checkpoint."""
import copy
import json
from pathlib import Path

from worldaakit.benchmarks._backends.libero.feedback_scaffold import ROBOT as LIBERO_ROBOT

# A two-armed robot addressed at its flange, which approaches along its local +X: what another
# harness could hand the same controller as its robot description.
BIMANUAL = {**copy.deepcopy(LIBERO_ROBOT), "embodiment": "test-bimanual", "arms": ["left", "right"],
            "approach_axis_local": [1.0, 0.0, 0.0], "pose_frame": "native_flange",
            "control_point": "grasp_point", "tcp_offset_m": 0.15}


def verified_checkpoint(root):
    """A checkpoint directory with a verified download receipt."""
    root = Path(root)
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    stat = (root / "config.json").stat()
    (root / ".massworld-download-complete.json").write_text(json.dumps({
        "status": "verified", "fingerprint": "f" * 64,
        "files": [{"path": "config.json", "ok": True, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}]}))
    return root


def decision(root, robot=LIBERO_ROBOT, feedback=None):
    """One decision's inputs as the LIBERO feedback harness sends them (two 4x4 views)."""
    import numpy as np
    from PIL import Image

    from worldaakit.contracts import Artifact

    frame = Path(root) / "frame.png"
    Image.fromarray(np.full((4, 4, 3), (255, 0, 0), dtype=np.uint8)).save(frame)
    arm = {"position": [0.0, 0.0, 0.9], "rotation6d": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "gripper": 1.0}
    inputs = {"prompt": Artifact.value("core.text", "Move upward for red"),
              "image": Artifact.file("core.image", frame), "wrist_image": Artifact.file("core.image", frame),
              "state": Artifact.value("core.state", {name: dict(arm) for name in robot["arms"]}),
              "budget": Artifact.value("core.json", {"remaining_native_steps": 100}),
              "robot": Artifact.value("core.json", copy.deepcopy(robot))}
    if feedback is not None:
        inputs["feedback"] = Artifact.value("core.json", feedback)
    return inputs


class HoldingController:
    """A controller that holds every step, recording what it was given (no model calls)."""

    def __init__(self, endpoint, model, path, checkpoint, config, api=None):
        self.path, self.config, self.seen = Path(path), config, []

    def decide(self, instruction, state, images, feedback, budget):
        self.seen.append((instruction, state, {k: v.shape for k, v in images.items()}, feedback, budget))
        return {"command_id": len(self.seen) - 1, "kind": "hold", "targets": {}, "steps": 1}

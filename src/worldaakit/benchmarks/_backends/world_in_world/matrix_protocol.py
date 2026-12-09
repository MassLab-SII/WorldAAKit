"""Camera controls used by Matrix in the native World-in-World solver."""
from dataclasses import replace

from worldaakit.protocols import CAMERA_TO_VIDEO

from . import MATRIX_SOLVER_ENTRY
from .bridge import FRAME_SIZE
from .matrix_bridge import MatrixWorldModelBridge
from .matrix_camera import NATIVE_POSES

SOLVER_CAMERA_INPUTS = CAMERA_TO_VIDEO.inputs_for_frames(NATIVE_POSES)


class _MatrixWorldInWorld:
    """Only the benchmark knows Habitat geometry; the model consumes typed camera data."""

    bridge_type = MatrixWorldModelBridge

    def __init__(self, options=None):
        super().__init__(options)
        if self.options.get("workers", 1) != 1:
            raise ValueError("Matrix WiW uses one solver worker so its native camera seam stays in-process")
        if tuple(self.options.get("frame_size", FRAME_SIZE)) != (480, 480):
            raise ValueError("Matrix WiW requires the historical 480x480 solver video contract")

    def cases(self, context):
        for case in super().cases(context):
            yield replace(case, parameters={"seed": 3407, "steps": 25, "cfg_scale": 5.0})

    @property
    def solver_name(self):
        return f"matrix_solver_entry.py -> downstream.solver_{self.task}"

    def solver_command(self, case, exp_id, workspace, world_model):
        argv = super().solver_command(case, exp_id, workspace, world_model)
        argv[argv.index("--world_model_type") + 1] = "camera"
        return ["-u", str(MATRIX_SOLVER_ENTRY), "--task", self.task, *argv[3:]]

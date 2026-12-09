"""Benchmark-side Cosmos3 prompt construction from the historical WiW worker."""

import json
from pathlib import Path

from .bridge import WorldModelBridge


_MOTIONS = {1: "forward 0.2m", 2: "turn left 22.5 degrees",
            3: "turn right 22.5 degrees", 4: "stop"}


class CosmosWorldModelBridge(WorldModelBridge):
    def prompt_for(self, actions, save_dir, request, index):
        task = self.case.metadata["task"]
        if task == "Manipulation":
            return self._manipulation_prompt(actions)
        if task not in {"AR", "IGNav", "AEQA"}:
            raise ValueError(f"unsupported Cosmos navigation task: {task}")
        sequence = ", then ".join(_MOTIONS[int(action)] for action in list(actions)[1:])
        if not sequence:
            raise ValueError("Cosmos navigation request has no future actions")
        if task == "AEQA":
            contexts = request.get("prediction_context")
            if not isinstance(contexts, (list, tuple)) or len(contexts) != len(request["save_dirs"]):
                raise ValueError("Cosmos A-EQA requires batched question context")
            context = contexts[index]
            if not isinstance(context, dict) or context.get("task") != "aeqa" or not str(context.get("question", "")).strip():
                raise ValueError("Cosmos A-EQA requires the original question context")
            caption = (f"Question to answer through embodied exploration: {context['question']} "
                       "Predict future first-person views for this exact candidate camera-motion "
                       f"sequence: {sequence}. Preserve scene identity and geometry; do not answer "
                       "the question in the generated video.")
        elif task == "IGNav":
            if not any((parent / "goal_image.png").is_file()
                       for parent in (Path(save_dir), *Path(save_dir).parents)):
                raise ValueError("Cosmos IGNav request has no goal_image.png")
            caption = ("A static first-person camera in an indoor environment navigates toward the "
                       "target represented by the episode goal image and follows this exact candidate "
                       f"sequence of camera motions: {sequence}. Preserve scene identity and geometry "
                       "while predicting the resulting future views.")
        else:
            caption = ("A static first-person camera in an indoor environment follows this exact "
                       f"sequence of camera motions: {sequence}. Preserve scene identity and "
                       "geometry while predicting the resulting future views.")
        fps = float(self.parameters.get("fps", 24))
        frames = int(self.parameters.get("frames", 81))
        return json.dumps({"temporal_caption": caption, "duration": f"{frames / fps:.3f}s",
                           "fps": fps, "resolution": {"H": int(self.parameters.get("height", 480)),
                                                       "W": int(self.parameters.get("width", 832))},
                           "aspect_ratio": "16,9"}, separators=(",", ":"))

    def _manipulation_prompt(self, control):
        """Reproduce the old Cosmos worker's text-only proxy for a WiW 14x8 control."""
        import numpy as np

        if not isinstance(control, dict) or control.get("protocol") != "PROMPT_CONDITIONED_PROXY":
            raise ValueError("Cosmos Manip control must declare PROMPT_CONDITIONED_PROXY")
        instruction = str(control.get("instruction", "")).strip()
        if not instruction:
            raise ValueError("Cosmos Manip instruction must not be empty")
        trajectory = np.asarray(control.get("wiw_pose_targets"), dtype=np.float64)
        if trajectory.shape != (14, 8) or not np.isfinite(trajectory).all():
            raise ValueError(f"WiW Manip trajectory must be finite [14,8], got {trajectory.shape}")
        waypoints = "; ".join(
            f"t{step:02d}=[" + ",".join(f"{value:.6f}" for value in row) + "]"
            for step, row in enumerate(trajectory)
        )
        caption = (
            "A fixed third-person camera observes a robot arm perform this manipulation: "
            f"{instruction}. Follow the candidate absolute end-effector trajectory exactly. "
            "Each waypoint is [x,y,z,qx,qy,qz,qw,gripper_open]: " + waypoints + ". "
            "Preserve the robot, objects, scene geometry, and physical continuity."
        )
        fps = float(self.parameters.get("fps", 24))
        frames = int(self.parameters.get("frames", 81))
        return json.dumps({"temporal_caption": caption, "duration": f"{frames / fps:.3f}s",
                           "fps": fps, "resolution": {"H": int(self.parameters.get("height", 480)),
                                                       "W": int(self.parameters.get("width", 832))},
                           "aspect_ratio": "16,9"}, separators=(",", ":"))

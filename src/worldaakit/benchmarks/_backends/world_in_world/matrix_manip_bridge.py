"""Matrix manipulation's historical text-proxy socket bridge.

RLBench supplies a robot-camera image and the planner's language instruction. The
historical Matrix request uses a static identity camera because RLBench's fixed
camera does not provide a camera trajectory. The adapter turns that one-pose
condition into the framework's typed 85-pose camera artifact; the native Matrix
inference entry pads the last pose to its 86-frame internal contract, as before.
"""

from __future__ import annotations

import json
import threading

from worldaakit.io import digest_file, stable_hash

from .matrix_bridge import MatrixWorldModelBridge
from .matrix_camera import NATIVE_POSES as CAMERA_POSES


def build_static_camera_arrays(*, width: int, height: int):
    """Return the historical static c2w camera in Matrix's typed 85-pose format."""
    import numpy as np

    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("camera image width and height must be positive integers")
    pose = np.eye(4, dtype=np.float32)
    poses = np.repeat(pose[None, ...], CAMERA_POSES, axis=0)
    focal = float(max(width, height))
    intrinsics = np.tile(
        np.asarray([focal, focal, width / 2.0, height / 2.0], dtype=np.float32),
        (CAMERA_POSES, 1),
    )
    return poses, intrinsics


def manipulation_prompt(control, context):
    """Build the exact old Matrix ``zero_shot_text`` proxy prompt and audit record."""
    import numpy as np

    if not isinstance(control, dict) or control.get("protocol") != "PROMPT_CONDITIONED_PROXY":
        raise ValueError("Matrix Manipulation requires PROMPT_CONDITIONED_PROXY control")
    if not isinstance(context, dict) or context.get("task") != "manip":
        raise ValueError("Matrix Manipulation requires task=manip prediction_context")
    instruction = str(control.get("instruction", "")).strip()
    if not instruction:
        raise ValueError("Matrix Manipulation proxy requires a non-empty language plan")
    raw_trajectory = context.get("candidate_trajectory")
    if raw_trajectory is None:
        raw_trajectory = control.get("wiw_pose_targets")
    trajectory = np.asarray(raw_trajectory, dtype=np.float64)
    if trajectory.shape != (14, 8) or not np.isfinite(trajectory).all():
        raise ValueError(f"Matrix Manipulation trajectory must be finite [14, 8], got {trajectory.shape}")
    prompt = (
        "Predict a plausible future visual sequence from the current robot-camera observation "
        "that illustrates this high-level manipulation plan: " + instruction + ". Preserve the "
        "objects, scene, and robot embodiment. This is a text-conditioned proxy prediction, "
        "not an exact trajectory-conditioned simulation."
    )
    provenance = {
        "protocol": "PROMPT_CONDITIONED_PROXY",
        "control_mode": "ADAPTER_PROMPT_CONTROL",
        "candidate_id": str(context.get("candidate_id", "")),
        "embodiment_id": str(context.get("embodiment_id", "franka_panda_parallel_gripper")),
        "task_instruction": str(context.get("task_instruction", instruction)),
        "language_plan": instruction,
        "candidate_trajectory": trajectory.tolist(),
        "trajectory_shape": [14, 8],
        "trajectory_semantics": "planner-provided RLBench pose targets; not a Matrix camera path",
        "camera_condition": "static_identity_c2w",
        "action_to_frame_alignment": "not_asserted_text_proxy",
        "prompt": prompt,
    }
    return prompt, provenance


class MatrixManipulationWorldModelBridge(MatrixWorldModelBridge):
    """Translate the native Manipulation socket payload to typed Matrix I2V requests."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._proxy_log = self.work_dir / "manipulation-proxy.jsonl"
        self._proxy_lock = threading.Lock()

    def _camera_path(self, save_dir, image):
        import numpy as np

        height, width = image.shape[-2:]
        poses, intrinsics = build_static_camera_arrays(width=int(width), height=int(height))
        root = self.work_dir / "manipulation-cameras"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{stable_hash([self.case.id, str(save_dir)])[:20]}.npz"
        if not path.exists():
            np.savez_compressed(path, extrinsics_c2w=poses, intrinsics=intrinsics)
        return path

    def handle(self, request):
        import numpy as np

        required = ("b_action", "save_dirs", "b_image", "prediction_context")
        if not isinstance(request, dict) or any(key not in request for key in required):
            raise ValueError("Matrix Manipulation requires b_action, save_dirs, b_image and prediction_context")
        if request.get("request_model_name") != "matrix_game_35":
            raise ValueError("Matrix Manipulation request_model_name must be matrix_game_35")
        actions = request["b_action"]
        save_dirs = [str(item) for item in request["save_dirs"]]
        images = np.asarray(request["b_image"])
        contexts = request["prediction_context"]
        count = len(save_dirs)
        if images.ndim != 4 or images.shape[1] != 3 or images.dtype != np.uint8:
            raise ValueError("Matrix Manipulation b_image must be uint8 [B, 3, H, W]")
        if any(len(value) != count for value in (actions, contexts)) or len(images) != count:
            raise ValueError("Matrix Manipulation proxy batch sizes differ")

        cameras, prompts, records = [], [], []
        for action, context, save_dir, image in zip(actions, contexts, save_dirs, images):
            prompt, provenance = manipulation_prompt(action, context)
            camera = self._camera_path(save_dir, image)
            cameras.append(str(camera))
            prompts.append(prompt)
            records.append({**provenance, "save_dir": save_dir, "camera_path": str(camera),
                            "camera_sha256": digest_file(camera)})
        with self._proxy_lock, self._proxy_log.open("a", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

        model_request = dict(request)
        model_request.update(camera_paths=cameras, prompts=prompts)
        return super().handle(model_request)

"""World-in-World camera-conditioned model socket, independent of Matrix internals."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from worldaakit.contracts import Artifact, Request
from worldaakit.io import digest_file, stable_hash

from .bridge import WorldModelBridge, read_video_frames, save_image
from .matrix_camera import solver_sample_indices


def matrix_video_to_solver_frames(decoded, frame_size):
    """Historical native 85x1280x704 -> 14x480x480, round-index + OpenCV cubic."""
    import cv2
    import numpy as np

    if len(decoded) != 85 or any(frame.shape[:2] != (704, 1280) for frame in decoded):
        raise ValueError("Matrix native video must contain 85 frames at 1280x704")
    indices = solver_sample_indices()
    return np.stack([cv2.resize(decoded[int(i)], tuple(frame_size), interpolation=cv2.INTER_CUBIC)
                     .transpose(2, 0, 1) for i in indices], axis=0).astype(np.uint8)


class MatrixWorldModelBridge(WorldModelBridge):
    """The benchmark supplies geometry; the model sees only typed image/prompt/camera."""

    def handle(self, request):
        if not isinstance(request, dict) or any(key not in request for key in
                                                ("b_action", "save_dirs", "camera_paths", "prompts")):
            raise ValueError("Matrix world-model requests need b_action, save_dirs, camera_paths and prompts")
        actions = request["b_action"]
        save_dirs = [str(item) for item in request["save_dirs"]]
        cameras = [Path(item) for item in request["camera_paths"]]
        prompts = request["prompts"]
        images = request.get("b_image")
        count = len(save_dirs)
        if any(len(values) != count for values in (actions, cameras, prompts)) or (images is not None and len(images) != count):
            raise ValueError("Matrix world-model request batch sizes differ")
        import numpy as np

        with self._lock:
            frames = []
            for index, save_dir in enumerate(save_dirs):
                if not cameras[index].is_file():
                    raise FileNotFoundError(f"Matrix camera condition is missing: {cameras[index]}")
                self.calls += 1
                directory = self.work_dir / f"call-{self.calls:06d}"
                directory.mkdir(parents=True, exist_ok=True)
                image = directory / "cond_rgb.png"
                if images is None:
                    shutil.copyfile(Path(save_dir) / "matrix_anchor.png", image)
                else:
                    save_image(images[index], image)
                frames.append(self._imagine_camera(self.calls, str(prompts[index]), image,
                                                   cameras[index], save_dir))
            return {"save_dirs": save_dirs, "pred_frames": np.stack(frames, axis=0),
                    "coord_type": "non_pano"}

    def _imagine_camera(self, call, prompt, image, camera, save_dir):
        import numpy as np

        binding, endpoint = self.model.binding, self.model.endpoint
        with np.load(camera, allow_pickle=False) as archive:
            trajectory = {k: archive[k].tolist() for k in ("extrinsics_c2w", "intrinsics")}
        request = Request(
            id=stable_hash([self.case.id, call, prompt, digest_file(image), digest_file(camera),
                            self.parameters])[:24],
            case_id=self.case.id, endpoint=endpoint.id,
            inputs={binding.inputs["image"]: Artifact.file("core.image", image),
                    binding.inputs["prompt"]: Artifact.value("core.text", prompt),
                    binding.inputs["camera"]: Artifact.value("control.camera_trajectory", trajectory)},
            outputs=tuple(dict.fromkeys(binding.outputs.values())), parameters=self.parameters,
        )
        started = time.monotonic()
        bundle = self.model.invoke(request)
        video = bundle.outputs[binding.outputs["video"]]
        decoded = read_video_frames(video.uri)
        indices = solver_sample_indices()
        frames = matrix_video_to_solver_frames(decoded, self.frame_size)
        identity = {key: bundle.provenance[key] for key in ("model", "version", "checkpoint")
                    if key in bundle.provenance}
        if self.model_identity is None:
            self.model_identity = identity
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call": call, "request_id": request.id, "prompt": prompt,
                                     "camera": str(camera), "camera_sha256": digest_file(camera),
                                     "video": video.uri, "native_frames": len(decoded),
                                     "solver_sample_indices": indices.tolist(),
                                     "seconds": round(time.monotonic() - started, 3),
                                     "save_dir": save_dir, "model": identity}, ensure_ascii=False) + "\n")
        return frames

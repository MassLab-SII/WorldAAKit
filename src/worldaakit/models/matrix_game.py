"""Matrix-Game 3.5 Base first-person inference through its native ``infer.py``.

The model receives a first frame, prompt and *camera* condition. World-in-World
episode geometry belongs to the benchmark, never to this model adapter.
"""

from __future__ import annotations

from pathlib import Path

from worldaakit.adapter import ModelAdapter
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.io import stable_hash
from worldaakit.options import Option
from worldaakit.protocols import CAMERA_TO_VIDEO
from worldaakit.runtime import OFFLINE, Runtime

CAMERA_FORMAT = "matrix35-npz-c2w-intrinsics-v1"
MODEL_VERSION = "RiemannDynamics/Matrix-Game-3.5-Base@c3b0c9c541b7754a78b5e2199e9587e003668de9+worldaakit2"


def validate_camera_npz(path: str | Path, *, num_blocks: int = 1) -> None:
    """Validate the historical 85-frame Matrix condition, without interpreting task actions."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if "extrinsics_c2w" not in data or "intrinsics" not in data:
            raise ValueError("Matrix camera needs extrinsics_c2w and intrinsics")
        poses, intrinsics = data["extrinsics_c2w"], data["intrinsics"]
    frames = 1 + 84 * num_blocks
    if poses.shape != (frames, 4, 4) or intrinsics.shape != (frames, 4):
        raise ValueError(f"Matrix camera needs {frames} c2w 4x4 poses and {frames} [fx, fy, cx, cy] intrinsics")
    if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Matrix camera contains non-finite numbers")
    if not np.allclose(poses[0], np.eye(4), atol=1e-5):
        raise ValueError("Matrix camera must start at the relative identity pose")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Matrix camera has invalid homogeneous rows")
    if (intrinsics[:, :2] <= 0).any():
        raise ValueError("Matrix camera focal lengths must be positive")


def private_runtime_view(source: Path, work_dir: Path) -> Path:
    """Keep infer.py's implicit ``REPO_DIR/.cache`` out of the historical source.

    The native script computes REPO_DIR from ``abspath(__file__)`` (not
    ``realpath``), so a private symlink entry preserves imports while its cache
    and output directories remain specific to this WorldAAKit run.
    """
    if not (source / "infer.py").is_file():
        raise FileNotFoundError(f"Matrix native infer.py is missing: {source}")
    target = work_dir / "matrix-game" / "runtime-source"
    target.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name in (".git", ".cache", "outputs", "__pycache__"):
            continue
        link = target / entry.name
        if link.is_symlink():
            if link.resolve() != entry.resolve():
                raise ValueError(f"Matrix run source has a conflicting link: {link}")
        elif link.exists():
            raise ValueError(f"Matrix run source has an unexpected file: {link}")
        else:
            link.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    cache = target / ".cache"
    if cache.is_symlink():
        raise ValueError("Matrix private cache must not point at historical source")
    cache.mkdir(exist_ok=True)
    return target


class MatrixGame3p5(ModelAdapter):
    id = "matrix-game-3.5-base"
    name = "Matrix-Game 3.5 Base (first-person native)"
    endpoints = {"camera": CAMERA_TO_VIDEO.endpoint(
        parameters={"type": "object", "additionalProperties": False, "properties": {
            "seed": {"type": "integer", "default": 3407},
            "steps": {"type": "integer", "minimum": 1, "default": 25},
            "cfg_scale": {"type": "number", "default": 5.0},
            "num_blocks": {"type": "integer", "minimum": 1, "default": 1},
            "caption_mode": {"type": "boolean", "default": False},
        }},
    )}
    options = {
        "runtime_root": Option(path=True),
        "checkpoint": Option(path=True),
        "wan_dir": Option(path=True),
        "da3_dir": Option(path=True),
        "tokenizer_dir": Option(path=True),
    }
    runtime = Runtime(environment="worldaakit-matrix35", imports=("numpy", "torch"),
                      assets=("{runtime_root}/infer.py", "{checkpoint}", "{wan_dir}", "{da3_dir}"),
                      variables=OFFLINE, isolate=False)
    tags = ("matrix-game", "camera-conditioned", "video-generation")

    def runtime_for_run(self):
        required = ("runtime_root", "checkpoint", "wan_dir", "da3_dir", "environment")
        if any(not self.options.get(name) for name in required):
            raise ValueError(f"{self.id} requires {', '.join(required)}")
        return self.runtime

    def predict(self, request):
        if self.context is None:
            raise RuntimeError("model must be started before prediction")
        self.spec().endpoint("camera").validate_request(request)
        image = Path(request.inputs["image"].uri)
        if not image.is_file():
            raise FileNotFoundError(image)
        parameters = request.parameters
        num_blocks = parameters.get("num_blocks", 1)
        prompt = request.inputs["prompt"].data if "prompt" in request.inputs else ""
        if not isinstance(prompt, str):
            raise ValueError("Matrix prompt must be nonempty text")
        name = stable_hash(request.to_dict())[:20]
        root = Path(self.context.work_dir) / "matrix-game" / name
        root.mkdir(parents=True, exist_ok=True)
        import numpy as np

        camera = root / "camera.npz"
        condition = request.inputs["camera"].data
        np.savez_compressed(camera, extrinsics_c2w=np.asarray(condition["extrinsics_c2w"], dtype=np.float32),
                            intrinsics=np.asarray(condition["intrinsics"], dtype=np.float32))
        validate_camera_npz(camera, num_blocks=num_blocks)
        prompt_file = root / "prompt.txt"
        prompt_file.write_text(prompt + "\n", encoding="utf-8")
        output = root / "native"
        checkpoint = self.path("checkpoint")
        wan_dir = self.path("wan_dir")
        da3_dir = self.path("da3_dir")
        tokenizer = self.path("tokenizer_dir", required=False) or wan_dir / "google/umt5-xxl"
        runtime_view = private_runtime_view(self.path("runtime_root"), Path(self.context.work_dir))
        argv = [str(runtime_view / "infer.py"), "--person", "first",
                "--image", str(image), "--camera", str(camera)]
        if parameters.get("caption_mode", False):
            import json
            caption = root / "caption.json"
            caption.write_text(json.dumps({"detailed": {"0": {"start": "", "dynamic": prompt}}}), encoding="utf-8")
            argv += ["--caption", str(caption)]
        else:
            argv += ["--prompt-file", str(prompt_file)]
        argv += ["--num-blocks", str(num_blocks), "--steps", str(parameters.get("steps", 25)),
                "--cfg-scale", str(float(parameters.get("cfg_scale", 5.0))),
                "--seed", str(parameters.get("seed", 3407)), "--ckpt", str(checkpoint),
                "--wan-dir", str(wan_dir), "--da3-dir", str(da3_dir),
                "--tokenizer-dir", str(tokenizer), "--output", str(output), "--name", name]
        self.context.command(argv, runtime=self.runtime_id, python=True,
                             cwd=runtime_view, name=f"{self.id}-native-infer")
        video = output / "first_person" / name / "result.mp4"
        if not video.is_file() or video.stat().st_size == 0:
            raise RuntimeError(f"Matrix native inference produced no result.mp4: {video}")
        return ArtifactBundle(request_id=request.id, case_id=request.case_id,
                              outputs={"video": Artifact("core.video", uri=str(video), mime_type="video/mp4")},
                              provenance={"model": self.id,
                                          "checkpoint": str(checkpoint), "camera_format": CAMERA_FORMAT,
                                          "native_entry": "infer.py", "parameters": dict(parameters)})

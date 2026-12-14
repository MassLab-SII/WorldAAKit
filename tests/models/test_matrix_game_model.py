"""CPU contract for Matrix-Game 3.5's native camera-conditioned CLI."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from worldaakit.contracts import Artifact, Request
from worldaakit.registry import Registry


class MatrixGameModelTest(unittest.TestCase):
    def test_registered_camera_endpoint_calls_native_infer_with_exact_inputs(self):
        from worldaakit.models.matrix_game import MatrixGame3p5

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "runtime"
            runtime.mkdir()
            (runtime / "infer.py").write_text("# native entry fixture\n")
            (runtime / ".cache").mkdir()
            image = root / "anchor.png"
            image.write_bytes(b"fixture image")
            camera = root / "camera.npz"
            poses = np.repeat(np.eye(4, dtype=np.float32)[None], 85, axis=0)
            intrinsics = np.repeat(np.array([[500, 500, 240, 240]], dtype=np.float32), 85, axis=0)
            np.savez(camera, extrinsics_c2w=poses, intrinsics=intrinsics)

            class Context:
                run_dir = root / "run"
                work_dir = root / "run" / "model"
                calls = []

                def command(self, argv, **kwargs):
                    self.calls.append((argv, kwargs))
                    destination = Path(argv[argv.index("--output") + 1]) / "first_person"
                    destination /= argv[argv.index("--name") + 1]
                    destination.mkdir(parents=True)
                    (destination / "result.mp4").write_bytes(b"fixture native video")

            model = MatrixGame3p5({"runtime_root": str(runtime), "checkpoint": str(root / "first-person.safetensors"),
                                  "wan_dir": str(root / "wan"), "da3_dir": str(root / "da3"),
                                  "environment": "/envs/matrix/bin/python"})
            context = Context()
            model.start(context)
            request = Request(case_id="one", endpoint="camera", inputs={
                "image": Artifact.file("core.image", image),
                "prompt": Artifact.value("core.text", "move forward"),
                "camera": Artifact.value("control.camera_trajectory", {k: v.tolist() for k, v in np.load(camera).items()}),
            }, outputs=("video",), parameters={"seed": 3407, "steps": 25, "cfg_scale": 5.0})
            result = model.predict(request)
            argv, kwargs = context.calls[0]
            self.assertNotEqual(argv[0], str(runtime / "infer.py"))
            self.assertEqual(Path(argv[0]).parent, context.work_dir / "matrix-game" / "runtime-source")
            self.assertFalse((runtime / ".cache" / "infer_runs").exists())
            self.assertFalse((context.work_dir / "matrix-game" / "runtime-source" / ".cache").is_symlink())
            with np.load(argv[argv.index("--camera") + 1]) as native, np.load(camera) as source:
                for key in source.files:
                    np.testing.assert_allclose(native[key], source[key])
            self.assertEqual(argv[argv.index("--person") + 1], "first")
            self.assertEqual(argv[argv.index("--seed") + 1], "3407")
            self.assertEqual(kwargs["runtime"], "runtime-matrix-game-3.5-base")
            self.assertTrue(Path(result.outputs["video"].uri).is_file())
            self.assertEqual(Registry.discover(strict=True).model(model.id).spec().endpoint("camera").protocol,
                             "generation.camera_to_video")

    def test_rejects_camera_missing_intrinsics_before_native_inference(self):
        from worldaakit.models.matrix_game import validate_camera_npz

        with tempfile.TemporaryDirectory() as directory:
            camera = Path(directory) / "invalid.npz"
            np.savez(camera, extrinsics_c2w=np.repeat(np.eye(4)[None], 85, axis=0))
            with self.assertRaisesRegex(ValueError, "intrinsics"):
                validate_camera_npz(camera)
